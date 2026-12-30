"""mkseedvr2golden.py -- the golden of tests/seedvr2_parity_test.cpp.

    mkseedvr2golden.py SRC OUT_DIR

SRC is a checkout of ComfyUI-SeedVR2_VideoUpscaler at f7362118d67d (numz), whose
src/models/dit_3b and dit_7b are checked by hash; they run under CPU Torch with the checkout's requirements
(diffusers, einops, omegaconf, psutil, rotary-embedding-torch).

Writes OUT_DIR/seedvr2_tiny/, a tiny random SeedVR2 laid out as ComfyUI-SeedVR2 ships it: the
NaDiT as seedvr2_tiny.safetensors (configs_3b/main.yaml at a width of 128: one head, a 256-wide
MLP, three blocks of which the first keeps separate visual and text weights, a 64-wide text input;
the blocks' linears E4M3 as in the release, everything else bf16) and pos_emb.pt, the fixed
prompt (58 rows, bf16). And OUT_DIR/seedvr2_golden.bin: the DiT's one step at t = 1000 and its
Euler endpoint x_t - v on two latent grids, a still of 1 x 48 x 48 (the shifted windows split it
in space) and a clip of 5 x 4 x 4 (they split it in time). Each runs twice on the same noise and
encoded latent, in bf16 as ComfyUI-SeedVR2 runs the model and in float64 from the same stored
weights, so radiance is judged against the bf16 run's own error.

The file is little-endian, a grid at a time, latents as [voxels, 16] in THW raster order: the
noise and the encoded latent (bf16), then the endpoint (f32 from the f64 run, then bf16 from the
bf16 run).

OUT_DIR/seedvr2_7b_tiny/ and seedvr2_7b_golden.bin are the same of 7B's network
(configs_7b/main.yaml at that width: a 512-wide MLP, every block with separate weights). Both of
its runs turn by the rotary's exact frequencies and angles, as the converter's table does and
ByteDance's code did; ComfyUI-SeedVR2 rounds angles of up to 402 to bf16, off by up to a radian,
which would hide any error of radiance's.

Run by hand, like the other mk*golden.py; the build and the suite never call it.
"""
import copy
import hashlib
import math
import sys
from pathlib import Path

import torch
from rotary_embedding_torch import apply_rotary_emb
from safetensors.torch import save_file

torch.set_grad_enabled(False)
torch.set_num_threads(1)

DIT_SHA256 = {"dit_3b": "3c84eb0b6123d1c35d95738c81c5d7eaa93bddc31ba1959e23e6199f18fb2acd",
              "dit_7b": "00b03d05cd6a6fa4a206800d7b27d2f8b1185cd47684b957060936ee3a0ae5db"}
WIDTH, TEXT_WIDTH, TEXT_ROWS, BLOCKS, MM_LAYERS = 128, 64, 58, 3, 1
GRIDS = ((1, 48, 48), (5, 4, 4))


def dit_hash(src, dit):
    root = src / "src/models" / dit
    h = hashlib.sha256()
    for p in sorted(root.rglob("*.py")):
        h.update(p.relative_to(root).as_posix().encode() + b"\0" + p.read_bytes())
    return h.hexdigest()


def make_dit_7b(nadit):
    windows = ["720pwin_by_size_bysize", "720pswin_by_size_bysize"]
    return nadit.NaDiT(
        vid_in_channels=33, vid_out_channels=16, vid_dim=WIDTH, txt_in_dim=TEXT_WIDTH, txt_dim=WIDTH,
        emb_dim=6 * WIDTH, heads=WIDTH // 128, head_dim=128, expand_ratio=4, norm="fusedrms", norm_eps=1e-5,
        ada="single", qk_bias=False, qk_rope=True, qk_norm="fusedrms", patch_size=[1, 2, 2], num_layers=BLOCKS,
        shared_mlp=False, shared_qkv=False, mlp_type="normal", block_type=["mmdit_sr"] * BLOCKS,
        window=[(4, 3, 3)] * BLOCKS, window_method=[windows[i % 2] for i in range(BLOCKS)])


def exact_rotary(model):
    """7B's rotary in float64 from pi linspace(1, 128, 10), its result rounded to the run's dtype."""
    for block in model.blocks:
        rope = block.attn.rope
        rope.rope.freqs = torch.linspace(1, 128, 10, dtype=torch.float64) * math.pi

        def forward(q, k, shape, cache, rope=rope):
            freqs = rope.get_freqs(shape)
            return tuple(apply_rotary_emb(freqs, x.double().transpose(0, 1)).transpose(0, 1).to(x.dtype)
                         for x in (q, k))

        rope.forward = forward


def make_dit(nadit):
    windows = ["720pwin_by_size_bysize", "720pswin_by_size_bysize"]
    return nadit.NaDiT(
        vid_in_channels=33, vid_out_channels=16, vid_dim=WIDTH, vid_out_norm="fusedrms",
        txt_in_dim=TEXT_WIDTH, txt_in_norm="fusedln", txt_dim=WIDTH, emb_dim=6 * WIDTH, heads=WIDTH // 128,
        head_dim=128, expand_ratio=1, norm="fusedrms", norm_eps=1e-5, ada="single", qk_bias=False,
        qk_norm="fusedrms", patch_size=[1, 2, 2], num_layers=BLOCKS, mm_layers=MM_LAYERS, mlp_type="swiglu",
        msa_type=None, block_type=["mmdit_sr"] * BLOCKS, window=[(4, 3, 3)] * BLOCKS,
        window_method=[windows[i % 2] for i in range(BLOCKS)], rope_type="mmrope3d", rope_dim=128)


def randomise(model, gen):
    """Weights at 1 / sqrt(fan-in), gains near one and small biases and shifts: every layer
    contributes. The blocks' linears are rounded to E4M3, everything else to bf16, as stored."""
    for name, p in model.named_parameters():
        if p.ndim >= 2:
            v = torch.randn(p.shape, generator=gen) / math.sqrt(p[0].numel())
        elif "norm" in name or name.endswith("_scale"):
            v = 1 + 0.1 * torch.randn(p.shape, generator=gen)
        else:
            v = 0.1 * torch.randn(p.shape, generator=gen)
        stored = torch.float8_e4m3fn if is_fp8(name, p) else torch.bfloat16
        p.copy_(v.to(stored).float())


def is_fp8(name, p):
    return name.startswith("blocks.") and p.ndim == 2


def step(model, x_t, lq, text, grid, dtype):
    """One Euler step at t = 1000 from the noise: x_t - v, with the SR condition [lq | 1]."""
    vid = torch.cat([x_t, lq, torch.ones_like(x_t[:, :1])], dim=-1).to(dtype)
    v = model(vid=vid, txt=text.to(dtype), vid_shape=torch.tensor([grid]), txt_shape=torch.tensor([[TEXT_ROWS]]),
              timestep=torch.tensor([1000.0])).vid_sample
    return x_t.to(dtype) - v


def write(out, name, model):
    gen = torch.Generator().manual_seed(0)
    randomise(model, gen)
    text = (0.5 * torch.randn((TEXT_ROWS, TEXT_WIDTH), generator=gen)).to(torch.bfloat16)

    (out / f"{name}_tiny").mkdir(parents=True, exist_ok=True)
    state = {k: v.to(torch.float8_e4m3fn if is_fp8(k, v) else torch.bfloat16).contiguous()
             for k, v in model.state_dict().items()}
    save_file(state, out / f"{name}_tiny/{name}_tiny.safetensors")
    torch.save(text.clone(), out / f"{name}_tiny/pos_emb.pt")

    m64, m16 = copy.deepcopy(model).double(), model.to(torch.bfloat16)
    if name == "seedvr2_7b":
        exact_rotary(m64)
        exact_rotary(m16)
    bf16 = torch.bfloat16
    with open(out / f"{name}_golden.bin", "wb") as f:
        for grid in GRIDS:
            voxels = math.prod(grid)
            x_t = torch.randn((voxels, 16), generator=gen).to(bf16)
            lq = torch.randn((voxels, 16), generator=gen).to(bf16)
            precise = step(m64, x_t.double(), lq.double(), text.double(), grid, torch.float64)
            upstream = step(m16, x_t, lq, text, grid, bf16)
            for t in (x_t, lq):
                f.write(t.contiguous().view(torch.int16).numpy().tobytes())
            f.write(precise.float().contiguous().numpy().tobytes())
            f.write(upstream.contiguous().view(torch.int16).numpy().tobytes())
            err = (upstream.double() - precise).flatten()
            print(f"{name} {grid}: rms {precise.square().mean().sqrt():.4g}, bf16 run relative rms "
                  f"{err.norm() / precise.flatten().norm():.4g}, max {err.abs().max():.4g}")


def main():
    src, out = Path(sys.argv[1]), Path(sys.argv[2])
    for dit, sha in DIT_SHA256.items():
        assert dit_hash(src, dit) == sha, (dit, dit_hash(src, dit))
    sys.path.insert(0, str(src))
    from src.models.dit_3b import nadit as nadit_3b
    from src.models.dit_7b import nadit as nadit_7b

    write(out, "seedvr2", make_dit(nadit_3b))
    write(out, "seedvr2_7b", make_dit_7b(nadit_7b))


if __name__ == "__main__":
    main()
