/* r4d_attn_prefill_h128_i8.h -- launch interface of r4d_attn_prefill_h128_i8.hip, the matrix-core
 * prompt forms of paged attention over the int8 cache at head_dim 128, and of a decode step's segments. */
#pragma once
#include <hip/hip_runtime.h>

#include <cstdint>

struct R4dI8PrefillArgs {
    const uint16_t* q;    long long q_rs, q_hs;    /* bf16; pitches in elements */
    const unsigned char* kv; long long kv_sh;      /* one block of one KV head: 16 rows of 260 bytes */
    unsigned kv_sb;                                /* bytes between blocks */
    const int*   bt;      long long bt_rs;
    const int*   seqused;
    const int*   cu;                               /* ragged batch, or null: q_len rows a sequence */
    const float* kdes;
    const float* vdes;
    uint16_t*    out;     long long o_rs, o_hs;
    float scale;                                   /* full: the softmax scale; window: times log2(e) */
    int   n_seq, q_len, max_blocks, kv_heads, gqa_sh, causal, window;
    int   bq;                                      /* query positions a workgroup */
};

/* Runs the launch, or returns 1 without launching when it is not served or the caller's own kernel is
 * the faster one for its shape (the caller then runs that, with the same output bits). `rows`: the rows
 * of all sequences. `n_blocks`: the pool's blocks, the bound the kernel's 32-bit offsets are checked
 * with. `window` in the arguments picks the arithmetic: 0 the query-tiled prefill's
 * (r4d_attn_prefill_h256_gqa6.hip), else the windowed kernel's (r4d_attn_paged_window.hip). */
int r4d_attn_prefill_h128_i8_launch(R4dI8PrefillArgs p, long long rows, long long kv_sb, long long n_blocks,
                                    int wgps, hipStream_t s);

/* A full layer's decode or verify step at five to sixteen query positions of sixteen heads: launches the
 * kernel that writes the step's `splits` segments into `scratch` for the merge, with the bits of
 * r4d_attn_decode_kernel, or returns 1 without launching when it is not served (the caller then runs that
 * kernel). `chain`: the chained form (r4d_chain.h). `total_q`: the query rows of all sequences. */
int r4d_attn_decode_h128_i8_launch(R4dI8PrefillArgs p, void* scratch, int splits, int total_q, bool chain,
                                   long long kv_sb, long long n_blocks, void* stream);
