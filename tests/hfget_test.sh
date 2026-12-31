#!/bin/sh
# hfget_test.sh -- offline unit tests for scripts/hfget.sh using a mock curl binary.
set -u

HFGET=${1:-$(dirname "$0")/../scripts/hfget.sh}
command -v jq >/dev/null 2>&1 || { echo "hfget_test: jq not found, skipping"; exit 77; }
command -v sha256sum >/dev/null 2>&1 || { echo "hfget_test: sha256sum not found, skipping"; exit 77; }

T=$(mktemp -d)
trap 'rm -rf "$T"' EXIT

MOCK_BIN="$T/bin"
MOCK_DIR="$T/mock"
MOCK_LOG="$T/log"
mkdir -p "$MOCK_BIN" "$MOCK_DIR/files" "$MOCK_LOG"

cat > "$MOCK_BIN/curl" <<'EOF'
#!/bin/sh
set -eu
hdr_out=""
file_out=""
resumed=0
url=""
while [ $# -gt 0 ]; do
    case "$1" in
        -K)
            shift
            if [ "$1" = "-" ]; then
                cat >> "$MOCK_LOG/curl_stdin"
            fi
            ;;
        -D)
            shift
            hdr_out=$1
            ;;
        -o)
            shift
            file_out=$1
            ;;
        -C)
            shift
            resumed=1
            ;;
        --proto|--proto-redir|--retry|--retry-delay)
            shift
            ;;
        --)
            shift
            url=${1:-}
            break
            ;;
        -*)
            ;;
        *)
            url=$1
            ;;
    esac
    shift
done

printf '%s\n' "$url" >> "$MOCK_LOG/urls"

case "$url" in
    https://huggingface.co/api/models/*/tree/*cursor=p2*)
        if [ -n "$hdr_out" ]; then
            if [ -f "$MOCK_DIR/page2.hdr" ]; then cp "$MOCK_DIR/page2.hdr" "$hdr_out"; else : > "$hdr_out"; fi
        fi
        cat "$MOCK_DIR/page2.json"
        exit 0
        ;;
    https://huggingface.co/api/models/*/tree/*)
        if [ -n "$hdr_out" ]; then
            if [ -f "$MOCK_DIR/page1.hdr" ]; then cp "$MOCK_DIR/page1.hdr" "$hdr_out"; else : > "$hdr_out"; fi
        fi
        cat "$MOCK_DIR/page1.json"
        exit 0
        ;;
    https://huggingface.co/*/resolve/*/*)
        rel=${url#*/resolve/*/}
        if [ "$resumed" = 1 ]; then
            printf '%s\n' "$rel" >> "$MOCK_LOG/resume_urls"
        fi
        if [ -n "${MOCK_FAIL_ON:-}" ] && [ "$rel" = "$MOCK_FAIL_ON" ]; then
            exit 22
        fi
        key=$(printf '%s' "$rel" | tr '/' '_')
        src="$MOCK_DIR/files/$key"
        [ -f "$src" ] || { echo "mock curl: missing fixture $src for $url" >&2; exit 22; }
        if [ "$resumed" = 1 ]; then
            cur=$(stat -c %s "$file_out" 2>/dev/null || echo 0)
            rem=$(stat -c %s "$src")
            [ "$cur" -le "$rem" ] || exit 22
            dd if="$src" bs=1 skip="$cur" 2>/dev/null >> "$file_out"
        else
            cp "$src" "$file_out"
        fi
        exit 0
        ;;
    *)
        echo "mock curl: unexpected url $url" >&2
        exit 22
        ;;
esac
EOF
chmod +x "$MOCK_BIN/curl"

PATH="$MOCK_BIN:$PATH"
export PATH MOCK_DIR MOCK_LOG

fails=0
ok()   { echo "  ok   $1"; }
fail() { echo "  FAIL $1"; fails=$((fails + 1)); }

check_rc() {
    label=$1; want=$2; got=$3
    if [ "$got" -eq "$want" ]; then ok "$label"; else fail "$label (got rc=$got, want $want)"; fi
}

# ---- 1. HF_TOKEN control-char / quote / single-backslash injection & HFGET_JOBS validation ----
dest="$T/dest_tok"
rc=0; HF_TOKEN='tok\escape' sh "$HFGET" org/repo "$dest" main >/dev/null 2>&1 || rc=$?
check_rc "HF_TOKEN single backslash rejected" 2 "$rc"

rc=0; HF_TOKEN='tok"quote' sh "$HFGET" org/repo "$dest" main >/dev/null 2>&1 || rc=$?
check_rc "HF_TOKEN double quote rejected" 2 "$rc"

_nl=$(printf 'a\nb')
rc=0; HF_TOKEN="$_nl" sh "$HFGET" org/repo "$dest" main >/dev/null 2>&1 || rc=$?
check_rc "HF_TOKEN newline rejected" 2 "$rc"

_cr=$(printf 'a\rb')
rc=0; HF_TOKEN="$_cr" sh "$HFGET" org/repo "$dest" main >/dev/null 2>&1 || rc=$?
check_rc "HF_TOKEN carriage return rejected" 2 "$rc"

_tab=$(printf 'a\tb')
rc=0; HF_TOKEN="$_tab" sh "$HFGET" org/repo "$dest" main >/dev/null 2>&1 || rc=$?
check_rc "HF_TOKEN tab rejected" 2 "$rc"

rc=0; HFGET_JOBS=0 sh "$HFGET" org/repo "$dest" main >/dev/null 2>&1 || rc=$?
check_rc "HFGET_JOBS=0 rejected" 2 "$rc"

rc=0; HFGET_JOBS=abc sh "$HFGET" org/repo "$dest" main >/dev/null 2>&1 || rc=$?
check_rc "HFGET_JOBS=abc rejected" 2 "$rc"

# ---- 2. RFC 8288 Link: multi-entry pagination, percent-encoding, LFS sha256, .bin skip ----
printf '0123456789' > "$MOCK_DIR/files/config.json"
printf 'hello' > "$MOCK_DIR/files/sub_a%20b%25.txt"
printf '0123456789abcdef' > "$MOCK_DIR/files/weights.safetensors"
printf 'skipme' > "$MOCK_DIR/files/model.bin"
lfs_sha=$(sha256sum "$MOCK_DIR/files/weights.safetensors" | awk '{print $1}')

cat > "$MOCK_DIR/page1.hdr" <<'EOF'
HTTP/2 200
Link: <https://huggingface.co/api/models/org/repo/tree/main?cursor=p0>; rel="prev", <https://huggingface.co/api/models/org/repo/tree/main?cursor=p2>; rel="next"
EOF
cat > "$MOCK_DIR/page1.json" <<'EOF'
[
  {"type": "file", "path": "config.json", "size": 10},
  {"type": "file", "path": "sub/a b%.txt", "size": 5}
]
EOF
: > "$MOCK_DIR/page2.hdr"
cat > "$MOCK_DIR/page2.json" <<EOF
[
  {"type": "file", "path": "weights.safetensors", "size": 16, "lfs": {"oid": "sha256:$lfs_sha"}},
  {"type": "file", "path": "model.bin", "size": 6}
]
EOF

dest="$T/dest_main"
: > "$MOCK_LOG/curl_stdin"; : > "$MOCK_LOG/urls"; : > "$MOCK_LOG/resume_urls"
rc=0; HF_TOKEN="valid_tok_123" HFGET_JOBS=2 sh "$HFGET" org/repo "$dest" main >/dev/null 2>&1 || rc=$?
check_rc "paginated download succeeds" 0 "$rc"

if [ -f "$dest/config.json" ] && [ "$(cat "$dest/config.json")" = "0123456789" ] \
   && [ -f "$dest/sub/a b%.txt" ] && [ "$(cat "$dest/sub/a b%.txt")" = "hello" ] \
   && [ -f "$dest/weights.safetensors" ] && [ "$(cat "$dest/weights.safetensors")" = "0123456789abcdef" ] \
   && [ ! -e "$dest/model.bin" ] && [ -f "$dest/.hfget-manifest" ]; then
    ok "files, percent-encoding, LFS sha256, and .bin skip verified"
else
    fail "downloaded tree mismatch"
fi

if grep -qF 'header = "Authorization: Bearer valid_tok_123"' "$MOCK_LOG/curl_stdin"; then
    ok "HF_TOKEN passed via curl -K stdin"
else
    fail "HF_TOKEN missing from curl -K stdin"
fi

# ---- 3. Shrunk remote file and grown non-LFS file refetch without -C - ----
printf 'abcd' > "$MOCK_DIR/files/config.json"
printf 'NEW_PREFIX_!' > "$MOCK_DIR/files/sub_a%20b%25.txt"
cat > "$MOCK_DIR/page1.json" <<'EOF'
[
  {"type": "file", "path": "config.json", "size": 4},
  {"type": "file", "path": "sub/a b%.txt", "size": 12}
]
EOF
: > "$MOCK_LOG/resume_urls"
rc=0; HFGET_JOBS=1 sh "$HFGET" org/repo "$dest" main >/dev/null 2>&1 || rc=$?
check_rc "shrunk and grown non-LFS refetch succeeds" 0 "$rc"

if [ "$(cat "$dest/config.json")" = "abcd" ] \
   && [ "$(cat "$dest/sub/a b%.txt")" = "NEW_PREFIX_!" ] \
   && [ ! -s "$MOCK_LOG/resume_urls" ]; then
    ok "shrunk and non-LFS files refetched cleanly without -C -"
else
    fail "shrunk/non-LFS content or resume mismatch"
fi

# ---- 4. LFS partial file resumes with -C - and verifies sha256 ----
printf '01234567' > "$dest/weights.safetensors"
: > "$MOCK_LOG/resume_urls"
rc=0; HFGET_JOBS=1 sh "$HFGET" org/repo "$dest" main >/dev/null 2>&1 || rc=$?
check_rc "LFS partial resume succeeds" 0 "$rc"

if [ "$(cat "$dest/weights.safetensors")" = "0123456789abcdef" ] \
   && grep -qxF "weights.safetensors" "$MOCK_LOG/resume_urls"; then
    ok "LFS partial resumed with -C - and passed sha256"
else
    fail "LFS partial resume mismatch"
fi

# ---- 5. Warm symlink refusal & direct child validation ----
printf 'SAFE' > "$T/victim"
rm -f "$dest/config.json"
ln -s "$T/victim" "$dest/config.json"
rc=0; HFGET_JOBS=1 sh "$HFGET" org/repo "$dest" main >/dev/null 2>&1 || rc=$?
if [ "$rc" -ne 0 ] && [ "$(cat "$T/victim")" = "SAFE" ]; then
    ok "warm symlink target refused and victim untouched"
else
    fail "warm symlink was not refused (rc=$rc)"
fi
rm -f "$dest/config.json"
printf 'abcd' > "$dest/config.json"

rc=0
HFGET_CHILD=1 HFGET_DEST="$dest" HFGET_REPO=org/repo HFGET_REV=main HFGET_MAN_OUT="$T/cm" \
    sh "$HFGET" "$(printf '4\t\t.hfget-manifest.tmp')" >/dev/null 2>&1 || rc=$?
check_rc "child refuses .hfget-manifest* path" 1 "$rc"

rc=0
HFGET_CHILD=1 HFGET_DEST="$dest" HFGET_REPO=org/repo HFGET_REV=main HFGET_MAN_OUT="$T/cm" \
    sh "$HFGET" "$(printf 'abc\t\tconfig.json')" >/dev/null 2>&1 || rc=$?
check_rc "child refuses non-numeric size" 1 "$rc"

# ---- 6. Disk-full exits 3 without creating dest ----
: > "$MOCK_DIR/page1.hdr"
cat > "$MOCK_DIR/page1.json" <<'EOF'
[
  {"type": "file", "path": "huge.bin", "size": 112589990684262400}
]
EOF
fresh_dest="$T/does_not_exist/sub"
rc=0; HFGET_JOBS=1 sh "$HFGET" org/repo "$fresh_dest" main >/dev/null 2>&1 || rc=$?
if [ "$rc" -eq 3 ] && [ ! -e "$T/does_not_exist" ]; then
    ok "disk-full exits 3 without creating dest"
else
    fail "disk-full behavior wrong (rc=$rc, exists=$([ -e "$T/does_not_exist" ] && echo yes || echo no))"
fi

# ---- 7. Interrupted update removes stale .hfget-manifest ----
cat > "$MOCK_DIR/page1.json" <<'EOF'
[
  {"type": "file", "path": "config.json", "size": 4}
]
EOF
rc=0; HFGET_JOBS=1 sh "$HFGET" org/repo "$dest" main >/dev/null 2>&1 || rc=$?
check_rc "baseline single-file manifest refresh" 0 "$rc"

printf '123456' > "$MOCK_DIR/files/config.json"
cat > "$MOCK_DIR/page1.json" <<'EOF'
[
  {"type": "file", "path": "config.json", "size": 6}
]
EOF
rc=0; MOCK_FAIL_ON=config.json HFGET_JOBS=1 sh "$HFGET" org/repo "$dest" main >/dev/null 2>&1 || rc=$?
if [ "$rc" -ne 0 ] && [ ! -e "$dest/.hfget-manifest" ]; then
    ok "interrupted update removed stale .hfget-manifest"
else
    fail "stale .hfget-manifest survived interrupted update (rc=$rc)"
fi

# ---- 8. Interrupted update preserves prior OIDs so resume refetches changed same-size LFS files ----
dest_same="$T/dest_same_size"
printf 'AAAAAAAAAAAAAAAA' > "$MOCK_DIR/files/same.bin"
printf 'abcd' > "$MOCK_DIR/files/config.json"
sha_a=$(sha256sum "$MOCK_DIR/files/same.bin" | awk '{print $1}')
: > "$MOCK_DIR/page1.hdr"
cat > "$MOCK_DIR/page1.json" <<EOF
[
  {"type": "file", "path": "config.json", "size": 4},
  {"type": "file", "path": "same.bin", "size": 16, "lfs": {"oid": "sha256:$sha_a"}}
]
EOF
rc=0; HFGET_JOBS=1 sh "$HFGET" org/repo "$dest_same" main >/dev/null 2>&1 || rc=$?
check_rc "same-size baseline download succeeds" 0 "$rc"

printf 'BBBBBBBBBBBBBBBB' > "$MOCK_DIR/files/same.bin"
printf '123456' > "$MOCK_DIR/files/config.json"
sha_b=$(sha256sum "$MOCK_DIR/files/same.bin" | awk '{print $1}')
cat > "$MOCK_DIR/page1.json" <<EOF
[
  {"type": "file", "path": "config.json", "size": 6},
  {"type": "file", "path": "same.bin", "size": 16, "lfs": {"oid": "sha256:$sha_b"}}
]
EOF
# Fail on same.bin so the interrupted run removes .hfget-manifest while leaving rev-A same.bin on disk.
rc=0; MOCK_FAIL_ON=same.bin HFGET_JOBS=1 sh "$HFGET" org/repo "$dest_same" main >/dev/null 2>&1 || rc=$?
if [ "$rc" -ne 0 ] && [ ! -e "$dest_same/.hfget-manifest" ] && [ -f "$dest_same/.hfget-manifest.prev" ]; then
    ok "interrupted same-size update hid live manifest and kept .hfget-manifest.prev"
else
    fail "interrupted same-size update manifest state wrong (rc=$rc)"
fi

# Resume must still detect that same.bin changed (same 16B size, new sha256) and refetch it.
rc=0; HFGET_JOBS=1 sh "$HFGET" org/repo "$dest_same" main >/dev/null 2>&1 || rc=$?
check_rc "same-size resume succeeds" 0 "$rc"
if [ "$(cat "$dest_same/same.bin")" = "BBBBBBBBBBBBBBBB" ] \
   && [ -f "$dest_same/.hfget-manifest" ] \
   && [ ! -e "$dest_same/.hfget-manifest.prev" ]; then
    ok "resumed update refetched changed same-size LFS file and cleaned .hfget-manifest.prev"
else
    fail "resumed update skipped changed same-size LFS file (content=$(cat "$dest_same/same.bin"))"
fi

if [ "$fails" -ne 0 ]; then
    echo "hfget_test: $fails check(s) failed" >&2
    exit 1
fi
echo "hfget_test: all checks passed"
