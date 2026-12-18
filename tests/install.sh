#!/usr/bin/env bash
# Exercise the real installer with a tiny checkpoint and no GPU or network.
set -euo pipefail
root=$(dirname "$(dirname "$(realpath "$0")")")
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
export HOME="$tmp/home" XDG_CACHE_HOME="$tmp/cache"
unset MODEL_DIR PREFIX HF_HOME HF_HUB_CACHE HF_HUB_OFFLINE
pkg="$tmp/release copy"
prefix="$tmp/local prefix"
cli="$prefix/bin/nosia-nano"
mkdir -p "$pkg/bin" "$tmp/mocks" "$tmp/files" "$HOME"
cp -r "$root"/{install.sh,scripts,LICENSE,NOTICE,THIRD_PARTY_NOTICES.md,MODEL-LICENSE.md} "$pkg/"
cd "$pkg"
export PATH="$tmp/mocks:$PATH" FIXTURES="$tmp/files"
cat > "$tmp/mocks/nvidia-smi" <<'EOF'
#!/bin/bash
echo "${GPU:-NVIDIA GB10, 12.1}"
EOF
cat > "$tmp/mocks/ldd" <<'EOF'
#!/bin/bash
echo "libcudart.so.13 => /cuda/lib64/libcudart.so.13"
EOF
cat > "$tmp/mocks/curl" <<'EOF'
#!/bin/bash
set -eu
echo requested >> "$FIXTURES/requests"
while (( $# )); do
    case $1 in
        --output|-o) out=$2; shift ;;
        https://*) name=${1##*/} ;;
    esac
    shift
done
cp "$FIXTURES/$name" "$out"
EOF
cat > bin/nosia-nano <<'EOF'
#!/bin/bash
set -eu
[[ -s $1/params.json ]]
printf '%s\n' "$NANO_MODE" "$@"
EOF
chmod +x "$tmp"/mocks/* bin/nosia-nano
sha256sum bin/nosia-nano > binary.sha256
while read -r _ name; do
    echo "$name" > "$FIXTURES/$name"
    (cd "$FIXTURES" && sha256sum "$name")
done < "$root/model.sha256" > model.sha256

fail() { echo "unexpected success: $*" >&2; exit 1; }
reject() {
    if "$@" </dev/null > "$tmp/error" 2>&1; then fail "$@"; fi
}
install=(./install.sh --prefix "$prefix")
./install.sh --help > /dev/null
reject "${install[@]}" --unknown
reject "${install[@]}" --offline --download
reject "${install[@]}" --long-context --offline --model-dir "$FIXTURES"
grep -q 'source' "$tmp/error"
reject "${install[@]}" --offline
reject "${install[@]}"
reject "${install[@]}" --model-dir "$tmp/absent"
reject env GPU='Other, 8.0' "${install[@]}" --model-dir "$FIXTURES"
reject env XDG_CACHE_HOME="$prefix/lib" "${install[@]}" --download
[[ ! -e $FIXTURES/requests && ! -e $cli ]]
[[ ! -e $prefix/lib/nosia-nano ]]

mkdir -p "$prefix/bin"
echo unrelated > "$cli"
reject "${install[@]}" --model-dir "$FIXTURES"
reject "${install[@]}" --uninstall
grep -qx unrelated "$cli"
rm "$cli"

"${install[@]}" --offline --model-dir "$FIXTURES"
"$cli" --version | grep -Fxq 'nosia-nano 7.5.0'
"$cli" generate 'two words' 32 > "$tmp/output"
printf 'fp4\n%s\ngenerate\ntwo words\n32\n' "$FIXTURES" | diff -u - "$tmp/output"
"$cli" serve | tail -2 | diff -u <(printf 'serve\n18765\n') -
"$cli" serve 8888 | tail -2 | diff -u <(printf 'serve\n8888\n') -
reject "$cli" serve 0
reject "$cli" serve 65536
"${install[@]}" --offline --model-dir "$FIXTURES"
cp bin/nosia-nano "$tmp/good"
echo '# changed' >> bin/nosia-nano
reject "${install[@]}" --model-dir "$FIXTURES"
cmp "$tmp/good" "$prefix/lib/nosia-nano/engine"
cp "$tmp/good" bin/nosia-nano
cp -r "$FIXTURES" "$tmp/corrupt"
echo 'bad' > "$tmp/corrupt/params.json"
reject "${install[@]}" --model-dir "$tmp/corrupt"
"$cli" inspect
[[ ! -e $FIXTURES/requests ]]
"${install[@]}" --uninstall
[[ ! -L $cli && ! -e $cli && -s $FIXTURES/params.json ]]

export HF_HUB_CACHE="$tmp/partial hub"
partial=$HF_HUB_CACHE/models--mistralai--NemoChonk-Nano-95B-A7B-Preview/snapshots/9cd610c3f4de49ebdaed5ca745acee74757713d6
mkdir -p "$partial"
cp "$FIXTURES/params.json" "$tmp/params.blob"
ln -s "$tmp/params.blob" "$partial/params.json"
"${install[@]}" --download > "$tmp/download.log"
grep -q 'commercial license' "$tmp/download.log"
[[ -s $FIXTURES/requests ]]
model=$("$cli" inspect | sed -n 2p)
cmp MODEL-LICENSE.md "$model/LICENSE.md"
rm "$partial/params.json" "$tmp/params.blob"
cmp "$FIXTURES/params.json" "$model/params.json"
rm "$FIXTURES/requests"
"${install[@]}" --offline
[[ ! -e $FIXTURES/requests ]]
cd "$HOME"
"$cli" inspect
"$pkg/install.sh" --prefix "$prefix" --uninstall
[[ -s $model/params.json && ! -e $cli ]]

# The 512K profile needs a source build; a binary package must not silently
# install the standard profile when the longer context is requested.
cd "$pkg"
mv bin/nosia-nano "$tmp/mock-engine"
rm binary.sha256
export CUDA_HOME="$tmp/cuda"
mkdir -p "$CUDA_HOME/bin"
ln -s /bin/true "$CUDA_HOME/bin/nvcc"
cat > "$tmp/mocks/cargo" <<'EOF'
#!/bin/bash
set -eu
[[ ${RUSTUP_AUTO_INSTALL:-1} == 0 ]]
printf '%s\n' "$@" > "$FIXTURES/build-flags"
target=${!#}
mkdir -p "$target/release"
cp "$FIXTURES/../mock-engine" "$target/release/nosia-nano"
EOF
chmod +x "$tmp/mocks/cargo"
"${install[@]}" --offline --long-context --model-dir "$FIXTURES"
grep -Fxq -- '--offline' "$FIXTURES/build-flags"
grep -Fxq -- '--features=long-context' "$FIXTURES/build-flags"
"${install[@]}" --uninstall
echo "Installer checks passed."
