#!/usr/bin/env bash
# Compare the complete source delta of the built checkout against the project patch.
set -euo pipefail
patch=$(realpath "${1:?current project patch}")
sim=$(realpath "${2:?built simulator checkout}")
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
cd "$sim"
expected_base=b3378cb9585c7fda0a5088100f7c5cdb60f4b0bd
test "$(git rev-parse HEAD)" = "$expected_base"
awk '/^diff --git / {print substr($4,3)}' "$patch" | sort >"$work/patch-paths"
git ls-files -m -o --exclude-standard | sort >"$work/built-paths"
cmp "$work/patch-paths" "$work/built-paths"
mkdir "$work/source"
while IFS= read -r file; do
    if git cat-file -e "HEAD:$file" 2>/dev/null; then
        mkdir -p "$work/source/$(dirname "$file")"
        git show "HEAD:$file" >"$work/source/$file"
    fi
done <"$work/patch-paths"
(cd "$work/source" && git apply "$patch")
while IFS= read -r file; do
    cmp "$work/source/$file" "$file"
done <"$work/patch-paths"
echo "FlashGPU-Sim base: $expected_base"
echo "Patched source files checked: $(wc -l < "$work/patch-paths")"
sha256sum "$patch"
