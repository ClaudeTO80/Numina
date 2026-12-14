#!/usr/bin/env bash
# Clones each third-party dependency listed in 3rdParty/versions.txt and checks
# out the pinned commit. Existing directories are left untouched.
set -euo pipefail

root="$(cd "$(dirname "$0")/.." && pwd)"
versions="$root/3rdParty/versions.txt"

while read -r dir url sha; do
    case "$dir" in ''|'#'*) continue ;; esac
    target="$root/3rdParty/$dir"
    if [ -e "$target/.git" ]; then
        echo "skip  $dir (already present)"
        continue
    fi
    echo "fetch $dir @ ${sha:0:12}"
    git init -q "$target"
    git -C "$target" remote add origin "$url"
    git -C "$target" fetch -q --depth 1 origin "$sha"
    git -C "$target" checkout -q FETCH_HEAD
done < "$versions"
