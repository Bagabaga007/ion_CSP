#!/usr/bin/env bash

set -euo pipefail

die() {
    printf 'ion_CSP MLP container overlay digest: %s\n' "$*" >&2
    exit 2
}

if [[ $# -ne 2 ]]; then
    die "usage: $0 <overlay-root> <absolute-pythonpath>"
fi

overlay_root=$1
pythonpath=$2

[[ "$overlay_root" = /* ]] || die "overlay root must be absolute"
[[ "$overlay_root" != "/" ]] || die "overlay root must not be /"
[[ "$overlay_root" != *"/../"* && "$overlay_root" != *"/./"* && \
    "$overlay_root" != */.. && "$overlay_root" != */. ]] || \
    die "overlay root must not contain . or .. components"
[[ -d "$overlay_root" && ! -L "$overlay_root" ]] || \
    die "overlay root must be a non-symlink directory"
[[ "$pythonpath" != :* && "$pythonpath" != *: && "$pythonpath" != *::* ]] || \
    die "PYTHONPATH must not contain empty entries"

root_real=$(realpath -e -- "$overlay_root")
[[ "$root_real" = "$overlay_root" ]] || \
    die "overlay root must not resolve through a symlink"

manifest=$(mktemp)
trap 'rm -f -- "$manifest"' EXIT

entry_index=0
IFS=':' read -r -a entries <<< "$pythonpath"
if [[ ${#entries[@]} -eq 0 ]]; then
    die "PYTHONPATH must contain at least one entry"
fi

for entry in "${entries[@]}"; do
    [[ "$entry" = /* ]] || die "PYTHONPATH entries must be absolute"
    [[ "$entry" != *"/../"* && "$entry" != *"/./"* && \
        "$entry" != */.. && "$entry" != */. ]] || \
        die "PYTHONPATH entries must not contain . or .. components"
    [[ -e "$entry" && ! -L "$entry" ]] || \
        die "PYTHONPATH entry must be a non-symlink path: $entry"

    entry_real=$(realpath -e -- "$entry")
    case "$entry_real" in
        "$root_real"|"$root_real"/*) ;;
        *) die "PYTHONPATH entry is outside the overlay root: $entry" ;;
    esac

    if [[ "$entry_real" = "$root_real" ]]; then
        entry_rel="."
    else
        entry_rel=${entry_real#"$root_real"/}
    fi
    [[ "$entry_rel" != *$'\n'* && "$entry_rel" != *$'\t'* && "$entry_rel" != *$'\r'* ]] || \
        die "overlay paths must not contain control characters"
    printf 'entry\t%s\t%s\n' "$entry_index" "$entry_rel" >> "$manifest"

    symlink_path=$(find -P -- "$entry_real" -type l -print -quit)
    [[ -z "$symlink_path" ]] || die "overlay contains a symlink: $symlink_path"
    special_path=$(find -P -- "$entry_real" ! -type d ! -type f -print -quit)
    [[ -z "$special_path" ]] || die "overlay contains a non-regular file: $special_path"

    while IFS= read -r -d '' file; do
        file_rel=${file#"$root_real"/}
        [[ "$file_rel" != *$'\n'* && "$file_rel" != *$'\t'* && "$file_rel" != *$'\r'* ]] || \
            die "overlay paths must not contain control characters"
        file_size=$(stat -c '%s' -- "$file")
        file_sha256=$(sha256sum -- "$file" | awk '{print $1}')
        printf 'file\t%s\t%s\t%s\n' "$file_rel" "$file_size" "$file_sha256" >> "$manifest"
    done < <(find -P -- "$entry_real" -type f -print0 | LC_ALL=C sort -z)
    entry_index=$((entry_index + 1))
done

sha256sum -- "$manifest" | awk '{print $1}'
