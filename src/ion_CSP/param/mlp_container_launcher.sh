#!/usr/bin/env bash

set -euo pipefail

export PATH=/usr/bin:/bin

die() {
    printf 'ion_CSP MLP container launcher: %s\n' "$*" >&2
    exit 2
}

if [[ $# -lt 2 ]]; then
    die "usage: $0 <container-python> <script> [args ...]"
fi

: "${ION_CSP_MLP_CONTAINER_RUNTIME:?ION_CSP_MLP_CONTAINER_RUNTIME is required}"
: "${ION_CSP_MLP_CONTAINER_IMAGE:?ION_CSP_MLP_CONTAINER_IMAGE is required}"
: "${ION_CSP_MLP_CONTAINER_ROOT:?ION_CSP_MLP_CONTAINER_ROOT is required}"
: "${ION_CSP_MLP_CONTAINER_PYTHONPATH:?ION_CSP_MLP_CONTAINER_PYTHONPATH is required}"
: "${ION_CSP_MLP_CONTAINER_IMAGE_SHA256:?ION_CSP_MLP_CONTAINER_IMAGE_SHA256 is required}"
: "${ION_CSP_MLP_CONTAINER_OVERLAY_SHA256:?ION_CSP_MLP_CONTAINER_OVERLAY_SHA256 is required}"
: "${CUDA_VISIBLE_DEVICES:?CUDA_VISIBLE_DEVICES is required for a GPU Slurm task}"
: "${SLURM_JOB_ID:?SLURM_JOB_ID is required for a Slurm task}"

runtime=$ION_CSP_MLP_CONTAINER_RUNTIME
image=$ION_CSP_MLP_CONTAINER_IMAGE
container_root=$ION_CSP_MLP_CONTAINER_ROOT
container_pythonpath=$ION_CSP_MLP_CONTAINER_PYTHONPATH
expected_sha256=${ION_CSP_MLP_CONTAINER_IMAGE_SHA256,,}
expected_overlay_sha256=${ION_CSP_MLP_CONTAINER_OVERLAY_SHA256,,}
container_python=$1
shift

[[ "$runtime" = /* ]] || die "runtime must be an absolute path"
[[ "$image" = /* ]] || die "image must be an absolute path"
[[ "$container_root" = /* ]] || die "container root must be an absolute path"
[[ "$container_python" = /* ]] || die "container Python must be an absolute path"
[[ "$container_root" != "/" ]] || die "container root must not be /"
[[ "$expected_sha256" =~ ^[[:xdigit:]]{64}$ ]] || \
    die "image SHA-256 must be exactly 64 hexadecimal characters"
[[ "$expected_overlay_sha256" =~ ^[[:xdigit:]]{64}$ ]] || \
    die "overlay SHA-256 must be exactly 64 hexadecimal characters"

for configured_path in "$runtime" "$image" "$container_root" "$container_python"; do
    [[ "$configured_path" != *"/../"* && "$configured_path" != *"/./"* && \
        "$configured_path" != */.. && "$configured_path" != */. ]] || \
        die "configured paths must not contain . or .. components"
done

[[ -x "$runtime" ]] || die "Apptainer runtime is not executable: $runtime"
[[ -f "$image" ]] || die "container image is missing: $image"
[[ -d "$container_root" ]] || die "container root is missing: $container_root"
[[ -d "$PWD" ]] || die "task working directory is missing: $PWD"

IFS=':' read -r -a pythonpath_entries <<< "$container_pythonpath"
container_root_prefix=${container_root%/}
for pythonpath_entry in "${pythonpath_entries[@]}"; do
    [[ "$pythonpath_entry" = /* ]] || \
        die "PYTHONPATH entries must be absolute paths"
    [[ "$pythonpath_entry" != *"/../"* && "$pythonpath_entry" != *"/./"* && \
        "$pythonpath_entry" != */.. && "$pythonpath_entry" != */. ]] || \
        die "PYTHONPATH entries must not contain . or .. components"
    case "$pythonpath_entry" in
        "$container_root_prefix"|"$container_root_prefix"/*) ;;
        *) die "PYTHONPATH entry must be under the bound container root: $pythonpath_entry" ;;
    esac
    [[ -e "$pythonpath_entry" ]] || \
        die "PYTHONPATH entry is missing: $pythonpath_entry"
done

overlay_digest_helper="$PWD/mlp_container_overlay_digest.sh"
[[ -f "$overlay_digest_helper" && -r "$overlay_digest_helper" && ! -L "$overlay_digest_helper" ]] || \
    die "overlay digest helper is missing, unreadable, or not a regular file"

safe_env=/usr/bin/env
[[ -x "$safe_env" ]] || safe_env=/bin/env
[[ -x "$safe_env" ]] || die "sanitizing env utility is unavailable"

actual_sha256=$(
    "$safe_env" -i PATH=/usr/bin:/bin HOME=/ \
        sha256sum -- "$image" | awk '{print $1}'
)
[[ "$actual_sha256" = "$expected_sha256" ]] || die "container image SHA-256 mismatch"

actual_overlay_sha256=$(
    "$safe_env" -i PATH=/usr/bin:/bin HOME=/ \
        /bin/bash "$overlay_digest_helper" "$container_root" "$container_pythonpath"
)
[[ "$actual_overlay_sha256" = "$expected_overlay_sha256" ]] || \
    die "container overlay SHA-256 mismatch"

# Apptainer starts with a read-only image.  Keep every writable Python cache
# inside the task directory so concurrent Slurm tasks cannot share or corrupt
# a user's home directory.
cache_root="$PWD/.ion_csp_container_cache"
home_dir="$cache_root/home"
xdg_cache_dir="$cache_root/xdg"
torch_home="$cache_root/torch"
torch_extensions_dir="$cache_root/torch_extensions"
triton_cache_dir="$cache_root/triton"
torchinductor_cache_dir="$cache_root/torchinductor"
mkdir -p "$home_dir" "$xdg_cache_dir" "$torch_home" "$torch_extensions_dir" \
    "$triton_cache_dir" "$torchinductor_cache_dir"

apptainer_env=(
    --env "ION_CSP_MLP_CONTAINER_IMAGE=$image"
    --env "ION_CSP_MLP_CONTAINER_ROOT=$container_root"
    --env "PYTHONPATH=$container_pythonpath"
    --env "ION_CSP_MLP_CONTAINER_PYTHONPATH=$container_pythonpath"
    --env "ION_CSP_MLP_CONTAINER_IMAGE_SHA256=$actual_sha256"
    --env "ION_CSP_MLP_CONTAINER_OVERLAY_SHA256=$actual_overlay_sha256"
    --env "HOME=$home_dir"
    --env "XDG_CACHE_HOME=$xdg_cache_dir"
    --env "TORCH_HOME=$torch_home"
    --env "TORCH_EXTENSIONS_DIR=$torch_extensions_dir"
    --env "TRITON_CACHE_DIR=$triton_cache_dir"
    --env "TORCHINDUCTOR_CACHE_DIR=$torchinductor_cache_dir"
    --env "PYTHONDONTWRITEBYTECODE=1"
    --env "PYTHONNOUSERSITE=1"
    --env "OMP_NUM_THREADS=1"
    --env "MKL_NUM_THREADS=1"
    --env "NUMEXPR_NUM_THREADS=1"
)
apptainer_env+=(--env "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES")
apptainer_env+=(--env "SLURM_JOB_ID=$SLURM_JOB_ID")

exec "$safe_env" -i PATH=/usr/bin:/bin HOME="$home_dir" \
    "$runtime" exec --nv --cleanenv --no-home \
    --bind "$container_root:$container_root" \
    --bind "$PWD:$PWD" \
    "${apptainer_env[@]}" \
    "$image" "$container_python" "$@"
