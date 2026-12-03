import hashlib
import os
import shutil
import subprocess
from pathlib import Path

import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[2]
LAUNCHER = PROJECT_ROOT / "src/ion_CSP/param/mlp_container_launcher.sh"
OVERLAY_HELPER = PROJECT_ROOT / "src/ion_CSP/param/mlp_container_overlay_digest.sh"


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.mark.parametrize("helper_mode", [0o755, 0o644])
def test_launcher_sanitizes_hostile_apptainer_environment_and_propagates_allowlist(
    tmp_path, helper_mode,
):
    task_dir = tmp_path / "task"
    task_dir.mkdir()
    root = tmp_path / "overlay"
    package_dir = root / "pkgs"
    package_dir.mkdir(parents=True)
    (package_dir / "module.py").write_text("VALUE = 1\n", encoding="utf-8")
    shutil.copy2(LAUNCHER, task_dir / LAUNCHER.name)
    shutil.copy2(OVERLAY_HELPER, task_dir / OVERLAY_HELPER.name)
    (task_dir / LAUNCHER.name).chmod(0o755)
    (task_dir / OVERLAY_HELPER.name).chmod(helper_mode)

    image = tmp_path / "python312.sif"
    image.write_bytes(b"test image")
    runtime = tmp_path / "fake-apptainer"
    runtime.write_text(
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        "env | sort > \"$(dirname \"$0\")/runtime-env.txt\"\n"
        "printf '%s\\n' \"$@\" > \"$(dirname \"$0\")/runtime-argv.txt\"\n"
        "if env | grep -Eq '^(APPTAINERENV_|SINGULARITYENV_|APPTAINER_BIND|SINGULARITY_BIND)'; then exit 9; fi\n",
        encoding="utf-8",
    )
    runtime.chmod(0o755)

    overlay_digest = subprocess.run(
        [
            str(OVERLAY_HELPER),
            str(root),
            str(package_dir),
        ],
        check=True,
        text=True,
        capture_output=True,
    ).stdout.strip()
    environment = os.environ.copy()
    environment.update(
        {
            "ION_CSP_MLP_CONTAINER_RUNTIME": str(runtime),
            "ION_CSP_MLP_CONTAINER_IMAGE": str(image),
            "ION_CSP_MLP_CONTAINER_ROOT": str(root),
            "ION_CSP_MLP_CONTAINER_PYTHONPATH": str(package_dir),
            "ION_CSP_MLP_CONTAINER_IMAGE_SHA256": _digest(image),
            "ION_CSP_MLP_CONTAINER_OVERLAY_SHA256": overlay_digest,
            "CUDA_VISIBLE_DEVICES": "GPU-test-visible",
            "SLURM_JOB_ID": "12345",
            "APPTAINERENV_HOSTILE": "should-not-enter-container",
            "SINGULARITYENV_HOSTILE": "should-not-enter-container",
            "APPTAINER_BIND": "/host/secret:/container/secret",
            "APPTAINER_BINDPATH": "/host/secret:/container/secret",
            "SINGULARITY_BIND": "/host/secret:/container/secret",
        }
    )

    completed = subprocess.run(
        ["bash", str(task_dir / LAUNCHER.name), "/usr/local/bin/python", "mlp_opt.py"],
        cwd=task_dir,
        env=environment,
        text=True,
        capture_output=True,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr
    runtime_env = (tmp_path / "runtime-env.txt").read_text(encoding="utf-8")
    assert "APPTAINERENV_HOSTILE" not in runtime_env
    assert "SINGULARITYENV_HOSTILE" not in runtime_env
    assert "APPTAINER_BIND" not in runtime_env
    assert "SINGULARITY_BIND" not in runtime_env
    runtime_argv = (tmp_path / "runtime-argv.txt").read_text(encoding="utf-8")
    assert "--env\nCUDA_VISIBLE_DEVICES=GPU-test-visible" in runtime_argv
    assert "--env\nSLURM_JOB_ID=12345" in runtime_argv
    assert "--env\nPYTHONDONTWRITEBYTECODE=1" in runtime_argv
    assert "--env\nION_CSP_MLP_CONTAINER_IMAGE=" + str(image) in runtime_argv
    assert "--env\nION_CSP_MLP_CONTAINER_ROOT=" + str(root) in runtime_argv
    assert "--env\nION_CSP_MLP_CONTAINER_PYTHONPATH=" + str(package_dir) in runtime_argv
    assert "--env\nION_CSP_MLP_CONTAINER_IMAGE_SHA256=" + _digest(image) in runtime_argv
    assert "--env\nION_CSP_MLP_CONTAINER_OVERLAY_SHA256=" + overlay_digest in runtime_argv

    # Readable-but-not-executable helpers must not bypass the provenance gate.
    environment["ION_CSP_MLP_CONTAINER_OVERLAY_SHA256"] = "0" * 64
    rejected = subprocess.run(
        ["bash", str(task_dir / LAUNCHER.name), "/usr/local/bin/python", "mlp_opt.py"],
        cwd=task_dir,
        env=environment,
        text=True,
        capture_output=True,
        check=False,
    )
    assert rejected.returncode != 0
    assert "container overlay SHA-256 mismatch" in rejected.stderr
