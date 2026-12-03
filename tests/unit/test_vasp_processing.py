import pytest
import logging
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator

from ion_CSP.vasp_processing import VaspProcessing  # 替换为你的模块名
from ion_CSP.vasp_processing import _require_local_diagnostic_dispatch
from dpdispatcher.contexts.local_context import LocalContext


def test_opt_in_vasp_diagnostics_require_local_shell_before_dispatch(
    vasp_processor: VaspProcessing, monkeypatch
):
    monkeypatch.setenv("ION_CSP_CAPTURE_VASP_DIAGNOSTICS", "1")
    remote = SimpleNamespace(
        serialize=lambda: {"context_type": "SSHContext", "batch_type": "Shell"}
    )
    wrong_batch = SimpleNamespace(
        serialize=lambda: {"context_type": "LocalContext", "batch_type": "Slurm"}
    )
    local = SimpleNamespace(
        serialize=lambda: {"context_type": "LocalContext", "batch_type": "Shell"}
    )
    _require_local_diagnostic_dispatch(local)
    for machine in (remote, wrong_batch):
        with pytest.raises(ValueError, match="LocalContext \\+ Shell"):
            _require_local_diagnostic_dispatch(machine)

    with patch(
        "ion_CSP.vasp_processing.machine_resources_prep",
        return_value=(remote, object(), ""),
    ), patch("ion_CSP.vasp_processing.Submission") as submission:
        with pytest.raises(ValueError, match="LocalContext \\+ Shell"):
            vasp_processor.dpdisp_vasp_optimization_tasks("machine.yaml", "resources.yaml")
        submission.assert_not_called()

        fine_dir = vasp_processor.vasp_optimized_dir / "candidate" / "fine"
        fine_dir.mkdir(parents=True)
        (fine_dir / "CONTCAR").write_text("fixture", encoding="utf-8")
        with pytest.raises(ValueError, match="LocalContext \\+ Shell"):
            vasp_processor.dpdisp_vasp_relaxation_tasks("machine.yaml", "resources.yaml")
        submission.assert_not_called()


def _mock_relaxed_atoms():
    atoms = Atoms(
        "CN",
        positions=[[0, 0, 0], [1, 0, 0]],
        cell=[5, 5, 5],
        pbc=True,
    )
    atoms.calc = SinglePointCalculator(atoms, energy=-12.3)
    return atoms


@pytest.fixture
def vasp_processor(tmp_path: Path):
    """
    每个测试获得一个全新的、干净的 VaspProcessing 实例。
    自动创建所有必要目录，确保测试隔离。
    """
    base_dir = tmp_path / "test_work_dir"
    base_dir.mkdir(parents=True, exist_ok=True)

    # 创建模拟的 param 目录
    param_dir = base_dir / "param"
    param_dir.mkdir()
    for f in ["INCAR_1", "INCAR_2", "POTCAR_H", "POTCAR_C", "POTCAR_N", "POTCAR_O", "sub_ori.sh", "INCAR_3", "sub_supple.sh"]:
        (param_dir / f).write_text("dummy content", encoding="utf-8")

    # 创建 config.yaml
    config_path = base_dir / "config.yaml"
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text("""
gen_opt:
  species: ["N2O.json", "H2O.json"]
  ion_numbers: [2, 1]
""", encoding="utf-8")

    # 创建 species JSON 文件
    species_dir = base_dir
    (species_dir / "N2O.json").write_text('{"volume": 50.0}', encoding="utf-8")
    (species_dir / "H2O.json").write_text('{"volume": 30.0}', encoding="utf-8")

    # 创建 VaspProcessing 实例
    vp = VaspProcessing(base_dir)
    vp.param_dir = param_dir

    # 确保目录存在（由 __init__ 创建）
    assert vp.for_vasp_opt_dir.exists()
    assert vp.vasp_optimized_dir.exists()
    assert vp.param_dir.exists()

    # 确保初始为空
    assert len(list(vp.vasp_optimized_dir.rglob("*"))) == 0

    yield vp


def test_initialization_does_not_create_dpdispatcher_log(
    vasp_processor: VaspProcessing,
):
    assert not (vasp_processor.base_dir / "dpdispatcher.log").exists()


# ==================== 测试 dpdisp_vasp_optimization_tasks ====================
@patch("dpdispatcher.Submission.run_submission")
@patch("dpdispatcher.Submission.__init__", return_value=None)
@patch("dpdispatcher.Task.__init__", return_value=None)
def test_dpdisp_vasp_optimization_tasks_success(
    mock_task, mock_sub, mock_run, vasp_processor: VaspProcessing, tmp_path: Path, caplog
):
    caplog.set_level(logging.INFO)

    # 创建测试 CONTCAR_ 文件
    for i in range(3):
        contcar = vasp_processor.for_vasp_opt_dir / f"CONTCAR_{i:03d}"
        contcar.write_text("dummy", encoding="utf-8")
        outcar = vasp_processor.for_vasp_opt_dir / f"OUTCAR_{i:03d}"
        outcar.write_text("TOTEN = -10.123456\n", encoding="utf-8")

    # 创建 machine 和 resources
    machine_path = tmp_path / "machine.yaml"
    resources_path = tmp_path / "resources.yaml"

    machine_path.write_text(
        """
context_type: LocalContext
local_root: ./ 
remote_root: /your/remote/workplace
batch_type: Shell
""",
        encoding="utf-8",
    )

    resources_path.write_text(
        """
number_node: 2
cpu_per_node: 8
gpu_per_node: 0
group_size: 1
""",
        encoding="utf-8",
    )

    # 执行
    vasp_processor.dpdisp_vasp_optimization_tasks(
        machine_path=str(machine_path),
        resources_path=str(resources_path),
        nodes=2,
    )

    # 验证日志
    assert "outputs returned for validation" in caplog.text

    # 验证 vasp_optimized_dir 被创建
    assert vasp_processor.vasp_optimized_dir.exists()
    assert len(list(vasp_processor.vasp_optimized_dir.rglob("CONTCAR_*"))) == 3
    assert len(list(vasp_processor.vasp_optimized_dir.rglob("OUTCAR_*"))) == 3

    # 验证 dpdispatcher 被调用
    mock_sub.assert_called()
    mock_task.assert_called()
    mock_run.assert_called_once()
    assert mock_sub.call_args.kwargs["machine"].retry_count == 0
    for call in mock_task.call_args_list:
        backward_files = call.kwargs["backward_files"]
        assert not any("/" in name or "*" in name for name in backward_files)
        assert any(name in {"000", "001", "002"} for name in backward_files)


@patch("dpdispatcher.Submission.run_submission")
@patch("dpdispatcher.Submission.__init__", return_value=None)
@patch("dpdispatcher.Task.__init__", return_value=None)
@pytest.mark.parametrize("diagnostics_enabled, expected_flag", [(False, "0"), (True, "1")])
def test_dpdisp_vasp_optimization_skips_empty_node(
    mock_task, mock_sub, mock_run, vasp_processor: VaspProcessing, tmp_path: Path,
    monkeypatch, diagnostics_enabled: bool, expected_flag: str,
):
    """One screened structure on two configured nodes must create one task."""
    (vasp_processor.for_vasp_opt_dir / "CONTCAR_001").write_text("dummy")
    machine_path = tmp_path / "machine.yaml"
    resources_path = tmp_path / "resources.yaml"
    machine_path.write_text(
        "context_type: LocalContext\nlocal_root: ./\n"
        "remote_root: /your/remote/workplace\nbatch_type: Shell\n"
    )
    resources_path.write_text(
        "number_node: 2\ncpu_per_node: 8\ngpu_per_node: 0\ngroup_size: 1\n"
    )
    if diagnostics_enabled:
        monkeypatch.setenv("ION_CSP_CAPTURE_VASP_DIAGNOSTICS", "1")

    vasp_processor.dpdisp_vasp_optimization_tasks(
        machine_path=str(machine_path),
        resources_path=str(resources_path),
        nodes=2,
    )

    mock_task.assert_called_once()
    assert mock_task.call_args.kwargs["task_work_path"] == "pop0"
    assert "CONTCAR_001" in mock_task.call_args.kwargs["forward_files"]
    assert mock_task.call_args.kwargs["command"].endswith(
        f"ION_CSP_CAPTURE_VASP_DIAGNOSTICS={expected_flag} ./sub_ori.sh"
    )
    submitted_tasks = mock_sub.call_args.kwargs["task_list"]
    assert len(submitted_tasks) == 1
    mock_run.assert_called_once()
    assert not (vasp_processor.for_vasp_opt_dir / "pop1").exists()


@pytest.mark.parametrize("candidate_id", ["candidate_75", "-173.92_75"])
@patch("dpdispatcher.Submission.run_submission")
@patch("dpdispatcher.Submission.__init__", return_value=None)
@patch("dpdispatcher.Task.__init__", return_value=None)
def test_dpdisp_vasp_optimization_preserves_candidate_token(
    mock_task,
    mock_sub,
    mock_run,
    vasp_processor: VaspProcessing,
    tmp_path: Path,
    candidate_id: str,
):
    """Optimization staging keeps both safe and legacy candidate IDs intact."""
    (vasp_processor.for_vasp_opt_dir / f"CONTCAR_{candidate_id}").write_text(
        "dummy", encoding="utf-8"
    )
    (vasp_processor.for_vasp_opt_dir / f"OUTCAR_{candidate_id}").write_text(
        "TOTEN = -10.123456\n", encoding="utf-8"
    )
    machine_path = tmp_path / "machine.yaml"
    resources_path = tmp_path / "resources.yaml"
    machine_path.write_text(
        "context_type: LocalContext\nlocal_root: ./\n"
        "remote_root: /your/remote/workplace\nbatch_type: Shell\n",
        encoding="utf-8",
    )
    resources_path.write_text(
        "number_node: 1\ncpu_per_node: 8\ngpu_per_node: 0\ngroup_size: 1\n",
        encoding="utf-8",
    )

    vasp_processor.dpdisp_vasp_optimization_tasks(
        machine_path=str(machine_path), resources_path=str(resources_path), nodes=1
    )

    task = mock_task.call_args.kwargs
    assert f"CONTCAR_{candidate_id}" in task["forward_files"]
    assert candidate_id in task["backward_files"]
    assert (vasp_processor.vasp_optimized_dir / f"CONTCAR_{candidate_id}").exists()
    assert (vasp_processor.vasp_optimized_dir / f"OUTCAR_{candidate_id}").exists()
    mock_sub.assert_called_once()
    mock_run.assert_called_once()


@patch("dpdispatcher.Submission.run_submission")
@patch("dpdispatcher.Submission.__init__", return_value=None)
@patch("dpdispatcher.Task.__init__", return_value=None)
def test_dpdisp_vasp_optimization_tasks_no_files(
    mock_task, mock_sub, mock_run, vasp_processor: VaspProcessing, tmp_path: Path, caplog
):
    caplog.set_level(logging.INFO)

    machine_path = tmp_path / "machine.yaml"
    resources_path = tmp_path / "resources.yaml"

    machine_path.write_text("""
context_type: LocalContext
local_root: ./ 
remote_root: /your/remote/workplace
batch_type: Shell
""", encoding="utf-8")

    resources_path.write_text("""
number_node: 2
cpu_per_node: 8
gpu_per_node: 0
group_size: 1
""", encoding="utf-8")

    # 不创建任何 CONTCAR 文件

    with pytest.raises(FileNotFoundError, match="No CONTCAR_ files found in"):
        vasp_processor.dpdisp_vasp_optimization_tasks(
            machine_path=str(machine_path),
            resources_path=str(resources_path),
            nodes=2,
        )

    mock_sub.assert_not_called()
    mock_task.assert_not_called()
    mock_run.assert_not_called()


# ==================== 测试 dpdisp_vasp_relaxation_tasks ====================
@patch("dpdispatcher.Submission.run_submission")
@patch("dpdispatcher.Submission.__init__", return_value=None)
@patch("dpdispatcher.Task.__init__", return_value=None)
def test_dpdisp_vasp_relaxation_tasks_success(
    mock_task, mock_sub, mock_run, vasp_processor: VaspProcessing, tmp_path: Path, caplog
):
    caplog.set_level(logging.INFO)

    # 创建 4_vasp_optimized 目录和子文件夹
    for i in range(2):
        folder = vasp_processor.vasp_optimized_dir / f"2.876_{i:03d}"
        folder.mkdir(parents=True)
        # 创建 OUTCAR
        (folder / "OUTCAR").write_text("TOTEN = -10.123456\n", encoding="utf-8")
        # 创建 fine/CONTCAR
        fine_dir = folder / "fine"
        fine_dir.mkdir()
        (fine_dir / "CONTCAR").write_text("dummy", encoding="utf-8")
        # 创建 fine/final/CONTCAR
        final_dir = fine_dir / "final"
        final_dir.mkdir()
        (final_dir / "CONTCAR").write_text("dummy", encoding="utf-8")

        machine_path = tmp_path / "machine.yaml"
    resources_path = tmp_path / "resources.yaml"

    machine_path.write_text(
        """
context_type: LocalContext
local_root: ./ 
remote_root: /your/remote/workplace
batch_type: Shell
""",
        encoding="utf-8",
    )

    resources_path.write_text(
        """
number_node: 2
cpu_per_node: 8
gpu_per_node: 0
group_size: 1
""",
        encoding="utf-8",
    )

    vasp_processor.dpdisp_vasp_relaxation_tasks(
        machine_path=str(machine_path),
        resources_path=str(resources_path),
        nodes=2,
    )

    assert "outputs returned for validation" in caplog.text
    mock_sub.assert_called()
    mock_run.assert_called_once()
    assert mock_sub.call_args.kwargs["machine"].retry_count == 0
    for call in mock_task.call_args_list:
        backward_files = call.kwargs["backward_files"]
        assert not any("/" in name or "*" in name for name in backward_files)
        assert any(name.startswith("2.876_") for name in backward_files)


@pytest.mark.parametrize("candidate_id", ["candidate_75", "-173.92_75"])
@patch("dpdispatcher.Submission.run_submission")
@patch("dpdispatcher.Submission.__init__", return_value=None)
@patch("dpdispatcher.Task.__init__", return_value=None)
def test_dpdisp_vasp_relaxation_preserves_candidate_token(
    mock_task,
    mock_sub,
    mock_run,
    vasp_processor: VaspProcessing,
    tmp_path: Path,
    candidate_id: str,
):
    """Final-relaxation staging keeps the full candidate directory name."""
    fine_contcar = vasp_processor.vasp_optimized_dir / candidate_id / "fine" / "CONTCAR"
    fine_contcar.parent.mkdir(parents=True)
    fine_contcar.write_text("dummy", encoding="utf-8")
    machine_path = tmp_path / "machine.yaml"
    resources_path = tmp_path / "resources.yaml"
    machine_path.write_text(
        "context_type: LocalContext\nlocal_root: ./\n"
        "remote_root: /your/remote/workplace\nbatch_type: Shell\n",
        encoding="utf-8",
    )
    resources_path.write_text(
        "number_node: 1\ncpu_per_node: 8\ngpu_per_node: 0\ngroup_size: 1\n",
        encoding="utf-8",
    )

    vasp_processor.dpdisp_vasp_relaxation_tasks(
        machine_path=str(machine_path), resources_path=str(resources_path), nodes=1
    )

    task = mock_task.call_args.kwargs
    assert f"{candidate_id}/fine/CONTCAR" in task["forward_files"]
    assert candidate_id in task["backward_files"]
    assert not any("*" in name for name in task["backward_files"])
    mock_sub.assert_called_once()
    mock_run.assert_called_once()


def test_local_dispatcher_can_download_nested_vasp_tree_without_parent_dirs(tmp_path: Path):
    """Real LocalContext used to fail on fine/* before its parent existed."""
    local_root = tmp_path / "local"
    remote_root = tmp_path / "remote"
    candidate = "1.272_0"
    local_task = local_root / "pop0"
    remote_task = remote_root / "pop0" / candidate / "fine" / "final"
    local_task.mkdir(parents=True)
    staged = local_task / candidate / "fine"
    staged.mkdir(parents=True)
    (staged / "CONTCAR").write_text("staged-input", encoding="utf-8")
    remote_task.mkdir(parents=True)
    (remote_root / "pop0" / candidate / "CONTCAR").write_text("rough", encoding="utf-8")
    (remote_root / "pop0" / candidate / "fine" / "CONTCAR").write_text("fine", encoding="utf-8")
    (remote_task / "CONTCAR").write_text("final", encoding="utf-8")
    diagnostic_marker = "ION_CSP_VASP_LIMIT_DIAGNOSTIC.json"
    marker_locations = (
        Path(diagnostic_marker),
        Path("fine") / diagnostic_marker,
        Path("fine") / "final" / diagnostic_marker,
        Path("failed_attempts") / "attempt_1_exit_255" / diagnostic_marker,
    )
    for index, relative_marker in enumerate(marker_locations):
        marker = remote_root / "pop0" / candidate / relative_marker
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.write_text(f"marker-{index}", encoding="utf-8")
    context = LocalContext(str(local_root), str(remote_root), {"symlink": False})
    context.local_root = str(local_root)
    context.remote_root = str(remote_root)
    submission = SimpleNamespace(
        belonging_tasks=[
            SimpleNamespace(task_work_path="pop0", backward_files=[candidate])
        ],
        backward_common_files=[],
    )
    context.download(submission)
    assert (local_task / candidate / "CONTCAR").read_text() == "rough"
    assert (local_task / candidate / "fine" / "CONTCAR").read_text() == "fine"
    assert (local_task / candidate / "fine" / "final" / "CONTCAR").read_text() == "final"
    for index, relative_marker in enumerate(marker_locations):
        returned_marker = local_task / candidate / relative_marker
        assert returned_marker.read_text(encoding="utf-8") == f"marker-{index}"


@patch("dpdispatcher.Submission.run_submission")
@patch("dpdispatcher.Submission.__init__", return_value=None)
@patch("dpdispatcher.Task.__init__", return_value=None)
def test_dpdisp_vasp_relaxation_tasks_no_fine_contcar(
    mock_task, mock_sub, mock_run, vasp_processor: VaspProcessing, tmp_path: Path, caplog
):
    caplog.set_level(logging.INFO)

    # 创建一个 folder，但没有 fine/CONTCAR
    folder = vasp_processor.vasp_optimized_dir / "2.876_001"
    folder.mkdir(parents=True)
    (folder / "OUTCAR").write_text("TOTEN = -10.123456\n", encoding="utf-8")
    # 没有 fine/CONTCAR

    machine_path = tmp_path / "machine.yaml"
    resources_path = tmp_path / "resources.yaml"

    machine_path.write_text("""
context_type: LocalContext
local_root: ./ 
remote_root: /your/remote/workplace
batch_type: Shell
""", encoding="utf-8")

    resources_path.write_text("""
number_node: 2
cpu_per_node: 8
gpu_per_node: 0
group_size: 1
""", encoding="utf-8")

    submitted_count = vasp_processor.dpdisp_vasp_relaxation_tasks(
        machine_path=str(machine_path),
        resources_path=str(resources_path),
        nodes=2,
    )

    assert submitted_count == 0
    assert "Skipping final relaxation for 2.876_001" in caplog.text
    assert "this combo has no Final candidates" in caplog.text
    summary = vasp_processor.base_dir / "final_relaxation_summary.json"
    assert '"status": "NO_FINE_INPUTS"' in summary.read_text(encoding="utf-8")
    mock_sub.assert_not_called()
    mock_run.assert_not_called()


@patch("dpdispatcher.Submission.run_submission")
@patch("dpdispatcher.Submission.__init__", return_value=None)
@patch("dpdispatcher.Task.__init__", return_value=None)
def test_dpdisp_vasp_relaxation_tasks_skips_missing_and_empty_fine_contcar(
    mock_task, mock_sub, mock_run, vasp_processor: VaspProcessing, tmp_path: Path, caplog
):
    """Only non-empty Fine structures reach Final; no empty node task is built."""
    caplog.set_level(logging.INFO)
    valid_fine = vasp_processor.vasp_optimized_dir / "2.876_001" / "fine"
    valid_fine.mkdir(parents=True)
    (valid_fine / "CONTCAR").write_text("dummy", encoding="utf-8")
    (vasp_processor.vasp_optimized_dir / "2.900_002").mkdir(parents=True)
    empty_fine = vasp_processor.vasp_optimized_dir / "2.950_003" / "fine"
    empty_fine.mkdir(parents=True)
    (empty_fine / "CONTCAR").touch()
    machine_path = tmp_path / "machine.yaml"
    resources_path = tmp_path / "resources.yaml"
    machine_path.write_text("""
context_type: LocalContext
local_root: ./
remote_root: /your/remote/workplace
batch_type: Shell
""", encoding="utf-8")
    resources_path.write_text("""
number_node: 2
cpu_per_node: 8
gpu_per_node: 0
group_size: 1
""", encoding="utf-8")

    submitted_count = vasp_processor.dpdisp_vasp_relaxation_tasks(
        machine_path=str(machine_path), resources_path=str(resources_path), nodes=2
    )

    assert submitted_count == 1
    assert "Skipping final relaxation for 2.900_002" in caplog.text
    assert "Skipping final relaxation for 2.950_003" in caplog.text
    assert "missing or empty" in caplog.text
    assert mock_task.call_count == 1
    forward_files = mock_task.call_args.kwargs["forward_files"]
    assert "2.876_001/fine/CONTCAR" in forward_files
    assert "2.900_002/fine/CONTCAR" not in forward_files
    assert "2.950_003/fine/CONTCAR" not in forward_files
    mock_sub.assert_called_once()
    mock_run.assert_called_once()


@patch("dpdispatcher.Submission.run_submission", side_effect=RuntimeError("Final job failed"))
@patch("dpdispatcher.Submission.__init__", return_value=None)
@patch("dpdispatcher.Task.__init__", return_value=None)
def test_dpdisp_vasp_relaxation_tasks_keeps_submission_errors_fatal(
    mock_task, mock_sub, mock_run, vasp_processor: VaspProcessing, tmp_path: Path
):
    """Scientific non-input is non-fatal; dispatcher/Final failures still propagate."""
    fine = vasp_processor.vasp_optimized_dir / "2.876_001" / "fine"
    fine.mkdir(parents=True)
    (fine / "CONTCAR").write_text("dummy", encoding="utf-8")
    machine_path = tmp_path / "machine.yaml"
    resources_path = tmp_path / "resources.yaml"
    machine_path.write_text("""
context_type: LocalContext
local_root: ./
remote_root: /your/remote/workplace
batch_type: Shell
""", encoding="utf-8")
    resources_path.write_text("""
number_node: 1
cpu_per_node: 8
gpu_per_node: 0
group_size: 1
""", encoding="utf-8")

    with pytest.raises(RuntimeError, match="Final job failed"):
        vasp_processor.dpdisp_vasp_relaxation_tasks(
            machine_path=str(machine_path), resources_path=str(resources_path), nodes=1
        )

    mock_task.assert_called_once()
    mock_sub.assert_called_once()
    mock_run.assert_called_once()


def test_read_vaspout_save_csv_allows_explicit_no_final_candidates(
    vasp_processor: VaspProcessing, caplog
):
    """An explicit zero-input Final outcome writes auditable empty CSVs and succeeds."""
    caplog.set_level(logging.WARNING)

    valid_count = vasp_processor.read_vaspout_save_csv(
        molecules_prior=False, relaxation=True, allow_empty=True
    )

    assert valid_count == 0
    assert "scientific no-candidate outcome" in caplog.text
    csv_path = vasp_processor.base_dir / "vasp_density_energy.csv"
    failures_path = vasp_processor.base_dir / "vasp_failures.csv"
    assert csv_path.read_text(encoding="utf-8").splitlines()[0].startswith(
        "Number,MLP_Energy,Rough_Energy,Fine_Energy,Final_Energy"
    )
    assert failures_path.read_text(encoding="utf-8").splitlines() == [
        "Number,Stage,Reason,Earliest_Failed_Stage,Root_Reason,Exit_Code,Signal,Target_Reason"
    ]


def test_failure_csv_reports_earliest_rough_failure_when_fine_never_started(
    vasp_processor: VaspProcessing,
):
    """An absent Fine OUTCAR must not hide a recorded Rough-stage failure."""
    candidate = vasp_processor.vasp_optimized_dir / "1.474_2"
    candidate.mkdir()
    (candidate / "ION_CSP_STAGE_STATUS").write_text(
        "stage=rough\n"
        "status=FAILURE\n"
        "reason=missing_or_empty_OUTCAR_or_CONTCAR\n"
        "exit_code=255\n",
        encoding="utf-8",
    )

    assert not (candidate / "OUTCAR").exists()
    assert not (candidate / "fine" / "OUTCAR").exists()
    valid_count = vasp_processor.read_vaspout_save_csv(
        molecules_prior=False, relaxation=False, allow_empty=True
    )

    import csv

    failures_path = vasp_processor.base_dir / "vasp_failures.csv"
    with failures_path.open("r", encoding="utf-8", newline="") as failure_file:
        row = next(csv.DictReader(failure_file))

    assert valid_count == 0
    assert row["Stage"] == "fine"  # compatibility: the requested result stage
    assert row["Earliest_Failed_Stage"] == "rough"
    assert row["Root_Reason"] == "missing_or_empty_OUTCAR_or_CONTCAR"
    assert row["Exit_Code"] == "255"
    assert row["Signal"] == ""
    assert "cannot read OUTCAR:" in row["Target_Reason"]
    assert row["Reason"] == (
        "upstream_failure: rough stage failed: "
        "missing_or_empty_OUTCAR_or_CONTCAR"
    )


@pytest.mark.parametrize(
    "marker_kind", ["symlink", "oversize", "directory", "mismatched_stage"]
)
def test_earliest_stage_failure_ignores_untrusted_status_markers(
    vasp_processor: VaspProcessing,
    tmp_path: Path,
    marker_kind: str,
):
    candidate = tmp_path / "candidate"
    candidate.mkdir()
    status_path = candidate / "ION_CSP_STAGE_STATUS"
    valid_marker = (
        "stage=rough\n"
        "status=FAILURE\n"
        "reason=missing_or_empty_OUTCAR_or_CONTCAR\n"
        "exit_code=255\n"
    )

    if marker_kind == "symlink":
        external_marker = tmp_path / "outside-status"
        external_marker.write_text(valid_marker, encoding="utf-8")
        try:
            status_path.symlink_to(external_marker)
        except (NotImplementedError, OSError) as exc:
            pytest.skip(f"symlinks are unavailable: {exc}")
    elif marker_kind == "directory":
        status_path.mkdir()
    elif marker_kind == "oversize":
        status_path.write_text(
            valid_marker + ("x" * (16 * 1024)), encoding="utf-8"
        )
    else:
        status_path.write_text(
            valid_marker.replace("stage=rough", "stage=fine"),
            encoding="utf-8",
        )

    assert vasp_processor._earliest_stage_failure(candidate, "fine") is None
    outcar = candidate / "OUTCAR"
    outcar.write_text("valid abbreviated OUTCAR\n", encoding="utf-8")
    valid, reason = vasp_processor._validate_vasp_outcar(outcar)
    assert valid is False
    assert reason


# ==================== 测试 _read_mlp_properties ====================
def test_read_mlp_properties_success(vasp_processor: VaspProcessing, tmp_path: Path):
    contcar = tmp_path / "CONTCAR"
    outcar = tmp_path / "OUTCAR"
    contcar.write_text("""System with 2 atoms
1.0
5.0 0.0 0.0
0.0 5.0 0.0
0.0 0.0 5.0
C N
1 1
Direct
0.0 0.0 0.0
1.0 0.0 0.0""")
    # 正确的 OUTCAR 格式（必须包含 "eV"）
    outcar.write_text("TOTEN =     -10.123456 eV\n", encoding="utf-8")

    density, energy = vasp_processor._read_mlp_properties(contcar, outcar)

    # 验证结果
    assert density is not None
    assert energy == -10.1  # 四舍五入到一位小数

    # 额外验证：密度是否合理？体积 = 125 Å³，质量 = 12 + 14 = 26 amu
    # 密度 = 1.66054 * 26 / 125 ≈ 0.345 g/cm³
    assert abs(density - 0.345) < 0.01  # 允许微小误差


def test_read_mlp_properties_contcar_parse_error(vasp_processor: VaspProcessing, tmp_path: Path, caplog):
    """测试 CONTCAR 文件解析错误"""
    caplog.set_level(logging.ERROR)

    contcar = tmp_path / "CONTCAR"
    outcar = tmp_path / "OUTCAR"
    # 创建格式错误的 CONTCAR
    contcar.write_text("Invalid CONTCAR format\n", encoding="utf-8")
    outcar.write_text("TOTEN =     -10.123456 eV\n", encoding="utf-8")

    density, energy = vasp_processor._read_mlp_properties(contcar, outcar)

    # 验证返回值
    assert density is None
    assert energy == -10.1
    # 验证日志（可能是 "Error reading" 或 "Unexpected error reading"）
    assert "reading CONTCAR file" in caplog.text


def test_read_mlp_properties_contcar_not_found(vasp_processor: VaspProcessing, tmp_path: Path, caplog):
    """测试 CONTCAR 文件不存在"""
    caplog.set_level(logging.ERROR)

    contcar = tmp_path / "CONTCAR_NOT_EXIST"
    outcar = tmp_path / "OUTCAR"
    outcar.write_text("TOTEN =     -10.123456 eV\n", encoding="utf-8")

    density, energy = vasp_processor._read_mlp_properties(contcar, outcar)

    assert density is None
    assert energy == -10.1
    assert "Error reading CONTCAR file" in caplog.text


def test_read_mlp_properties_outcar_not_found(vasp_processor: VaspProcessing, tmp_path: Path, caplog):
    """测试 OUTCAR 文件不存在"""
    caplog.set_level(logging.ERROR)

    contcar = tmp_path / "CONTCAR"
    outcar = tmp_path / "OUTCAR_NOT_EXIST"
    contcar.write_text("""System with 2 atoms
1.0
5.0 0.0 0.0
0.0 5.0 0.0
0.0 0.0 5.0
C N
1 1
Direct
0.0 0.0 0.0
1.0 0.0 0.0""")

    density, energy = vasp_processor._read_mlp_properties(contcar, outcar)

    assert density is not None
    assert energy is None
    assert "Error reading OUTCAR file" in caplog.text


# ==================== 测试 _read_vasp_outcar ====================
@patch("ion_CSP.vasp_processing.read_vasp_out")
def test_read_vasp_outcar_success(mock_read_vasp_out, vasp_processor: VaspProcessing, tmp_path: Path):
    """测试成功读取 VASP OUTCAR 文件"""
    from ase import Atoms
    from ase.calculators.singlepoint import SinglePointCalculator

    # Mock read_vasp_out 返回一个 Atoms 对象
    mock_atoms = Atoms("CN", positions=[[0, 0, 0], [1, 0, 0]], cell=[5, 5, 5], pbc=False)
    # 使用 SinglePointCalculator 设置能量
    calc = SinglePointCalculator(mock_atoms, energy=-10.12345678)
    mock_atoms.calc = calc
    mock_read_vasp_out.return_value = mock_atoms

    outcar = tmp_path / "OUTCAR"
    outcar.write_text("dummy content", encoding="utf-8")

    atoms, density, energy = vasp_processor._read_vasp_outcar(outcar)

    # 验证结果
    assert atoms is not None
    assert len(atoms) == 2
    assert density > 0
    assert energy == -10.1  # 四舍五入到一位小数
    mock_read_vasp_out.assert_called_once()


def test_read_vasp_outcar_parse_error(vasp_processor: VaspProcessing, tmp_path: Path):
    """测试 OUTCAR 解析错误"""
    outcar = tmp_path / "OUTCAR"
    outcar.write_text("Invalid OUTCAR format\n", encoding="utf-8")

    atoms, density, energy = vasp_processor._read_vasp_outcar(outcar)

    # 验证返回值
    assert atoms is None
    assert density == float("-inf")
    assert energy == float("inf")


def test_read_vasp_outcar_file_not_found(vasp_processor: VaspProcessing, tmp_path: Path):
    """测试 OUTCAR 文件不存在"""
    outcar = tmp_path / "OUTCAR_NOT_EXIST"

    atoms, density, energy = vasp_processor._read_vasp_outcar(outcar)

    assert atoms is None
    assert density == float("-inf")
    assert energy == float("inf")


@pytest.mark.parametrize(
    ("body", "expected_valid", "reason_fragment"),
    [
        (
            " vasp.6.3.0\n ZBRENT: fatal error in bracketing\n",
            False,
            "fatal VASP marker",
        ),
        (
            " vasp.6.3.0\n executed on Linux\n",
            False,
            "did not terminate normally",
        ),
        (
            " vasp.6.3.0\n executed on Linux\n"
            " General timing and accounting informations for this job\n",
            True,
            None,
        ),
        (
            " vasp.6.3.0\n executed on Linux\n"
            " reached required accuracy - stopping structural energy minimisation\n"
            " General timing and accounting informations for this job\n",
            True,
            None,
        ),
    ],
)
def test_validate_real_vasp_outcar(
    vasp_processor: VaspProcessing,
    tmp_path: Path,
    body: str,
    expected_valid: bool,
    reason_fragment: str | None,
):
    outcar = tmp_path / "OUTCAR"
    outcar.write_text(body, encoding="utf-8")

    valid, reason = vasp_processor._validate_vasp_outcar(outcar)

    assert valid is expected_valid
    if reason_fragment is None:
        assert reason is None
    else:
        assert reason_fragment in reason




def test_intermediate_stage_accepts_fatal_outcar_for_restart(
    vasp_processor: VaspProcessing, tmp_path: Path
):
    stage = tmp_path / "sample" / "fine"
    stage.mkdir(parents=True)
    outcar = stage / "OUTCAR"
    outcar.write_text(
        " vasp.6.3.0\nZBRENT: fatal error in bracketing\n",
        encoding="utf-8",
    )
    (stage / "ION_CSP_STAGE_STATUS").write_text(
        "stage=fine\nstatus=SUCCESS\nreason=intermediate_output_accepted_vasp_exit_1\n",
        encoding="utf-8",
    )

    valid, reason = vasp_processor._validate_vasp_outcar(outcar)

    assert valid is True
    assert reason is None

def test_strict_ionic_gate_can_be_enabled_for_final_diagnostics(
    vasp_processor: VaspProcessing, tmp_path: Path, monkeypatch
):
    final_dir = tmp_path / "fine" / "final"
    final_dir.mkdir(parents=True)
    outcar = final_dir / "OUTCAR"
    outcar.write_text(
        " vasp.6.3.0\n"
        " executed on Linux\n"
        " General timing and accounting informations for this job\n",
        encoding="utf-8",
    )
    (final_dir / "ION_CSP_STAGE_STATUS").write_text(
        "stage=final\nstatus=SUCCESS\nreason=normal_termination_relaxed_gate\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("ION_CSP_REQUIRE_IONIC_CONVERGENCE", "1")

    valid, reason = vasp_processor._validate_vasp_outcar(outcar)

    assert valid is False
    assert "did not reach" in reason


def test_stage_failure_status_overrides_converged_outcar(
    vasp_processor: VaspProcessing, tmp_path: Path
):
    fine_dir = tmp_path / "fine"
    fine_dir.mkdir()
    outcar = fine_dir / "OUTCAR"
    outcar.write_text(
        " vasp.6.3.0\n"
        " executed on Linux\n"
        " reached required accuracy - stopping structural energy minimisation\n"
        " General timing and accounting informations for this job\n",
        encoding="utf-8",
    )
    assert vasp_processor._validate_vasp_outcar(outcar) == (True, None)

    (fine_dir / "ION_CSP_STAGE_STATUS").write_text(
        "stage=fine\nstatus=FAILURE\nreason=pressure_not_converged\n",
        encoding="utf-8",
    )
    valid, reason = vasp_processor._validate_vasp_outcar(outcar)

    assert valid is False
    assert "pressure_not_converged" in reason


def test_stage_failure_status_explains_intentionally_missing_outcar(
    vasp_processor: VaspProcessing, tmp_path: Path
):
    fine_dir = tmp_path / "fine"
    fine_dir.mkdir()
    (fine_dir / "ION_CSP_STAGE_STATUS").write_text(
        "stage=fine\nstatus=FAILURE\nreason=rough_stage_not_successful\n",
        encoding="utf-8",
    )

    valid, reason = vasp_processor._validate_vasp_outcar(fine_dir / "OUTCAR")

    assert valid is False
    assert "rough_stage_not_successful" in reason


def test_potcar_preflight_rejects_missing_boron(
    vasp_processor: VaspProcessing, tmp_path: Path
):
    structure = tmp_path / "CONTCAR_BN"
    structure.write_text(
        """BN
1.0
5.0 0.0 0.0
0.0 5.0 0.0
0.0 0.0 5.0
B N
1 1
Direct
0.0 0.0 0.0
0.25 0.25 0.25
""",
        encoding="utf-8",
    )

    with pytest.raises(FileNotFoundError, match="POTCAR_B"):
        vasp_processor._potcar_files_for_structures([structure])


# ==================== 测试 read_vaspout_save_csv ====================
@patch("ion_CSP.vasp_processing.identify_molecules")
@patch("ion_CSP.vasp_processing.read_vasp_out")
def test_read_vaspout_save_csv_without_relaxation(
    mock_read_vasp_out,
    mock_identify,
    vasp_processor: VaspProcessing,
    tmp_path: Path,
    caplog,
):
    """测试无弛豫模式的 CSV 生成"""
    caplog.set_level(logging.INFO)
    mock_read_vasp_out.return_value = _mock_relaxed_atoms()

    # 模拟 identify_molecules 返回值
    mock_identify.return_value = (
        {frozenset([("C", 1), ("H", 4)]): 1},  # molecules
        True,  # molecules_flag
        [{"C": 1, "H": 4}],  # initial_info
    )

    # 创建测试结构文件夹
    folder = vasp_processor.vasp_optimized_dir / "2.876_001"
    folder.mkdir(parents=True)

    # 创建 MLP CONTCAR 和 OUTCAR
    mlp_contcar = vasp_processor.vasp_optimized_dir / "CONTCAR_2.876_001"
    mlp_contcar.write_text("""System with 2 atoms
1.0
5.0 0.0 0.0
0.0 5.0 0.0
0.0 0.0 5.0
C N
1 1
Direct
0.0 0.0 0.0
1.0 0.0 0.0""", encoding="utf-8")

    mlp_outcar = vasp_processor.vasp_optimized_dir / "OUTCAR_2.876_001"
    mlp_outcar.write_text("TOTEN =     -10.123456 eV\n", encoding="utf-8")

    # 创建 Rough OUTCAR
    rough_outcar = folder / "OUTCAR"
    rough_outcar.write_text("""
 POTCAR:    PAW_PBE C 08Apr2002
 FREE ENERGIE OF THE ION-ELECTRON SYSTEM (eV)
  free  energy   TOTEN  =       -11.5 eV
 VOLUME and BASIS-vectors are now :
  volume of cell :      125.00
      direct lattice vectors
     5.000000000  0.000000000  0.000000000
     0.000000000  5.000000000  0.000000000
     0.000000000  0.000000000  5.000000000
 POSITION                                       TOTAL-FORCE (eV/Angst)
      0.00000      0.00000      0.00000         0.000000      0.000000      0.000000
      1.00000      0.00000      0.00000         0.000000      0.000000      0.000000
""", encoding="utf-8")

    # 创建 Fine OUTCAR
    fine_dir = folder / "fine"
    fine_dir.mkdir()
    fine_outcar = fine_dir / "OUTCAR"
    fine_outcar.write_text("""
 POTCAR:    PAW_PBE C 08Apr2002
 FREE ENERGIE OF THE ION-ELECTRON SYSTEM (eV)
  free  energy   TOTEN  =       -12.3 eV
 VOLUME and BASIS-vectors are now :
  volume of cell :      125.00
      direct lattice vectors
     5.000000000  0.000000000  0.000000000
     0.000000000  5.000000000  0.000000000
     0.000000000  0.000000000  5.000000000
 POSITION                                       TOTAL-FORCE (eV/Angst)
      0.00000      0.00000      0.00000         0.000000      0.000000      0.000000
      1.00000      0.00000      0.00000         0.000000      0.000000      0.000000
""", encoding="utf-8")

    # 执行测试
    vasp_processor.read_vaspout_save_csv(molecules_prior=False, relaxation=False)

    # 验证 CSV 文件生成
    csv_file = vasp_processor.base_dir / "vasp_density_energy.csv"
    assert csv_file.exists()

    # 读取并验证 CSV 内容
    import csv
    with csv_file.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        assert len(rows) == 1
        assert rows[0]["Number"] == "001"
        assert "Fine_Energy" in rows[0]
        assert "Final_Energy" not in rows[0]  # 无弛豫模式

    # 验证日志
    assert "Maximum MLP Density" in caplog.text
    assert "Maximum Fine Density" in caplog.text


@patch("ion_CSP.vasp_processing.identify_molecules")
@patch("ion_CSP.vasp_processing.read_vasp_out")
def test_read_vaspout_save_csv_with_relaxation(
    mock_read_vasp_out,
    mock_identify,
    vasp_processor: VaspProcessing,
    tmp_path: Path,
    caplog,
):
    """测试有弛豫模式的 CSV 生成"""
    caplog.set_level(logging.INFO)
    mock_read_vasp_out.return_value = _mock_relaxed_atoms()

    mock_identify.return_value = (
        {frozenset([("C", 1), ("H", 4)]): 1},
        True,
        [{"C": 1, "H": 4}],
    )

    # 创建测试结构
    folder = vasp_processor.vasp_optimized_dir / "2.876_001"
    folder.mkdir(parents=True)

    mlp_contcar = vasp_processor.vasp_optimized_dir / "CONTCAR_2.876_001"
    mlp_contcar.write_text("""System with 2 atoms
1.0
5.0 0.0 0.0
0.0 5.0 0.0
0.0 0.0 5.0
C N
1 1
Direct
0.0 0.0 0.0
1.0 0.0 0.0""", encoding="utf-8")

    mlp_outcar = vasp_processor.vasp_optimized_dir / "OUTCAR_2.876_001"
    mlp_outcar.write_text("TOTEN =     -10.123456 eV\n", encoding="utf-8")

    rough_outcar = folder / "OUTCAR"
    rough_outcar.write_text("""
 POTCAR:    PAW_PBE C 08Apr2002
 FREE ENERGIE OF THE ION-ELECTRON SYSTEM (eV)
  free  energy   TOTEN  =       -11.5 eV
 VOLUME and BASIS-vectors are now :
  volume of cell :      125.00
      direct lattice vectors
     5.000000000  0.000000000  0.000000000
     0.000000000  5.000000000  0.000000000
     0.000000000  0.000000000  5.000000000
 POSITION                                       TOTAL-FORCE (eV/Angst)
      0.00000      0.00000      0.00000         0.000000      0.000000      0.000000
      1.00000      0.00000      0.00000         0.000000      0.000000      0.000000
""", encoding="utf-8")

    fine_dir = folder / "fine"
    fine_dir.mkdir()
    fine_outcar = fine_dir / "OUTCAR"
    fine_outcar.write_text("""
 POTCAR:    PAW_PBE C 08Apr2002
 FREE ENERGIE OF THE ION-ELECTRON SYSTEM (eV)
  free  energy   TOTEN  =       -12.3 eV
 VOLUME and BASIS-vectors are now :
  volume of cell :      125.00
      direct lattice vectors
     5.000000000  0.000000000  0.000000000
     0.000000000  5.000000000  0.000000000
     0.000000000  0.000000000  5.000000000
 POSITION                                       TOTAL-FORCE (eV/Angst)
      0.00000      0.00000      0.00000         0.000000      0.000000      0.000000
      1.00000      0.00000      0.00000         0.000000      0.000000      0.000000
""", encoding="utf-8")

    # 创建 Final OUTCAR
    final_dir = fine_dir / "final"
    final_dir.mkdir()
    final_outcar = final_dir / "OUTCAR"
    final_outcar.write_text("""
 POTCAR:    PAW_PBE C 08Apr2002
 FREE ENERGIE OF THE ION-ELECTRON SYSTEM (eV)
  free  energy   TOTEN  =       -13.8 eV
 VOLUME and BASIS-vectors are now :
  volume of cell :      125.00
      direct lattice vectors
     5.000000000  0.000000000  0.000000000
     0.000000000  5.000000000  0.000000000
     0.000000000  0.000000000  5.000000000
 POSITION                                       TOTAL-FORCE (eV/Angst)
      0.00000      0.00000      0.00000         0.000000      0.000000      0.000000
      1.00000      0.00000      0.00000         0.000000      0.000000      0.000000
""", encoding="utf-8")

    # 执行测试
    vasp_processor.read_vaspout_save_csv(molecules_prior=False, relaxation=True)

    # 验证 CSV 文件
    csv_file = vasp_processor.base_dir / "vasp_density_energy.csv"
    assert csv_file.exists()

    import csv
    with csv_file.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        assert len(rows) == 1
        assert "Final_Energy" in rows[0]  # 有弛豫模式
        assert "Final_Density" in rows[0]

    assert "Maximum Final Density" in caplog.text


# ==================== 测试 export_max_density_structure ====================
def test_export_max_density_structure_without_relaxation(
    vasp_processor: VaspProcessing, tmp_path: Path, caplog
):
    """测试导出最高密度结构（无弛豫）"""
    caplog.set_level(logging.INFO)

    # 创建 CSV 文件
    csv_file = vasp_processor.base_dir / "vasp_density_energy.csv"
    csv_file.write_text("""Number,MLP_Energy,Rough_Energy,Fine_Energy,MLP_Density,Rough_Density,Fine_Density,Fine_Ions_Check,Fine_PC
001,-10.1,-11.5,-12.3,0.345,0.350,0.355,True,0.85
002,-10.2,-11.6,-12.4,0.340,0.345,0.350,True,0.83
003,-10.3,-11.7,-12.5,0.350,0.360,0.370,True,0.87
""", encoding="utf-8")

    # 创建对应的结构文件夹
    for num in ["001", "002", "003"]:
        folder = vasp_processor.vasp_optimized_dir / f"2.876_{num}"
        folder.mkdir(parents=True)
        fine_dir = folder / "fine"
        fine_dir.mkdir()
        contcar = fine_dir / "CONTCAR"
        contcar.write_text(f"Structure {num}\n", encoding="utf-8")

    # 执行导出
    vasp_processor.export_max_density_structure(relaxation=False)

    # 验证 POSCAR 文件生成
    poscar = vasp_processor.base_dir / "POSCAR"
    assert poscar.exists()
    content = poscar.read_text(encoding="utf-8")
    assert "Structure 003" in content  # 003 的密度最高

    # 验证日志
    assert "Maximum Fine Density: 0.37" in caplog.text
    assert "Structure Number: 003" in caplog.text


def test_export_max_density_structure_with_relaxation(
    vasp_processor: VaspProcessing, tmp_path: Path, caplog
):
    """测试导出最高密度结构（有弛豫）"""
    caplog.set_level(logging.INFO)

    # 创建 CSV 文件
    csv_file = vasp_processor.base_dir / "vasp_density_energy.csv"
    csv_file.write_text("""Number,MLP_Energy,Rough_Energy,Fine_Energy,Final_Energy,MLP_Density,Rough_Density,Fine_Density,Final_Density,Final_Ions_Check,Final_PC
001,-10.1,-11.5,-12.3,-13.8,0.345,0.350,0.355,0.365,True,0.85
002,-10.2,-11.6,-12.4,-13.9,0.340,0.345,0.350,0.360,True,0.83
003,-10.3,-11.7,-12.5,-14.0,0.350,0.360,0.370,0.380,True,0.87
""", encoding="utf-8")

    # 创建对应的结构文件夹
    for num in ["001", "002", "003"]:
        folder = vasp_processor.vasp_optimized_dir / f"2.876_{num}"
        folder.mkdir(parents=True)
        fine_dir = folder / "fine"
        fine_dir.mkdir()
        final_dir = fine_dir / "final"
        final_dir.mkdir()
        contcar = final_dir / "CONTCAR"
        contcar.write_text(f"Final Structure {num}\n", encoding="utf-8")

    # 执行导出
    exported = vasp_processor.export_max_density_structure(relaxation=True)

    # 验证 POSCAR 文件
    poscar = vasp_processor.base_dir / "POSCAR"
    assert poscar.exists()
    assert exported == poscar
    content = poscar.read_text(encoding="utf-8")
    assert "Final Structure 003" in content

    assert "Maximum Final Density: 0.38" in caplog.text


def test_export_max_density_structure_no_csv(
    vasp_processor: VaspProcessing, caplog
):
    """测试 CSV 文件不存在的情况"""
    caplog.set_level(logging.INFO)

    vasp_processor.export_max_density_structure(relaxation=False)

    assert "CSV file not found" in caplog.text


def test_export_max_density_structure_no_valid_structure(
    vasp_processor: VaspProcessing, caplog
):
    """测试没有有效结构（Ions_Check 全为 False）"""
    caplog.set_level(logging.INFO)

    # 创建 CSV，所有 Ions_Check 都是 False
    csv_file = vasp_processor.base_dir / "vasp_density_energy.csv"
    csv_file.write_text("""Number,MLP_Energy,Rough_Energy,Fine_Energy,MLP_Density,Rough_Density,Fine_Density,Fine_Ions_Check,Fine_PC
001,-10.1,-11.5,-12.3,0.345,0.350,0.355,False,0.85
002,-10.2,-11.6,-12.4,0.340,0.345,0.350,False,0.83
""", encoding="utf-8")

    exported = vasp_processor.export_max_density_structure(relaxation=False)

    assert "No valid structure found" in caplog.text
    assert exported is None


def test_export_max_density_structure_with_backup(
    vasp_processor: VaspProcessing, caplog
):
    """测试 POSCAR 备份机制"""
    caplog.set_level(logging.INFO)

    # 创建已存在的 POSCAR
    existing_poscar = vasp_processor.base_dir / "POSCAR"
    existing_poscar.write_text("Old POSCAR\n", encoding="utf-8")

    # 创建 CSV
    csv_file = vasp_processor.base_dir / "vasp_density_energy.csv"
    csv_file.write_text("""Number,MLP_Energy,Rough_Energy,Fine_Energy,MLP_Density,Rough_Density,Fine_Density,Fine_Ions_Check,Fine_PC
001,-10.1,-11.5,-12.3,0.345,0.350,0.355,True,0.85
""", encoding="utf-8")

    # 创建结构文件
    folder = vasp_processor.vasp_optimized_dir / "2.876_001"
    folder.mkdir(parents=True)
    fine_dir = folder / "fine"
    fine_dir.mkdir()
    contcar = fine_dir / "CONTCAR"
    contcar.write_text("New Structure\n", encoding="utf-8")

    # 执行导出
    vasp_processor.export_max_density_structure(relaxation=False)

    # 验证备份文件存在
    backup_files = list(vasp_processor.base_dir.glob("POSCAR.bak.*"))
    assert len(backup_files) == 1
    assert "Existing POSCAR backed up" in caplog.text

    # 验证新 POSCAR
    assert existing_poscar.read_text() == "New Structure\n"


# ==================== 测试 SSH 分支和异常处理 ====================
@patch("dpdispatcher.Submission.run_submission")
@patch("dpdispatcher.Submission.__init__", return_value=None)
@patch("dpdispatcher.Task.__init__", return_value=None)
def test_dpdisp_vasp_optimization_tasks_ssh_context(
    mock_task, mock_sub, mock_run, vasp_processor: VaspProcessing, tmp_path: Path, caplog
):
    """测试 SSH 模式下的目录清理"""
    caplog.set_level(logging.INFO)

    # 创建测试 CONTCAR 文件
    contcar = vasp_processor.for_vasp_opt_dir / "CONTCAR_001"
    contcar.write_text("dummy", encoding="utf-8")
    outcar = vasp_processor.for_vasp_opt_dir / "OUTCAR_001"
    outcar.write_text("TOTEN = -10.123456\n", encoding="utf-8")

    # 创建 data 目录（模拟 SSH 模式会创建的目录）
    data_dir = vasp_processor.for_vasp_opt_dir / "data"
    data_dir.mkdir()
    (data_dir / "test.txt").write_text("test", encoding="utf-8")

    # 创建 machine 和 resources（SSH 模式）
    machine_path = tmp_path / "machine.yaml"
    resources_path = tmp_path / "resources.yaml"

    machine_path.write_text("""
context_type: SSHContext
local_root: ./
remote_root: /remote/path
remote_profile:
  hostname: example.com
  username: user
batch_type: Shell
""", encoding="utf-8")

    resources_path.write_text("""
number_node: 1
cpu_per_node: 8
gpu_per_node: 0
group_size: 1
""", encoding="utf-8")

    # Mock machine.serialize() 返回 SSHContext
    from unittest.mock import MagicMock
    mock_machine = MagicMock()
    mock_machine.serialize.return_value = {"context_type": "SSHContext"}

    with patch("ion_CSP.vasp_processing.machine_resources_prep") as mock_prep:
        mock_prep.return_value = (mock_machine, MagicMock(), "test")

        # 执行
        vasp_processor.dpdisp_vasp_optimization_tasks(
            machine_path=str(machine_path),
            resources_path=str(resources_path),
            nodes=1,
        )
    assert mock_task.call_args.kwargs["command"].endswith(
        "ION_CSP_CAPTURE_VASP_DIAGNOSTICS=0 ./sub_ori.sh"
    )

    # 验证 data 目录被删除
    assert not data_dir.exists()
    assert "outputs returned for validation" in caplog.text




def test_read_mlp_properties_outcar_generic_exception(
    vasp_processor: VaspProcessing, tmp_path: Path, caplog
):
    """测试 OUTCAR 读取的通用异常"""
    caplog.set_level(logging.ERROR)

    contcar = tmp_path / "CONTCAR"
    contcar.write_text("""System with 2 atoms
1.0
5.0 0.0 0.0
0.0 5.0 0.0
0.0 0.0 5.0
C N
1 1
Direct
0.0 0.0 0.0
1.0 0.0 0.0""")

    # 创建一个会导致通用异常的 OUTCAR（例如权限问题）
    outcar = tmp_path / "OUTCAR"
    outcar.write_text("TOTEN = invalid_value\n", encoding="utf-8")

    density, energy = vasp_processor._read_mlp_properties(contcar, outcar)

    assert density is not None
    assert energy is None
    assert "Unexpected error reading OUTCAR file" in caplog.text


@patch("ion_CSP.vasp_processing.read_vasp_out")
def test_read_vasp_outcar_generic_exception(
    mock_read_vasp_out, vasp_processor: VaspProcessing, tmp_path: Path, caplog
):
    """测试 _read_vasp_outcar 的通用异常"""
    caplog.set_level(logging.ERROR)

    # Mock 抛出通用异常
    mock_read_vasp_out.side_effect = RuntimeError("Unexpected error")

    outcar = tmp_path / "OUTCAR"
    outcar.write_text("dummy", encoding="utf-8")

    atoms, density, energy = vasp_processor._read_vasp_outcar(outcar)

    assert atoms is None
    assert density == float("-inf")
    assert energy == float("inf")
    assert "Unexpected error reading OUTCAR file" in caplog.text


# ==================== 测试 read_vaspout_save_csv 的边界情况 ====================
@patch("ion_CSP.vasp_processing.identify_molecules")
@patch("ion_CSP.vasp_processing.read_vasp_out")
def test_read_vaspout_save_csv_invalid_folder_name(
    mock_read_vasp_out, mock_identify, vasp_processor: VaspProcessing, caplog
):
    """测试文件夹名称格式异常 - 需要至少一个有效文件夹"""
    caplog.set_level(logging.WARNING)
    mock_read_vasp_out.return_value = _mock_relaxed_atoms()

    mock_identify.return_value = (
        {frozenset([("C", 1), ("H", 4)]): 1},
        True,
        [{"C": 1, "H": 4}],
    )

    # 创建一个格式错误的文件夹
    invalid_folder = vasp_processor.vasp_optimized_dir / "invalidname"
    invalid_folder.mkdir()

    # 创建一个有效的文件夹以避免空序列错误
    valid_folder = vasp_processor.vasp_optimized_dir / "2.876_001"
    valid_folder.mkdir()

    mlp_contcar = vasp_processor.vasp_optimized_dir / "CONTCAR_2.876_001"
    mlp_contcar.write_text("""System with 2 atoms
1.0
5.0 0.0 0.0
0.0 5.0 0.0
0.0 0.0 5.0
C N
1 1
Direct
0.0 0.0 0.0
1.0 0.0 0.0""", encoding="utf-8")

    mlp_outcar = vasp_processor.vasp_optimized_dir / "OUTCAR_2.876_001"
    mlp_outcar.write_text("TOTEN = -10.123456\n", encoding="utf-8")

    rough_outcar = valid_folder / "OUTCAR"
    rough_outcar.write_text("""
 POTCAR:    PAW_PBE C 08Apr2002
 FREE ENERGIE OF THE ION-ELECTRON SYSTEM (eV)
  free  energy   TOTEN  =       -11.5 eV
 VOLUME and BASIS-vectors are now :
  volume of cell :      125.00
      direct lattice vectors
     5.000000000  0.000000000  0.000000000
     0.000000000  5.000000000  0.000000000
     0.000000000  0.000000000  5.000000000
 POSITION                                       TOTAL-FORCE (eV/Angst)
      0.00000      0.00000      0.00000         0.000000      0.000000      0.000000
      1.00000      0.00000      0.00000         0.000000      0.000000      0.000000
""", encoding="utf-8")

    fine_dir = valid_folder / "fine"
    fine_dir.mkdir()
    fine_outcar = fine_dir / "OUTCAR"
    fine_outcar.write_text("""
 POTCAR:    PAW_PBE C 08Apr2002
 FREE ENERGIE OF THE ION-ELECTRON SYSTEM (eV)
  free  energy   TOTEN  =       -12.3 eV
 VOLUME and BASIS-vectors are now :
  volume of cell :      125.00
      direct lattice vectors
     5.000000000  0.000000000  0.000000000
     0.000000000  5.000000000  0.000000000
     0.000000000  0.000000000  5.000000000
 POSITION                                       TOTAL-FORCE (eV/Angst)
      0.00000      0.00000      0.00000         0.000000      0.000000      0.000000
      1.00000      0.00000      0.00000         0.000000      0.000000      0.000000
""", encoding="utf-8")

    vasp_processor.read_vaspout_save_csv(molecules_prior=False, relaxation=False)

    # 验证警告日志
    assert "Skipping folder with unexpected name format" in caplog.text
    # 验证 CSV 仍然生成（使用有效文件夹）
    csv_file = vasp_processor.base_dir / "vasp_density_energy.csv"
    assert csv_file.exists()


@patch("ion_CSP.vasp_processing.identify_molecules")
def test_read_vaspout_save_csv_packing_coefficient_from_cell(
    mock_identify, vasp_processor: VaspProcessing, caplog
):
    """fine 结构不可读时 PC 为 False；PC 不再依赖 JSON（删掉 JSON 也不报错）"""
    caplog.set_level(logging.INFO)

    mock_identify.return_value = (
        {frozenset([("C", 1), ("H", 4)]): 1},
        True,
        [{"C": 1, "H": 4}],
    )

    # 删除 JSON 文件（新算法不需要，PC 仍应正常计算）
    (vasp_processor.base_dir / "N2O.json").unlink()
    (vasp_processor.base_dir / "H2O.json").unlink()

    # 创建测试结构
    folder = vasp_processor.vasp_optimized_dir / "2.876_001"
    folder.mkdir()

    mlp_contcar = vasp_processor.vasp_optimized_dir / "CONTCAR_2.876_001"
    mlp_contcar.write_text("""System with 2 atoms
1.0
5.0 0.0 0.0
0.0 5.0 0.0
0.0 0.0 5.0
C N
1 1
Direct
0.0 0.0 0.0
1.0 0.0 0.0""", encoding="utf-8")

    mlp_outcar = vasp_processor.vasp_optimized_dir / "OUTCAR_2.876_001"
    mlp_outcar.write_text("TOTEN = -10.123456\n", encoding="utf-8")

    rough_outcar = folder / "OUTCAR"
    rough_outcar.write_text("""
 POTCAR:    PAW_PBE C 08Apr2002
 FREE ENERGIE OF THE ION-ELECTRON SYSTEM (eV)
  free  energy   TOTEN  =       -11.5 eV
 VOLUME and BASIS-vectors are now :
  volume of cell :      125.00
      direct lattice vectors
     5.000000000  0.000000000  0.000000000
     0.000000000  5.000000000  0.000000000
     0.000000000  0.000000000  5.000000000
 POSITION                                       TOTAL-FORCE (eV/Angst)
      0.00000      0.00000      0.00000         0.000000      0.000000      0.000000
      1.00000      0.00000      0.00000         0.000000      0.000000      0.000000
""", encoding="utf-8")

    fine_dir = folder / "fine"
    fine_dir.mkdir()
    fine_outcar = fine_dir / "OUTCAR"
    fine_outcar.write_text("""
 POTCAR:    PAW_PBE C 08Apr2002
 FREE ENERGIE OF THE ION-ELECTRON SYSTEM (eV)
  free  energy   TOTEN  =       -12.3 eV
 VOLUME and BASIS-vectors are now :
  volume of cell :      125.00
      direct lattice vectors
     5.000000000  0.000000000  0.000000000
     0.000000000  5.000000000  0.000000000
     0.000000000  0.000000000  5.000000000
 POSITION                                       TOTAL-FORCE (eV/Angst)
      0.00000      0.00000      0.00000         0.000000      0.000000      0.000000
      1.00000      0.00000      0.00000         0.000000      0.000000      0.000000
""", encoding="utf-8")

    # 无可读 fine 结构时不能生成伪成功结果；失败详情单独留档。
    with pytest.raises(RuntimeError, match="No valid, converged VASP structures"):
        vasp_processor.read_vaspout_save_csv(
            molecules_prior=False, relaxation=False
        )

    csv_file = vasp_processor.base_dir / "vasp_density_energy.csv"
    failures_file = vasp_processor.base_dir / "vasp_failures.csv"
    assert csv_file.exists()
    assert failures_file.exists()

    import csv

    with csv_file.open("r", encoding="utf-8") as f:
        assert list(csv.DictReader(f)) == []
    with failures_file.open("r", encoding="utf-8") as f:
        failures = list(csv.DictReader(f))
    assert failures == [
        {
            "Number": "001",
            "Stage": "fine",
            "Reason": "OUTCAR parse failed",
            "Earliest_Failed_Stage": "fine",
            "Root_Reason": "OUTCAR parse failed",
            "Exit_Code": "",
            "Signal": "",
            "Target_Reason": "OUTCAR parse failed",
        }
    ]


def test_export_max_density_structure_csv_parse_error(
    vasp_processor: VaspProcessing, caplog
):
    """测试 CSV 解析错误"""
    caplog.set_level(logging.WARNING)

    # 创建格式错误的 CSV（缺少必需的列）
    csv_file = vasp_processor.base_dir / "vasp_density_energy.csv"
    csv_file.write_text("""Number,Energy
001,-10.1
""", encoding="utf-8")

    vasp_processor.export_max_density_structure(relaxation=False)

    assert "Required column not found" in caplog.text


def test_export_max_density_structure_incomplete_row(
    vasp_processor: VaspProcessing, caplog
):
    """测试 CSV 中不完整的行"""
    caplog.set_level(logging.WARNING)

    csv_file = vasp_processor.base_dir / "vasp_density_energy.csv"
    csv_file.write_text("""Number,MLP_Energy,Rough_Energy,Fine_Energy,MLP_Density,Rough_Density,Fine_Density,Fine_Ions_Check,Fine_PC
001,-10.1
002,-10.2,-11.6,-12.4,0.340,0.345,0.350,True,0.83
""", encoding="utf-8")

    # 创建结构文件
    folder = vasp_processor.vasp_optimized_dir / "2.876_002"
    folder.mkdir(parents=True)
    fine_dir = folder / "fine"
    fine_dir.mkdir()
    contcar = fine_dir / "CONTCAR"
    contcar.write_text("Structure 002\n", encoding="utf-8")

    vasp_processor.export_max_density_structure(relaxation=False)

    # 应该跳过不完整的行，使用 002
    poscar = vasp_processor.base_dir / "POSCAR"
    assert poscar.exists()
    assert "Warning: Incomplete row" in caplog.text


def test_export_max_density_structure_contcar_not_found(
    vasp_processor: VaspProcessing, caplog
):
    """测试目标 CONTCAR 不存在"""
    caplog.set_level(logging.INFO)

    csv_file = vasp_processor.base_dir / "vasp_density_energy.csv"
    csv_file.write_text("""Number,MLP_Energy,Rough_Energy,Fine_Energy,MLP_Density,Rough_Density,Fine_Density,Fine_Ions_Check,Fine_PC
001,-10.1,-11.5,-12.3,0.345,0.350,0.355,True,0.85
""", encoding="utf-8")

    # 创建文件夹但不创建 CONTCAR
    folder = vasp_processor.vasp_optimized_dir / "2.876_001"
    folder.mkdir(parents=True)
    fine_dir = folder / "fine"
    fine_dir.mkdir()
    # 不创建 CONTCAR

    vasp_processor.export_max_density_structure(relaxation=False)

    assert "Eligible CONTCAR not found" in caplog.text


def test_export_max_density_structure_no_matching_folder(
    vasp_processor: VaspProcessing, caplog
):
    """测试没有匹配的文件夹"""
    caplog.set_level(logging.INFO)

    csv_file = vasp_processor.base_dir / "vasp_density_energy.csv"
    csv_file.write_text("""Number,MLP_Energy,Rough_Energy,Fine_Energy,MLP_Density,Rough_Density,Fine_Density,Fine_Ions_Check,Fine_PC
999,-10.1,-11.5,-12.3,0.345,0.350,0.355,True,0.85
""", encoding="utf-8")

    # 不创建任何匹配的文件夹

    vasp_processor.export_max_density_structure(relaxation=False)

    assert "No folder found for structure number 999" in caplog.text


@patch("dpdispatcher.Submission.run_submission")
@patch("dpdispatcher.Submission.__init__", return_value=None)
@patch("dpdispatcher.Task.__init__", return_value=None)
def test_dpdisp_vasp_optimization_tasks_src_not_exists(
    mock_task, mock_sub, mock_run, vasp_processor: VaspProcessing, tmp_path: Path, caplog
):
    """测试源目录不存在的情况"""
    caplog.set_level(logging.INFO)

    # 创建测试 CONTCAR 文件
    contcar = vasp_processor.for_vasp_opt_dir / "CONTCAR_001"
    contcar.write_text("dummy", encoding="utf-8")
    outcar = vasp_processor.for_vasp_opt_dir / "OUTCAR_001"
    outcar.write_text("TOTEN = -10.123456\n", encoding="utf-8")

    machine_path = tmp_path / "machine.yaml"
    resources_path = tmp_path / "resources.yaml"

    machine_path.write_text("""
context_type: LocalContext
local_root: ./
remote_root: /your/remote/workplace
batch_type: Shell
""", encoding="utf-8")

    resources_path.write_text("""
number_node: 1
cpu_per_node: 8
gpu_per_node: 0
group_size: 1
""", encoding="utf-8")

    # 执行（不创建pop目录，所以src不存在）
    vasp_processor.dpdisp_vasp_optimization_tasks(
        machine_path=str(machine_path),
        resources_path=str(resources_path),
        nodes=1,
    )

    # 验证完成
    assert "outputs returned for validation" in caplog.text


@patch("dpdispatcher.Submission.run_submission")
@patch("dpdispatcher.Submission.__init__", return_value=None)
@patch("dpdispatcher.Task.__init__", return_value=None)
def test_dpdisp_vasp_relaxation_tasks_final_dir_exists(
    mock_task, mock_sub, mock_run, vasp_processor: VaspProcessing, tmp_path: Path, caplog
):
    """测试final目录存在的情况"""
    caplog.set_level(logging.INFO)

    # 创建测试结构
    folder = vasp_processor.vasp_optimized_dir / "2.876_001"
    folder.mkdir(parents=True)
    fine_dir = folder / "fine"
    fine_dir.mkdir()
    fine_contcar = fine_dir / "CONTCAR"
    fine_contcar.write_text("dummy", encoding="utf-8")

    machine_path = tmp_path / "machine.yaml"
    resources_path = tmp_path / "resources.yaml"

    machine_path.write_text("""
context_type: LocalContext
local_root: ./
remote_root: /remote/path
batch_type: Shell
""", encoding="utf-8")

    resources_path.write_text("""
number_node: 1
cpu_per_node: 8
""", encoding="utf-8")

    from unittest.mock import MagicMock
    mock_machine = MagicMock()
    mock_machine.serialize.return_value = {"context_type": "LocalContext"}

    with patch("ion_CSP.vasp_processing.machine_resources_prep") as mock_prep:
        mock_prep.return_value = (mock_machine, MagicMock(), "test")

        # 在调用前创建正确的目录结构
        task_dir = vasp_processor.vasp_optimized_dir / "testpop0"
        task_dir.mkdir()

        # 创建fine/CONTCAR（这是必需的）
        task_fine_dir = task_dir / "fine"
        task_fine_dir.mkdir()
        (task_fine_dir / "CONTCAR").write_text("dummy", encoding="utf-8")

        # 创建final目录
        vasp_dir = task_dir / "2.876_001"
        vasp_dir.mkdir()
        final_dir = vasp_dir / "fine" / "final"
        final_dir.mkdir(parents=True)
        (final_dir / "test.txt").write_text("test", encoding="utf-8")

        vasp_processor.dpdisp_vasp_relaxation_tasks(
            machine_path=str(machine_path),
            resources_path=str(resources_path),
            nodes=1,
        )

    # 验证final目录被复制
    dst_final = vasp_processor.vasp_optimized_dir / "2.876_001" / "fine" / "final"
    assert dst_final.exists()
    assert (dst_final / "test.txt").exists()
    assert "outputs returned for validation" in caplog.text


@patch("ion_CSP.vasp_processing.identify_molecules")
@patch("ion_CSP.vasp_processing.read_vasp_out")
def test_read_vaspout_save_csv_no_initial_molecules(
    mock_read_vasp_out, mock_identify, vasp_processor: VaspProcessing
):
    """测试没有初始分子的情况"""
    from ase import Atoms
    from ase.calculators.singlepoint import SinglePointCalculator

    # Mock read_vasp_out返回有效的atoms
    mock_atoms = Atoms("CN", positions=[[0, 0, 0], [1, 0, 0]], cell=[5, 5, 5], pbc=False)
    calc = SinglePointCalculator(mock_atoms, energy=-12.3)
    mock_atoms.calc = calc
    mock_read_vasp_out.return_value = mock_atoms

    # Mock identify_molecules返回空的initial_info
    mock_identify.return_value = (
        {frozenset([("C", 1), ("H", 4)]): 1},
        True,
        [],  # 空的initial_info
    )

    # 创建测试结构
    folder = vasp_processor.vasp_optimized_dir / "2.876_001"
    folder.mkdir()

    mlp_contcar = vasp_processor.vasp_optimized_dir / "CONTCAR_2.876_001"
    mlp_contcar.write_text("""System with 2 atoms
1.0
5.0 0.0 0.0
0.0 5.0 0.0
0.0 0.0 5.0
C N
1 1
Direct
0.0 0.0 0.0
1.0 0.0 0.0""", encoding="utf-8")

    mlp_outcar = vasp_processor.vasp_optimized_dir / "OUTCAR_2.876_001"
    mlp_outcar.write_text("TOTEN =     -10.123456 eV\n", encoding="utf-8")

    rough_outcar = folder / "OUTCAR"
    rough_outcar.write_text("dummy", encoding="utf-8")

    fine_dir = folder / "fine"
    fine_dir.mkdir()
    fine_outcar = fine_dir / "OUTCAR"
    fine_outcar.write_text("dummy", encoding="utf-8")

    # 应该抛出KeyError
    with pytest.raises(KeyError, match="No available initial molecules"):
        vasp_processor.read_vaspout_save_csv(molecules_prior=False, relaxation=False)


@patch("ion_CSP.vasp_processing.identify_molecules")
@patch("ion_CSP.vasp_processing.read_vasp_out")
def test_read_vaspout_save_csv_with_relaxation_no_initial_molecules(
    mock_read_vasp_out, mock_identify, vasp_processor: VaspProcessing
):
    """测试relaxation模式下没有初始分子的情况"""
    from ase import Atoms
    from ase.calculators.singlepoint import SinglePointCalculator

    # Mock read_vasp_out返回有效的atoms
    mock_atoms = Atoms("CN", positions=[[0, 0, 0], [1, 0, 0]], cell=[5, 5, 5], pbc=False)
    calc = SinglePointCalculator(mock_atoms, energy=-13.8)
    mock_atoms.calc = calc
    mock_read_vasp_out.return_value = mock_atoms

    # Mock identify_molecules返回空的initial_info
    mock_identify.return_value = (
        {frozenset([("C", 1), ("H", 4)]): 1},
        True,
        [],  # 空的initial_info
    )

    # 创建测试结构
    folder = vasp_processor.vasp_optimized_dir / "2.876_001"
    folder.mkdir()

    mlp_contcar = vasp_processor.vasp_optimized_dir / "CONTCAR_2.876_001"
    mlp_contcar.write_text("""System with 2 atoms
1.0
5.0 0.0 0.0
0.0 5.0 0.0
0.0 0.0 5.0
C N
1 1
Direct
0.0 0.0 0.0
1.0 0.0 0.0""", encoding="utf-8")

    mlp_outcar = vasp_processor.vasp_optimized_dir / "OUTCAR_2.876_001"
    mlp_outcar.write_text("TOTEN =     -10.123456 eV\n", encoding="utf-8")

    rough_outcar = folder / "OUTCAR"
    rough_outcar.write_text("dummy", encoding="utf-8")

    fine_dir = folder / "fine"
    fine_dir.mkdir()
    fine_outcar = fine_dir / "OUTCAR"
    fine_outcar.write_text("dummy", encoding="utf-8")

    # 创建final目录
    final_dir = fine_dir / "final"
    final_dir.mkdir()
    final_outcar = final_dir / "OUTCAR"
    final_outcar.write_text("dummy", encoding="utf-8")

    # 应该抛出KeyError
    with pytest.raises(KeyError, match="No available initial molecules"):
        vasp_processor.read_vaspout_save_csv(molecules_prior=False, relaxation=True)



def test_read_mlp_properties_no_toten_in_outcar(vasp_processor: VaspProcessing, tmp_path: Path):
    """Test _read_mlp_properties when OUTCAR has no TOTEN line"""
    contcar = vasp_processor.vasp_optimized_dir / "CONTCAR_2.876_001"
    contcar.write_text("""Test
1.0
10.0 0.0 0.0
0.0 10.0 0.0
0.0 0.0 10.0
H
2
Direct
0.0 0.0 0.0
1.0 0.0 0.0""", encoding="utf-8")

    outcar = vasp_processor.vasp_optimized_dir / "OUTCAR_2.876_001"
    # Write OUTCAR without TOTEN line
    outcar.write_text("Some other content\nNo TOTEN here\n", encoding="utf-8")

    density, energy = vasp_processor._read_mlp_properties(contcar, outcar)

    assert density is not None
    assert energy is None  # Should be None when TOTEN not found


def test_read_vaspout_save_csv_no_config_file(vasp_processor: VaspProcessing):
    """Test read_vaspout_save_csv when config.yaml doesn't exist"""
    from ase import Atoms

    # Remove config file
    config_path = vasp_processor.base_dir / "config.yaml"
    if config_path.exists():
        config_path.unlink()

    folder = vasp_processor.vasp_optimized_dir / "2.876_001"
    folder.mkdir()

    mlp_contcar = vasp_processor.vasp_optimized_dir / "CONTCAR_2.876_001"
    mlp_contcar.write_text("""Test
1.0
10.0 0.0 0.0
0.0 10.0 0.0
0.0 0.0 10.0
H
2
Direct
0.0 0.0 0.0
1.0 0.0 0.0""", encoding="utf-8")

    mlp_outcar = vasp_processor.vasp_optimized_dir / "OUTCAR_2.876_001"
    mlp_outcar.write_text("TOTEN =     -10.123456 eV\n", encoding="utf-8")

    rough_outcar = folder / "OUTCAR"
    rough_outcar.write_text("dummy", encoding="utf-8")

    fine_dir = folder / "fine"
    fine_dir.mkdir()
    fine_outcar = fine_dir / "OUTCAR"
    fine_outcar.write_text("dummy", encoding="utf-8")

    # Create mock Atoms object with calculator
    from ase.calculators.singlepoint import SinglePointCalculator
    mock_atoms = Atoms('H2', positions=[[0, 0, 0], [1, 0, 0]], cell=[10, 10, 10], pbc=True)
    mock_atoms.calc = SinglePointCalculator(mock_atoms, energy=-10.0)

    with patch("ion_CSP.vasp_processing.read_vasp_out") as mock_read:
        mock_read.return_value = mock_atoms
        with patch("ion_CSP.vasp_processing.identify_molecules") as mock_identify:
            mock_identify.return_value = ({frozenset([("H", 2)]): 1}, True, [{"H": 2}])

            vasp_processor.read_vaspout_save_csv(molecules_prior=False, relaxation=False)

            # Should work without config file (species_json and ion_numbers will be None)
            csv_path = vasp_processor.base_dir / "vasp_density_energy.csv"
            assert csv_path.exists()


def test_read_vaspout_save_csv_config_no_gen_opt(vasp_processor: VaspProcessing):
    """Test read_vaspout_save_csv when config.yaml has no gen_opt key"""
    # Overwrite config without gen_opt
    config_path = vasp_processor.base_dir / "config.yaml"
    config_path.write_text("other_key: value\n", encoding="utf-8")

    folder = vasp_processor.vasp_optimized_dir / "2.876_001"
    folder.mkdir()

    mlp_contcar = vasp_processor.vasp_optimized_dir / "CONTCAR_2.876_001"
    mlp_contcar.write_text("""Test
1.0
10.0 0.0 0.0
0.0 10.0 0.0
0.0 0.0 10.0
H
2
Direct
0.0 0.0 0.0
1.0 0.0 0.0""", encoding="utf-8")

    mlp_outcar = vasp_processor.vasp_optimized_dir / "OUTCAR_2.876_001"
    mlp_outcar.write_text("TOTEN =     -10.123456 eV\n", encoding="utf-8")

    rough_outcar = folder / "OUTCAR"
    rough_outcar.write_text("dummy", encoding="utf-8")

    fine_dir = folder / "fine"
    fine_dir.mkdir()
    fine_outcar = fine_dir / "OUTCAR"
    fine_outcar.write_text("dummy", encoding="utf-8")

    with patch("ion_CSP.vasp_processing.read_vasp_out") as mock_read:
        from ase import Atoms
        from ase.calculators.singlepoint import SinglePointCalculator
        mock_atoms = Atoms("H2", positions=[[0, 0, 0], [1, 0, 0]], cell=[10, 10, 10], pbc=True)
        mock_atoms.calc = SinglePointCalculator(mock_atoms, energy=-10.0)
        mock_read.return_value = mock_atoms
        with patch("ion_CSP.vasp_processing.identify_molecules") as mock_identify:
            mock_identify.return_value = ({frozenset([("H", 2)]): 1}, True, [{"H": 2}])

            vasp_processor.read_vaspout_save_csv(molecules_prior=False, relaxation=False)

            csv_path = vasp_processor.base_dir / "vasp_density_energy.csv"
            assert csv_path.exists()


def test_read_vaspout_save_csv_with_molecules_information(vasp_processor: VaspProcessing):
    """Test read_vaspout_save_csv with molecules_information in fine step"""
    folder = vasp_processor.vasp_optimized_dir / "2.876_001"
    folder.mkdir()

    mlp_contcar = vasp_processor.vasp_optimized_dir / "CONTCAR_2.876_001"
    mlp_contcar.write_text("""Test
1.0
10.0 0.0 0.0
0.0 10.0 0.0
0.0 0.0 10.0
H
2
Direct
0.0 0.0 0.0
1.0 0.0 0.0""", encoding="utf-8")

    mlp_outcar = vasp_processor.vasp_optimized_dir / "OUTCAR_2.876_001"
    mlp_outcar.write_text("TOTEN =     -10.123456 eV\n", encoding="utf-8")

    rough_outcar = folder / "OUTCAR"
    rough_outcar.write_text("dummy", encoding="utf-8")

    fine_dir = folder / "fine"
    fine_dir.mkdir()
    fine_contcar = fine_dir / "CONTCAR"
    fine_contcar.write_text("""Test
1.0
10.0 0.0 0.0
0.0 10.0 0.0
0.0 0.0 10.0
H
2
Direct
0.0 0.0 0.0
1.0 0.0 0.0""", encoding="utf-8")
    fine_outcar = fine_dir / "OUTCAR"
    fine_outcar.write_text("dummy", encoding="utf-8")

    with patch("ion_CSP.vasp_processing.read_vasp_out") as mock_read:
        from ase import Atoms
        from ase.calculators.singlepoint import SinglePointCalculator
        mock_atoms = Atoms("H2", positions=[[0, 0, 0], [1, 0, 0]], cell=[10, 10, 10], pbc=True)
        mock_atoms.calc = SinglePointCalculator(mock_atoms, energy=-10.0)
        mock_read.return_value = mock_atoms
        with patch("ion_CSP.vasp_processing.identify_molecules") as mock_identify:
            mock_identify.return_value = ({frozenset([("H", 2)]): 1}, True, [{"H": 2}])

            vasp_processor.read_vaspout_save_csv(molecules_prior=False, relaxation=False)

            # Verify identify_molecules was called for fine step
            assert mock_identify.call_count >= 1


def test_read_vaspout_save_csv_final_atoms_none(vasp_processor: VaspProcessing, caplog):
    """Test read_vaspout_save_csv when final_atoms is None in relaxation"""
    folder = vasp_processor.vasp_optimized_dir / "2.876_001"
    folder.mkdir()

    mlp_contcar = vasp_processor.vasp_optimized_dir / "CONTCAR_2.876_001"
    mlp_contcar.write_text("""Test
1.0
10.0 0.0 0.0
0.0 10.0 0.0
0.0 0.0 10.0
H
2
Direct
0.0 0.0 0.0
1.0 0.0 0.0""", encoding="utf-8")

    mlp_outcar = vasp_processor.vasp_optimized_dir / "OUTCAR_2.876_001"
    mlp_outcar.write_text("TOTEN =     -10.123456 eV\n", encoding="utf-8")

    rough_outcar = folder / "OUTCAR"
    rough_outcar.write_text("dummy", encoding="utf-8")

    fine_dir = folder / "fine"
    fine_dir.mkdir()
    fine_outcar = fine_dir / "OUTCAR"
    fine_outcar.write_text("dummy", encoding="utf-8")

    final_dir = fine_dir / "final"
    final_dir.mkdir()
    final_outcar = final_dir / "OUTCAR"
    final_outcar.write_text("dummy", encoding="utf-8")

    with patch("ion_CSP.vasp_processing.read_vasp_out") as mock_read:
        # Return None for final_atoms by making read_vasp_out raise an exception
        from ase import Atoms
        from ase.calculators.singlepoint import SinglePointCalculator
        mock_atoms = Atoms("H2", positions=[[0, 0, 0], [1, 0, 0]], cell=[10, 10, 10], pbc=True)
        mock_atoms.calc = SinglePointCalculator(mock_atoms, energy=-10.0)

        # First two calls return atoms, third call (for final) raises exception
        mock_read.side_effect = [mock_atoms, mock_atoms, Exception("Parse error")]

        with patch("ion_CSP.vasp_processing.identify_molecules") as mock_identify:
            mock_identify.return_value = ({frozenset([("H", 2)]): 1}, True, [{"H": 2}])
            with caplog.at_level(logging.ERROR):
                with pytest.raises(
                    RuntimeError, match="No valid, converged VASP structures"
                ):
                    vasp_processor.read_vaspout_save_csv(
                        molecules_prior=False, relaxation=True
                    )

                # Check error was logged for final OUTCAR
                assert any(
                    "Error reading final/OUTCAR file" in record.message
                    for record in caplog.records
                )


def test_read_vaspout_save_csv_with_final_density_logging(vasp_processor: VaspProcessing, caplog):
    """Test read_vaspout_save_csv logs final density correctly"""
    folder = vasp_processor.vasp_optimized_dir / "2.876_001"
    folder.mkdir()

    mlp_contcar = vasp_processor.vasp_optimized_dir / "CONTCAR_2.876_001"
    mlp_contcar.write_text("""Test
1.0
10.0 0.0 0.0
0.0 10.0 0.0
0.0 0.0 10.0
H
2
Direct
0.0 0.0 0.0
1.0 0.0 0.0""", encoding="utf-8")

    mlp_outcar = vasp_processor.vasp_optimized_dir / "OUTCAR_2.876_001"
    mlp_outcar.write_text("TOTEN =     -10.123456 eV\n", encoding="utf-8")

    rough_outcar = folder / "OUTCAR"
    rough_outcar.write_text("dummy", encoding="utf-8")

    fine_dir = folder / "fine"
    fine_dir.mkdir()
    fine_outcar = fine_dir / "OUTCAR"
    fine_outcar.write_text("dummy", encoding="utf-8")

    final_dir = fine_dir / "final"
    final_dir.mkdir()
    final_contcar = final_dir / "CONTCAR"
    final_contcar.write_text("""Test
1.0
10.0 0.0 0.0
0.0 10.0 0.0
0.0 0.0 10.0
H
2
Direct
0.0 0.0 0.0
1.0 0.0 0.0""", encoding="utf-8")
    final_outcar = final_dir / "OUTCAR"
    final_outcar.write_text("dummy", encoding="utf-8")

    with patch("ion_CSP.vasp_processing.read_vasp_out") as mock_read:
        from ase import Atoms
        from ase.calculators.singlepoint import SinglePointCalculator
        mock_atoms = Atoms("H2", positions=[[0, 0, 0], [1, 0, 0]], cell=[10, 10, 10], pbc=True)
        mock_atoms.calc = SinglePointCalculator(mock_atoms, energy=-10.0)
        mock_read.return_value = mock_atoms
        with patch("ion_CSP.vasp_processing.identify_molecules") as mock_identify:
            mock_identify.return_value = ({frozenset([("H", 2)]): 1}, True, [{"H": 2}])
            with caplog.at_level(logging.INFO):
                vasp_processor.read_vaspout_save_csv(molecules_prior=False, relaxation=True)

                # Check final density was logged
                assert any("Final_Density" in record.message for record in caplog.records)


def test_calculate_packing_coefficient_none_and_empty(vasp_processor: VaspProcessing):
    """atoms 为 None 或空原子时返回 False（vdW 并集体积无法计算）"""
    from ase import Atoms
    # None atoms
    fine_PC, final_PC = vasp_processor._calculate_packing_coefficient(
        None, relaxation=False
    )
    assert fine_PC is False and final_PC is False
    # 空原子晶胞
    empty = Atoms(cell=[10, 10, 10], pbc=True)
    fine_PC, _ = vasp_processor._calculate_packing_coefficient(empty, relaxation=False)
    assert fine_PC is False


def test_calculate_packing_coefficient_single_atom(vasp_processor: VaspProcessing):
    """单原子在大晶胞中：PC ≈ (4/3πr³)/V_cell，且严格 <1"""
    from ase import Atoms
    # 单个 C 原子(vdW半径1.7Å)在 20³ 晶胞
    atoms = Atoms("C", positions=[[10, 10, 10]], cell=[20, 20, 20], pbc=True)
    fine_PC, final_PC = vasp_processor._calculate_packing_coefficient(
        atoms, relaxation=False
    )
    import math
    expected = (4 / 3 * math.pi * 1.7 ** 3) / 8000
    assert abs(fine_PC - round(expected, 3)) < 0.01  # 网格法近似
    assert 0 < fine_PC < 1
    assert final_PC is False


def test_calculate_packing_coefficient_overlap_not_double_counted(
    vasp_processor: VaspProcessing,
):
    """两原子重叠时按并集算，不重复计体积（union < 两球体积之和）"""
    from ase import Atoms
    import math
    # 两个 C 原子相距 0.5Å（远小于 2×1.7），球体严重重叠
    atoms = Atoms("C2", positions=[[10, 10, 10], [10.5, 10, 10]],
                  cell=[20, 20, 20], pbc=True)
    fine_PC, _ = vasp_processor._calculate_packing_coefficient(atoms, relaxation=False)
    two_spheres = 2 * (4 / 3 * math.pi * 1.7 ** 3) / 8000
    assert fine_PC < two_spheres  # 并集体积明显小于两球之和


def test_write_csv_file_existing_file(vasp_processor: VaspProcessing):
    """Test _write_csv_file when CSV already exists"""
    csv_path = vasp_processor.vasp_optimized_dir / "test.csv"
    csv_path.write_text("old content", encoding="utf-8")

    assert csv_path.exists()

    data_rows = [{
        "Number": "001",
        "MLP_Energy": -10.0,
        "Rough_Energy": -9.0,
        "Fine_Energy": -8.0,
        "MLP_Density": 2.5,
        "Rough_Density": 2.4,
        "Fine_Density": 2.3,
        "Fine_Ions_Check": "H2",
        "Fine_PC": 0.5
    }]

    vasp_processor._write_csv_file(data_rows, csv_path, molecules_prior=False, relaxation=False)

    # File should be recreated
    assert csv_path.exists()
    content = csv_path.read_text()
    assert "Number" in content
    assert "001" in content


def test_write_csv_file_with_molecules_prior_sorting(vasp_processor: VaspProcessing):
    """Test _write_csv_file with molecules_prior=True to trigger sort key"""
    csv_path = vasp_processor.vasp_optimized_dir / "test.csv"

    data_rows = [
        {
            "Number": "001",
            "MLP_Energy": -10.0,
            "Rough_Energy": -9.0,
            "Fine_Energy": -8.0,
            "MLP_Density": 2.5,
            "Rough_Density": 2.4,
            "Fine_Density": 2.3,
            "Fine_Ions_Check": "",  # No molecules
            "Fine_PC": 0.5
        },
        {
            "Number": "002",
            "MLP_Energy": -11.0,
            "Rough_Energy": -10.0,
            "Fine_Energy": -9.0,
            "MLP_Density": 2.6,
            "Rough_Density": 2.5,
            "Fine_Density": 2.4,
            "Fine_Ions_Check": "H2",  # Has molecules
            "Fine_PC": 0.6
        }
    ]

    vasp_processor._write_csv_file(data_rows, csv_path, molecules_prior=True, relaxation=False)

    # Verify file was created and sorted correctly
    assert csv_path.exists()
    content = csv_path.read_text()
    lines = content.strip().split('\n')
    # With molecules_prior=True, row with molecules should come first
    assert "002" in lines[1]  # First data row after header


def test_export_max_density_structure_csv_value_error(vasp_processor: VaspProcessing, caplog):
    """Test export_max_density_structure with ValueError in CSV parsing"""
    csv_path = vasp_processor.vasp_optimized_dir / "vasp_results.csv"
    csv_path.write_text("""Number,Fine_Density,Fine_Ions_Check,Fine_PC
001,invalid_density,True,0.5
""", encoding="utf-8")

    # Copy CSV to expected location
    target_csv = vasp_processor.base_dir / "vasp_density_energy.csv"
    target_csv.write_text(csv_path.read_text(), encoding="utf-8")

    folder = vasp_processor.vasp_optimized_dir / "2.876_001"
    folder.mkdir()
    fine_dir = folder / "fine"
    fine_dir.mkdir()
    fine_contcar = fine_dir / "CONTCAR"
    fine_contcar.write_text("""Test
1.0
10.0 0.0 0.0
0.0 10.0 0.0
0.0 0.0 10.0
H
2
Direct
0.0 0.0 0.0
1.0 0.0 0.0""", encoding="utf-8")

    with caplog.at_level(logging.INFO):
        vasp_processor.export_max_density_structure(relaxation=False)

        # Should log "No valid structure found" because invalid_density causes ValueError
        assert any("No valid structure found" in record.message for record in caplog.records)


@patch("dpdispatcher.Machine.load_from_yaml")
@patch("ion_CSP.vasp_processing.Task")
@patch("dpdispatcher.Submission.__init__", return_value=None)
@patch("dpdispatcher.Submission.run_submission")
def test_dpdisp_vasp_relaxation_tasks_ssh_context(
    mock_run, mock_sub, mock_task, mock_machine_load, vasp_processor: VaspProcessing, tmp_path: Path
):
    """Test dpdisp_vasp_relaxation_tasks with SSH context to trigger rmtree"""
    fine_dir = vasp_processor.vasp_optimized_dir / "2.876_001" / "fine"
    fine_dir.mkdir(parents=True)

    fine_contcar = fine_dir / "CONTCAR"
    fine_contcar.write_text("""Test
1.0
10.0 0.0 0.0
0.0 10.0 0.0
0.0 0.0 10.0
H
2
Direct
0.0 0.0 0.0
1.0 0.0 0.0""", encoding="utf-8")

    # Create machine and resources files
    machine_path = tmp_path / "machine.yaml"
    resources_path = tmp_path / "resources.yaml"

    machine_path.write_text("""
context_type: SSHContext
local_root: ./
remote_root: /tmp
remote_profile:
  hostname: localhost
  username: test
batch_type: Shell
""", encoding="utf-8")

    resources_path.write_text("""
number_node: 1
cpu_per_node: 4
gpu_per_node: 0
group_size: 1
""", encoding="utf-8")

    # Mock Machine to return a machine with SSHContext
    from unittest.mock import MagicMock
    mock_machine = MagicMock()
    mock_machine.serialize.return_value = {"context_type": "SSHContext"}
    mock_machine_load.return_value = mock_machine

    vasp_processor.dpdisp_vasp_relaxation_tasks(
        machine_path=str(machine_path),
        resources_path=str(resources_path),
        nodes=1
    )
    assert mock_task.call_args.kwargs["command"].endswith(
        "ION_CSP_CAPTURE_VASP_DIAGNOSTICS=0 ./sub_supple.sh"
    )

    # Verify Machine.load_from_yaml was called
    mock_machine_load.assert_called_once()


def test_calculate_packing_coefficient_with_final_volume(vasp_processor: VaspProcessing):
    """relaxation=True 时同时算 fine 与 final PC，均为 (0,1) 内的浮点，且更大晶胞 PC 更小"""
    from ase import Atoms
    fine_atoms = Atoms("C2", positions=[[0, 0, 0], [3, 0, 0]], cell=[10, 10, 10], pbc=True)
    final_atoms = Atoms("C2", positions=[[0, 0, 0], [3, 0, 0]], cell=[12, 12, 12], pbc=True)

    fine_PC, final_PC = vasp_processor._calculate_packing_coefficient(
        fine_atoms, relaxation=True, final_atoms=final_atoms
    )

    assert isinstance(fine_PC, float) and 0 < fine_PC < 1
    assert isinstance(final_PC, float) and 0 < final_PC < 1
    # 更大晶胞(体积大)→ 堆积系数更小
    assert final_PC < fine_PC


@patch("dpdispatcher.Submission.run_submission")
@patch("dpdispatcher.Submission.__init__", return_value=None)
@patch("dpdispatcher.Task.__init__", return_value=None)
def test_dpdisp_vasp_optimization_tasks_missing_outcar_and_src_copy(
    mock_task, mock_sub, mock_run, vasp_processor: VaspProcessing, tmp_path: Path, caplog
):
    """一个结构有 OUTCAR 且 pop 结果目录存在(copytree)，另一个缺 OUTCAR(跳过复制)"""
    caplog.set_level(logging.INFO)

    # 001: 有 CONTCAR + OUTCAR
    (vasp_processor.for_vasp_opt_dir / "CONTCAR_001").write_text("dummy", encoding="utf-8")
    (vasp_processor.for_vasp_opt_dir / "OUTCAR_001").write_text(
        "TOTEN = -10.123456\n", encoding="utf-8"
    )
    # 002: 只有 CONTCAR，没有对应 OUTCAR → 覆盖 line 128 False 分支
    (vasp_processor.for_vasp_opt_dir / "CONTCAR_002").write_text("dummy", encoding="utf-8")

    # 预先创建 pop0/001 结果目录，使 src 存在 → 覆盖 line 143 的 copytree
    src_result = vasp_processor.for_vasp_opt_dir / "pop0" / "001"
    src_result.mkdir(parents=True, exist_ok=True)
    (src_result / "CONTCAR").write_text("result", encoding="utf-8")

    machine_path = tmp_path / "machine.yaml"
    resources_path = tmp_path / "resources.yaml"
    machine_path.write_text("""
context_type: LocalContext
local_root: ./
remote_root: /your/remote/workplace
batch_type: Shell
""", encoding="utf-8")
    resources_path.write_text("""
number_node: 1
cpu_per_node: 8
gpu_per_node: 0
group_size: 1
""", encoding="utf-8")

    vasp_processor.dpdisp_vasp_optimization_tasks(
        machine_path=str(machine_path),
        resources_path=str(resources_path),
        nodes=1,
    )

    assert "outputs returned for validation" in caplog.text
    # 001 有 OUTCAR，CONTCAR 被复制到 optimized 目录
    assert (vasp_processor.vasp_optimized_dir / "CONTCAR_001").exists()
    # 002 缺 OUTCAR，未被复制
    assert not (vasp_processor.vasp_optimized_dir / "CONTCAR_002").exists()
    # pop0/001 结果目录被 copytree 复制
    assert (vasp_processor.vasp_optimized_dir / "001" / "CONTCAR").exists()


def test_calculate_packing_coefficient_zero_final_volume(vasp_processor: VaspProcessing):
    """final_atoms 体积为 0 时跳过 final_PC（保持 False），fine 正常"""
    from ase import Atoms
    from unittest.mock import MagicMock

    fine_atoms = Atoms("C", positions=[[5, 5, 5]], cell=[10, 10, 10], pbc=True)
    # final_atoms 体积为 0 → 返回 None → final_PC 保持 False
    final_atoms = MagicMock()
    final_atoms.get_volume.return_value = 0
    final_atoms.__len__.return_value = 1

    fine_PC, final_PC = vasp_processor._calculate_packing_coefficient(
        fine_atoms, relaxation=True, final_atoms=final_atoms
    )

    assert isinstance(fine_PC, float)
    assert final_PC is False


def test_atom_vdw_radius_fallback(vasp_processor: VaspProcessing, caplog):
    """无 vdW 半径的元素回退到 1.5 Å 并只警告一次；覆盖 NaN 与越界两种缺失"""
    caplog.set_level(logging.WARNING)
    # 已知元素返回真实半径
    assert vasp_processor._atom_vdw_radius("C") > 0
    # NaN 半径元素(Fe 在 ase.vdw_radii 中为 NaN) → 回退
    assert vasp_processor._atom_vdw_radius("Fe") == 1.5
    # 越界元素(Og, 原子序数超出 vdw_radii 长度) → 回退
    assert vasp_processor._atom_vdw_radius("Og") == 1.5
    # 重复调用同一元素不重复警告
    vasp_processor._atom_vdw_radius("Fe")
    assert caplog.text.count("Fe, using fallback") == 1


def test_log_max_densities_empty_rows(vasp_processor: VaspProcessing, caplog):
    """空数据时应记录警告并直接返回，不抛 ValueError"""
    caplog.set_level(logging.WARNING)
    vasp_processor._log_max_densities([], relaxation=False)
    assert "No structure data available" in caplog.text


def test_log_max_densities_all_none(vasp_processor: VaspProcessing, caplog):
    """所有密度均为 None（读取失败）时不应抛 TypeError，最大值记为 None"""
    caplog.set_level(logging.INFO)
    data_rows = [
        {"Number": "001", "MLP_Density": None, "Fine_Density": None, "Final_Density": None},
        {"Number": "002", "MLP_Density": None, "Fine_Density": None, "Final_Density": None},
    ]
    # 不应抛异常
    vasp_processor._log_max_densities(data_rows, relaxation=True)
    assert "Maximum MLP Density: None" in caplog.text


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--cov=ion_CSP.vasp_processing"])
