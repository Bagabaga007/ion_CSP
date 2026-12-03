"""VASP calculation processing and management module.

This module provides functionality for processing VASP calculations, including
input file preparation, job submission, output parsing, and result analysis.
"""

import os
import csv
import json
import shutil
import logging
import stat
import numpy as np
from pathlib import Path
import importlib.resources
from ase.atoms import Atoms
from ase.io import ParseError
from ase.data import vdw_radii, atomic_numbers
from datetime import datetime
from typing import Optional, Tuple
from ion_CSP.log_and_time import dpdisp_logging, machine_resources_prep
from ion_CSP.slurm_submit_guard import install_guarded_slurm_submit
from dpdispatcher import Task, Submission
from ase.io.vasp import read_vasp, read_vasp_out
from ion_CSP.identify_molecules import identify_molecules, molecules_information


_VASP_FATAL_MARKERS = (
    "zbrent: fatal error",
    "i refuse to continue with this sick job",
    "very bad news",
    "segmentation fault",
)
_VASP_NORMAL_END_MARKER = "general timing and accounting informations for this job"
_VASP_IONIC_CONVERGENCE_MARKER = (
    "reached required accuracy - stopping structural energy minimisation"
)
_VASP_STAGE_STATUS_MAX_BYTES = 16 * 1024


def _read_vasp_stage_status(status_path: Path):
    """Read a small, regular, non-symlink stage marker.

    Returns ``(fields, error)``. A missing marker has neither fields nor an
    error; malformed or unsafe markers return an error and are never trusted.
    """
    nofollow = getattr(os, "O_NOFOLLOW", None)
    if nofollow is None:
        return None, "O_NOFOLLOW is unavailable"

    flags = os.O_RDONLY | nofollow
    flags |= getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NONBLOCK", 0)
    descriptor = None
    try:
        descriptor = os.open(status_path, flags)
        status_stat = os.fstat(descriptor)
        if not stat.S_ISREG(status_stat.st_mode):
            return None, "VASP stage status is not a regular file"
        if status_stat.st_size > _VASP_STAGE_STATUS_MAX_BYTES:
            return None, "VASP stage status exceeds the size limit"
        with os.fdopen(descriptor, "rb") as status_file:
            descriptor = None
            status_bytes = status_file.read(_VASP_STAGE_STATUS_MAX_BYTES + 1)
    except FileNotFoundError:
        return None, None
    except OSError as exc:
        return None, f"cannot safely read VASP stage status: {exc}"
    finally:
        if descriptor is not None:
            try:
                os.close(descriptor)
            except OSError:
                pass

    if len(status_bytes) > _VASP_STAGE_STATUS_MAX_BYTES:
        return None, "VASP stage status exceeds the size limit"
    status_text = status_bytes.decode("utf-8", errors="replace")
    fields = {
        key.strip(): value.strip()
        for line in status_text.splitlines()
        if "=" in line
        for key, value in (line.split("=", 1),)
    }
    return fields, None


def _require_local_diagnostic_dispatch(machine) -> None:
    """Fail before dispatch if the opt-in rank wrapper would run remotely."""
    if os.environ.get("ION_CSP_CAPTURE_VASP_DIAGNOSTICS") != "1":
        return
    try:
        description = machine.serialize()
    except (AttributeError, TypeError, ValueError):
        raise ValueError("VASP diagnostics require LocalContext + Shell") from None
    if (
        type(description) is not dict
        or description.get("context_type") != "LocalContext"
        or not isinstance(description.get("batch_type"), str)
        or description["batch_type"].lower() != "shell"
    ):
        raise ValueError("VASP diagnostics require LocalContext + Shell")


class VaspProcessing:

    def __init__(self, work_dir: Path):
        """
        This directory is used to store all the files related to VASP optimizations.

        :params
            work_dir: The working directory where VASP optimization files will be stored.
        """
        self.base_dir = work_dir.resolve()
        self.for_vasp_opt_dir = self.base_dir / "3_for_vasp_opt"
        self.vasp_optimized_dir = self.base_dir / "4_vasp_optimized"
        self.for_vasp_opt_dir.mkdir(parents=True, exist_ok=True)
        self.vasp_optimized_dir.mkdir(parents=True, exist_ok=True)
        self.param_dir = importlib.resources.files("ion_CSP.param")
        self._vdw_warned_elements = set()  # track warned elements for fallback radii
        self._vasp_validation_cache = {}

    def _potcar_files_for_structures(self, structure_files):
        """Return packaged POTCAR files and fail early for unsupported elements."""
        available = {
            path.name.removeprefix("POTCAR_"): path.name
            for path in self.param_dir.iterdir()
            if path.name.startswith("POTCAR_") and path.is_file()
        }
        required = set()
        for structure_file in structure_files:
            try:
                atoms = read_vasp(structure_file)
            except Exception as exc:
                logging.warning(
                    "Could not preflight elements in %s: %s",
                    structure_file,
                    exc,
                )
                continue
            required.update(atoms.get_chemical_symbols())

        missing = sorted(required - available.keys())
        if missing:
            expected = ", ".join(f"POTCAR_{symbol}" for symbol in missing)
            raise FileNotFoundError(
                "Missing VASP potential files for elements "
                f"{', '.join(missing)}. Add {expected} to {self.param_dir}."
            )
        return [available[symbol] for symbol in sorted(required)]

    def _write_final_relaxation_summary(self, status, eligible_folders, skipped_folders):
        """Persist an explicit, atomic audit record for Final input selection."""
        summary_path = self.base_dir / "final_relaxation_summary.json"
        payload = {
            "updated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "status": status,
            "eligible_count": len(eligible_folders),
            "eligible_structures": [folder.name for folder in eligible_folders],
            "skipped_count": len(skipped_folders),
            "skipped_structures": list(skipped_folders),
        }
        tmp_path = summary_path.with_suffix(".tmp")
        tmp_path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        tmp_path.replace(summary_path)


    @staticmethod
    def _stage_name_for_outcar(outcar_path: Path) -> str:
        """Derive the VASP stage from the returned directory layout."""
        parent = outcar_path.parent
        if parent.name == "final" and parent.parent.name == "fine":
            return "final"
        if parent.name == "fine":
            return "fine"
        return "rough"


    def dpdisp_vasp_optimization_tasks(
        self,
        machine_path: str,
        resources_path: str,
        nodes: int = 1,
    ):
        """
        Based on the dpdispatcher module, prepare and submit files for optimization on remote server or local machine.
        :params
            machine: The machine configuration file, which can be in JSON or YAML format.
            resources: The resources configuration file, which can be in JSON or YAML format.
            nodes: The number of nodes to distribute the optimization tasks across.
        """
        # 读取machine.json和resources.json的参数
        machine, resources, parent = machine_resources_prep(
            machine_path=machine_path, resources_path=resources_path
        )
        _require_local_diagnostic_dispatch(machine)
        diagnostic_flag = "1" if os.environ.get("ION_CSP_CAPTURE_VASP_DIAGNOSTICS") == "1" else "0"

        # 获取文件夹中所有以prefix_name开头的文件，在此实例中为CONTCAR_
        mlp_contcar_files = sorted(
            (
                f for f in self.for_vasp_opt_dir.iterdir()
                if f.is_file() and f.name.startswith("CONTCAR_")
            ),
            key=lambda f: f.name,
        )
        if not mlp_contcar_files:
            raise FileNotFoundError(
                f"No CONTCAR_ files found in {self.for_vasp_opt_dir}"
            )
        if nodes < 1:
            raise ValueError("nodes must be at least 1")
        potcar_files = self._potcar_files_for_structures(mlp_contcar_files)
        # A screened combo can contain fewer structures than configured nodes.
        # Never submit an empty pop task: sub_ori.sh requires a CONTCAR_* input.
        active_nodes = min(nodes, len(mlp_contcar_files))
        node_jobs = [[] for _ in range(active_nodes)]
        for index, file in enumerate(mlp_contcar_files):
            node_index = index % active_nodes
            node_jobs[node_index].append(index)
        task_list = []
        for pop in range(active_nodes):
            forward_files = [
                "INCAR_1",
                "INCAR_2",
                "sub_ori.sh",
                *potcar_files,
            ]
            backward_files = ["log", "err"]
            # 将所有参数文件各复制一份到每个 task_dir 目录下
            task_dir = self.for_vasp_opt_dir / f"{parent}pop{pop}"
            task_dir.mkdir(parents=True, exist_ok=True)
            for file in forward_files:
                src = self.param_dir / file
                dst = task_dir / file
                shutil.copyfile(str(src), str(dst))
            for job_i in node_jobs[pop]:
                # 将分配好的POSCAR文件添加到对应的上传文件中
                contcar = mlp_contcar_files[job_i]
                forward_files.append(contcar.name)
                vasp_dir_name = contcar.name.split("CONTCAR_")[1]
                # 每个POSCAR文件在优化后都取回对应的CONTCAR和OUTCAR输出文件
                # Download the candidate directory as one tree. dpdispatcher's
                # LocalContext does not create parents for nested glob matches;
                # requesting fine/* first fails when popN/<candidate>/fine is
                # absent locally, even after VASP completed successfully.
                backward_files.append(vasp_dir_name)
                dst = task_dir / contcar.name
                shutil.copyfile(str(contcar), str(dst))

            remote_task_dir = f"{parent}pop{pop}"
            # Override resource envs/source_list and remote shell defaults with
            # the context-validated decision made by this submitter.
            command = (
                "chmod +x sub_ori.sh && "
                f"ION_CSP_CAPTURE_VASP_DIAGNOSTICS={diagnostic_flag} ./sub_ori.sh"
            )
            task = Task(
                command=command,
                task_work_path=remote_task_dir,
                forward_files=forward_files,
                backward_files=backward_files,
            )
            task_list.append(task)

        # The stage shell already has an explicit attempt cap. Prevent
        # dpdispatcher from silently resubmitting the same costly VASP job.
        machine.retry_count = 0
        install_guarded_slurm_submit(machine)
        submission = Submission(
            work_base=str(self.for_vasp_opt_dir),
            machine=machine,
            resources=resources,
            task_list=task_list,
        )
        with dpdisp_logging(self.base_dir / "dpdispatcher.log"):
            submission.run_submission()

        # 创建用于存放优化后文件的 4_vasp_optimized 目录
        self.vasp_optimized_dir.mkdir(exist_ok=True)
        for contcar in mlp_contcar_files:
            vasp_dir_name = contcar.name.split("CONTCAR_")[1]
            outcar = self.for_vasp_opt_dir / f"OUTCAR_{vasp_dir_name}"
            if outcar.exists():
                shutil.copyfile(
                    str(contcar), str(self.vasp_optimized_dir / contcar.name)
                )
                shutil.copyfile(str(outcar), str(self.vasp_optimized_dir / outcar.name))

        for pop in range(active_nodes):
            # 从传回的 pop 文件夹中将结果文件取到 4_vasp_optimized 目录
            task_dir = self.for_vasp_opt_dir / f"{parent}pop{pop}"
            for job_i in node_jobs[pop]:
                contcar = mlp_contcar_files[job_i]
                vasp_dir_name = contcar.name.split("CONTCAR_")[1]
                src = task_dir / vasp_dir_name
                dst = self.vasp_optimized_dir / vasp_dir_name
                if src.exists():
                    shutil.copytree(str(src), str(dst), dirs_exist_ok=True)
            # 在成功完成 VASP 分步优化后，删除 3_for_vasp_opt/{parent}/pop{n} 文件夹以节省空间
            shutil.rmtree(task_dir, ignore_errors=True)
        if machine.serialize()["context_type"] == "SSHContext":
            # 如果调用远程服务器，则删除data级目录
            shutil.rmtree(self.for_vasp_opt_dir / "data", ignore_errors=True)
        logging.info("Batch VASP execution finished; outputs returned for validation.")


    def dpdisp_vasp_relaxation_tasks(
        self,
        machine_path: str,
        resources_path: str,
        nodes: int = 1,
    ):
        """
        Based on the dpdispatcher module, prepare and submit files for VASP relaxation on remote server or local machine.
        :params
            machine: The machine configuration file, which can be in JSON or YAML format.
            resources: The resources configuration file, which can be in JSON or YAML format.
            nodes: The number of nodes to distribute the optimization tasks across.
        """
        # Only non-empty Fine outputs can enter Final relaxation. Missing or
        # empty outputs are scientific non-candidates, not a combo-wide fatal
        # error. Dispatcher/infrastructure failures below still propagate.
        all_vasp_optimized_folders = sorted(
            (
                folder
                for folder in self.vasp_optimized_dir.iterdir()
                if folder.is_dir() and folder.name != "data"
            ),
            key=lambda folder: folder.name,
        )
        vasp_optimized_folders = []
        skipped_folders = []
        for folder in all_vasp_optimized_folders:
            fine_contcar_path = folder / "fine" / "CONTCAR"
            if fine_contcar_path.is_file() and fine_contcar_path.stat().st_size > 0:
                vasp_optimized_folders.append(folder)
            else:
                skipped_folders.append(folder.name)
                logging.warning(
                    "Skipping final relaxation for %s: fine/CONTCAR is missing "
                    "or empty; this structure has no Final candidate.",
                    folder.name,
                )

        if not vasp_optimized_folders:
            self._write_final_relaxation_summary(
                "NO_FINE_INPUTS", vasp_optimized_folders, skipped_folders
            )
            logging.warning(
                "No usable fine/CONTCAR inputs were found in %s; skipping Final "
                "relaxation because this combo has no Final candidates.",
                self.vasp_optimized_dir,
            )
            return 0

        self._write_final_relaxation_summary(
            "PREPARED", vasp_optimized_folders, skipped_folders
        )
        machine, resources, parent = machine_resources_prep(
            machine_path=machine_path, resources_path=resources_path
        )
        _require_local_diagnostic_dispatch(machine)
        diagnostic_flag = "1" if os.environ.get("ION_CSP_CAPTURE_VASP_DIAGNOSTICS") == "1" else "0"
        fine_contcars = [folder / "fine" / "CONTCAR" for folder in vasp_optimized_folders]
        potcar_files = self._potcar_files_for_structures(fine_contcars)
        # 创建一个嵌套列表来存储每个节点的任务并将文件平均依次分配给每个节点
        # 例如：对于10个结构文件任务分发给4个节点的情况，则4个节点领到的任务分别[0, 4, 8], [1, 5, 9], [2, 6], [3, 7]
        active_nodes = min(nodes, len(vasp_optimized_folders))
        node_jobs = [[] for _ in range(active_nodes)]
        for index, _file in enumerate(vasp_optimized_folders):
            node_index = index % active_nodes
            node_jobs[node_index].append(index)
        task_list = []
        for pop in range(active_nodes):
            forward_files = [
                "INCAR_3",
                "sub_supple.sh",
                *potcar_files,
            ]
            backward_files = ["log", "err"]
            # 将所有参数文件各复制一份到每个 task_dir 目录下
            task_dir = self.vasp_optimized_dir / f"{parent}pop{pop}"
            task_dir.mkdir(parents=True, exist_ok=True)
            for file in forward_files:
                src = self.param_dir / file
                dst = task_dir / file
                shutil.copyfile(str(src), str(dst))
            for job_i in node_jobs[pop]:
                # 将分配好的POSCAR文件添加到对应的上传文件中
                vasp_dir_name = vasp_optimized_folders[job_i].name
                fine_optimized_file = f"{vasp_dir_name}/fine/CONTCAR"
                fine_contcar_path = self.vasp_optimized_dir / fine_optimized_file
                dst = task_dir / fine_optimized_file
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(str(fine_contcar_path), str(dst))
                forward_files.append(fine_optimized_file)
                # 每个POSCAR文件在优化后都取回对应的CONTCAR和OUTCAR输出文件
                # The local task has a staged fine/CONTCAR. Downloading the
                # complete candidate tree replaces it with the authoritative
                # remote rough/fine/final results without nested-glob parents.
                backward_files.append(vasp_dir_name)

            remote_task_dir = f"{parent}pop{pop}"
            command = (
                "chmod +x sub_supple.sh && "
                f"ION_CSP_CAPTURE_VASP_DIAGNOSTICS={diagnostic_flag} ./sub_supple.sh"
            )
            task = Task(
                command=command,
                task_work_path=remote_task_dir,
                forward_files=forward_files,
                backward_files=backward_files,
            )
            task_list.append(task)

        machine.retry_count = 0
        install_guarded_slurm_submit(machine)
        submission = Submission(
            work_base=str(self.vasp_optimized_dir),
            machine=machine,
            resources=resources,
            task_list=task_list,
        )
        with dpdisp_logging(self.base_dir / "dpdispatcher.log"):
            submission.run_submission()

        for pop in range(active_nodes):
            # 从传回的 pop 文件夹中将结果文件取到 4_vasp_optimized 目录
            task_dir = self.vasp_optimized_dir / f"{parent}pop{pop}"
            for job_i in node_jobs[pop]:
                vasp_dir_name = vasp_optimized_folders[job_i].name
                final_dir = task_dir / vasp_dir_name / "fine" / "final"
                dst_dir = self.vasp_optimized_dir / vasp_dir_name / "fine" / "final"
                if final_dir.exists():
                    dst_dir.mkdir(parents=True, exist_ok=True)
                    shutil.copytree(str(final_dir), str(dst_dir), dirs_exist_ok=True)
                else:
                    logging.error(
                        f"No final optimization results found for {vasp_dir_name} in {task_dir}"
                    )
            # 在成功完成 VASP 分步优化后，删除 4_vasp_optimized /{parent}/pop{n} 文件夹以节省空间
            shutil.rmtree(task_dir, ignore_errors=True)
        if machine.serialize()["context_type"] == "SSHContext":
            # 如果调用远程服务器，则删除data级目录
            shutil.rmtree(self.vasp_optimized_dir / parent)
        self._write_final_relaxation_summary(
            "SUBMISSION_COMPLETED", vasp_optimized_folders, skipped_folders
        )
        logging.info("Batch VASP execution finished; outputs returned for validation.")
        return len(vasp_optimized_folders)


    def _read_mlp_properties(self, contcar_path: Path, outcar_path: Path):
        """
        Read a single MLP CONTCAR and OUTCAR file and extract density and energy information.
        :params
            contcar_path: The path to the MLP CONTCAR file.
            outcar_path: The path to the MLP OUTCAR file.
        :return: density, energy
        1. density: The calculated density of the structure in g/cm³, rounded to three decimal places. If reading fails, returns None.
        2. energy: The total energy of the structure in eV, rounded to one decimal place. If reading fails, returns None.
        """
        density = None
        energy = None
        try:
            atoms = read_vasp(contcar_path)
            volume = atoms.get_volume()  # 体积单位为立方埃（Å³）
            masses = sum(atoms.get_masses())  # 质量单位为原子质量单位(amu)
            # 1.66054这一转换因子用于将原子质量单位转换为克，以便在宏观尺度上计算密度g/cm³
            density = round(1.66054 * masses / volume, 3)
        except (ParseError, FileNotFoundError) as e:
            logging.error(f"Error reading CONTCAR file {contcar_path}: {e}")
            density = None
        except Exception as e:
            logging.error(f"Unexpected error reading CONTCAR file {contcar_path}: {e}")
            density = None
        try:
            # 由于机器学习势优化的 OUTCAR 文件并非常规格式，因此需要逐行读取
            with outcar_path.open("r") as f:
                for line in f:
                    if "TOTEN" in line:
                        values = line.split()
                        energy = round(float(values[-2]), 1)
        except (ParseError, FileNotFoundError) as e:
            logging.error(f"Error reading OUTCAR file {outcar_path}: {e}")
            energy = None
        except Exception as e:
            logging.error(f"Unexpected error reading OUTCAR file {outcar_path}: {e}")
            energy = None
        return density, energy


    def _validate_vasp_outcar(
        self, outcar_path: Path
    ) -> Tuple[bool, Optional[str]]:
        """Reject fatal or truncated output while allowing metastable runs.

        Ionic and pressure convergence are intentionally advisory by default:
        energetic-material candidates may be useful metastable structures before
        reaching a zero-force/zero-pressure minimum. Set
        ``ION_CSP_REQUIRE_IONIC_CONVERGENCE=1`` to restore the strict ionic gate
        for diagnostic runs. Topology is checked separately from the parsed
        final structure.
        """
        outcar_error = None
        try:
            stat_result = outcar_path.stat()
        except OSError as exc:
            stat_result = None
            outcar_error = exc

        status_path = outcar_path.parent / "ION_CSP_STAGE_STATUS"
        try:
            status_stat = status_path.lstat()
            status_signature = (
                status_stat.st_dev,
                status_stat.st_ino,
                status_stat.st_mode,
                status_stat.st_size,
                status_stat.st_mtime_ns,
            )
        except FileNotFoundError:
            status_signature = None
        except OSError as exc:
            status_signature = ("stat_error", exc.errno)

        require_ionic_convergence = (
            os.environ.get("ION_CSP_REQUIRE_IONIC_CONVERGENCE", "0")
            .strip()
            .lower()
            in {"1", "true", "yes"}
        )
        cache_key = (
            str(outcar_path.resolve()),
            stat_result.st_size if stat_result is not None else None,
            stat_result.st_mtime_ns if stat_result is not None else None,
            status_signature,
            require_ionic_convergence,
        )
        cached = self._vasp_validation_cache.get(cache_key)
        if cached is not None:
            return cached

        # A skipped downstream stage intentionally has no OUTCAR. Surface its
        # recorded upstream failure instead of replacing it with a less useful
        # file-not-found message.
        status_fields = {}
        read_status_fields, status_error = _read_vasp_stage_status(status_path)
        if status_error:
            result = (False, status_error)
            self._vasp_validation_cache[cache_key] = result
            return result
        if status_signature is not None and read_status_fields is None:
            result = (False, "VASP stage status disappeared while being read")
            self._vasp_validation_cache[cache_key] = result
            return result
        if read_status_fields is not None:
            status_fields = read_status_fields
            recorded_stage = status_fields.get("stage", "").strip().lower()
            expected_stage = self._stage_name_for_outcar(outcar_path)
            if recorded_stage != expected_stage:
                result = (
                    False,
                    "VASP stage status stage does not match its output directory",
                )
                self._vasp_validation_cache[cache_key] = result
                return result
            stage_status = status_fields.get("status", "").strip().upper()
            if stage_status and stage_status != "SUCCESS":
                result = (
                    False,
                    f"VASP stage status is {stage_status}: "
                    f"{status_fields.get('reason', 'no reason recorded')}",
                )
                self._vasp_validation_cache[cache_key] = result
                return result

        stage_name = (
            self._stage_name_for_outcar(outcar_path)
            if status_fields
            else ""
        )
        intermediate_stage = stage_name in {"rough", "fine"}
        if intermediate_stage:
            # Rough/fine are preconditioning only. If a usable last frame was
            # written, defer fatal-marker and normal-termination acceptance to
            # the final ISIF=3 stage.
            if outcar_error is not None:
                result = (False, f"cannot read OUTCAR: {outcar_error}")
            elif stat_result is None or stat_result.st_size == 0:
                result = (False, "OUTCAR is missing or empty")
            else:
                result = (True, None)
            self._vasp_validation_cache[cache_key] = result
            return result

        if outcar_error is not None:
            result = (False, f"cannot read OUTCAR: {outcar_error}")
            self._vasp_validation_cache[cache_key] = result
            return result

        try:
            output = outcar_path.read_text(
                encoding="utf-8", errors="replace"
            ).lower()
        except OSError as exc:
            result = (False, f"cannot read OUTCAR: {exc}")
            self._vasp_validation_cache[cache_key] = result
            return result

        for marker in _VASP_FATAL_MARKERS:
            if marker in output:
                result = (False, f"fatal VASP marker: {marker}")
                self._vasp_validation_cache[cache_key] = result
                return result

        # Abbreviated OUTCAR fragments are used by callers and tests. Real VASP
        # output begins with a version/execution banner; require normal
        # termination so a readable final frame cannot mask an aborted run.
        looks_like_real_vasp = (
            output.lstrip().startswith("vasp.") or "\n executed on" in output
        )
        if not looks_like_real_vasp:
            result = (True, None)
        elif _VASP_NORMAL_END_MARKER not in output:
            result = (
                False,
                "OUTCAR is incomplete or VASP did not terminate normally",
            )
        elif require_ionic_convergence and _VASP_IONIC_CONVERGENCE_MARKER not in output:
            result = (
                False,
                "ionic relaxation did not reach the configured convergence criterion",
            )
        else:
            # A complete, normally terminated run is useful for metastable
            # candidate ranking even when EDIFFG was not reached. Pressure and
            # ionic convergence remain available in OUTCAR diagnostics.
            result = (True, None)

        self._vasp_validation_cache[cache_key] = result
        return result

    def _read_vasp_outcar(self, outcar_path: Path) -> Tuple[Optional[Atoms], Optional[float], Optional[float]]:
        """
        Read a single VASP OUTCAR file and extract density and energy information.
        :params
            outcar_path: The path to the VASP OUTCAR file.
        :return: atoms, density, energy
        1. atoms: The ASE Atoms object read from the OUTCAR file. If reading fails, returns None.
        2. density: The calculated density of the structure in g/cm³, rounded to three decimal places. If reading fails, returns -inf.
        3. energy: The total energy of the structure in eV, rounded to one decimal place. If reading fails, returns None.
        """
        density = float("-inf")
        energy = float("inf")
        valid, reason = self._validate_vasp_outcar(outcar_path)
        if not valid:
            logging.error("Invalid VASP output %s: %s", outcar_path, reason)
            return None, density, energy
        try:
            atoms = read_vasp_out(str(outcar_path))
            volume = atoms.get_volume()  # 体积单位为立方埃（Å³）
            masses = sum(atoms.get_masses())  # 质量单位为原子质量单位(amu)
            # 1.66054这一转换因子用于将原子质量单位转换为克，以便在宏观尺度上计算密度g/cm³
            density = round(1.66054 * masses / volume, 3)
            energy = round(atoms.get_total_energy(), 1)
            return atoms, density, energy
        except (ParseError, FileNotFoundError):
            return None, float("-inf"), float("inf")
        except Exception as e:
            logging.error(f"Unexpected error reading OUTCAR file {outcar_path}: {e}\n")
            return None, float("-inf"), float("inf")



    def _read_structure_properties(self, folder: Path, relaxation: bool):
        """
        Read properties from a single structure folder.

        Args:
            folder: Path to the structure folder
            relaxation: Whether to read final relaxation results

        Returns:
            dict: Dictionary containing all properties for this structure
        """
        number = folder.name.split("_")[-1]
        logging.info(f"CONTCAR_{folder.name}")

        # Read MLP properties
        mlp_contcar = self.vasp_optimized_dir / f"CONTCAR_{folder.name}"
        mlp_outcar = self.vasp_optimized_dir / f"OUTCAR_{folder.name}"
        mlp_density, mlp_energy = self._read_mlp_properties(mlp_contcar, mlp_outcar)
        logging.info(f"  MLP_Density: {mlp_density}, MLP_Energy: {mlp_energy}")

        # Read Rough optimization
        rough_outcar = folder / "OUTCAR"
        rough_output_valid, rough_failure_reason = self._validate_vasp_outcar(
            rough_outcar
        )
        rough_atoms, rough_density, rough_energy = self._read_vasp_outcar(rough_outcar)
        if rough_atoms is None:
            logging.error(f"Error reading OUTCAR file {rough_outcar}\n")
        else:
            logging.info(f"  Rough_Density: {rough_density}, Rough_Energy: {rough_energy}")

        # Read Fine optimization
        fine_outcar = folder / "fine/OUTCAR"
        fine_output_valid, fine_failure_reason = self._validate_vasp_outcar(
            fine_outcar
        )
        fine_atoms, fine_density, fine_energy = self._read_vasp_outcar(fine_outcar)
        fine_ions_check = False

        if fine_atoms is None:
            logging.error(f"Error reading fine/OUTCAR file {fine_outcar}\n")
        else:
            if not relaxation:
                molecules, fine_ions_check, initial_info = identify_molecules(
                    fine_atoms, base_dir=self.base_dir
                )
                if not initial_info:
                    raise KeyError("No available initial molecules")
                logging.info(
                    f"  Fine_Density: {fine_density}, Fine_Energy: {fine_energy}, Ions_Check: {fine_ions_check}"
                )
                molecules_information(molecules, fine_ions_check, initial_info)
            else:
                logging.info(f"  Fine_Density: {fine_density}, Fine_Energy: {fine_energy}")

        # Read Final relaxation (if applicable)
        final_density, final_energy = float("-inf"), float("inf")
        final_ions_check = False
        final_atoms = None
        final_output_valid = False
        final_failure_reason = "final relaxation was not requested"

        # A converged final restart can recover from an invalid fine stage, so
        # assess it independently whenever relaxation was requested.
        if relaxation:
            final_outcar = folder / "fine/final/OUTCAR"
            final_output_valid, final_failure_reason = self._validate_vasp_outcar(
                final_outcar
            )
            final_atoms, final_density, final_energy = self._read_vasp_outcar(final_outcar)
            if final_atoms is None:
                logging.error(f"Error reading final/OUTCAR file {final_outcar}\n")
            else:
                molecules, final_ions_check, initial_info = identify_molecules(
                    final_atoms, base_dir=self.base_dir
                )
                if not initial_info:
                    raise KeyError("No available initial molecules")
                logging.info(
                    f"  Final_Density: {final_density}, Final_Energy: {final_energy}, Ions_Check: {final_ions_check}"
                )
                molecules_information(molecules, final_ions_check, initial_info)

        return {
            "number": number,
            "mlp_density": mlp_density,
            "mlp_energy": mlp_energy,
            "rough_density": rough_density,
            "rough_energy": rough_energy,
            "rough_output_valid": rough_output_valid,
            "rough_failure_reason": rough_failure_reason,
            "fine_density": fine_density,
            "fine_energy": fine_energy,
            "fine_output_valid": fine_output_valid,
            "fine_failure_reason": fine_failure_reason,
            "fine_ions_check": fine_ions_check,
            "fine_atoms": fine_atoms,
            "final_density": final_density,
            "final_energy": final_energy,
            "final_output_valid": final_output_valid,
            "final_failure_reason": final_failure_reason,
            "final_ions_check": final_ions_check,
            "final_atoms": final_atoms,
        }


    def _earliest_stage_failure(self, folder: Path, target_stage: str):
        """Return the earliest recorded failure up to the requested stage.

        A downstream OUTCAR can be absent because an earlier stage failed and
        the launcher never ran the downstream stage. Read only the compact
        ``ION_CSP_STAGE_STATUS`` records, in execution order, so the failure
        report can preserve that root cause without interpreting VASP output.
        """
        stage_dirs = (
            ("rough", folder),
            ("fine", folder / "fine"),
            ("final", folder / "fine" / "final"),
        )
        allowed_stages = {"rough": 0, "fine": 1, "final": 2}
        target_index = allowed_stages[target_stage]

        for index, (path_stage, stage_dir) in enumerate(stage_dirs):
            if index > target_index:
                break
            status_path = stage_dir / "ION_CSP_STAGE_STATUS"
            fields, status_error = _read_vasp_stage_status(status_path)
            if status_error or fields is None:
                continue
            # The directory layout is authoritative. A copied or malformed
            # marker must not claim to describe a different execution stage.
            if fields.get("stage", "").lower() != path_stage:
                continue
            status = fields.get("status", "").upper()
            if not status or status == "SUCCESS":
                continue

            reason = fields.get("reason", "") or f"status_{status.lower()}"
            # Some launchers record a downstream skip as e.g.
            # ``fine_stage_not_successful``. If the upstream status record was
            # not returned, retain the explicitly named stage as the root.
            named_upstream = next(
                (
                    stage
                    for stage, _ in stage_dirs[:index]
                    if reason == f"{stage}_stage_not_successful"
                ),
                None,
            )
            root_stage = named_upstream or path_stage
            return {
                "earliest_failed_stage": root_stage,
                "root_reason": reason,
                "exit_code": fields.get("exit_code", "") if not named_upstream else "",
                "signal": fields.get("signal", "") if not named_upstream else "",
            }

        return None


    def _atom_vdw_radius(self, symbol: str) -> float:
        """
        Helper: 获取元素的 van der Waals 半径(Å)，无数据时用 1.5 fallback 并记录警告。
        """
        try:
            r = vdw_radii[atomic_numbers[symbol]]
            if np.isnan(r):
                raise KeyError
            return r
        except (KeyError, IndexError):
            if symbol not in self._vdw_warned_elements:
                logging.warning(f"No vdW radius for {symbol}, using fallback 1.5 Å")
                self._vdw_warned_elements.add(symbol)
            return 1.5


    def _calculate_packing_coefficient(self, atoms, relaxation: bool, final_atoms=None):
        """
        计算 Kitaigorodskii 堆积系数：vdW 球体并集体积 / 晶胞体积。
        用网格法直接从晶胞原子算，不再依赖 config 的 species/ion_numbers —— 解决了
        分子/分母离子数不匹配和 Multiwfn 0.001 面体积过大两问题。

        Args:
            atoms: Fine 优化的 Atoms 对象
            relaxation: 是否有 final relaxation
            final_atoms: Final relaxation 的 Atoms 对象（可选）

        Returns:
            tuple: (fine_PC, final_PC)，无效时返回 (False, False)
        """
        def _vdw_union_volume(a):
            if a is None or len(a) == 0:
                return None
            cell_vol = a.get_volume()
            if cell_vol <= 0:
                return None
            # 网格分辨率 0.15 Å (相对误差 ~1%, 约 30万格点)
            cell = a.get_cell()
            spacing = 0.15
            n_grid = np.ceil(cell.lengths() / spacing).astype(int)
            # 生成分数坐标网格
            frac = np.mgrid[0:n_grid[0], 0:n_grid[1], 0:n_grid[2]].astype(float)
            for i in range(3):
                frac[i] /= n_grid[i]
            frac = frac.reshape(3, -1).T  # (N_pts, 3)
            # 转笛卡尔坐标
            cart = frac @ cell
            # 对每原子判断格点是否在 vdW 球内(最小镜像约定)
            inside = np.zeros(len(cart), dtype=bool)
            for sym, pos in zip(a.get_chemical_symbols(), a.get_positions()):
                r_vdw = self._atom_vdw_radius(sym)
                delta = cart - pos
                # 最小镜像（假设正交晶胞近似）
                frac_delta = delta @ np.linalg.inv(cell)
                frac_delta -= np.round(frac_delta)
                delta_mic = frac_delta @ cell
                dist_sq = (delta_mic ** 2).sum(axis=1)
                inside |= (dist_sq <= r_vdw ** 2)
            vol_vdw = inside.sum() / len(inside) * cell_vol
            return vol_vdw

        fine_vol = _vdw_union_volume(atoms)
        fine_PC = round(fine_vol / atoms.get_volume(), 3) if fine_vol else False
        final_PC = False
        if relaxation and final_atoms is not None:
            final_vol = _vdw_union_volume(final_atoms)
            final_PC = round(final_vol / final_atoms.get_volume(), 3) if final_vol else False
        return fine_PC, final_PC


    def _write_csv_file(self, data_rows, csv_path: Path, molecules_prior: bool, relaxation: bool):
        """
        Write data rows to CSV file with proper sorting.

        Args:
            data_rows: List of data dictionaries
            csv_path: Path to output CSV file
            molecules_prior: Whether to prioritize molecular structures in sorting
            relaxation: Whether final relaxation was performed
        """
        if csv_path.exists():
            csv_path.unlink()

        with csv_path.open("w", newline="", encoding="utf-8") as csv_file:
            header = (
                [
                    "Number",
                    "MLP_Energy",
                    "Rough_Energy",
                    "Fine_Energy",
                    "MLP_Density",
                    "Rough_Density",
                    "Fine_Density",
                    "Fine_Ions_Check",
                    "Fine_PC",
                ]
                if not relaxation
                else [
                    "Number",
                    "MLP_Energy",
                    "Rough_Energy",
                    "Fine_Energy",
                    "Final_Energy",
                    "MLP_Density",
                    "Rough_Density",
                    "Fine_Density",
                    "Final_Density",
                    "Final_Ions_Check",
                    "Final_PC",
                ]
            )

            def sort_key(row):
                if not relaxation:
                    density_val = row["Fine_Density"]
                    ions_check = row["Fine_Ions_Check"]
                else:
                    density_val = row["Final_Density"]
                    ions_check = row["Final_Ions_Check"]
                if molecules_prior:
                    return (not bool(ions_check), -density_val)
                else:
                    return -density_val

            writer = csv.DictWriter(csv_file, fieldnames=header, extrasaction="ignore")
            data_rows.sort(key=sort_key)
            writer.writeheader()
            writer.writerows(data_rows)


    def _log_max_densities(self, data_rows, relaxation: bool):
        """
        Log maximum density information.

        Args:
            data_rows: List of data dictionaries
            relaxation: Whether final relaxation was performed
        """
        # 创建以number为键的字典
        if not data_rows:
            logging.warning("No structure data available to report maximum densities.")
            return
        data_dict = {}
        for row in data_rows:
            number = row["Number"]
            data_dict[number] = {
                "mlp_density": row["MLP_Density"],
                "fine_density": row["Fine_Density"],
                "final_density": row["Final_Density"] if relaxation else None
            }

        def _max_num(field):
            # 读取失败的密度为 None，将其排除后再取最大，避免 None 与 float 比较报错
            candidates = {k: v[field] for k, v in data_dict.items() if v[field] is not None}
            if not candidates:
                return None, None
            num = max(candidates, key=lambda k: candidates[k])
            return num, candidates[num]

        # 获取每种密度的最大值所对应的编号及数值
        max_mlp_num, max_mlp_density = _max_num("mlp_density")
        max_fine_num, max_fine_density = _max_num("fine_density")

        # 打印结果
        logging.info(
            f"Maximum MLP Density: {max_mlp_density} (Structure Number: {max_mlp_num})"
        )

        if not relaxation:
            logging.info(
                f"Maximum Fine Density: {max_fine_density} (Structure Number: {max_fine_num})\n"
            )
        else:
            max_final_num, max_final_density = _max_num("final_density")
            logging.info(
                f"Maximum Fine Density: {max_fine_density} (Structure Number: {max_fine_num})"
            )
            logging.info(
                f"Maximum Final Density: {max_final_density} (Structure Number: {max_final_num})\n"
            )


    def read_vaspout_save_csv(
        self, molecules_prior: bool, relaxation: bool = False, allow_empty: bool = False
    ):
        """
        Read VASP output files in batches and save energy and density to corresponding CSV files in the directory

        Args:
            molecules_prior: Whether to prioritize molecular structures in sorting
            relaxation: Whether to read final relaxation results
        """
        data_rows = []
        failed_rows = []

        for folder in self.vasp_optimized_dir.iterdir():
            if not folder.is_dir():
                continue
            if "_" not in folder.name:
                logging.warning(
                    f"Skipping folder with unexpected name format: {folder.name}"
                )
                continue

            # Read all properties for this structure
            props = self._read_structure_properties(folder, relaxation)

            target_stage = "final" if relaxation else "fine"
            target_valid = props[f"{target_stage}_output_valid"]
            target_atoms = props[f"{target_stage}_atoms"]
            if not target_valid or target_atoms is None:
                target_reason = (
                    props[f"{target_stage}_failure_reason"]
                    or "OUTCAR parse failed"
                )
                stage_failure = self._earliest_stage_failure(folder, target_stage)
                if stage_failure is None:
                    stage_failure = {
                        "earliest_failed_stage": target_stage,
                        "root_reason": target_reason,
                        "exit_code": "",
                        "signal": "",
                    }
                earliest_failed_stage = stage_failure["earliest_failed_stage"]
                root_reason = stage_failure["root_reason"]
                if earliest_failed_stage != target_stage:
                    reason = (
                        f"upstream_failure: {earliest_failed_stage} stage failed: "
                        f"{root_reason}"
                    )
                else:
                    reason = target_reason
                failed_rows.append(
                    {
                        "Number": props["number"],
                        "Stage": target_stage,
                        "Reason": reason,
                        "Earliest_Failed_Stage": earliest_failed_stage,
                        "Root_Reason": root_reason,
                        "Exit_Code": stage_failure["exit_code"],
                        "Signal": stage_failure["signal"],
                        "Target_Reason": target_reason,
                    }
                )
                logging.warning(
                    "Skipping structure %s: %s VASP result is invalid (%s)",
                    props["number"],
                    target_stage,
                    reason,
                )
                continue

            # Calculate packing coefficient
            fine_PC, final_PC = self._calculate_packing_coefficient(
                props["fine_atoms"], relaxation, props["final_atoms"]
            )

            row = {
                "Number": props["number"],
                "MLP_Density": props["mlp_density"],
                "MLP_Energy": props["mlp_energy"],
                "Rough_Density": props["rough_density"],
                "Rough_Energy": props["rough_energy"],
                "Fine_Density": props["fine_density"],
                "Fine_Energy": props["fine_energy"],
                "Fine_Ions_Check": props["fine_ions_check"],
                "Fine_PC": fine_PC,
            }
            if relaxation:
                row.update(
                    {
                        "Final_Density": props["final_density"],
                        "Final_Energy": props["final_energy"],
                        "Final_Ions_Check": props["final_ions_check"],
                        "Final_PC": final_PC,
                    }
                )
            data_rows.append(row)

        csv_file_path = self.base_dir / "vasp_density_energy.csv"
        self._write_csv_file(data_rows, csv_file_path, molecules_prior, relaxation)
        logging.info(f"VASP Density and Energy data saved to {csv_file_path}")

        failures_path = self.base_dir / "vasp_failures.csv"
        with failures_path.open("w", newline="", encoding="utf-8") as failure_file:
            writer = csv.DictWriter(
                failure_file,
                fieldnames=[
                    "Number",
                    "Stage",
                    "Reason",
                    "Earliest_Failed_Stage",
                    "Root_Reason",
                    "Exit_Code",
                    "Signal",
                    "Target_Reason",
                ],
            )
            writer.writeheader()
            writer.writerows(failed_rows)

        if not data_rows:
            message = (
                "No valid, converged VASP structures were found; "
                f"see {failures_path}"
            )
            if allow_empty:
                logging.warning(
                    "%s. This combo had no usable Fine inputs, so the empty "
                    "Final result is recorded as a scientific no-candidate outcome.",
                    message,
                )
                return 0
            raise RuntimeError(message)

        self._log_max_densities(data_rows, relaxation)
        return len(data_rows)

    def export_max_density_structure(self, relaxation: bool = False):
        """
        Read the structure number from the vasp_sensitiy_energy.csv file in the results folder, then search for the corresponding folder based on that sequence number, copy the highest density and highest precision CONTCAR file, and rename it POSCAR
        :params
            relaxation: Whether the final relaxation step has been performed. If True, the POSCAR will be copied from the final relaxation step; if False, it will be copied from the fine optimization step
        """
        # 找到 vasp_density_energy.csv 文件
        logging.info("Preparing to export the structure with the highest density...")
        csv_file_path = self.base_dir / "vasp_density_energy.csv"

        if not csv_file_path.exists():
            logging.info(f"CSV file not found in {csv_file_path}")
            return

        # 读取 CSV 文件并找到 Fine_Density 最大的结构
        max_density = float("-inf")
        best_number = None

        with csv_file_path.open("r", encoding='utf-8') as csvfile:
            reader = csv.reader(csvfile)
            header = next(reader)  # 读取表头
            # 检查表头格式
            try:
                if not relaxation:
                    target_density_col = header.index("Fine_Density")
                    target_ions_check_col = header.index("Fine_Ions_Check")
                    density_type = "Fine"
                else:
                    target_density_col = header.index("Final_Density")
                    target_ions_check_col = header.index("Final_Ions_Check")
                    density_type = "Final"
            except ValueError as e:
                logging.error(f"Required column not found in CSV file: {e}")
                return

            #遍历所有行寻找最大密度
            for row_num, row in enumerate(
                reader, start=2
            ):  # row_num从2开始（表头后第一行）
                if len(row) <= max(target_density_col, target_ions_check_col):
                    logging.warning(f"Warning: Incomplete row {row_num} skipped")
                    continue  # 跳过不完整的行

                # 检查 Ions_Check 是否为 True
                ions_check = row[target_ions_check_col].strip().lower()
                if ions_check != "true":
                    continue  # 跳过 Ions_Check=False 的行
                try:
                    current_density = float(row[target_density_col])
                    if current_density > max_density:
                        max_density = current_density
                        best_number = row[0]  # 第一列是 Number
                except ValueError:
                    continue  # 跳过无法转换为数字的值

        if best_number is None:
            logging.info("No valid structure found in CSV file")
            return

        logging_info = f"Maximum {density_type} Density: {max_density} (Structure Number: {best_number})"
        logging.info(logging_info)

        target_contcar = None
        # 根据结构序号构建要查找的文件夹路径
        for folder in self.vasp_optimized_dir.iterdir():
            if folder.is_dir() and folder.name.endswith(f"_{best_number}"):
                logging.info(f"Found matching folder: {folder}")

                # 根据 relaxation 参数决定复制哪个 CONTCAR 文件
                if not relaxation:
                    target_contcar = folder / "fine" / "CONTCAR"
                else:
                    target_contcar = folder / "fine" / "final" / "CONTCAR"

                if target_contcar.exists():
                    # 复制前备份现有的 POSCAR 文件（如果存在）
                    poscar_path = self.base_dir / "POSCAR"
                    if poscar_path.exists():
                        backup_path = self.base_dir / f"POSCAR.bak.{datetime.now().strftime('%Y%m%d_%H%M%S')}"
                        shutil.move(str(poscar_path), str(backup_path))
                        logging.info(f"Existing POSCAR backed up to {backup_path}")
                    # 复制并重命名 CONTCAR 为 POSCAR
                    shutil.copy(str(target_contcar), str(poscar_path))
                    logging.info(f"Copied CONTCAR from target {target_contcar} to {poscar_path}")
                    return poscar_path
                else:
                    logging.info(f"Eligible CONTCAR not found at expected location: {target_contcar}")
                break

        if target_contcar is None:
            logging.info(f"No folder found for structure number {best_number}")

    def render_final_vesta_snapshots(
        self, poscar_path: Path, *, vesta_executable: Optional[str] = None
    ) -> Optional[Path]:
        """Render the exported Final POSCAR in VESTA from three crystal axes.

        A visualization failure is recorded separately and does not invalidate
        the already selected and copied scientific structure.
        """
        from ion_CSP.vesta_snapshots import render_vesta_views, write_snapshot_status

        status_path = self.base_dir / "crystal_snapshots" / "final_snapshot_status.json"
        try:
            manifest = render_vesta_views(
                poscar_path,
                self.base_dir / "crystal_snapshots",
                executable=vesta_executable,
            )
        except Exception as exc:
            write_snapshot_status(
                status_path,
                poscar_path,
                status="failed",
                error=f"{type(exc).__name__}: {exc}",
            )
            logging.warning("Final VESTA snapshots could not be rendered: %s", exc)
            return None
        write_snapshot_status(
            status_path, poscar_path, status="success", manifest=manifest
        )
        logging.info("Final VESTA snapshots saved: %s", manifest)
        return manifest

    def record_no_final_vesta_snapshot(self) -> None:
        """Prevent an old snapshot from being mistaken for this run's result."""
        from ion_CSP.vesta_snapshots import write_snapshot_status

        write_snapshot_status(
            self.base_dir / "crystal_snapshots" / "final_snapshot_status.json",
            None,
            status="no_exported_final_poscar",
        )
