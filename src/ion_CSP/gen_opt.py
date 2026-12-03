"""Crystal structure generation and optimization module.

This module provides functionality for generating and optimizing crystal structures
using various methods including CALYPSO, USPEX, and other crystal structure prediction tools.
"""

import csv
import os
import re
import time
import shlex
import shutil
import psutil
import logging
import subprocess
import math
from typing import List
from types import SimpleNamespace
from ase.io import read
from pathlib import Path
from pyxtal import pyxtal
from pyxtal.msg import Comp_CompatibilityError, Symm_CompatibilityError

from ion_CSP.log_and_time import dpdisp_logging, machine_resources_prep


_NVIDIA_SMI_COMMAND_TIMEOUT = 10
_GPU_WAIT_TIMEOUT = 300
_GPU_POLL_INTERVAL = 10


_MLP_CONTAINER_ENV_NAMES = (
    "ION_CSP_MLP_CONTAINER_RUNTIME",
    "ION_CSP_MLP_CONTAINER_IMAGE",
    "ION_CSP_MLP_CONTAINER_ROOT",
    "ION_CSP_MLP_CONTAINER_PYTHONPATH",
    "ION_CSP_MLP_CONTAINER_IMAGE_SHA256",
    "ION_CSP_MLP_CONTAINER_OVERLAY_SHA256",
)
_MLP_CONTAINER_IMAGE_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_MLP_CONTAINER_SAFE_PATH_RE = re.compile(r"^[A-Za-z0-9_./@%+=,-]+$")
_MLP_CONTAINER_PYTHON = "/usr/local/bin/python"


def _validate_mlp_container_configuration(
    machine_info: dict,
    resources_info: dict,
) -> dict[str, str]:
    """Validate the remote Apptainer contract before creating any Task.

    The values are intentionally read from the dpdispatcher resources ``envs``
    mapping.  They are evaluated on the compute host by the staged launcher,
    so the controller validates their shape and safety here but does not try to
    resolve remote paths locally.
    """

    context_type = machine_info.get("context_type")
    batch_type = machine_info.get("batch_type")
    if context_type != "SSHContext" or not (
        isinstance(batch_type, str) and batch_type.lower() == "slurm"
    ):
        raise ValueError(
            "MLP container mode requires machine context_type='SSHContext' "
            "and batch_type='Slurm'"
        )

    gpu_per_node = resources_info.get("gpu_per_node")
    if type(gpu_per_node) is not int or gpu_per_node != 1:
        raise ValueError(
            "MLP container mode requires resources.gpu_per_node == 1"
        )

    envs = resources_info.get("envs")
    if not isinstance(envs, dict):
        raise ValueError(
            "MLP container mode requires resources.envs with the Apptainer contract"
        )

    values: dict[str, str] = {}
    for name in _MLP_CONTAINER_ENV_NAMES:
        value = envs.get(name)
        if (
            not isinstance(value, str)
            or not value
            or value != value.strip()
        ):
            raise ValueError(
                f"MLP container resources.envs.{name} must be a non-empty string "
                "without surrounding whitespace"
            )
        values[name] = value

    path_names = _MLP_CONTAINER_ENV_NAMES[:4]
    for name in path_names:
        raw_value = values[name]
        path_values = raw_value.split(os.pathsep) if name.endswith("PYTHONPATH") else [raw_value]
        if any(
            not Path(path).is_absolute()
            or _MLP_CONTAINER_SAFE_PATH_RE.fullmatch(path) is None
            or Path(path) == Path("/")
            or any(part in {".", ".."} for part in Path(path).parts)
            for path in path_values
        ):
            raise ValueError(
                f"MLP container resources.envs.{name} must contain safe absolute path(s)"
            )
        if name.endswith("PYTHONPATH"):
            container_root = Path(values["ION_CSP_MLP_CONTAINER_ROOT"])
            if any(
                not (
                    Path(path) == container_root
                    or Path(path).is_relative_to(container_root)
                )
                for path in path_values
            ):
                raise ValueError(
                    "MLP container PYTHONPATH entries must be under "
                    "ION_CSP_MLP_CONTAINER_ROOT"
                )
    for name in (
        "ION_CSP_MLP_CONTAINER_IMAGE_SHA256",
        "ION_CSP_MLP_CONTAINER_OVERLAY_SHA256",
    ):
        digest = values[name]
        if _MLP_CONTAINER_IMAGE_SHA256_RE.fullmatch(digest) is None:
            raise ValueError(
                f"MLP container resources.envs.{name} must be exactly "
                "64 hexadecimal characters"
            )
    return values


class CrystalGenerator:

    def __init__(self, work_dir: Path, ion_numbers: List[int], species: List[str]):
        """
        Initialize the class based on the provided ionic crystal composition structure files and corresponding composition numbers.

        :params
            work_dir: The working directory where the ionic crystal structure files are located.
            ion_numbers: A list of integers representing the number of each ion in the ionic crystal.
            species: A list of strings representing the species of ions in the ionic crystal.
        """
        self.base_dir = work_dir.resolve()
        package_dir = Path(__file__).resolve().parent
        self.mlp_opt_file = package_dir / "mlp_opt.py"
        self.mlp_container_launcher_file = (
            package_dir / "param" / "mlp_container_launcher.sh"
        )
        self.mlp_container_overlay_digest_file = (
            package_dir / "param" / "mlp_container_overlay_digest.sh"
        )
        self.model_file = package_dir / "model" / "model.pt"
        # 记录离子晶体的组成信息
        self.ion_numbers = ion_numbers
        self.species = species
        self.species_paths: List[Path] = []
        ion_atomss, species_atoms = [], []
        logging.info(
            f"The components of ions {self.species} in the ionic crystal are {self.ion_numbers}"
        )
        # 读取离子晶体各组分的原子数，并在日志文件中记录
        for ion, number in zip(self.species, self.ion_numbers):
            species_path = self.base_dir / ion
            self.species_paths.append(species_path)
            species_atom = len(read(species_path))
            species_atoms.append(species_atom)
            ion_atoms = species_atom * number
            ion_atomss.append(ion_atoms)
        self.cell_atoms = sum(ion_atomss)
        logging.info(
            f"The number of atoms for each ion is: {species_atoms}, and the total number of atoms is {self.cell_atoms}"
        )
        # 创建用于存放生成结构文件的目录
        self.generation_dir = self.base_dir / "1_generated"
        self.POSCAR_dir = self.base_dir / "1_generated/POSCAR_Files"
        self.primitive_cell_dir = self.base_dir / "1_generated/primitive_cell"
        self.generation_dir.mkdir(exist_ok=True)


    def _sequentially_read_files(self, directory: Path, prefix_name: str = "POSCAR_"):
        """
        Private method:
        Extract numbers from file names, convert them to integers, sort them by sequence, and return a list containing both indexes and file names
        """
        # 获取dir文件夹中所有以prefix_name开头的文件，在此实例中为POSCAR_
        files = [f for f in directory.iterdir() if f.name.startswith(prefix_name)]
        file_index_pairs = []
        for file in files:
            index_part = file.name[len(prefix_name) :]  # 选取去除前缀'POSCAR_'的数字
            if index_part.isdigit():  # 确保剩余部分全是数字
                index = int(index_part)
                file_index_pairs.append((index, file.name))
        file_index_pairs.sort(key=lambda pair: pair[0])
        if not file_index_pairs:
            logging.error(f"No files found with prefix '{prefix_name}' in {directory}")
            raise FileNotFoundError(
                f"No files found with prefix '{prefix_name}' in {directory}"
            )
        return file_index_pairs


    def generate_structures(
        self, num_per_group: int = 100, space_groups_limit: int = 230
    ):
        """
        Based on the provided ion species and corresponding numbers, use pyxtal to randomly generate ion crystal structures based on crystal space groups.
        :params
            num_per_group: The number of POSCAR files to be generated for each space group, default is 100.
            space_groups_limit: The maximum number of space groups to be searched, default is 230, which is the total number of space groups.
        """
        # 限制空间群搜索范围以节约测试时间，否则搜索所有的230个空间群
        assert 1 <= space_groups_limit <= 230 and isinstance(space_groups_limit, int), (
            "Space group number should be an integer between 1 and 230."
        )
        space_groups = space_groups_limit if space_groups_limit else 230

        self.POSCAR_dir.mkdir(exist_ok=True)
        group_counts, group_exceptions = [], []
        total_count = 0  # 用于给生成的POSCAR文件计数
        for space_group in range(1, space_groups + 1):
            group_count, exception_message = 0, "None"
            # 参数num_per_group确定对每个空间群所要生成的POSCAR结构文件个数
            for i in range(num_per_group):
                try:
                    # 调用pyxtal类
                    pyxtal_structure = pyxtal(molecular=True)
                    # 根据阴阳离子结构文件与对应的配比以及空间群信息随机生成离子晶体，N取100以上
                    pyxtal_structure.from_random(
                        dim=3,
                        group=space_group,
                        species=[str(p) for p in self.species_paths],
                        numIons=self.ion_numbers,
                        conventional=False,
                    )
                    # 生成POSCAR_n文件
                    POSCAR_path = self.POSCAR_dir / f"POSCAR_{total_count}"
                    pyxtal_structure.to_file(POSCAR_path, fmt="poscar")
                    total_count += 1
                    group_count += 1
                # 捕获对于某一空间群生成结构的运行时间过长、组成兼容性错误、对称性兼容性错误等异常，使结构生成能够完全进行而不中断
                except (
                    RuntimeError,
                    Comp_CompatibilityError,
                    Symm_CompatibilityError,
                ) as e:
                    # 记录异常类型并跳出当前空间群的生成循环
                    exception_message = type(e).__name__
                    break
            group_counts.append(group_count)
            group_exceptions.append(exception_message)
            # 每 20 个空间群汇总一次进度，避免逐群刷屏（明细见 generation.csv）
            if space_group % 20 == 0 or space_group == space_groups:
                logging.info(
                    f"Progress: space groups 1-{space_group}/{space_groups} processed, "
                    f"{total_count} POSCAR generated so far."
                )
        # 写入排序后的 .csv 文件
        self.generation_csv_file = self.generation_dir / "generation.csv"
        with self.generation_csv_file.open(
            "w", newline="", encoding="utf-8"
        ) as csv_file:
            writer = csv.writer(csv_file)
            # 动态生成表头
            header = ["Space_group", "POSCAR_num", "Bad_num", "Exception"]
            writer.writerow(header)
            # 写入排序后的数
            for space_group, group_count, group_exception in zip(
                range(1, space_groups + 1), group_counts, group_exceptions
            ):
                writer.writerow([space_group, group_count, 0, group_exception])
        # 保存group_counts供后续使用
        self.group_counts = group_counts
        logging.info(
            f"Using pyxtal.from_random, {total_count} ion crystal structures were randomly generated based on crystal space groups."
        )


    def _find_space_group(self, poscar_index: int) -> int:
        """
        Private method:
        Find the space group for a given POSCAR index based on the group_counts.

        :params
            poscar_index: The index of the POSCAR file to find the space group for.

        :return: The space group number corresponding to the POSCAR index.
        """
        cumulative = 0
        for idx, count in enumerate(self.group_counts, start=1):
            if cumulative <= poscar_index < cumulative + count:
                return idx
            cumulative += count
        raise ValueError(f"POSCAR {poscar_index} not found in any space group")


    def _single_phonopy_processing(self, filename: str) -> bool:
        """
        Private method:
        Process a single POSCAR file using phonopy to generate symmetric primitive cells and conventional cells.

        :params
            filename: The name of the POSCAR file to be processed.

        :return: True if the file was deleted due to an atom number mismatch, otherwise False.
        """
        try:
            # 按顺序将生成的 POSCAR_n 文件复制为无数字后缀的 POSCAR 文件以供 phonopy 使用
            src_path = self.POSCAR_dir / filename
            poscar_temp = self.POSCAR_dir / "POSCAR"
            shutil.copyfile(str(src_path), str(poscar_temp))
            subprocess.run(
                ["phonopy", "--symmetry", str(poscar_temp)],
                cwd=str(self.POSCAR_dir),
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.STDOUT,
            )
            # 读取生成的 PPOSCAR，并将文件名改回 POSCAR_index
            pposcar_path = self.POSCAR_dir / "PPOSCAR"
            dst_path = self.primitive_cell_dir / filename
            shutil.move(str(pposcar_path), str(dst_path))

            # 检查生成的 POSCAR 中的原子数，如果不匹配则删除该 POSCAR 并在日志中记录
            cell_atoms = len(read(dst_path))
            if cell_atoms != self.cell_atoms:
                # 回溯空间群归属
                poscar_index = int(filename.split("_")[1])  # 提取POSCAR编号
                space_group = self._find_space_group(poscar_index)
                # 更新 .csv 文件
                with self.generation_csv_file.open("r", encoding="utf-8") as f:
                    reader = csv.reader(f)
                    rows = list(reader)
                # 更新对应空间群的 Bad_num 和 Exception
                for row in rows[1:]:  # 跳过表头
                    if int(row[0]) == space_group:
                        row[2] = str(int(row[2]) + 1)
                        row[3] = "AtomNumberError"
                        break
                # 将更新的信息写入 .csv 文件
                with self.generation_csv_file.open(
                    "w", newline="", encoding="utf-8"
                ) as f:
                    writer = csv.writer(f)
                    writer.writerows(rows)
                # 删除原子数不匹配的POSCAR
                dst_path.unlink()
                # 逐条 WARNING 会在大批量生成时刷爆日志，明细已记入 generation.csv，
                # 此处仅返回标志由调用方汇总统计。
                return True
            return False

        except (subprocess.CalledProcessError, FileNotFoundError) as e:
            # 新增：捕获phonopy执行错误
            logging.error(f"Phonopy execution failed for {filename}: {str(e)}")
            raise


    def phonopy_processing(self):
        """
        Use phonopy to check and generate symmetric primitive cells, reducing the complexity of subsequent optimization calculations, and preventing pyxtal.from_random from generating double proportioned supercells.
        """
        self.primitive_cell_dir.mkdir(exist_ok=True)
        logging.info("The necessary files are fully prepared.")
        POSCAR_file_index_pairs = self._sequentially_read_files(
            self.POSCAR_dir, prefix_name="POSCAR_"
        )
        # 开始对每个 POSCAR 文件进行 phonopy 处理
        total_files = len(POSCAR_file_index_pairs)
        logging.info(f"Start running phonopy processing for {total_files} POSCAR files ...")
        deleted_count = 0
        for _, filename in POSCAR_file_index_pairs:
            if self._single_phonopy_processing(filename=filename):
                deleted_count += 1
        # 汇总原子数不匹配而删除的结构数量（明细见 generation.csv 的 Bad_num / Exception 列）
        if deleted_count:
            logging.warning(
                f"Deleted {deleted_count}/{total_files} POSCAR files due to atom number "
                f"mismatch (details recorded in generation.csv)."
            )
        # 在 phonopy 成功进行对称化处理后，删除 1_generated/POSCAR_Files 文件夹以节省空间
        logging.info(
            f"The phonopy processing has been completed!! {total_files - deleted_count} "
            "symmetrized primitive cells have been saved in POSCAR format to the primitive_cell folder."
        )
        shutil.rmtree(self.POSCAR_dir)


    def dpdisp_mlp_tasks(
        self,
        machine_path: str,
        resources_path: str,
        nodes: int = 1,
        backend: str = "deepmd",
        python_executable: str = "python",
        model: str = "model.pt",
        device: str = None,
        workers: int = 0,
        preflight_receipt: str | None = None,
        allow_unallocated_mlp_probe: bool = False,
        mlp_container: bool = False,
    ):
        """
        Based on the dpdispatcher module, prepare and submit files for optimization on remote server or local machine.

        params:
            machine: The machine configuration file for dpdispatcher, can be in JSON or YAML format.
            resources: The resources configuration file for dpdispatcher, can be in JSON or YAML format.
            nodes: The number of nodes to be used for optimization, default is 1.

        Local Shell GPU selection emits the selected nvidia-smi GPU UUID. Explicit
        CUDA_VISIBLE_DEVICES masks must contain full GPU UUIDs; numeric ordinals
        and MIG UUIDs are rejected because their mapping is ambiguous here.
        """
        # 读取machine和resources的参数
        machine, resources, parent = machine_resources_prep(
            machine_path=machine_path, resources_path=resources_path
        )
        machine_info = machine.serialize()
        resources_info = resources.serialize()
        if type(mlp_container) is not bool:
            raise ValueError("mlp_container must be a boolean")
        container_resources = None
        effective_python_executable = python_executable
        if mlp_container:
            container_resources = _validate_mlp_container_configuration(
                machine_info, resources_info
            )
            if python_executable in (None, "", "python"):
                effective_python_executable = _MLP_CONTAINER_PYTHON
            elif not isinstance(python_executable, str) or not Path(
                python_executable
            ).is_absolute():
                raise ValueError(
                    "container mode requires mlp_python to be omitted/default "
                    "'python' or an explicit absolute path"
                )
        if type(allow_unallocated_mlp_probe) is not bool:
            raise ValueError("allow_unallocated_mlp_probe must be a boolean")
        if allow_unallocated_mlp_probe and not (
            machine_info["context_type"] in {"LocalContext", "SSHContext"}
            and machine_info["batch_type"] == "Shell"
        ):
            raise ValueError(
                "unallocated MLP probe receipts are allowed only for an explicitly "
                "configured direct Shell compute host"
            )
        if type(workers) is not int or workers < 0:
            raise ValueError("MLP workers must be a non-negative integer")
        effective_workers = workers or 1
        cpu_per_node = resources_info["cpu_per_node"]
        gpu_per_node = resources_info["gpu_per_node"]
        if effective_workers > cpu_per_node:
            raise ValueError(
                f"MLP workers={effective_workers} exceeds cpu_per_node={cpu_per_node}"
            )
        if gpu_per_node and effective_workers != 1:
            raise ValueError(
                "GPU MLP tasks require exactly one worker per task; "
                f"received workers={effective_workers}"
            )
        if (
            machine_info["batch_type"] == "Shell"
            and gpu_per_node
            and machine_info["context_type"] == "LocalContext"
            and (gpu_per_node != 1 or nodes != 1)
        ):
            raise ValueError(
                "Local Shell GPU selection supports only "
                "gpu_per_node=1 with nodes=1; received "
                f"gpu_per_node={gpu_per_node}, nodes={nodes}"
            )
        from dpdispatcher import Task, Submission

        # 准备dpdispatcher运行所需的文件，将其复制到primitive_cell文件夹中
        dpdisp_base = self.primitive_cell_dir
        backend = backend.lower()
        if backend not in {"deepmd", "dpa4", "dpa4_ion_ft", "mattersim"}:
            raise ValueError(f"Unsupported MLP backend: {backend}")
        model_argument = model
        self.required_files = [self.mlp_opt_file]
        if mlp_container:
            self.required_files.append(self.mlp_container_launcher_file)
            self.required_files.append(self.mlp_container_overlay_digest_file)
        if backend == "deepmd":
            self.required_files.append(self.model_file)
            model_argument = "model.pt"
        else:
            model_path = Path(model)
            bundled_model_path = self.mlp_opt_file.parent / "model" / model_path.name
            if not model_path.is_file() and bundled_model_path.is_file():
                model_path = bundled_model_path
        if backend != "deepmd" and model_path.is_file():
            self.required_files.append(model_path)
            model_argument = model_path.name
        if backend in {"deepmd", "dpa4", "dpa4_ion_ft"}:
            if not preflight_receipt:
                raise ValueError(
                    "MLP submission requires gen_opt.mlp_preflight_receipt from a "
                    "successful compute-node runtime probe"
                )
            from ion_CSP.mlp_receipt import validate_mlp_receipt

            staged_model = self.model_file if backend == "deepmd" else model_path
            receipt_validation_kwargs = {
                "path": preflight_receipt,
                "backend": backend,
                "python_executable": effective_python_executable,
                "model_path": staged_model,
                "require_gpu": bool(gpu_per_node),
                "allow_noncompute_probe": allow_unallocated_mlp_probe,
            }
            if mlp_container:
                receipt_validation_kwargs.update(
                    {
                        "expected_container_image_sha256": container_resources[
                            "ION_CSP_MLP_CONTAINER_IMAGE_SHA256"
                        ],
                        "expected_container_overlay_sha256": container_resources[
                            "ION_CSP_MLP_CONTAINER_OVERLAY_SHA256"
                        ],
                    }
                )
            receipt_ok, receipt_reason = validate_mlp_receipt(
                **receipt_validation_kwargs,
            )
            if not receipt_ok:
                raise ValueError(f"MLP submission preflight failed: {receipt_reason}")
        selected_gpu = None
        if machine_info["batch_type"] == "Shell" and gpu_per_node:
            if machine_info["context_type"] == "LocalContext":
                allowed_gpu_uuids = _resolve_allowed_gpu_uuids(
                    resources_info.get("envs", {})
                )
                selected_gpu = _wait_for_gpu(
                    memory_percent_threshold=40,
                    timeout=_GPU_WAIT_TIMEOUT,
                    poll_interval=_GPU_POLL_INTERVAL,
                    allowed_gpu_uuids=allowed_gpu_uuids,
                )
            elif machine_info["context_type"] == "SSHContext":
                logging.info(
                    "Skipping local GPU selection for remote Shell task; "
                    "using the remote resource environment."
                )
        for file in self.required_files:
            shutil.copy(str(file), str(dpdisp_base))
        # 依次读取primitive_cell文件夹中的所有POSCAR文件和对应的序号
        primitive_cell_file_index_pairs = self._sequentially_read_files(
            dpdisp_base, prefix_name="POSCAR_"
        )
        total_files = len(primitive_cell_file_index_pairs)
        logging.info(f"The total number of POSCAR files to be optimized: {total_files}")
        # 创建一个嵌套列表来存储每个GPU的任务并将文件平均依次分配给每个GPU
        # 例如：对于10个结构文件任务分发给4个GPU的情况，则4个GPU领到的任务分别[0, 4, 8], [1, 5, 9], [2, 6], [3, 7], 便于快速分辨GPU与作业的分配关系
        node_jobs = [[] for _ in range(nodes)]
        for index, _ in primitive_cell_file_index_pairs:
            node_index = index % nodes
            node_jobs[node_index].append(index)
        # 为每个GPU创建一个Task对象，并将对应的文件添加到forward_files和backward_files
        task_list = []
        for pop in range(nodes):
            remote_task_dir = f"{parent}pop{pop}"
            forward_files = [file.name for file in self.required_files]
            # A non-converged structure has no normal output.  Wildcards return
            # only the paired files that actually exist on the worker.
            backward_files = [
                "log", "err", "mlp_worker_failures.jsonl", "CONTCAR_*", "OUTCAR_*"
            ]
            recovered_dir = self.base_dir / "2_mlp_optimized"

            # 将mlp_opt.py和model.pt复制一份到task_dir下
            task_dir = dpdisp_base / f"{parent}pop{pop}"
            task_dir.mkdir(exist_ok=True, parents=True)
            container_helper_names = (
                {
                    self.mlp_container_launcher_file.name,
                    self.mlp_container_overlay_digest_file.name,
                }
                if mlp_container
                else set()
            )
            for file in forward_files:
                src_path = dpdisp_base / file
                dst_path = task_dir / file
                if file in container_helper_names:
                    # copyfile drops mode bits.  The production popN copy must
                    # preserve executable helpers before dpdispatcher uploads.
                    shutil.copy2(str(src_path), str(dst_path))
                else:
                    shutil.copyfile(str(src_path), str(dst_path))
            for job_i in node_jobs[pop]:
                # 将分配好的POSCAR文件添加到对应的上传文件中
                poscar_name = f"POSCAR_{job_i}"
                forward_files.append(poscar_name)
                # 每个POSCAR文件在优化后都取回对应的CONTCAR和OUTCAR输出文件
                shutil.copyfile(
                    str(dpdisp_base / poscar_name), str(task_dir / poscar_name)
                )
                shutil.copyfile(
                    str(dpdisp_base / f"POSCAR_{job_i}"),
                    str(task_dir / f"ori_{poscar_name}"),
                )
                # A recovered pair is forwarded to a new submission so the
                # worker skips it.  Never forward a lone partial output.
                pair = (f"CONTCAR_{job_i}", f"OUTCAR_{job_i}")
                if all((recovered_dir / name).is_file() for name in pair):
                    for name in pair:
                        shutil.copyfile(str(recovered_dir / name), str(task_dir / name))
                        forward_files.append(name)

            previous_failures = recovered_dir / f"mlp_worker_failures_pop{pop}.jsonl"
            if previous_failures.is_file():
                shutil.copyfile(
                    str(previous_failures), str(task_dir / "mlp_worker_failures.jsonl")
                )
                forward_files.append("mlp_worker_failures.jsonl")

            if mlp_container:
                command_parts = [
                    "bash",
                    self.mlp_container_launcher_file.name,
                    effective_python_executable,
                    "mlp_opt.py",
                ]
            else:
                command_parts = [effective_python_executable, "mlp_opt.py"]
            command_parts.extend(
                [
                    "--backend",
                    backend,
                    "--model",
                    model_argument,
                ]
            )
            if device:
                command_parts.extend(["--device", device])
            command_parts.extend(["--workers", str(effective_workers)])
            command = " ".join(shlex.quote(part) for part in command_parts)
            if selected_gpu is not None:
                command = f"CUDA_VISIBLE_DEVICES={selected_gpu} {command}"
            task = Task(
                command=command,
                task_work_path=remote_task_dir,
                forward_files=forward_files,
                backward_files=backward_files,
            )
            task_list.append(task)

        # 创建 submission 实例并保存为实例变量（用于后续终止）
        # dpdispatcher otherwise resubmits a terminated job up to three times.
        # MLP runtime/ABI failures are deterministic for this allocation, so
        # do not burn GPU time retrying an unchanged task/environment.
        machine.retry_count = 0
        self._submission = Submission(
            work_base=str(dpdisp_base),
            machine=machine,
            resources=resources,
            task_list=task_list,
        )


        # 执行提交（阻塞直到任务完成）
        # aborted 标志区分「正常结束」与「被信号/异常中断」：
        # 被 kill 时若仍遍历数万个结构去回收不存在的 CONTCAR/OUTCAR，会瞬间刷出
        # 数万行 "Missing output files" ERROR 撑爆日志（曾达 18MB），且毫无意义。
        # 使用 try/except/else：回收逻辑放在 else 中，仅在提交成功（无异常）时执行。
        # 所有中断/异常分支都会终止子进程并重新抛出，从而跳过回收，避免海量无效日志。
        try:
            logging.info("Submitting tasks to dpdispatcher...")
            with dpdisp_logging(self.base_dir / "dpdispatcher.log"):
                self._submission.run_submission()
        except KeyboardInterrupt:
            # 捕获 KeyboardInterrupt，终止任务后重新抛出让 StatusLogger 处理
            logging.info("Received KeyboardInterrupt, terminating tasks...")
            self._terminate_tasks()
            raise  # 重新抛出，让 StatusLogger 的信号处理器处理状态更新
        except SystemExit:
            # StatusLogger 的信号处理器（SIGINT/SIGTERM）会调用 sys.exit()，抛出
            # SystemExit。它属于 BaseException，不会被下面的 except Exception 捕获，
            # 需单独处理，否则会执行无意义的输出回收并刷爆日志。
            logging.warning(
                "Submission interrupted by termination signal, terminating tasks "
                "and skipping output recovery."
            )
            self._terminate_tasks()
            raise
        except Exception as e:
            logging.error(f"Submission failed with error: {e}")
            self._terminate_tasks()
            try:
                self._recover_failure_diagnostics()
            except Exception as diagnostic_error:
                logging.warning(
                    "Could not recover MLP diagnostic logs after submission failure: %s",
                    diagnostic_error,
                )
            raise
        else:
            # 仅在提交正常结束时回收优化结果
            self._recover_optimized_outputs(dpdisp_base, parent, nodes)
            if machine.serialize()["context_type"] == "SSHContext":
                # 如果调用远程服务器，则删除 data 级目录
                shutil.rmtree(dpdisp_base / parent, ignore_errors=True)
            # 完成后删除不必要的运行文件以节省空间
            for file in self.required_files:
                (dpdisp_base / file.name).unlink(missing_ok=True)
            logging.info("Batch optimization completed!!!")
            # 清理内部引用
            self._submission = None


    def _recover_failure_diagnostics(self):
        """Download only optional task logs after a failed dispatcher submission.

        dpdispatcher skips its normal result download when a job terminates.
        Downloading the original task would demand thousands of unproduced
        CONTCAR/OUTCAR files, so present the context with a diagnostics-only
        view and skip absent log files without creating failure tags.
        """
        submission = self._submission
        if submission is None:
            return
        diagnostics = ("log", "err", "mlp_worker_failures.jsonl")
        diagnostic_tasks = [
            SimpleNamespace(
                task_work_path=task.task_work_path,
                backward_files=list(diagnostics),
            )
            for task in submission.belonging_tasks
        ]
        view = SimpleNamespace(
            belonging_tasks=diagnostic_tasks,
            backward_common_files=[],
        )
        submission.machine.context.download(
            view,
            check_exists=True,
            mark_failure=False,
        )


    def _recover_optimized_outputs(self, dpdisp_base: Path, parent: str, nodes: int):
        """
        Private method:
        Collect CONTCAR/OUTCAR outputs from each pop task directory into 2_mlp_optimized.
        Missing outputs are aggregated into a single summary log instead of one error per
        file, which previously bloated the log to tens of thousands of lines on failure.
        """
        # 创建用于存放优化后文件的 mlp_optimized 目录
        optimized_dir = self.base_dir / "2_mlp_optimized"
        optimized_dir.mkdir(exist_ok=True)
        recovered, missing = 0, []
        for pop in range(nodes):
            # 从传回 primitive_cell 目录下的 pop 文件夹中将结果文件取到 mlp_optimized 目录
            task_dir = dpdisp_base / f"{parent}pop{pop}"
            # 按照给定的 POSCAR 结构文件按顺序读取 CONTCAR 和 OUTCAR 文件并复制
            task_file_index_pairs = self._sequentially_read_files(
                task_dir, prefix_name="POSCAR_"
            )
            for index, _ in task_file_index_pairs:
                contcar = task_dir / f"CONTCAR_{index}"
                outcar = task_dir / f"OUTCAR_{index}"
                if not (contcar.is_file() and outcar.is_file()):
                    missing.append(index)
                    continue
                shutil.copyfile(str(contcar), str(optimized_dir / contcar.name))
                shutil.copyfile(str(outcar), str(optimized_dir / outcar.name))
                recovered += 1
            # Preserve per-structure failures before removing the dispatcher
            # task directory; these explain intentional missing output pairs.
            failure_log = task_dir / "mlp_worker_failures.jsonl"
            if failure_log.is_file():
                shutil.copyfile(
                    str(failure_log),
                    str(optimized_dir / f"mlp_worker_failures_pop{pop}.jsonl"),
                )
            # 在成功完成机器学习势优化后，删除 pop 文件夹以节省空间
            shutil.rmtree(task_dir)
        # 汇总回收结果，缺失文件只记一条摘要并给出排查提示
        if missing:
            preview = ", ".join(f"POSCAR_{i}" for i in missing[:10])
            more = f" (and {len(missing) - 10} more)" if len(missing) > 10 else ""
            logging.warning(
                f"Recovered {recovered} optimized structures; {len(missing)} POSCAR files "
                f"have no CONTCAR/OUTCAR output: {preview}{more}. "
                "The optimization jobs likely failed or produced no output — "
                "check dpdispatcher.log and the remote task logs."
            )
        else:
            logging.info(f"Recovered {recovered} optimized structures.")


    def _terminate_tasks(self):
        """
        终止当前 submission 的所有任务：先调用 dpdispatcher 官方接口，
        再兜底查找可能残留的 mlp_opt.py 进程（通过工作目录匹配，避免误杀）。
        """
        if not hasattr(self, "_submission") or self._submission is None:
            return

        try:
            machine_info = self._submission.machine.serialize()
        except AttributeError:
            logging.error("Cannot retrieve machine information for termination.")
            return
        context_type = machine_info.get("context_type", "LocalContext")

        # 1. 优先调用 dpdispatcher 的官方 kill 接口（针对记录的 job_id）
        try:
            logging.info("Terminating tasks via dpdispatcher.Submission...")
            for job in self._submission.belonging_jobs:
                if getattr(job, "job_id", None):
                    try:
                        self._submission.machine.kill(job)
                        logging.info(f"Killed job {job.job_hash} (job_id: {job.job_id})")
                    except Exception as e:
                        logging.warning(f"Failed to kill job {job.job_hash}: {e}")
        except Exception as e:
            logging.warning(f"dpdispatcher kill failed: {e}")

        # 2. 兜底：查找本地残留的 mlp_opt.py 进程（工作目录匹配）
        if context_type == "LocalContext":
            remote_root = str(self._submission.machine.context.remote_root)
            logging.info(f"Checking for residual mlp_opt.py processes in {remote_root}...")
            killed_count = 0
            for proc in psutil.process_iter(["pid", "name", "cmdline", "cwd"]):
                try:
                    cmdline = proc.info.get("cmdline")
                    cwd = proc.info.get("cwd")
                    # 匹配：命令行含 mlp_opt.py，且工作目录以 remote_root 开头
                    if (
                        cmdline
                        and any("mlp_opt.py" in arg for arg in cmdline)
                        and cwd
                        and cwd.startswith(remote_root)
                    ):
                        proc.terminate()
                        try:
                            proc.wait(timeout=5)
                        except psutil.TimeoutExpired:
                            proc.kill()
                        logging.info(f"Killed residual process {proc.pid}: {' '.join(cmdline)}")
                        killed_count += 1
                except (
                    psutil.NoSuchProcess,
                    psutil.AccessDenied,
                    psutil.ZombieProcess,
                ):
                    pass
            if killed_count == 0:
                logging.info("No residual mlp_opt.py processes found.")

        elif context_type == "SSHContext":
            # 远程：通过 ssh 执行 pkill，匹配工作目录下的 mlp_opt.py
            remote_profile = machine_info.get("remote_profile", {})
            hostname = remote_profile.get("hostname")
            username = remote_profile.get("username")
            if not hostname or not username:
                logging.warning("Cannot terminate remote tasks: missing remote_profile")
                return
            remote_root = self._submission.machine.context.remote_root
            # pkill -f 匹配命令行中的 mlp_opt.py，限定工作目录（pwdx + grep 预过滤）
            remote_cmd = (
                f'for pid in $(pgrep -f mlp_opt.py); do '
                f'  [[ $(pwdx $pid 2>/dev/null) == *"{remote_root}"* ]] && kill -9 $pid; '
                f'done'
            )
            cmd = ["ssh", f"{username}@{hostname}", remote_cmd]
            logging.info(f"Terminating remote mlp_opt.py tasks on {hostname}...")
            try:
                result = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
                if result.returncode == 0 or result.returncode == 1:  # 1 = no matching process
                    logging.info("Remote termination command executed.")
                else:
                    logging.warning(f"Remote termination exit code {result.returncode}: {result.stderr}")
            except subprocess.TimeoutExpired:
                logging.error("Remote termination command timed out.")
            except Exception as e:
                logging.error(f"Failed to execute remote termination: {e}")
        else:
            logging.warning(f"Unknown context_type: {context_type}, cannot terminate tasks")


_GPU_UUID_PATTERN = re.compile(
    r"GPU-[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}", re.IGNORECASE
)


def parse_cuda_visible_devices_uuids(mask: str) -> set[str]:
    """Parse full GPU UUIDs; numeric ordinals and MIG UUIDs are ambiguous here."""
    if not isinstance(mask, str) or not mask.strip():
        raise ValueError(
            "CUDA_VISIBLE_DEVICES must be a non-empty comma-separated list of "
            "full GPU UUIDs"
        )

    gpu_uuids = set()
    for item in mask.split(","):
        item = item.strip()
        if not _GPU_UUID_PATTERN.fullmatch(item):
            raise ValueError(
                "CUDA_VISIBLE_DEVICES supports only full GPU UUIDs; "
                "numeric ordinals and MIG UUIDs are unsupported"
            )
        gpu_uuids.add(item.upper())
    return gpu_uuids


def _resolve_allowed_gpu_uuids(resources_envs) -> set[str] | None:
    """Intersect controller and resource UUID masks, or return None for auto-selection."""
    if resources_envs is None:
        resources_envs = {}
    if not isinstance(resources_envs, dict):
        raise ValueError("resources.envs must be a mapping for local GPU selection")

    masks = []
    if "CUDA_VISIBLE_DEVICES" in os.environ:
        masks.append(parse_cuda_visible_devices_uuids(os.environ["CUDA_VISIBLE_DEVICES"]))
    if "CUDA_VISIBLE_DEVICES" in resources_envs:
        masks.append(
            parse_cuda_visible_devices_uuids(resources_envs["CUDA_VISIBLE_DEVICES"])
        )

    if not masks:
        return None

    allowed_gpu_uuids = masks[0].copy()
    for mask in masks[1:]:
        allowed_gpu_uuids.intersection_update(mask)
    if not allowed_gpu_uuids:
        raise ValueError(
            "controller and resources CUDA_VISIBLE_DEVICES masks have no GPU UUIDs in common"
        )
    return allowed_gpu_uuids


def _get_available_gpus(
    memory_percent_threshold=40,
    command_timeout=_NVIDIA_SMI_COMMAND_TIMEOUT,
    allowed_gpu_uuids: set[str] | None = None,
):
    """
    Private method:
    Get available GPUs with memory usage below the specified threshold.

    params:
        memory_percent_threshold (int): The threshold for GPU memory usage percentage.
        command_timeout (int): Maximum seconds to wait for nvidia-smi.
        allowed_gpu_uuids (set[str] | None): Optional GPU UUID allowlist.
    """
    try:
        # 获取 nvidia-smi 的输出
        output = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,uuid,memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            encoding="utf-8",
            timeout=command_timeout,
        )
        if not output.strip():
            return []
        available_gpus = []
        for line in output.strip().splitlines():
            fields = [field.strip() for field in line.split(",")]
            if len(fields) != 4:
                raise ValueError("expected index, UUID, used memory, and total memory")
            index = int(fields[0])
            gpu_uuid = fields[1]
            normalized_uuid = next(
                iter(parse_cuda_visible_devices_uuids(gpu_uuid))
            )
            memory_used, memory_total = map(int, fields[2:])
            memory_used_percent = memory_used / memory_total * 100
            # 判断内存负载是否低于阈值
            if memory_used_percent < memory_percent_threshold and (
                allowed_gpu_uuids is None or normalized_uuid in allowed_gpu_uuids
            ):
                available_gpus.append((gpu_uuid, index, memory_used_percent))
        # 根据内存负载百分比排序，负载小的优先
        available_gpus.sort(key=lambda x: x[2])
        return [gpu[0] for gpu in available_gpus]
    except subprocess.TimeoutExpired as e:
        raise RuntimeError(
            f"nvidia-smi timed out after {command_timeout} seconds while querying local GPUs"
        ) from e
    except subprocess.CalledProcessError as e:
        raise RuntimeError(f"Failed to query local GPUs with nvidia-smi: {e}") from e
    except OSError as e:
        raise RuntimeError(f"Failed to query local GPUs with nvidia-smi: {e}") from e
    except (ValueError, ZeroDivisionError) as e:
        raise RuntimeError(f"Invalid GPU memory data from nvidia-smi: {e}") from e


def _wait_for_gpu(
    memory_percent_threshold=40,
    timeout=_GPU_WAIT_TIMEOUT,
    poll_interval=_GPU_POLL_INTERVAL,
    allowed_gpu_uuids: set[str] | None = None,
):
    """
    Private method:
    Wait until a GPU is available with memory usage below the specified threshold.
    params:
        memory_percent_threshold (int): The threshold for GPU memory usage percentage.
        timeout (int): Maximum total time to wait for an available GPU, in seconds.
        poll_interval (int): Time between GPU availability checks, in seconds.
        allowed_gpu_uuids (set[str] | None): Optional GPU UUID allowlist.
    """
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("GPU wait timeout must be a finite positive number of seconds")
    if not math.isfinite(poll_interval) or poll_interval <= 0:
        raise ValueError("GPU poll interval must be a finite positive number of seconds")

    deadline = time.monotonic() + timeout
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        available_gpus = _get_available_gpus(
            memory_percent_threshold,
            command_timeout=min(_NVIDIA_SMI_COMMAND_TIMEOUT, remaining),
            allowed_gpu_uuids=allowed_gpu_uuids,
        )
        logging.info(f"Available GPU: {available_gpus}")
        if available_gpus:
            if deadline - time.monotonic() <= 0:
                break
            selected_gpu = available_gpus[0]
            logging.info(f"Using GPU: {selected_gpu}")
            return selected_gpu

        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        sleep_time = min(poll_interval, remaining)
        logging.info(
            f"No available GPUs found. Waiting for {sleep_time:g} seconds ..."
        )
        time.sleep(sleep_time)

    raise TimeoutError(
        "No local GPU below "
        f"{memory_percent_threshold}% memory usage became available within "
        f"{timeout:g} seconds"
    )
