# ion_CSP 使用指南

本文档对应当前 2.3.12 源码。ion_CSP 是一套计算工作流编排软件，而不是单一的
晶体预测模型。它包含两条可以串联的工作流：

~~~text
EE:
ions.csv
  → RDKit 生成离子结构
  → Gaussian 几何优化
  → Multiwfn 静电势分析
  → 经验公式排序
  → 生成 combo_n

CSP:
combo_n 中的离子 GJF
  → PyXtal 随机生成晶体
  → Phonopy 原胞化
  → MLP 优化
  → 密度/能量筛选
  → VASP 分步优化与无约束弛豫
  → 导出最佳 POSCAR
~~~

## 安装

### Python 环境

主项目推荐 Python 3.11。使用仓库内 Conda 环境文件安装：

~~~bash
cd /path/to/ion_CSP
conda env create -f environment.yml
conda activate ion-csp-env
python -m pip install -e .
python -c "import ion_CSP; print(ion_CSP.__version__)"
~~~

也可以使用虚拟环境：

~~~bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
~~~

仓库内的 dist 目录可能保留旧版本构建产物。开发或使用当前工作树功能时，应从
项目根目录执行可编辑安装，而不是安装旧 wheel。

### 外部程序

Python 安装不会提供以下程序：

| 程序 | 调用位置 | 用途 |
|---|---|---|
| Gaussian 16：g16、formchk | Gaussian 任务所在计算节点 | EE 离子几何优化 |
| Multiwfn 或 Multiwfn_noGUI | 启动 EE 主进程的环境 | 静电势分析及 LOG→GJF |
| phonopy | 启动 CSP 主进程的环境 | 晶体原胞化与对称化 |
| VASP：vasp_std、mpirun | VASP 任务所在计算节点 | 结构精细优化与最终弛豫 |
| DeePMD/DPA4/MatterSim | MLP 任务所在计算节点 | 初筛阶段的结构优化 |

使用 LocalContext 时，主进程和计算任务在同一台机器上运行，以上程序都必须在
该机器可用。使用 SSHContext 时，Gaussian、MLP、VASP 可以在远程计算节点执行，
但 Multiwfn 和 Phonopy 仍由启动主工作流的环境直接调用。

## 快速开始

### 验证安装

~~~bash
python -c "import ion_CSP; print(ion_CSP.__version__)"
python -m ion_CSP.run.main_EE --help
python -m ion_CSP.run.main_CSP --help
~~~

EE 和 CSP 主入口都只接受一个可选的位置参数 work_dir。未提供时会交互式询问。
主配置固定读取：

~~~text
<work_dir>/config.yaml
~~~

主工作流配置必须是 YAML，并且不支持 --config 参数。dpdispatcher 的 machine
和 resources 文件可以是 YAML 或 JSON。

### 最短运行路径

先将模板复制为工作目录内的 config.yaml，并替换 machine/resources 路径：

~~~bash
mkdir -p runs/ee_demo
cp examples/example_1/ions.csv runs/ee_demo/
cp config/complete_config.yaml runs/ee_demo/config.yaml

# 编辑 runs/ee_demo/config.yaml 后运行
python -m ion_CSP.run.main_EE "$(realpath runs/ee_demo)"

# 对 EE 排名第一的组合运行 CSP
python -m ion_CSP.run.main_CSP   "$(realpath runs/ee_demo/2_density_combos/combo_1)"
~~~

如果只测试 CSP，可以使用已经准备好的离子组合：

~~~bash
mkdir -p runs
cp -a examples/example_2/combo_1 runs/csp_demo

# 必须先替换 runs/csp_demo/config.yaml 中作者机器上的路径
python -m ion_CSP.run.main_CSP "$(realpath runs/csp_demo)"
~~~

不要直接在 examples/example_1_results 或 examples/example_2_results 中启动新任务；
这些目录是用于理解产物格式的历史结果样例。

## 交互模式

安装后运行：

~~~bash
ion-csp
~~~

也可以运行：

~~~bash
python -m ion_CSP
~~~

交互菜单提供：

1. 启动 EE 后台任务
2. 启动 CSP 后台任务
3. 分页查看任务日志
4. 终止本程序启动的任务

任务管理器会在启动命令的当前目录创建 logs/，并建立
CSP_<PID>.log 或 EE_<PID>.log 软链接。若希望日志集中在某个目录，应先切换到该
目录再启动 ion-csp。

ion-csp 本身是交互式菜单，不是带子命令的参数型 CLI；不要使用
ion-csp --help 来期待 argparse 帮助页面。

## 脚本调用

项目提供两个 nohup 后台脚本：

~~~bash
./scripts/main_EE.sh /absolute/path/to/ee_work_dir
./scripts/main_CSP.sh /absolute/path/to/combo_1
~~~

它们分别写入：

~~~text
<work_dir>/main_EE_console.log
<work_dir>/main_CSP_console.log
~~~

脚本只使用第一个参数，不支持 --config。脚本内部使用固定的 python 命令，并且
没有为传给 Python 的工作目录添加 shell 引号，因此带空格的路径应改用前台的
python -m 命令或交互式任务管理器。

首次配置新机器、调度器或外部程序时，推荐前台运行：

~~~bash
python -m ion_CSP.run.main_EE /absolute/path/to/work_dir
python -m ion_CSP.run.main_CSP /absolute/path/to/combo_1
~~~

前台运行更容易定位环境、路径和调度错误。

## 配置文件

### 模板

项目提供：

- config/complete_config.yaml：列出全部常用参数
- config/simple_config.yaml：保留 EE→CSP 串联所需的配置段，其他参数使用默认值
- examples/server/example_local_machine.yaml：本地 dpdispatcher 机器配置
- examples/server/example_local_resources.yaml：本地资源配置
- examples/server/example_remote_machine.yaml：远程 SSH 配置
- examples/server/example_remote_resources.yaml：远程调度资源配置

复制模板后必须替换所有 /your/... 占位路径。examples/example_1 和
examples/example_2 也使用这些占位路径，不能在实际计算中原样使用。

### EE 配置段

~~~yaml
convert_SMILES:
  csv_file: ions.csv
  screen: false
  charge_screen: -1
  group_screen: '[N+](=O)[O-]'
  group_name: nitro
  group_screen_invert: false

  # 没有中央预优化离子库时保持为空
  database_dir: ''
  preserve_smiles_topology: true
  validate_topology: true
  structure_snapshots: true
  snapshot_dpi: 160

  machine: /absolute/path/cpu_machine.yaml
  resources: /absolute/path/cpu_resources.yaml
  nodes: 1

empirical_estimate:
  folders:
    - charge_2
    - charge_-1
  ratios:
    - 1
    - 2

  # density、nitrogen 或 NC_ratio
  sort_by: density
  make_combo_dir: true

  # 留空使用默认目录；也可以填写相对 EE 工作目录的路径或绝对路径
  target_dir: ''

  num_combos: 20
  ion_numbers:
    - 2
    - 4
  update: true
~~~

参数含义：

| 参数 | 说明 |
|---|---|
| csv_file | 位于 EE 工作目录中的 CSV 文件名 |
| screen | 是否按电荷和官能团进行额外筛选 |
| database_dir | 中央预优化离子库根目录；空字符串表示禁用 |
| preserve_smiles_topology | Gaussian 输入是否冻结原始 SMILES 中的键长 |
| validate_topology | 组合前是否验证优化结构与 SMILES 的图同构关系 |
| structure_snapshots | 是否保存初始和优化后的带键四视角 PNG 与总览图 |
| snapshot_dpi | PNG 分辨率，最小值为 72 |
| folders | 参与组合的 charge_* 文件夹，顺序很重要 |
| ratios | 经验公式使用的各文件夹离子计量比 |
| sort_by | density、nitrogen 或 NC_ratio |
| make_combo_dir | 是否根据排序结果创建 combo_n |
| target_dir | 留空使用默认目录；相对路径按 EE 工作目录解析 |
| num_combos | 最多创建多少个 combo_n |
| ion_numbers | 后续 PyXtal 晶胞中各类离子的实际数量 |
| update | 每次运行 EE 时是否重新生成组合 |

folders、ratios、ion_numbers 必须长度一致、顺序一致，并保持所构造晶体电荷中性。
ion_numbers 可以是 ratios 的整数倍。

target_dir 留空时，默认输出目录为：

~~~text
<EE work_dir>/2_<sort_by>_combos/
~~~

target_dir 也可以填写非空字符串：相对路径按 EE 工作目录解析，绝对路径保持不变。
Python API 同时接受 pathlib.Path 和字符串。

### CSP 配置段

~~~yaml
gen_opt:
  # EE 创建 combo_n 时会自动写入这两个字段
  species:
    - ACEGUL.gjf
    - AGIDOM.gjf
  ion_numbers:
    - 2
    - 4

  num_per_group: 10
  space_groups_limit: 15

  # deepmd、dpa4、dpa4_ion_ft 或 mattersim
  mlp_backend: deepmd
  mlp_python: /absolute/path/to/mlp-python
  mlp_container: false
  mlp_model: model.pt
  mlp_device:
  mlp_workers: 1
  mlp_preflight_receipt: /absolute/path/to/mlp-receipt.json

  machine: /absolute/path/gpu_machine.yaml
  resources: /absolute/path/gpu_resources.yaml
  nodes: 1

read_mlp_density:
  n_screen: 2

  # density：密度从高到低；energy：能量从低到高
  sort_by: density
  molecules_screen: true
  detail_log: false

vasp_processing:
  machine: /absolute/path/cpu_machine.yaml
  resources: /absolute/path/cpu_resources.yaml
  nodes: 1
  molecules_prior: true
~~~

参数含义：

| 参数 | 说明 |
|---|---|
| species | combo 根目录中的离子 GJF 文件名 |
| ion_numbers | 与 species 对应的晶胞离子数量 |
| num_per_group | 每个空间群最多尝试生成的结构数 |
| space_groups_limit | 从空间群 1 搜索到该编号，范围 1–230 |
| mlp_backend | deepmd、dpa4、dpa4_ion_ft 或 mattersim |
| mlp_python | MLP 计算节点上用于运行 mlp_opt.py 的 Python |
| mlp_container | 默认 false；true 时要求 Slurm + SSHContext 和恰好一个 GPU，并通过 Apptainer 容器启动 MLP |
| mlp_model | DPA4/MatterSim 模型名或文件；deepmd 使用内置 model.pt |
| mlp_device | 例如 cuda；留空时由后端选择 |
| mlp_workers | 默认 1；GPU MLP 使用 1，CPU 并行须显式配置并校验资源 |
| mlp_preflight_receipt | DeepMD/DPA4 必填；计算节点在同一模型与解释器下完成 `--probe-poscar` 后生成的 JSON 验收记录绝对路径 |
| mlp_allow_unallocated_probe | 默认 false；仅专用本地工作站显式允许无调度器 probe receipt，SSH 集群任务不接受 |
| n_screen | 送入 VASP 的候选结构数 |
| sort_by | density 或 energy |
| molecules_screen | 是否剔除离子结构发生变化的 MLP 结果 |
| molecules_prior | VASP 排序时是否优先保留离子结构完整的结果 |
| nodes | 工作流拆分出的 pop0/pop1/... 并行任务组数量 |

nodes 是工作流层面的任务分组数，不等同于 resources 文件中的 number_node。

### Slurm Apptainer MLP 模式

将 `gen_opt.mlp_container` 设为 `true` 可在远程 Slurm 计算节点的 Apptainer
镜像中运行 MLP。此模式只接受 `context_type: SSHContext`、`batch_type: Slurm`
以及 `resources.gpu_per_node == 1`；普通主机、Shell 直连和 CPU 资源会在创建
dpdispatcher Task 之前拒绝。`mlp_python` 可以省略（或保留代码默认值
`python`），此时 receipt 和任务命令都使用容器内的 `/usr/local/bin/python`；如果
显式填写，则必须是容器内的绝对路径。DeepMD/DPA4 的
`mlp_preflight_receipt` 仍然必须由同一镜像、同一解释器和同一模型生成，receipt
校验不会因为容器模式而放宽。

容器运行时设置在 GPU resources 文件的 `envs` 中，而不是主工作流配置中。必须
提供以下六个无凭据变量：

| 变量 | 要求 |
|---|---|
| `ION_CSP_MLP_CONTAINER_RUNTIME` | 计算节点上的绝对 Apptainer 可执行文件路径 |
| `ION_CSP_MLP_CONTAINER_IMAGE` | 计算节点上的绝对 `.sif` 镜像路径 |
| `ION_CSP_MLP_CONTAINER_ROOT` | 计算节点上的绝对 overlay/依赖根目录 |
| `ION_CSP_MLP_CONTAINER_PYTHONPATH` | 一个或多个以 `:` 分隔的绝对依赖路径 |
| `ION_CSP_MLP_CONTAINER_IMAGE_SHA256` | 镜像的 64 位十六进制 SHA-256 |
| `ION_CSP_MLP_CONTAINER_OVERLAY_SHA256` | 按 PYTHONPATH 顺序对 overlay 文件路径和内容计算的 64 位十六进制 SHA-256 |

任务会把固定的 `mlp_container_launcher.sh` 与 `mlp_opt.py` 一起暂存。启动器在
计算节点重新核对 runtime、镜像、依赖路径、镜像摘要和 overlay 摘要，然后使用
`apptainer exec --nv --cleanenv --no-home`，绑定依赖根目录和当前任务目录。它只
显式传入 `CUDA_VISIBLE_DEVICES`、`SLURM_JOB_ID`、`PYTHONPATH` 以及位于任务目录
下的 HOME、XDG、Torch、TorchInductor 和 Triton 缓存，避免污染共享 home 或跨任务
复用可写缓存。两个 Slurm/GPU 变量缺失或为空时启动器会 fail closed；PYTHONPATH
中的每个路径必须实际存在并位于 `ION_CSP_MLP_CONTAINER_ROOT` 下，因为适配器只绑定
这个根目录和任务目录。镜像与 overlay 摘要也会写入 preflight receipt，并在提交
前与 receipt 中的 provenance 逐项比对。
完整的无凭据 resources 示例见
[`config/example_remote_gpu_container_resources.yaml`](../config/example_remote_gpu_container_resources.yaml)。

### 本地 machine/resources

本地机器配置示例：

~~~yaml
batch_type: Shell
local_root: ./
remote_root: /absolute/path/to/ion-csp-tasks
context_type: LocalContext
remote_profile:
  symlink: false
~~~

CPU 资源示例：

~~~yaml
number_node: 1
cpu_per_node: 16
gpu_per_node: 0
group_size: 1
queue_name: local
~~~

GPU 资源示例：

~~~yaml
number_node: 1
cpu_per_node: 8
gpu_per_node: 1
group_size: 1
queue_name: local
~~~

建议为 CPU 和 GPU 分别保存资源文件。Shell + LocalContext 会直接在当前机器执行
任务；运行前必须确认该机器允许重计算任务，并且相关可执行程序已加入 PATH。

### 远程集群

远程集群通常使用 SSHContext，并将 batch_type 设置为实际调度器，例如 Slurm、
LSF、PBS 或 SGE。不要把真实密码提交到仓库；优先使用 SSH 密钥。

Shell + SSHContext 会通过 SSH 直接在远程主机执行任务，不经过调度器。如果远程
主机是集群登录/主节点，这会把 Gaussian、VASP 或 MLP 直接压在登录节点上。当前
代码会记录警告，但不会强制阻止。共享集群应选择正确的调度器 batch_type。

## EE模块使用

### 输入 CSV

CSV 至少需要以下列：

- SMILES
- Charge
- Refcode 或 Number，至少一个

示例：

~~~csv
SMILES,Refcode,Charge
[NH4+],AMMONIUM,1
O=C([O-])O,FORMATE,-1
~~~

Charge 必须是数值。程序会根据 SMILES 去重，并以 Refcode 或 Number 作为文件名。

### EE 阶段

EE 依次执行：

1. 0_convertion
   - RDKit 将 SMILES 转为 GJF
   - 按电荷建立 charge_* 文件夹
   - 可选复用中央数据库中的同 SMILES、同电荷离子
   - 通过 dpdispatcher 调用 Gaussian
2. 0_estimation
   - Multiwfn 读取 FCHK 进行静电势分析
   - 生成同名 JSON
   - 将 Gaussian LOG 最后一帧转为优化后的 GJF
3. 0_update_combo
   - 按 density、nitrogen 或 NC_ratio 排序
   - 复制候选 GJF/JSON 到 combo_n
   - 自动写入 combo_n/config.yaml 中的 gen_opt.species 和 ion_numbers

运行：

~~~bash
python -m ion_CSP.run.main_EE /absolute/path/to/ee_work_dir
~~~

### EE 输出

~~~text
<EE work_dir>/
├── ions.csv
├── config.yaml
├── 1_1_SMILES_gjf/
│   └── <csv stem>/
│       └── charge_*/
├── 1_2_Gaussian_optimized/
│   ├── charge_*/
│   ├── Optimized/
│   ├── sorted_density.csv
│   ├── sorted_nitrogen.csv
│   └── specific_NC_ratio.csv
├── structure_snapshots/
│   ├── initial/charge_*/<ion>/
│   └── optimized/charge_*/<ion>/
├── 2_density_combos/       # sort_by=density
│   └── combo_n/
│       ├── <ion>.gjf
│       ├── <ion>.json
│       └── config.yaml
├── main_EE_output.log
├── workflow_status.yaml
├── workflow_status.log
└── dpdispatcher.log
~~~

sort_by=nitrogen 或 NC_ratio 时，组合目录名相应变为
2_nitrogen_combos 或 2_NC_ratio_combos。

database_dir 为空时禁用中央库。如果启用，它应指向包含
3_For_CSP_module/charge_* 的数据库根目录。数据库视图使用可迁移的相对软链接，
migrate_database_copies 可迁移完全相同的旧副本，validate_topology 会在组合前验证
项目离子的 Gaussian 邻接图。命中规范化 SMILES 和电荷的离子会
复用已有 GJF/JSON，从而跳过 Gaussian。

每个离子的快照目录包含 `xy`、`xz`、`yz`、`isometric` 四张单图、一个
`*_multiview.png` 总览图和一个 `*_snapshot.json`。灰色实线表示 SMILES 预期键
在几何邻接图中存在；红色虚线表示预期键缺失；橙色点线表示几何中出现了额外键；
原子标签使用“元素+1-based 原子编号”。键宽反映 SMILES 键级，方便比较优化前后。
快照只按项目 CSV 生成，不为配对时链接进来的数据库离子复制文件。
对缺少原始 SMILES 的历史生产结构，可以显式使用 geometry-only 回填模式；标题会
显示 `GEOMETRY ONLY · no source SMILES available`，JSON 中的
`reference_source` 为 `geometry`、`topology_match` 为 `null`。这种图片只用于查看
几何推断的键，不能视为原始拓扑验证通过。

## CSP模块使用

### 输入目录

CSP 工作目录通常是 EE 生成的 combo_n：

~~~text
combo_1/
├── cation.gjf
├── anion.gjf
└── config.yaml
~~~

species 中的每个文件都必须位于 combo 根目录，并且能被 ASE/PyXtal 读取。

运行：

~~~bash
python -m ion_CSP.run.main_CSP /absolute/path/to/combo_1
~~~

### CSP 阶段和输出

| 状态名 | 功能 | 主要输出 |
|---|---|---|
| 1_generation | PyXtal 随机生成并用 Phonopy 原胞化 | 1_generated/primitive_cell/POSCAR_n |
| 1_optimization | MLP 批量优化 | 2_mlp_optimized/CONTCAR_n、OUTCAR_n |
| 2_read_mlp_density | 分子完整性检查和排序 | max_density/ 或 min_energy/ |
| 3_vasp_optimization | VASP 粗优化与精细优化 | 4_vasp_optimized/<结构>/fine/ |
| 3_vasp_relaxation | VASP 最终弛豫、导出和 VESTA 快照 | vasp_density_energy.csv、vasp_failures.csv、POSCAR、crystal_snapshots/ |

完整目录：

~~~text
<combo>/
├── 1_generated/
│   ├── generation.csv
│   └── primitive_cell/
├── 2_mlp_optimized/
│   ├── CONTCAR_n
│   ├── OUTCAR_n
│   ├── max_density/       # density 模式
│   ├── min_energy/        # energy 模式
│   └── primitive_cell/
├── 3_for_vasp_opt/
├── 4_vasp_optimized/
│   └── <筛选值_编号>/
│       └── fine/
│           └── final/
├── vasp_density_energy.csv
├── vasp_failures.csv
├── POSCAR
├── crystal_snapshots/
│   ├── final_snapshot_status.json
│   └── <POSCAR哈希>-<时间戳>/
│       ├── a.png
│       ├── b.png
│       ├── c.png
│       ├── a_screen.png、b_screen.png、c_screen.png
│       └── manifest.json
├── main_CSP_output.log
├── workflow_status.yaml
├── workflow_status.log
└── dpdispatcher.log
~~~

generation.csv 记录各空间群成功生成数及异常。实际生成结构数可能小于
num_per_group × space_groups_limit，因为部分空间群与给定分子/配比不兼容。

MLP 筛选会计算密度并读取 OUTCAR 中的 TOTEN。sort_by=density 时密度从高到低；
sort_by=energy 时能量从低到高。molecules_screen=true 时，只保留能够识别出原始
离子组成的结构。

VASP 阶段依次使用 INCAR_1、INCAR_2 和 INCAR_3。每个远端阶段会写入
ION_CSP_STAGE_STATUS。rough/fine 只是为 final 提供较好的重启状态：只要 VASP 写出了
可读的 OUTCAR/CONTCAR，就保留最后一帧，即使这两个中间阶段出现 ZBRENT、非零退出
或未正常结束。rough/fine 的离子力和 external pressure 不参与候选验收。真正的
fatal/正常结束检查、数值结果读取和拓扑筛选只在 final 阶段执行；如果中间阶段连
OUTCAR/CONTCAR 都没有，则无法进入 final 并写入 vasp_failures.csv。

rough 和 fine 使用 ISIF=8：固定晶胞形状，同时允许晶胞长度（整体尺度/体积）和离子
坐标变化。rough 使用 IBRION=3、SMASS=0.4 的阻尼动力学跨过初始陡峭区域，保留
EDIFF=1e-4；fine 使用 IBRION=1/RMM-DIIS 精修，保留 EDIFF=1e-6。
最后的 final 阶段使用 INCAR_3（默认 ISIF=3）放开晶胞形状，进行完整晶胞优化。
每个阶段的 CONSTRAINED_RELAXATION_HISTORY.tsv 记录压力和是否达到离子收敛，便于
在放宽门禁后评估结构稳定性。VASP 返回 exit 255 时默认自动重试最多两次，失败
输出会归档到对应阶段的 failed_attempts/，不会覆盖成功重试的结果。

如需进行严格离子收敛诊断，可设置 ION_CSP_REQUIRE_IONIC_CONVERGENCE=1；生产候选
筛选默认不设置该变量。ION_CSP_VASP_MAX_ATTEMPTS 可调整 exit 255 的重试次数。

### 本地 VASP 文件限额诊断（2.3.7）

2.3.7 新增仅在 `LocalContext + Shell` 且操作员显式设置
`ION_CSP_CAPTURE_VASP_DIAGNOSTICS=1` 时启用的元数据诊断；已冻结的 2.3.6 wheel
不含此功能，不能只改环境变量就声称已启用。默认 `mpirun … vasp_std` 命令保持不变。
启用时，MPI 每个 rank 的启动器在同一进程 `exec vasp_std` 前记录其 soft/hard
`RLIMIT_FSIZE`（字节），并恢复 Python 默认忽略的 `SIGPIPE`、`SIGXFZ`、
`SIGXFSZ` 为原生默认处理。`mpirun` 返回后、dpdispatcher 清理前，各阶段写入
`ION_CSP_VASP_LIMIT_DIAGNOSTIC.json`，只含限额、退出分类及已知 VASP 输出文件的
阶段相对路径和字节数；不复制文件内容、POTCAR 或任意文件名。失败重试时标记随
`failed_attempts/` 归档。

`candidate_at_limit` 仅表示留存文件的大小与记录的 soft limit 相同，不能证明
哪个写入文件描述符触发了 `SIGXFSZ`；若文件在扫描前已被删除，标记会给出
`offender_unconfirmed`。使用本功能前须安装并验签 2.3.7 core wheel，并与平台 runner
及 profile 的精确哈希配套；仅凭旧 2.3.6 wheel 不得重新提交科学任务。

最终 POSCAR 从 Final_Ions_Check=true 的结构中按 Final_Density 选取最大值，并复制：

~~~text
4_vasp_optimized/<结构>/fine/final/CONTCAR
  → <combo>/POSCAR
~~~

若根目录已有 POSCAR，程序会先将其备份为 POSCAR.bak.<时间戳>。

复制 Final CONTCAR 成功后，默认通过 VESTA 在独立的虚拟显示上生成沿 a、b、c
三个晶轴观察的 PNG。`manifest.json` 记录根 POSCAR 的 SHA-256、原子数、VESTA
可执行文件和每张图的哈希；`final_snapshot_status.json` 指向当前结果或明确记录
制图失败原因。相同 POSCAR 已有完整且哈希匹配的图时会复用。没有通过 Final
拓扑检查的候选、或所选 Final CONTCAR 未能导出时不生成新图，状态文件标为
`no_exported_final_poscar`，且不会把旧 POSCAR 或旧图片关联到本次结果。
制图失败不会改变已选中的根 POSCAR。

服务器需要 VESTA GUI、`xvfb-run`、`xwininfo`、ImageMagick `import` 和 XTest
库。VESTA 路径可在 `vasp_processing.vesta_executable` 中指定，或设置
`ION_CSP_VESTA_BIN`；若该 VESTA 安装需要额外动态库，可设置
`ION_CSP_VESTA_LIBRARY_PATH`。程序也会查找工作区的
`.local/opt/vesta-3.5.8/VESTA-gui` 稳定安装。已有 `~/.VESTA/VESTA.ini`
会原样保留；缺失时程序仅用 VESTA 安装目录中的默认 INI 初始化一次。可通过
`vasp_processing.vesta_snapshots: false` 关闭自动制图。

为已有 `<combo>/POSCAR` 补图时，可运行：

~~~bash
python -m ion_CSP.backfill_vesta_snapshots /workplace/home/yangze/results --workers 4
~~~

命令只扫描 combo 根 POSCAR，不扫描 `stable/` 或 `4_vasp_optimized/` 中的输入。
正在运行 CSP 的 combo 会暂缓处理；汇总与逐项状态保存在 results 根目录的
`vesta_snapshot_backfill.json` 和各 combo 的 `final_snapshot_status.json`。任务中断后
重跑同一命令会通过 POSCAR/PNG 哈希复用已经完成的图。若需等待正在运行的 CSP
进程结束后自动补图，可随后运行 `--launch-watcher`。
回填结束后可运行同一命令加 `--audit`，核对根 POSCAR、快照目录、三张 PNG
及其哈希；审计结果保存到 `results/vesta_snapshot_audit.json`。

## 日志与断点续跑

每个工作目录包含：

| 文件 | 内容 |
|---|---|
| main_EE_output.log / main_CSP_output.log | 主工作流详细日志和异常栈 |
| main_EE_console.log / main_CSP_console.log | 后台脚本或任务管理器的 stdout/stderr |
| workflow_status.log | 阶段状态变化 |
| workflow_status.yaml | 各阶段状态和运行次数 |
| dpdispatcher.log | 仅在实际调用 run_submission 时写入对应计算目录；纯实例化/解析不创建 |

阶段状态包括 INITIAL、RUNNING、SUCCESS、FAILURE 和 KILLED。再次运行同一工作流时：

- SUCCESS 阶段自动跳过
- FAILURE、KILLED、RUNNING 或 INITIAL 阶段重新执行
- 某阶段失败后，修复环境或输入，再运行同一命令即可续跑

如果修改了已成功阶段的配置，工作流不会自动发现配置变化。最安全的做法是使用
新的工作目录。确需在原目录重跑时，应先备份 workflow_status.yaml，再把目标阶段
及其所有下游阶段设为非 SUCCESS。

EE 的 update=true 会在常规阶段循环结束后再次运行组合更新，因此首次执行时
0_update_combo 的 run_count 可能为 2，这是当前实现行为。

## Python API使用

### EE

~~~python
from ion_CSP.log_and_time import get_work_dir_and_config, merge_config
from ion_CSP.run.main_EE import DEFAULT_CONFIG, main

work_dir, config = get_work_dir_and_config()
for module in ["convert_SMILES", "empirical_estimate"]:
    config[module] = merge_config(
        default_config=DEFAULT_CONFIG,
        user_config=config,
        key=module,
    )

main(work_dir, config)
~~~

### CSP

~~~python
from ion_CSP.log_and_time import get_work_dir_and_config, merge_config
from ion_CSP.run.main_CSP import DEFAULT_CONFIG, main

work_dir, config = get_work_dir_and_config()
for module in ["gen_opt", "read_mlp_density", "vasp_processing"]:
    config[module] = merge_config(
        default_config=DEFAULT_CONFIG,
        user_config=config,
        key=module,
    )

main(work_dir, config)
~~~

当前 main 签名是 main(work_dir, config)。不要导入 src.main_EE/src.main_CSP，也
不要使用旧的 main(script_name, work_dir, config) 三参数形式。可直接运行：

~~~bash
python docs/example_usage_EE.py /absolute/path/to/ee_work_dir
python docs/example_usage_CSP.py /absolute/path/to/combo_1
~~~

## MLP 后端与元素限制

默认 deepmd 后端使用包内 model/model.pt。该模型只支持 H、C、N、O。当前 deepmd
任务实现固定发送包内 model.pt；配置中的 mlp_model 主要用于 DPA4 和 MatterSim
后端。

包含其他元素的结构可以考虑：

- dpa4
- dpa4_ion_ft
- mattersim

这些后端通常使用独立 Python 环境，并通过 mlp_python 指定计算节点上的解释器。
核心控制端的 `pyproject.toml` 和 `environment.yml` 对科学 Python 包使用最低版本约束；
`uv.lock` 仍是可复现的精确核心解析结果，修改最低版本后必须重新解析并验证该锁文件。
默认 DeepMD 工作节点也必须使用独立环境；受支持的组合为
`deepmd-kit[torch]==3.2.0`、`torch==2.11.0`、`triton==3.6.0`，
这三个包以及其 CUDA runtime 是精确的运行时/ABI 配对，不能单独提升其中一个组件。
可在计算节点创建环境：

~~~bash
conda env create -f environment-mlp.yml
conda run -n ion-csp-mlp python -m pip check
~~~

仅导入 DeepMD 不足以确认其可用于晶胞优化。首次部署或环境/模型变化后，必须在
Slurm/PBS 等调度器分配的计算节点上，按 [部署指南](delivery.md#mlp-节点)
使用 `--probe-poscar` 执行真实的力、应力和一步优化验收，将 JSON receipt 放到
控制端，并将 `mlp_python` 和 `mlp_preflight_receipt` 配置为与该记录一致的绝对路径。
DeepMD/DPA4 若缺少合格 receipt，会在复制大量 POSCAR 或提交 dpdispatcher 任务前失败。

Torch 2.11 仍有一个只影响 `torch.jit.script` 的低风险告警
`GHSA-rrmf-rvhw-rf47`；ion_CSP 的 MLP 运行器不调用该 API。MLP 模型必须来自
可信来源并校验摘要，不要加载不可信的 PyTorch/DeepMD 模型文件。DPA4/MatterSim
一般将 mlp_workers 设置为 1，避免同一 GPU 重复加载多个大模型。
详见 DPA4_BACKEND.md 和 MATTERSIM_BACKEND.md。

VASP 提交会从结构元素动态发现并按 POSCAR 元素顺序拼接
src/ion_CSP/param/POTCAR_<元素>。Git 历史中的 H、C、N、O 与 JLU_184 的
PBE/PAW_PBE.52 势库逐字节匹配（忽略换行格式）。当前计算环境已从同一势库部署
POTCAR_B，因此 BNx 可以进入 VASP；该 B 势文件已确认许可并随项目分发。其他新增势文件仍受 VASP 许可约束并默认由 `.gitignore` 阻止提交，必须逐个确认授权。缺失势会在
远程提交前明确报错，不会生成少元素的错误 POTCAR。

## 故障排除

### ModuleNotFoundError: ion_CSP

确认已经在当前 Python 环境安装项目：

~~~bash
cd /path/to/ion_CSP
python -m pip install -e .
python -c "import ion_CSP; print(ion_CSP.__file__)"
~~~

### 找不到 config.yaml

配置文件必须准确位于：

~~~text
<work_dir>/config.yaml
~~~

文件名不是 config.json，也不能通过 --config 指向其他位置。

### Multiwfn not found

EE 仅在实际进行 ESP 或 LOG→GJF 转换时检查 Multiwfn_noGUI 或 Multiwfn。只重建组合或运行 CSP 不需要 Multiwfn。确认执行 EE 分析的
的环境 PATH 中存在其中一个：

~~~bash
command -v Multiwfn_noGUI
command -v Multiwfn
~~~

### phonopy not found

Phonopy 由 CSP 主进程直接调用：

~~~bash
command -v phonopy
python -m pip show phonopy
~~~

### Gaussian/VASP 无输出

优先检查：

1. dpdispatcher.log
2. main_EE_output.log 或 main_CSP_output.log
3. machine/resources 的 context_type、batch_type 和 remote_root
4. 计算节点 PATH 中的 g16、formchk、mpirun、vasp_std
5. 调度器队列、CPU/GPU 和 module_list 配置
6. 每个结构目录中的 ION_CSP_STAGE_STATUS 和根目录 vasp_failures.csv

如果日志含 ZBRENT: fatal error，不能把现有 CONTCAR/OUTCAR 直接当作已收敛结果。
先核对 ION_CSP_STAGE_STATUS、ISIF 和离子坐标是否实际变化。rough 的
EDIFF=1e-4 是有意的效率设置，不应把通用的“减小 EDIFF”提示机械套用到所有失败。
VASP 6.3 的 rough/fine 预优化使用 ISIF=8（rough IBRION=3，fine IBRION=1），
final 使用 INCAR_3 的无约束晶胞优化。
rough/fine 只负责保留重启帧，final 才须通过正常结束和致命错误检查；离子拓扑
检查保持为独立硬条件，Fine_Ions_Check/Final_Ions_Check=False 的结构不会被导出为
最终高密度候选。

### MLP 候选少于 n_screen

molecules_screen=true 时，离子结构改变的晶体会被排除。如果仍有至少一个有效结构，
当前阶段会记录警告并将全部有效结构送入后续步骤；零个有效结构才会报错。应先检查
详细日志和结构质量，再根据情况增加生成数量、降低 n_screen，或在明确接受结构
变化的前提下关闭 molecules_screen。

### 修改配置后没有重新计算

workflow_status.yaml 中的 SUCCESS 阶段会被跳过。使用新工作目录，或备份状态文件
后将受影响阶段及其下游阶段改为非 SUCCESS。

## 最佳实践

1. 首次接入机器或集群时使用前台 python -m 命令。
2. 对 EE、每个 combo 和每次模型实验使用独立工作目录。
3. 提交前检查 folders、ratios、ion_numbers 的顺序和电荷平衡。
4. 小规模设置 num_per_group、space_groups_limit、n_screen 验证全链路后再放大。
5. 不在共享集群登录节点使用 Shell + SSHContext 跑重计算。
6. 不把 SSH 密码、私钥或许可证信息写入仓库配置。
7. 保留 workflow_status.yaml、主日志、dpdispatcher.log 和排序 CSV。
8. MLP 只用于预筛选；最终结构和排序应以 VASP/DFT 结果及人工检查为准。
