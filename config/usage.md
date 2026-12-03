# 模板配置文件使用

`complete_config.yaml` 列出 EE 和 CSP 的全部常用参数；`simple_config.yaml`
保留完整串联 EE→CSP 所需的实际选择，其余安全参数使用代码默认值。它仍显式
限制生成规模（`num_per_group` 和 `space_groups_limit`），避免把示例意外放大到
完整 230 个空间群。

使用时：

1. 复制其中一个模板到工作目录并命名为 `config.yaml`。
2. 将所有 `machine`、`resources` 占位路径替换为本机或集群上的实际路径。
3. 不使用中央预优化离子库时，将 `database_dir` 保持为空字符串。
4. `folders`、`ratios` 和 `ion_numbers` 必须按相同的离子顺序填写。
5. `target_dir` 留空时，组合输出到工作目录下的 `2_<sort_by>_combos/`；
   非空相对路径按 EE 工作目录解析，也可以填写绝对路径。

主工作流固定读取 `<work_dir>/config.yaml`，不支持 `--config` 参数。机器和
资源配置文件本身可以使用 YAML 或 JSON；主工作流配置必须使用 YAML。

启用 Slurm Apptainer MLP 时，在 `gen_opt` 中设置 `mlp_container: true`，并省略
`mlp_python` 以使用容器内的 `/usr/local/bin/python`。此模式要求 GPU
resources 文件使用 `SSHContext` + `Slurm` machine、`gpu_per_node: 1`，并在 resources 的 `envs`
中提供绝对路径的 `ION_CSP_MLP_CONTAINER_RUNTIME`、
`ION_CSP_MLP_CONTAINER_IMAGE`、`ION_CSP_MLP_CONTAINER_ROOT`、
`ION_CSP_MLP_CONTAINER_PYTHONPATH` 和 64 位十六进制的
`ION_CSP_MLP_CONTAINER_IMAGE_SHA256`、`ION_CSP_MLP_CONTAINER_OVERLAY_SHA256`。
最后一个摘要由 `mlp_container_overlay_digest.sh` 对 PYTHONPATH 下的 regular files
计算；示例中的全零值必须替换。DeepMD/DPA4 仍须配置与容器解释器和模型
一致的 `mlp_preflight_receipt`；无凭据 resources 示例见
[`example_remote_gpu_container_resources.yaml`](example_remote_gpu_container_resources.yaml)。
PYTHONPATH 中的每个路径也必须位于 `ION_CSP_MLP_CONTAINER_ROOT` 下；启动器会在
计算节点核对镜像摘要、依赖路径以及非空的 `CUDA_VISIBLE_DEVICES` 和
`SLURM_JOB_ID`，不满足时直接失败。

完整说明见 [`docs/usage.md`](../docs/usage.md)。

## Template configuration files

Copy `complete_config.yaml` or `simple_config.yaml` into the work directory as
`config.yaml`, then replace every `machine` and `resources` placeholder. Keep
`database_dir` empty when no central optimized-ion database is available. The
workflow always reads `<work_dir>/config.yaml`; it does not accept a `--config`
option. See [`docs/usage.md`](../docs/usage.md) for the complete guide.
