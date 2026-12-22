# DeepSeek-V4.1-Flash 安全更新的性能复测

目标是在保留八卡路径、数值证据和撤销验证的条件下缩短事务。仅适用于 [DS4.1 图外探针](dsv41-safety.md)。这些选项不会自动修改通用 vLLM、SGLang 或图内适配器。

## 基线与变更

历史基线取自提交 f79dd1d 的五次正常更新，中位数为 7.480 秒。第 4 轮的两次重放合计 5.166 秒，三次资源快照合计 2.253 秒，余项约 62 毫秒。首次更新另含一轮初始基线登记。切换 RPC 是完整事务的一部分，不应与整笔事务直接比较。回滚另做一次恢复前资源确认。

| 环境变量 | 默认值 | 可选值和含义 |
| --- | --- | --- |
| `DS_REPLAY_CONCURRENCY` | 1 | 1、2、4、8。分组并发向不同 DP rank 提交，每卡一个请求。任一请求失败则取消并等候同组其他请求，停止下一组，保持隔离 |
| `DS_HASH_WORKERS` | 0 | 0 使用原 SHA-256。1 至 8 按 8 MiB 顺序读取，用 CPU 线程池并行计算各块 SHA-256，再按顺序对格式、布局与分块摘要计算 SHA-256 |
| `DS_DEVICE_COMPARE` | 0 | 1 先在原设备上以 uint8 视图逐字节比较。完全相等时只回传一份算摘要，不同则记录两份摘要并使用原始 logits 采样 |

资源扫描仍覆盖注册投影的每个字节。按块模式的输出格式为 `rsinner-blocks-v1`，与原格式不同，不能混用基线。每卡最多保留约 (线程数 + 1) × 8 MiB 的在途主机块，另计框架分配和非连续张量的临时副本。没有用指针或版本计数替代内容检查。

三个选项均写入版本清单与验证契约。新记录还把每次原始 logits 摘要纳入提交前的严格比较。若并发改变了数值顺序、触发未覆盖路径或导致输出漂移，应保留失败证据，使用新进程组单独诊断。不要以切换诊断模式规避失败。旧记录仍按原契约审计。

## 在已分配的八卡测试环境中复测

先按[环境说明](dsv41-safety.md)准备镜像、只读模型和独占进程。使用新前缀运行。下列命令测组合方案，默认方案请将三个值设为 1、0、0。

```bash
cd /lab
source lab2/env.sh
mkdir -p results/ds-opt
export DS_RUN=results/ds-opt/combined
export DS_REPLAY_CONCURRENCY=8 DS_HASH_WORKERS=4 DS_DEVICE_COMPARE=1
test ! -e "$DS_RUN.sqlite" && test ! -e "$DS_RUN.log" || exit 1
python -u -m examples.dsv41_start > "$DS_RUN.log" 2>&1 || exit 1
grep -E '^(CONFIG |READY |DS7 )' "$DS_RUN.log" > "$DS_RUN.records"
python -m examples.audit_dsv41 "$DS_RUN.sqlite" > "$DS_RUN.json" || exit 1
python -m rsinner.safety_audit "$DS_RUN.sqlite"
```

按 1、2、4、8 路分别测重放，再单独改哈希线程和设备比较，最后看组合效果。每种设置重新登记基线，保留 .sqlite、.records 和源码版本。审计确认五轮应用与恢复、四个故障注入、两笔复核及最终 head 后再比较延迟。检查不同会话的原始 logits 序列和 token 是否一致。

`metrics.apply` 和 `metrics.restore` 的 `wall_ms` 是各五次完整事务的中位数。`resources_ms` 含 RPC 往返。`resource_sync_ms`、`resource_parameters_ms` 和 `resource_projection_ms` 分别统计同步、参数检查、投影读取与摘要。每次快照先取该项跨卡最大耗时，再在同一笔事务内累加。最慢的卡可能不同，各子项中位数不能相加当作总时间。

## 独立检查 CPU 开销

在安装了 PyTorch 和 NumPy 的环境中执行以下命令，无需 NPU 和模型。

```bash
python -m examples.bench_validation --mib 256 --repeats 9
python -m unittest discover -s tests -p "test_tensor_validation.py" -v
```

一次 CPU 容器实测使用镜像 d85708de25c6、PyTorch 2.10.0+cpu、4 CPU 配额、2 个 Torch 线程。预热后正反序交替取 9 次中位数。256 MiB 张量原始摘要 128.172 ms，1、2、4 线程分块分别为 128.600、64.642、32.935 ms。对同值 BF16 张量 [6, 129280]，计算两份摘要为 1.527 ms，先逐字节比较再计算一份为 1.387 ms。仅说明这组 CPU 操作的成本，未计入设备传输、推理、同步和端到端事务。
