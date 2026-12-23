# 固定拓扑与逐副本回放

本分支用于离线、独占、单控制器实验。目标是在既有通信组内切换可信代码，并验证每个相关进程的执行结果。改变并行度、迁移权重、在线扩缩容和重分配专家需要重新部署。

## 选入口

| 入口 | 范围 | 已验证的内容 |
| --- | --- | --- |
| `VLLMAdapter.install(initial)` | Eager 宿主显式调用插槽 | 八进程 Gloo，含 TP、DP、EP、PCP、DCP、PP、SP 的合成算例 |
| `VLLMAdapter.install(initial, methods=True)` | 独立 DP 副本，TP=PP=PCP=DCP=1，关闭 EP、SP 与前缀缓存 | 8 进程 CPU Transformers 小型 Qwen3MoE 前向，Attention、MoE 和 LM Head |
| `GraphReplica` | 单 TP 组，DP=PP=PCP=DCP=1，独占解码图 | 新协议在主机侧模拟测试通过。旧版 TP2、EP 关闭的 NPU 数据可复核。新版 NPU、EP 图内更新仍待验证 |
| `lab2/drive.py` | 旧 DeepSeek 图外采样实验的升级路径，TP × DP | 定向探测每个 DP 副本。历史 8 卡数据只命中 rank 0，尚未复跑新版 NPU 路径 |

没有改动 SGLang 单进程入口。跨节点通信、断网恢复、EPLB、弹性 EP 和动态 KV 布局没有完成实机验证。控制器拒绝弹性 EP 和 EPLB。识别某种分组并不自动赋予宿主替换该组算子的能力。

## 身份与提交

1. 控制器从引擎的 `parallel_config` 推导全体进程，按 DP、PP、PCP、TP 排列，TP 最快变化。总数为 DP × PP × PCP × TP。DCP 复用已有进程。开启 EP 时，同一个 PP 阶段的 DP、PCP、TP 成员组成专家组。
2. 每个 worker 用 vLLM 的全局通信组取得 rank，检查各子组的成员及顺序。每条事务回执携带 rank、布局摘要、成员摘要、PID 和 worker UUID。摘要用于一致性检查，无法抵御恶意 worker 伪造证据。
3. 安装清单包含上述维度、EP、SP 和 KV 交错粒度。版本哈希及图缓存键随之变化。控制器持久化进程身份。重新打开数据库仍校验成员。旧数据库只做离线审计，请用新数据库启动。
4. DP > 1 时客户端必须能访问全部 EngineCore。通过 `call_utility_all_async` 收集各引擎结果。遗漏、重复、混组、不可知的提交回执或身份漂移会保持隔离。显式拒绝与输出校验失败走撤销，再验证原版本。若回滚校验失败，同样需要隔离。
5. 收到 `RecoveryRequired` 后保持外部入口关闭，核实 SQLite 的 head 与 pending。按持久化版本重建完整进程组及宿主状态，校验后使用 `confirm_restart()`。旧进程仍存活或无法恢复宿主检查点时，不应重开流量。图实验与 lab2 使用全新会话。

## 宿主接线

下面的示例适用于独立的 Eager DP 副本。宿主提供 `engine`、独占入口 `gate`、含执行点和源码的 `initial`、每个副本的原生基线，以及检查点回调。完整可运行示例见 [parallel_probe.py](../examples/parallel_probe.py) 的 `model_trial`。

```python
from rsinner import Loop
from rsinner.parallel import Replay
from rsinner.vllm import VLLMAdapter

adapter = VLLMAdapter(engine, gate=gate)
manifest = await adapter.install(initial, methods=True)

async def verify_one(dp, version, kind):
    # 由宿主实现可信内部前向。外部队列始终关闭。
    result = await run_internal_probe(dp)
    return {"ok": bool(compare_to_reference(result, baseline[dp]))}

replay = Replay(adapter.topology, adapter.replay_counts, verify_one,
                local={site: None for site in manifest["slots"]})
policy = replay.policy(snapshot=read_settings, install=restore_settings,
                       invalidate=reset_transient_state)
loop = Loop("fresh.sqlite", adapter, manifest, state=policy)
```

- `snapshot` 返回可序列化的稳定设置。不要把活跃计数和设备张量当作设置。恢复及清理回调必须明确返回 True。
- `observe` 读取所有 worker 的累积计数 `counts`、版本、身份及分组证明。`probe(dp, version, kind)` 在外部入口关闭时向指定副本送验证请求，返回带布尔 `ok` 的 JSON 字典。必须真实比较输出，推荐额外记录误差、摘要及非有限值统计。DP 只返回 True 无法通过。
- `Replay(local={"attention": None, "head": 1})` 要求当前 DP 组全员命中 attention，且仅 PP 的 stage 1 命中 head。跨 DP 路由的专家用 `shared={"expert_3": {4, 5}}` 明确指定所有者，整个回放周期都要覆盖。专家归属由接入方通过模型分片信息提供。
- 直接调用 AsyncLLM 时，暂停的调度器无法直接完成内部请求。需独立的可信验证通道，或像 lab2 一样在严格单客户端模式下短暂恢复内部调度，在 finally 再排空。不要在存在外部调用者时使用后一种办法。
- 任意自定义 adapter 如未绑定 `Topology`，仍使用原有接口。该接口无法独立判断宿主是否少声明整个进程组。仅在可控的本地测试中采用。

## 独立 DP 副本的分批验证

默认的 `Replay` 仍逐副本回放。仅当每个 DP 副本独占一个进程、没有 EP 或 SP，且宿主能向指定副本同时发起独立前向并等待全部结束时，才可换成以下实现。普通 AsyncLLM 的共享入口不能直接当作分批验证通道。

```python
from rsinner.parallel import BatchedReplay

replay = BatchedReplay(adapter.topology, adapter.replay_counts, probe_batch,
                       sites=manifest["slots"], width=4)
policy = replay.policy(snapshot=read_settings, install=restore_settings,
                       invalidate=reset_transient_state)
```

1. 宿主实现 `probe_batch(ranks, version, kind, probe_id)`，向本批每个指定进程发送一次带批次标识的验证请求。在执行前向的进程中读取本地身份与当前版本，并把输入对应的完整输出与可信基线比较。不得在控制器端用预期身份填充回执。
2. 回调返回列表，每项带 `rank`、`pid`、`worker`、`version`、`probe_id`、`result`。结果字典至少含布尔值 `ok`。先检查有限性。遇到 NaN 时记录 `finite=False`、`delta=None`，禁止把非有限浮点数写入 JSON。
3. 每批前后核对全组累计计数和身份。所有目标执行点均须在相应进程上命中，批次外不得命中。输出不符时撤销并复验，回执缺失、重复、身份变化或批次未确认时保持隔离。全批命中只能证明该时间段发生了调用，输入与输出的对应关系须由宿主保证。
4. `replay_counts()` 只检查方法绑定及执行证据。事务前后仍要通过 `method_counters()` 读取参数地址等资源信息。地址摘要不能检测原地修改权重。分批验证不能代替数值比对。

## 复测

在仓库根目录执行 `python -m unittest discover -s tests -v`。八进程脚本需 Linux、PyTorch Gloo 和本次适配的 vLLM 0.34.0。实验使用 vLLM-Ascend 0.34.0rc1 镜像中的 CPU 环境，无需挂载加速卡。

```bash
export PYTHONPATH=$PWD OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export TORCH_DEVICE_BACKEND_AUTOLOAD=0 HF_HUB_OFFLINE=1 GLOO_SOCKET_IFNAME=lo
python examples/parallel_probe.py
python examples/parallel_probe.py --model /tiny
for width in 1 2 4 8; do
    python examples/parallel_probe.py --model /tiny --replay-width "$width"
done
```

第一条实验命令运行十种拓扑。每组覆盖正常提交、主动恢复、数值错误、7∶1 部分激活及提交回执丢失。后两项需把本地小型 Qwen3MoE Transformers 权重挂到 /tiny，采用 8 个独立 CPU 前向进程，逐元素比对原生 logits，并注入倍率错误和 NaN。省略 `--replay-width` 走原有串行接口，显式传 1 走单副本分批接口。不要使用 Python -O。

测试沿用 vLLM 的分组函数，以 Gloo 构建实际子组，用进程管道模拟 EngineCore 传输。SP 使用显式的合成配置与序列分片算例。该实验不运行 NPU 图、HCCL 或在线调度器。
