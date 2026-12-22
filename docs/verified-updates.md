# RSInner 验证式热更新

本文介绍离线独占模式。控制器拥有一组 Worker，并独占所有请求入口和版本库。仅接收受信任的候选。启动模型后不能新增执行点、改变权重布局或改变进程拓扑。涉及这些改动时请重建进程组。

## 双卡实测 · 2026-12-22

在 2 × Ascend 950DT 上运行 vLLM 0.34.0+empty、vLLM-Ascend 0.34.0rc1（镜像 ID 前缀 d85708de25c6）。V2 模型执行器，TP=2，单副本，使用 `UpdatableGraph` 和 `FULL_DECODE_ONLY`。4 组通过，每组 199 条事件、20 笔事务。两次启用 EP 的实验均在首次事务之前失败。

| 组 | 模型与策略 | 冷更新 ms | 缓存更新 ms | 恢复 ms | 结果 |
|---|---|---:|---:|---:|---|
| A | Qwen3.5-4B，按批量重捕获 | 863.626 | 140.667 | 145.783 | 通过 |
| B | 相同权重，重捕获全部解码规格 | 968.109 | 142.094 | 146.088 | 通过 |
| C | 随机 Qwen3MoE，H=512 | 686.573 | 40.900 | 42.377 | 通过 |
| D | C 开启 EP | — | — | — | 初始化报错 561002 |
| E | 随机 Qwen3MoE，H=1024，开启 EP | — | — | — | 基线推理报错 507011 |
| F | E 关闭 EP | 682.933 | 39.976 | 41.242 | 通过 |

各行是独立进程组。时间为控制端总耗时中位数，包含两种批量的验证。冷更新 3 次（单规格、双规格、单规格），缓存更新 4 次，显式恢复 8 次。每种配置只跑一次实验序列。模型加载和初始捕获不计入单笔时间。结束时部分 Worker 超出 vLLM 退出宽限期，由执行器发送 SIGTERM，控制器正常退出。实验期间所有已通过组的 Worker 身份和参数地址保持不变。

**如何看性能。** 只取需要改一个批量的两次冷更新，A 和 B 的中位数分别为 845.352、941.557 ms，局部重捕获耗时低 10.2%。同时改两个批量时，两边都重捕获两个图。比较 A 中完全相同的 `attention@1` 候选，被淘汰后重捕获一次用时 827.078 ms，后续 4 次复用中位数 140.667 ms。缓存命中时，阶段耗时中位数中，图准备仅 0.348 ms，验证占 129.888 ms。首次预热本身用了 965.662 ms。预热把准备成本移到了空闲窗口。样本量较小，只能说明本轮更新成本。没有测推理吞吐量，也不能直接对比旧单卡实验中未包含验证的切换时间。

**如何确认回滚。** 每组有 8 次候选提交、8 次显式恢复、1 次预热、3 次预期撤销和 2 次图淘汰。共 32 次显式恢复及 12 次故障撤销，4 组结束均回到初始版本，未决事务均为 0。每次恢复检查原图实例、两种批量的全部生成 token，以及每个 Rank 最后一步第一行隐藏状态的 SHA-256。每组共 21 轮事务内验证，另有 1 轮初始基线。每轮两种批量各有 3 次解码回放。输入 token 为 [67, 23, 55, 11]，批量 2 使用两条相同输入，贪心生成 4 个 token。

- A 组扫描出 42 个可选入口，实际绑定第 3 层 self_attn 和第 0 层 mlp（从 0 开始）。两卡各有 354 个参数张量，Worker PID 为 270 和 271。候选在原方法输出上增加图内计数并将张量置零。生成 token 仍是 [220, 16, 15, 15]，被修改规格的隐藏状态摘要却发生变化。未修改规格的图对象、输出保持一致。该验证仅证明已绑定的图内操作确实生效，不代表可以替换任意内核或保持精度。
- 故障分别发生在 Rank 1 准备前、Rank 0 已激活而 Rank 1 未激活时，以及控制端主动拒绝候选时。A 的部分激活回执中，两卡版本前缀分别为 `3fe232` 和 `d40914`，撤销后均为 `d40914`。真实设备掉线、进程崩溃及通信中断后的自动恢复不在本次实测范围。
- 两个随机模型均为 2 层、8 个专家、每个 token 选择 2 个专家。D 的分发算子要求 H 在 [1024, 8192]。E 已完成图捕获，但初始请求遇到 `Execution_Error_UB_CQE (EI0018)`，数据库中事件数为 0。相同权重关闭 EP 后 F 通过。E 已安装扩展，无法据此定位错误根因。新增的 `--native-only` 对照入口可完全省去 Worker 扩展，本轮只跑了该入口的本地模拟测试。
- 另在 CPU 上用真实 Transformers 模型对 Attention 方法做内存中的源码改动模拟。只绑定第一层时识别出 2 个图槽，报告第二层漏绑。展开 `attention:*` 后两层共命中 4 个图槽，安装文件保持原样。

**审计边界。** 原始 C、F 库来自不同模型宽度，但旧清单未含模型配置，导致执行表版本号相同。请按实验编号、库文件摘要和版本号联合检索。实测后新增模型配置摘要、维度、精度与可选的 `checkpoint_revision`，并在激活前核对实际重捕获范围、缓存和淘汰记录。新的回执校验已离线重放四份数据库。配置摘要与新校验接入经过本地测试，尚未重新上卡。未传入权重修订号时，相同配置和路径中的权重内容变化仍不能自动识别。

## 1. 从文件改动找到执行点

[discovery.py](../rsinner/discovery.py) 统一枚举常见的 Attention、MLP、MoE 和输出投影入口。默认跳过视觉模块。路径中的层号从 0 开始。短名称选首次匹配，显式路径选中一层，通配符展开同类层。不能重复选择同一方法。

```python
from rsinner.discovery import inventory, resolve, SourceWatch
catalog = inventory(model)
sites = resolve(catalog, ["attention:*", "ffn"])
watch = SourceWatch(model)  # 在绑定包装函数前建立基线
# 修改已索引的源文件后
report = watch.scan(manifest)
```

- vLLM Eager Worker 通过 `rsi_discover`、`rsi_watch`、`rsi_scan` 操作常驻模型。SGLang 会话指定 `index_sources=True` 后可调用 `session.scan()`。图扩展用 `rsi_graph("discover")` 枚举。图槽名还含批量后缀，例如 `attention@1`。源文件报告按方法定位，图版本需明确选择目标批量。
- 在 `GraphReplica(..., index_sources=True)` 安装前检查各 Rank 的原始源码摘要和方法索引。随后 `replica.scan()` 检查磁盘，`replica.scan(revisions={绝对路径: 新文件字节})` 也能模拟改动。各卡对版本、影响范围及修改内容的报告需一致。扫描不触发发布。这个多卡扫描入口在实机实验后接入，已用本地模拟 Worker 验证。
- 报告中的 direct 表示直接命中，affected 包含执行表中声明的传递消费者。修改同一类方法可能命中多个层。unbound 表示没有绑定，unknown 表示无法定位行，opaque 表示缺少可读的 Python 实现。
- 支持静态方法调用、同模块辅助函数和候选工厂内的字面量依赖 `deps["kernel"]`。原有声明保留。动态分发、装饰器生成的代码、间接导入、原生算子和跨文件全局状态仍需人工审核。扫描只覆盖建立索引时已知的文件，不能作为自动执行新代码的许可。使用 `loop.preview` 复查依赖，之后以明确的可信 patch 提交。

## 2. 状态和输出一起验证

[StatePolicy](../rsinner/state.py) 在 `Loop(..., state=policy)` 中启用。回调可以同步或异步。

| 回调 | 约定 |
|---|---|
| snapshot() | 返回 JSON 可序列化的稳定设置，禁止返回张量和临时计数器 |
| install(saved) | 恢复宿主设置，成功返回 True。控制器再次读取并核对 |
| invalidate(changed) | 同步设备并使可复用的 KV、前缀或循环状态失效，成功返回 True |
| verify(version, kind) | 在流量隔离期间执行内部见证请求，返回布尔值或含布尔 ok 的指标字典 |

每次变更先保存原设置。候选激活后执行见证请求，成功后持久化提交决定。失败则全组撤销、恢复设置、清理临时状态、重新验证原版本。前后两次验证的独立结果写入 events。旧版本也未通过、回执丢失、超时或被取消时保留 pending，阻止继续变更。不得在原进程组上强制清锁。

状态策略只覆盖宿主登记的状态。图实验禁用前缀复用、异步调度、投机解码和跨请求会话，仅在固定离线请求全部结束后做同步和版本核验。该适配器检查进程、Worker 和参数地址，并由图选择操作恢复执行版本。没有复制 KV、HCCL 或权重内容，也没有实现任意有副作用代码的逆操作。图实验的身份检查只适用于同一进程生命周期。

## 3. 多 Rank 提交

[GraphReplica](../rsinner/replica.py) 使用 vLLM 的 collective_rpc。每轮所有 Rank 都必须报告同一事务、操作、候选摘要和缓存顺序，并保持各自的 Worker 身份。分片可以有不同的参数地址。

1. 关闭外部入口并检查当前状态。
2. prepare 在每个 Rank 单独构建执行表、检查缓存是否命中。
3. 所有 Rank 的准备回执一致后才进入 materialize，防止部分 Rank 等待其他 Rank 尚未进入的图捕获通信。
4. 核对 materialize 与准备投票是否一致、实际捕获范围和缓存状态是否符合预期。activate 后先执行验证，再决定 commit 或 abort。确认提交或恢复后才恢复外部调用。

Worker 明确返回的失败与失联采用不同路径。已知的单 Rank 失败可以集体撤销。通信状态未知、捕获期间发生设备错误时停止使用整组 Worker，防止延迟到达的激活请求与撤销竞争。

## 4. 按解码图规格重捕获

新版图适配器以执行点和批量规格共同决定失效范围。例如 `attention@1` 改变后只重捕获批量 1 的完整解码图。批量 2 的图对象和对应的事件、工作区、句柄、注意力参数继续使用原版本。重捕获时核对共享输出缓冲区身份。只在明确的捕获窗口执行图候选，短预填充不会因为形状相同就误入候选路径。

粒度是完整的解码图规格。尚不支持在一个已捕获图内部就地替换单个算子，也未覆盖任意动态合批、PIECEWISE、预填充图或跨节点执行。

## 5. 将准备开销移到空闲窗口

下例使用新的[严格验证策略](safety.md)。旧实验中的置零候选只用于诊断，严格模式会拒绝它。

```python
from rsinner import Loop
from rsinner.replica import GraphReplica
replica = GraphReplica(engine, 2, ["attention", "ffn"], batch_size=2, max_banks=3)
loop = Loop("new.sqlite", replica, replica.manifest, state=replica.verified_policy(), timeout=180)
base = loop.head
patch = {"attention@1": "def build(d): return lambda x, marker: x + 0."}
replica.precompile(patch)
target = await loop.prewarm(base, patch)
assert loop.head == base
applied = await loop.apply(base, patch)
assert applied == target
await loop.restore(target, base)
```

预编译只缓存 Python 代码对象，候选工厂仍需在 Worker 构建。预热占用独立的排空窗口，生成候选图后释放暂存事务，保持旧版服务逻辑。预热不保证下一次命中，缓存容量不足时可重新捕获。缓存按最近使用顺序淘汰，固定保留初始图和当前活动图。限制的是版本数量，显存占用随模型、批量与图池变化。

## 复现及审计

沿用[上次图实验](aclgraph.md)的 vLLM-Ascend 镜像和权重。在已取得双卡使用权、配置好 Ascend 环境的独占容器内运行。每个实验使用新的数据库。随机 MoE 模型只用于验证路径。测试候选会主动把模块输出置零，请勿接入真实流量。

```bash
export PYTHONPATH="$PWD" HF_HUB_OFFLINE=1 VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_WORKER_MULTIPROC_METHOD=spawn ASCEND_USE_FIA=1
python examples/replica_probe.py --tp 2 --db selective.sqlite
python examples/replica_probe.py --tp 2 --full --db full.sqlite
python examples/tiny_moe.py ./moe512
python examples/tiny_moe.py ./moe1024 --hidden-size 1024
python examples/source_probe.py --model ./moe512
python examples/replica_probe.py --tp 2 --tiny --tiny-path ./moe512 --db moe.sqlite
python examples/replica_probe.py --tp 2 --tiny --tiny-path ./moe1024 --db wide.sqlite
python -m rsinner.replica_audit selective.sqlite > selective.json
```

EP 仍在排查。确认设备健康后，先运行 `python examples/replica_probe.py --tp 2 --tiny --tiny-path ./moe1024 --ep --native-only` 作为不安装扩展的对照。原生通过后，再把 `--native-only` 替换为 `--db ep.sqlite`。出现设备错误后停用该进程组，检查运行环境和设备健康状况。

[实机脚本](../examples/replica_probe.py) 使用同一事务序列验证准备失败、部分激活失败、候选输出被拒绝、预热、单规格和联合更新、容量淘汰、重复切换与回滚。 [审计工具](../rsinner/replica_audit.py) 只读检查 SQLite，无需安装 vLLM 或执行候选。wall_ms 为调用总耗时，gate_ms 包含排空和验证，capture_ms 是 materialize 阶段的集体调用耗时，verify_ms 是两种批量下的验证和取证耗时。这些区间互相包含，不应相加。
