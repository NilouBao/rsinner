# rsinner

面向常驻推理进程的优化实验内环，Python 3.10+，核心仅使用标准库。独立实现，设计参考 RSInfer 502a47a 的 ChangeSet、Planner、Coordinator 和 Unit Runtime。无需安装 RSInfer。当前面向隔离的离线实验，单个控制器独占一个引擎和一份 SQLite 数据库。

新版入口见[验证式热更新](docs/verified-updates.md)。包含执行点与源文件扫描、宿主状态检查点、提交前见证请求、多 Rank 准备投票、按批量重捕获、图预热与缓存淘汰。新版 TP 实验使用 `GraphReplica`，旧版单卡实验保留作为对照。升级时控制器与所有 Worker 需要同步更新，避免混用不同的回执格式。

并行接入见[固定拓扑与逐副本回放](docs/parallel.md)。vLLM 适配器从引擎配置获取完整成员，并逐阶段检查实际通信组。新安装请使用 `await adapter.install(initial)`。多进程版本要求宿主提供校验策略，DP 多副本还需逐副本执行证据。旧数据库可离线审计，请为新实验创建独立数据库。

## 快速验证

在本目录运行

```powershell
python demo.py
python -m unittest discover -s tests -v
```

demo 启动两个 CPU Worker。输入 5 时，kernel 从 x+1 改为 x+3，forward 对结果乘 2。故意改变输出以观察候选被拒绝后恢复基线。预期 12 → 16 → 12。demo 使用临时库，结束后自动清理。正式实验请传入持久路径。

## 使用内环

```python
from rsinner import Loop

loop = Loop("experiment.sqlite", adapter, initial)
base = loop.head
patch = {"kernel": "def build(d): return lambda x: 1 + x"}
target, affected = loop.preview(base, patch)
candidate = await loop.apply(base, patch)
# 在同一独占实验会话中运行目标框架的真实评测
metrics = await evaluate()
loop.record(candidate, **metrics)
if not metrics["accepted"]:
    await loop.restore(candidate, base)
print(loop.history())
loop.db.close()
```

initial 格式见 demo.py。host 由接入者填写框架版本、模型及权重摘要、硬件、依赖、并行拓扑和执行模式。版本号为完整清单的 SHA-256。当前实现不自动探测环境。数据库保存完整源码清单、变更范围、各阶段时间戳、Rank 回执、事务决定、评测记录。没有自动清理或外部权重备份。重新打开已有库时以持久化 head 为准。

- 每个执行点提供 build(deps) 工厂，返回可调用对象。显式 deps 构成有向无环图。更改源码时只构造该节点及传递消费者。新增节点、改变宿主或图形拓扑请重新部署。未声明的全局引用不会被追踪。
- 仅加载可信代码。Worker 使用 exec，拥有宿主完整权限。不要向不可信调用者开放 RPC。工厂必须无外部副作用。可变权重、缓存、流和通信域由宿主持有，通过调用参数传入。不能依靠替换函数恢复已修改的外部状态。
- Adapter.pause 必须禁止新请求、排空所有请求和异步设备任务。broadcast 必须覆盖整个预期 Rank 集合并等待所有响应。无法确定交付状态时抛出 ConnectionError 或 TimeoutError。resume 只在一致性确认后放行。实现接口见 rsinner/control.py。
- 提交前异常走 abort，恢复原执行表。提交决定和 head 在同一 SQLite 事务中落盘。提交后效果差时用 restore 创建反向变更，仍保留完整历史。Identity 只证明注册表版本，必须另做实际路径探针与精度验证。
- 遇到 RecoveryRequired、进程崩溃或任务取消，外部调度器应保持流量隔离，停止旧进程组。读取 loop.version(loop.head)，用该清单初始化全新进程组，重连同一数据库，调用 await loop.confirm_restart() 核对所有 Rank 并解除事务锁，再由宿主恢复流量。该方法不能证明旧进程已退出。不要在未隔离的原组上清锁。

## 前向执行点与 SGLang

旧实验的 `lab2/plugin.py` 只接入采样入口。编辑磁盘上的 Attention、MoE 或 LM Head 实现后，常驻进程不会自动重新导入这些文件。新接口 `EagerBindings` 在常驻模型实例上绑定指定的方法，后续只切换执行表。每个方法可以调用原实现、包装原实现，或用签名和输出契约兼容的候选取代它。先绑定，再更新。

SGLang 0.5.21 的离线适配器使用独占的 `Session`。可分别指定 Attention、MLP、MoE 与输出投影，支持联合事务和按版本恢复。详见[接入、实测与限制](docs/sglang.md)及[离线审计工具](rsinner/audit.py)。

## vLLM-Ascend 接入原型

单卡离线使用 [Session](docs/ascend-session.md) 自动发现方法、建立原生基线、预览变更、验证完整 logits、按版本回滚，再用 `python -m rsinner.session_audit` 核对 SQLite 记录。新版会话已在 CPU 模型和模拟同步宿主上跑通，真实 NPU 路径待验。

使用[原生配置开关](docs/ascend-switch.md)时，在带有本仓补丁的 vLLM-Ascend 镜像中加入 `--additional-config '{"enable_rsinner":true}'`。默认关闭，按执行模式注册 Eager 或解码图 Worker 扩展。可信控制器仍需显式绑定、验证并提交候选。下面的手动接入方式继续保留。

### ACL Graph 解码图实测

[双卡图更新与回滚实验](docs/verified-updates.md) 在 vLLM-Ascend 0.34.0rc1 V2 的 `FULL_DECODE_ONLY` 模式下，支持按解码批量 1、2 选择性重捕获、预热、复用和回滚。Qwen3.5-4B 和两种随机 MoE 模型的 TP=2 实验覆盖了准备失败、部分激活、验证拒绝。EP 开启后基线失败，尚未验证 EP 热更新。

[原单卡实验](docs/aclgraph.md) 采用整组重捕获。仅更新 Python 方法无法改变已捕获图。两种实验使用独立的 `GraphExtension` 和固定输入，均在模块返回的张量上插入候选操作。通用 Eager 适配器仍拒绝图模式。动态批次、跨请求缓存、并发负载和设备故障恢复仍需单独验证。

### 按实例绑定模型方法

`await adapter.install(initial, methods=True)` 使用 `model_runner.get_model().named_modules()` 解析 `host.sites` 的路径、类型和方法名。当前允许单进程或独立 DP 副本，要求 Eager、关闭前缀缓存、TP=PP=PCP=DCP=1、关闭 EP 与 SP。支持 `forward` 和 `compute_logits`。该入口与基础插槽安装二选一。宿主负责阻止并发准入、排空设备、清理其余可重用状态。使用 `adapter.method_counters` 核对各进程的执行点命中。

在下述 vLLM-Ascend 镜像内使用同一个随机 Qwen3MoE 小模型运行 `PYTHONPATH=/lab OMP_NUM_THREADS=2 VLLM_PLUGINS= HF_HUB_OFFLINE=1 python examples/vllm_methods_cpu.py`。真实 WorkerWrapperBase 注入扩展，CPU Transformers 负责前向。Attention、MoE、LM Head 分别置零后完整 logits 均有变化，三次恢复后均与基线逐元素相等。基线首 token 为 471，三次修改后分别为 585、471、0。MoE 修改未改变首 token。这里未验证 vLLM EngineCore、多卡或图模式下的前向方法替换。

### 镜像实验

镜像 `quay.io/ascend/vllm-ascend:v0.34.0rc1-a5-openeuler`，镜像 ID 前缀 `d85708de25c6`，vLLM 0.34.0+empty，vllm-ascend 0.34.0rc1。将实验工程映射到 /lab，Qwen3.5-4B 只读映射到 /model。

| 阶段 | token ID | 执行点累计调用数 | 控制端耗时 |
|---|---:|---:|---:|
| 基线 | 11 | 1 | — |
| 替换 | 42 | 2 | 3.085 ms |
| 回滚 | 11 | 3 | 2.908 ms |

CPU 实验中 PID 和 723 个参数张量的地址摘要保持一致。真实 vLLM WorkerWrapperBase.init_worker 将扩展注入自定义 CPU Worker，模型前向由 Transformers 完成。直接调用 Worker 方法，未经过 EngineCore 传输。候选主动提高 token 42 的 logit 用来验证路径命中。该数字不衡量优化收益。时间不含模型加载和推理，不能外推到 NPU。

在上述无设备容器内用 `PYTHONPATH=/lab OMP_NUM_THREADS=4 VLLM_PLUGINS= HF_HUB_OFFLINE=1 python examples/cpu_probe.py` 重现。需要只读挂载宿主驱动库供 torch_npu 导入。单卡脚本 [npu_probe.py](examples/npu_probe.py) 使用离线 LLM.generate 与 collective_rpc，仅适用于独占的同步实验进程。运行前必须在节点取得有效租约并确认设备空闲。

### 多进程采样热更实验

独立实验适配器见 [lab2/drive.py](lab2/drive.py) 和 [lab2/plugin.py](lab2/plugin.py)。在单请求、8 × Ascend 950DT 上用 DeepSeek V4.1-Flash 进行 158 次候选下发和 59 次显式恢复。切换位于图外的采样入口。43 次恢复有后续请求，其余 16 次仅确认执行表和版本。只验证了已接入的候选分支。实验脚本与离线报告工具依赖指定模型、镜像和原始记录，仓库不包含模型、输入、原始日志、节点预约脚本及实验数据库。

旧实验六个就绪阶段共 93,120 次 sample 调用，全部来自 DP rank 0。新版驱动独立验证各 DP 副本，记录访问过的 rank 与输出摘要。尚需在目标 NPU 上验证新版驱动。

### 异步适配器

用于宿主独占、显式 Eager 的 AsyncLLM。多副本需要同一个客户端能够触达全部 EngineCore。部署前核对 vLLM、vllm-ascend、CANN 和模型版本，确认暂停期间 collective_rpc 和 host 验证通道可用。

1. 在控制端和所有 Worker 上安装本包（pip install .）。构造引擎时指定 worker_extension_cls="rsinner.vllm.WorkerExtension" 和 enforce_eager=True。
2. 在目标 ModelRunner 选一个无状态 Python 策略，例如预填充分块选择。为其注册名为 choose_chunk 的执行点，baseline 工厂返回现有等价逻辑。在调用处保留启动预热的默认路径，安装完成后通过注册表调用。示意如下。

```python
slots = getattr(self, "rsi_slots", None)
if slots is None:
    chunk = original_choose_chunk(length, limit)
else:
    chunk = slots.call("choose_chunk", length, limit)
```

3. 初始安装在无流量时进行。gate 是宿主实现的入口管理器，需提供异步 close_and_drain、assert_idle_and_synchronize 和 open。确保队列、流式请求、所有 Rank 的 NPU 流及通信都已完成。仅暂停调度不能保证这些条件。

```python
from rsinner import Loop
from rsinner.vllm import VLLMAdapter

adapter = VLLMAdapter(engine, gate=gate)
manifest = await adapter.install(initial)
# policy 由宿主实现，参见 docs/parallel.md
loop = Loop("ascend.sqlite", adapter, manifest, state=policy)
```

4. 确认基线实际命中执行点，做一次可观测的等价替换，检查各 Rank 调用计数、输出、PID、权重地址、NPU 内存和耗时，再恢复基线。Worker 扩展本身不会自动改写模型调用路径。RPC 外层超时应短于平台任务超时，超时后需由宿主隔离旧进程。

## 当前边界

不支持任意模块重载、已捕获图的原地改写、原生算子卸载、权重迁移、在线改变并行度或自动重启。切勿将 ACL Graph、编译缓存、HCCL 拓扑等操作包装成普通工厂。在线并发流量隔离与多卡故障恢复仍需实测。

参考 [vLLM Worker Extension](https://docs.vllm.ai/en/latest/api/vllm/config/parallel/)、[暂停语义](https://docs.vllm.ai/en/latest/training/async_rl/)、[ACL Graph](https://docs.vllm.ai/projects/ascend/en/main/developer_guide/Design_Documents/ACL_Graph.html)。
