# 在 vLLM-Ascend 中启用 rsinner

这是针对 vLLM-Ascend 0.34.0rc1 快照 `f76408ca`、vLLM 0.34.0+empty 的可选集成。运行时只增加一个布尔开关。需要使用打过补丁的镜像或源码。原始镜像没有声明这个参数。

| 启动配置 | 行为 |
| --- | --- |
| 省略或 `false` | 不导入 rsinner，不改 Worker 扩展和模型方法。之前显式指定的其他扩展仍按原配置加载。 |
| `true` | 按已解析的执行模式注册 rsinner Worker 扩展。缺少依赖、已有不同的 Worker 扩展或配置不兼容时，明确报错。 |
| 字符串、数字或 null | 拒绝，避免把字符串 `"false"` 当成开启。 |

**开关在引擎启动时生效。** 开启后，还需由可信控制器选择执行点和验证输入，再显式提交或回滚候选。禁止将源码、内部 RPC 或日志数据库开放给外部请求方。没有目录监听或 HTTP 上传接口。更改开关需重启引擎，已绑定方法的更新和恢复可以在同一进程内进行。

## 构建和启动

在 rsinner 工程根目录构建派生镜像。构建过程将补丁应用于镜像内的 vLLM-Ascend 源码，并离线安装 rsinner。基础镜像应已在本机。

```bash
docker build --pull=false --network=none -f integrations/vllm-ascend/Dockerfile \
  -t vllm-ascend:rsinner .
```

已有独立的 Ascend 源码树时，可先在那棵树里运行 `git apply --check /path/to/rsinner/integrations/vllm-ascend/platform.patch`，确认匹配后再运行 `git apply`。控制端和所有 Worker 需安装相同版本的 rsinner。未修改 vLLM 核心。补丁对应的路径和字段会随 Ascend 版本变化。

在满足下表条件的现有启动命令上加入一个参数。如已经有 `--additional-config`，把该键并入原 JSON。

```bash
--additional-config '{"enable_rsinner":true}'
```

例如下面的命令只演示 Eager 引擎的启动配置。使用受控的隔离环境，配合自有控制器完成热更实验。普通 `vllm serve` 进程不会自行创建控制器。

```bash
vllm serve /model --enforce-eager --no-enable-prefix-caching \
  --additional-config '{"enable_rsinner":true}'
```

Python 接入时，同样把 `additional_config={"enable_rsinner": True}` 传给原有的引擎构造参数，无需再设置 `worker_extension_cls`。基础镜像和模型仍须满足原本的启动条件。

| 路径 | 开关接受的配置 | 更新范围 |
| --- | --- | --- |
| Eager | `enforce_eager=True`、图关闭、TP=1、独立 DP 副本 | 按实例绑定显式选择的 `forward` 或 `compute_logits`。要验证 Attention、MoE 或 LM Head，必须选中真实执行的方法。 |
| 解码图 | V2、`FULL_DECODE_ONLY`、DP=1、TP=1 或 2、关闭异步调度、图规格为 [1] 或 [1,2] | 已选解码层输出的分批量重捕获、预热、复用和恢复。安装时还会检查真实图管理器及捕获清单。 |

两条路径均要求关闭前缀缓存、推测解码、外部 KV 传输、EP、SP、EPLB 和弹性 EP，PP、PCP、DCP 均为 1。其中部分限制是此次开关的验证边界。原有的手动接入和合成拓扑测试仍然保留。开关不会自动关闭性能选项或调整并行度。八卡 EP、DSpark 等历史专用实验不能直接套用。

## Eager 控制器

单个同步 `vllm.LLM` 优先参考[离线会话](ascend-session.md)，可以省去手写执行点清单、门控和校验回调。以下接口适用于自行提供内部回放和状态管理的宿主。

`NPUPlatform` 在确定执行模式和 Worker 类型后选择扩展。vLLM 0.34 会修改 Worker 类的继承关系，因此每个 RPC 都会核查接收实例的开关与扩展类型。即使同进程稍后新建了关闭开关的实例，继承的方法也拒绝执行。

下面是宿主接入的核心步骤。宿主首先在入口关闭时用原生方法建立可信基线，在独占会话内调用 `open_eager`。完整的 CPU 示例见 [ascend_switch_cpu.py](../examples/ascend_switch_cpu.py)。

```python
from rsinner.ascend import open_eager
from rsinner.bindings import NATIVE

# sites 由宿主根据实际模型生成，每项包括 path、method、type。
initial = {
    "host": {"model": model_revision, "sites": sites},
    "slots": {name: {"source": NATIVE, "deps": []} for name in sites},
}
loop = await open_eager(
    engine, "fresh.sqlite", initial,
    gate=gate, probe=verify_one, snapshot=read_settings,
    install=restore_settings, invalidate=reset_transient_state,
)
try:
    base = loop.head
    candidate = await loop.apply(base, {"attention": trusted_source})
    # 评测后需要撤回时，创建一笔反向事务。
    await loop.restore(candidate, base)
    history = loop.history()
finally:
    loop.db.close()
```

- `engine` 使用 AsyncLLM 的控制接口。宿主 `gate` 提供停止准入、排空、同步及重新放行。正常调度暂停时，`verify_one(dp, version, kind)` 需要通过宿主的独立内部路径向对应副本回放，返回含布尔 `ok` 的证据。此时直接向暂停的公共生成队列发请求可能一直等待。
- 首次绑定仅接受原生透传。初始回放、候选提交前、显式恢复和异常撤销后均验证实际命中与宿主输出。初始回放还核对进程身份和宿主状态。可指定 `width` 使用 [BatchedReplay](../rsinner/parallel.py)，此时回调接口为 `probe(ranks, version, kind, probe_id)`，每份结果都需要携带对应进程的身份。
- 使用新数据库文件。SQLite 记录基线证据、版本源码、事务决定、每个进程的回执与回放结果。发生 `RecoveryRequired`、失联或取消时保持外部入口关闭，检查持久版本与未决记录并重建。具体方法见[固定拓扑与逐副本回放](parallel.md)。
- 候选以宿主权限运行。只允许无副作用的可信代码。执行表回滚无法撤销任意权重、缓存、全局对象或原生库的原地修改。当前接入使用并行分支的验证策略，不包含独立安全分支的全部检查。

## 复测

**无需分配设备的 CPU 路径。** 只读挂载驱动库供依赖导入。脚本使用真实的参数解析器、AscendConfig、平台开关函数与 WorkerWrapperBase。为解析 CLI 默认值指定 CPU 设备类型，模型使用随机权重 Qwen3MoE。通信、拓扑与调度由测试替身提供，未启动 EngineCore。

```bash
docker run --rm --network none --cpus=3 --memory=6g \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
  -e VLLM_PLUGINS= -e OMP_NUM_THREADS=2 -e HF_HUB_OFFLINE=1 \
  vllm-ascend:rsinner python /opt/rsinner-src/examples/ascend_switch_cpu.py
```

预期结果为关闭 → 开启 → 关闭的实例检查通过，解码图扩展完成注册。三种方法分别更新和恢复。错误倍率和 NaN 均被拒绝，撤销后与基线的完整 logits 逐元素相等，未决事务数为零。测试数据库在内存中。

**解码图设备路径。** 在已经取得两张空闲设备使用权的隔离容器内，挂载 Qwen3.5-4B 到 `/model`，将结果目录挂载到 `/results`。脚本在指定层插入改变输出的标记，并注入故障。仅在独占实验引擎运行。

```bash
export HF_HUB_OFFLINE=1 VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_WORKER_MULTIPROC_METHOD=spawn ASCEND_USE_FIA=1
python /opt/rsinner-src/examples/replica_probe.py --tp 2 --native-only
python /opt/rsinner-src/examples/replica_probe.py --tp 2 --enable-rsinner --db /results/switch.sqlite
python -m rsinner.replica_audit /results/switch.sqlite
```

`--enable-rsinner` 是实验脚本的参数，脚本只通过 `additional_config` 开启能力。vLLM 命令行使用上文的 JSON 开关。省略脚本的两个模式参数时仍使用原有的显式扩展注入。历史图实验的数据见[验证式热更新](verified-updates.md)，新镜像尚未完成真实 NPU 图验证。
