# vLLM-Ascend 离线热更新会话

此入口在 [Ascend 原生开关](ascend-switch.md) 之上提供执行点发现、原生基线、影响预览、静态检查、完整 logits 核验、显式回滚和只读审计。针对单一同步 `vllm.LLM` 的 Eager 文本生成。现有异步控制器、多副本和图路径保持独立。

## 接入

使用本仓派生镜像。当前快照基于 vLLM-Ascend 0.34.0rc1。按模型选择有效 token ID，确保两次基线完全可复现。下面的片段在同步 LLM 所在的一个事件循环中执行。

```python
import asyncio
from vllm import LLM
from rsinner.ascend_session import Session

async def run(llm):
    session = await Session.attach(
        llm, "run-001.sqlite",
        sites=("attention", "ffn", "lm_head"),
        prompts=[[67, 23, 55, 11], [11, 55, 23, 67]],
        max_tokens=2,
    )
    try:
        print(session.sites)
        base = session.head
        patch = {"attention": """
def build(deps):
    def forward(orig, record, *args, **kwargs):
        record(1)
        return orig(*args, **kwargs)
    return forward
"""}
        print(session.preview(base, patch))
        candidate = await session.apply(base, patch)
        print(session.status())
        # 在此通过 session.generate(...) 运行独占的评测。
        await session.rollback(candidate, base)
        print(session.history()[-1])
    finally:
        session.close()

if __name__ == "__main__":
    llm = LLM(model="/model", enforce_eager=True, enable_prefix_caching=False,
              async_scheduling=False, additional_config={"enable_rsinner": True})
    try:
        asyncio.run(run(llm))
    finally:
        llm.llm_engine.engine_core.shutdown()
```

- 所有调用必须在同一线程、同一事件循环串行运行。会话独占 LLM。禁止绕过会话向原始 LLM 发请求。不得把候选源码和内部 RPC 暴露给公众。同步 `generate` 会阻塞当前事件循环。RPC 的超时不保证能中断卡死的同步设备操作。
- 使用新的 SQLite 路径。挂接前可用 `llm.collective_rpc("rsi_discover")` 查看可选位置。挂接后用 `session.catalog` 查看发现结果，`session.sites` 查看实际绑定。短名称只选首个匹配。指定层可用 `attention:model.layers.0.self_attn`，全选可用 `attention:*`。输出映射在模型根对象的 `compute_logits`，不保证经过独立的 `lm_head.forward`。
- `Session.attach` 先采集未绑定的原生基线，再以原生透传函数绑定并复验。每条输入单独贪心生成 `max_tokens` 个 token。每步都需经过 `compute_logits` 恰好一次。模型必须使用该方法，且输入和推理配置不能触发不确定输出。不会联网取模型或读取未声明的候选文件。
- `preview` 检查基线与依赖，解析候选语法，不运行工厂。候选仅允许一个 `build(deps)` 入口。禁止导入、写全局、已知原地操作等。此检查不能隔离恶意 Python。只运行同权限的可信代码。实际 `apply` 会重复检查并记录静态拒绝的原因和摘要。
- 更新在暂时关闭会话的公开调用时执行。同步设备并重置前缀缓存后，对比 token、逐次 logits 的形状、类型、全字节摘要与有限性，并验证所有绑定点在本轮回放中确实被调用。非有限 logits 会先记为失败，私有探针用零张量完成采样以便安全退出。事务验证结束后移除观测方法。若模型在输出词表上合法使用负无穷掩码，当前严格验证会拒绝接入。
- 默认 `verify_weights=True` 对模型参数和注册缓冲区的内容做完整摘要，可能有显著性能和内存开销。动态注册缓冲区发生变化也可能触发隔离。显式选择 `verify_weights=False` 时只核对驻留参数地址、参数项数量、进程与输出，无法发现所有同址写入。输入集、权重声明、基线摘要等会进入版本。可传入 `checkpoint_revision` 固定外部版本。
- 显式 `rollback(当前版本, 目标版本)` 只接受本会话已确认的版本。省略目标恢复启动基线。数值拒绝会尝试撤销并复验。若出现 `RecoveryRequired`、异常中止、资源漂移、回执丢失，保留证据并停止整个引擎。关闭会话只关闭控制入口和数据库，不能代替引擎退出。没有自动进程接管。
- 目前仅单进程拓扑、TP=DP=PP=PCP=DCP=1、无 EP/SP、无图、无推测解码、无外部 KV 传输、前缀缓存关闭。多副本继续用 `open_eager` 与逐副本回放。解码图继续用 `GraphReplica`。新会话接入了安全分支的静态规则与内容摘要，没有合并完整 SafetyPolicy 或独立冷启动复核。

## 复测与审计

在派生镜像内使用新数据库名。无设备 CPU 测试需挂载驱动库供运行环境导入。设置 `VLLM_PLUGINS=` 只适用于 CPU 替身实验，不要在 NPU 运行时禁用 Ascend 插件。

```bash
VLLM_PLUGINS= OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1 python /opt/rsinner-src/examples/ascend_session_probe.py --cpu --db /results/cpu.sqlite
python -m rsinner.session_audit /results/cpu.sqlite
```

CPU 版使用真实 WorkerWrapperBase、Ascend 平台开关、随机权重 Qwen3MoE 和本地模拟的同步宿主、拓扑与采样循环。额外的同址权重故障只在另一个一次性 CPU 实例执行。真实 NPU 入口需要独占空闲设备和已挂载的 Qwen3.5-4B 权重，仅在隔离实验环境使用。

```bash
HF_HUB_OFFLINE=1 VLLM_USE_V2_MODEL_RUNNER=1 python /opt/rsinner-src/examples/ascend_session_probe.py --model /model --db /results/npu.sqlite
python -m rsinner.session_audit /results/npu.sqlite
```

审计只读打开数据库，不执行候选。检查快照哈希、版本链、进程回执、阶段顺序、命中、输出摘要、资源记录和未决事务。无法从摘要重建张量或防止拥有写权限的人同时篡改全部凭据。测试通过仅说明指定输入的观测一致。
