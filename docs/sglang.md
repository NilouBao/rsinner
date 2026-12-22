# 常驻前向热更新实验

## 接入模型方法

同一个进程可以在前向的多个位置独立切换逻辑。是否生效取决于真实的执行路径是否经过已绑定的 Python 方法。采样入口本身无法替换先前已执行的 Attention 或 MoE。投影位置因框架而异，部分实现从采样入口调用投影，部分实现直接使用权重矩阵。要看调用命中和张量变化。

| 方法 | 默认发现规则 | 修改范围 |
|---|---|---|
| attention | `self_attn.forward` 或 decoder 层的 `self_attention` | 一个完整自注意力调用 |
| mlp / moe | `mlp.forward`，按有无 `experts` 区分 | 一个前馈模块，含 MoE 块的输出 |
| lm_head | `LogitsProcessor._compute_lm_head` | 输出投影，绕过单独调用 lm_head.forward 的假设 |

默认跳过视觉分支，每类只选择首次匹配。传入 `sites=["attention:model.layers.0.self_attn", "moe:model.layers.1.mlp", "lm_head"]` 可选择特定路径，前提是模型存在这些方法。可用 `session.available` 查看识别结果，`session.sites` 查看实际绑定。发现规则只覆盖已知结构。命中一个 MoE 块不能证明其内部每个专家都运行了。

1. 常驻 Engine 启动一个本地调度进程。使用 Engine 的启动钩子，在这个子进程的 `Scheduler.ingest_requests` 上接入私有 Pipe。宿主源文件不变。控制器只支持单线程、同步、非流式的独占调用。
2. 调度循环等最后一个 batch 清理完毕，再处理控制消息。切换前同步设备、清理前缀和循环状态缓存、再次同步。保持权重驻留。每次变更都清缓存，包含只改 LM Head 的情况。
3. 每个实例方法只绑定一次。候选工厂接收依赖并返回 `fn(original, record, *args, **kwargs)`。prepare 构建受影响节点，activate 一次交换整张执行表，控制器持久化提交决定后才确认 commit。已知构建失败走 abort。评测未通过则以 restore 新建反向事务。
4. 出现超时、回执丢失、版本或参数地址漂移时阻止后续调用。可用 `restore(version, verify=callback)` 校验恢复结果。回调接收会话和事务耗时，必须返回 True。若回调失败，会话被隔离并记录失败原因。省略回调只验证控制状态和驻留身份。当前启动器要求新数据库，未实现故障后自动重放。已提交的代码在首次推理时报错时也可能需要重启。

```python
# 在有 __main__ 保护的脚本中运行。opts 参见 examples/sglang_probe.py。
from rsinner.sglang import Session

def run(model_path, opts):
    session = Session(model_path, "fresh.sqlite", model_id="my-checkpoint", **opts)
    try:
        base = session.head
        def replay(engine):
            return engine.generate(input_ids=[67, 23, 55, 11],
                                   sampling_params={"temperature": 0, "max_new_tokens": 3})["output_ids"]
        expected = replay(session)
        patch = """def build(deps):
    def forward(original, record, *args, **kwargs):
        result = original(*args, **kwargs)
        record("executed")
        return result
    return forward
"""
        version, ms = session.apply({"attention": patch})
        output = replay(session)
        snap = session.snapshot()
        session.record(tokens=output, hits=snap["calls"], signals=snap["signals"])
        if snap["signals"].get("attention") != "executed":
            raise RuntimeError("attention did not run")
        session.restore(base, verify=lambda engine, ms: replay(engine) == expected)
    finally:
        session.close()
```

## 复现步骤

在已获授权且设备空闲的隔离容器中运行。镜像标签 `lmsysorg/sglang:cann9.2.0-950-B061`，镜像 ID 前缀 `7dad98fc9b8f`，SGLang 0.5.21、torch 2.13.0、torch_npu 2.13.0、CANN 9.2、Python 3.12、单卡 Ascend 950DT。独占一个调度进程，TP、PP、DP 均为 1，禁用图回放、torch.compile 和调度重叠。先加载镜像提供的 CANN、算子和 ATB 环境。使用新的数据库文件名。

```bash
export PYTHONPATH="$PWD" HF_HUB_OFFLINE=1 SGLANG_HOST_IP=127.0.0.1
export ASCEND_USE_FIA=1 OMP_NUM_THREADS=4
python examples/tiny_moe.py /lab/tiny
python examples/sglang_probe.py --db moe.sqlite --model /lab/tiny --synthetic
python -m rsinner.audit moe.sqlite > moe.json
python examples/sglang_probe.py --db dense.sqlite --model /model --options '{"mamba_ssm_dtype":"bfloat16"}'
python -m rsinner.audit dense.sqlite > dense.json
```

随机权重的 Qwen3MoE 有两层、8 个专家，每个 token 选择 2 个专家。真实 Qwen3.5-4B 权重只读挂载到 /model，使用语言分支。两个实验均输入 [67, 23, 55, 11]，贪心生成三个 token。探针把目标隐藏输出置零并记录替换前后的最大绝对值，或把 token 42 的 logit 强制设为 10000。此类破坏性标记只能用于隔离的验证环境。每次生成都检查各方法的调用增量。单独验证后再做联合切换，以免投影的强制标记掩盖上游效果。

审计工具只读打开本次探针的 SQLite，校验快照摘要、版本链、受影响方法、事务阶段、回执、故障撤销、实际调用、输出恢复和待处理事务。它不运行候选源码。数据库由同一控制器写入，无法防御恶意修改者重写整份记录。PID 和参数地址摘要用于识别重启或重新分配，不验证权重内容。模型标识由调用者提供。真实实验应另存权重文件、镜像和依赖版本的摘要。

## 2026-12-22 实测

最终两次实验均禁用 Radix 缓存。每次运行 10 个请求，覆盖一次基线、一次注入构建失败后的复测、三次单独变更及各自恢复、一次联合变更及恢复。每个请求的三个方法各被调用 3 次。每次查到 6 份源码快照、71 条事件、0 个未决事务，4 次恢复后的输出都等于初始输出。独立运行之间允许更换进程。

| 证据 | Qwen3.5-4B 真实权重 | Qwen3MoE 随机权重 |
|---|---|---|
| 基线与每次恢复的 token | 220, 16, 15 | 471, 705, 831 |
| 单独置零 Attention | 220, 16, 15 | 585, 153, 412 |
| 单独置零 MLP 或 MoE | 220, 16, 24 | 471, 336, 1007 |
| 单改 LM Head 或三处同时改 | 42, 42, 42 | 42, 42, 42 |
| 调度进程 PID / 参数张量数 | 6763 / 627 | 7848 / 21 |
| 4 次应用的中位数 | 5.42 ms | 4.98 ms |
| 4 次恢复的中位数 | 5.11 ms | 4.70 ms |
| 初始和最终版本前缀 | cea48b6b9150 | ca037322b191 |

Qwen3.5-4B 绑定第 3 层 self_attention 和第 0 层 mlp，层号从 0 开始。单改 Attention 时 token 没有改变，但最后一次调用记录的隐藏输出最大绝对值从 2.296875 变为 0。Qwen3MoE 绑定第 0 层 self_attn 和 mlp，两处单改的最大绝对值分别从 0.310546875、0.0322265625 变为 0。每个进程内参数名称与地址的摘要未发生变化。实验验证了方法调用和恢复，没有验证任意新内核、模型精度或吞吐提升。

耗时按控制端单调时钟计量，包含事务规划、排空、同步、清缓存、IPC 和 SQLite 写入，未包含模型加载、事务返回后的驻留身份检查和验证推理。样本数很小。以每组 8 次成功事务的事件时间戳估算，开始到 inspect 回执的中位数分别为 1.57 ms 和 1.23 ms，inspect 到 prepare 为 0.88 ms 和 0.86 ms。这些区间混合了日志、通信和设备操作，无法单独归因于清缓存。应优先分段计时和缩短暂停区间，保留提交决定的持久化顺序。

### 未通过的实验与对照

首次开启 Radix 缓存时，Qwen3.5-4B 在 Attention 恢复后虽然版本一致，输出却变为 220, 15, 87。该轮判为失败。关闭后在三个独立进程中完成了全流程。再次分别开关缓存，各做 10 次原样推理及 10 次等价函数切换或恢复后的推理，均未复现偏差。根因尚未定位。为减少复用状态，当前会话默认禁用 Radix 缓存，探针在每次恢复后都强制校验输出。仍需扩大请求和重复次数。

可在上述 dense 命令中更换数据库路径，增加 `--control`，并在 `--options` 中显式指定 `"disable_radix_cache":false` 或 `true`。对照模式输出 CONTROL 统计，独立于完整探针的审计格式。

## 下一步

| 优先级 | 优化 | 需要通过的验证 |
|---|---|---|
| 1 | 将候选预检和构建前移，缩短暂停时间。对经过审核的纯输出投影变更保留前缀缓存，上游改动默认清理 | 冷热前缀对照、首个请求延迟、暂停时间的 P50 和 P95、相同输入的 logits 差异 |
| 2 | 在独占流量期间增加候选试跑，失败后恢复快照，设备异常时切换到新进程 | 错误形状、非有限值、超时、异常退出、重放已提交版本 |
| 3 | 将多 Rank 回执与真实的 TP、EP 同步屏障连接，对不同分片维护独立方法清单 | 注入单 Rank 准备或激活失败，验证整组一致恢复和不接收混合版本请求 |
| 4 | 按依赖区域失效编译产物、重新捕获图，验证后切换。权重布局、通信拓扑或原生扩展 ABI 改动走重启 | 对预填充和逐 token 解码分别验证实际命中，检查旧图释放、显存峰值和恢复耗时 |

只允许可信的无副作用候选。候选拥有宿主进程权限，执行表回滚无法撤销对外部权重、缓存、全局对象或文件的原地修改。当前没有对公网提供热更新入口，不应让不可信请求调用该接口。
