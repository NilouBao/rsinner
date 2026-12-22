# vLLM-Ascend 解码图热更新实测

2026-12-22 · Ascend 950DT 单卡 · vLLM 0.34.0+empty · vllm-ascend 0.34.0rc1 · V2 · FULL_DECODE_ONLY

**只替换 Python 方法对已经捕获的解码图无效。** 在同一 Worker 内为新代码重新捕获整组解码图，并将图对象、输出缓冲区和后端参数一起切换，可以改变实际解码结果。保留原图后，回滚无需再次捕获。当前是隔离实验实现，未接入在线流量。

## 最终两组结果

同一版本保留批量 1 和 2 两个图规格。每次变更后分别请求这两种规格，每个请求输入 4 个 token、贪心生成 4 个 token。预填充产生首个输出，后 3 步走解码图。批量 2 同时传入两个相同的短提示，验证两行的生成 token 相同，记录最终解码隐藏状态第 1 行的摘要。

| 指标 | i · Qwen3.5-4B 真实权重 | j · Qwen3MoE 随机权重 |
|---|---:|---:|
| 全新候选，含两种规格重捕获，中位数 | 714.379 ms | 593.208 ms |
| 再次选择同一候选，中位数 | 5.459 ms | 4.055 ms |
| 回到原图，中位数 | 5.372 ms | 4.041 ms |
| 成功回滚 / 尝试 | 6 / 6 | 6 / 6 |
| 图回放次数 | 84 | 84 |
| 事务 / 事件 / 未决事务 | 12 / 98 / 0 | 12 / 98 / 0 |
| PID / 参数张量数 | 5180 / 354 | 5576 / 21 |
| 基线与最终版本前缀 | dd8f08cdb49a | eb84d6802a4f |
| 运行末尾相对基线的分配器保留显存增量 | 488 MiB | 654 MiB |

每组做 3 次新候选、3 次候选复用和 6 次回滚。控制端单调时钟覆盖一次 Loop 事务，包括准备、设备同步、状态检查、通信、SQLite 持久化和切换。首次应用包含完整解码图重捕获。耗时不含引擎初始化、随后的验证请求和后续离线审计。数值反映这次小样本实验，不能外推吞吐或生产延迟。显存指标取 torch.npu.memory_reserved() 首尾差值，包含分配器缓存，不能直接归为图本身占用。

### 各次应用耗时

| 目标 | Qwen3.5-4B 首次 / 复用（ms） | Qwen3MoE 首次 / 复用（ms） |
|---|---:|---:|
| Attention | 418.629 / 5.459 | 361.736 / 4.055 |
| MLP 或 MoE | 714.379 / 5.755 | 626.308 / 3.896 |
| 联合变更 | 719.901 / 5.320 | 593.208 / 4.123 |

### 证明调用路径

| 操作 | Qwen3.5-4B 隐藏状态 SHA-256 前缀 | Qwen3MoE 输出 token |
|---|---|---|
| 原图 | 12fe3aabe8 | 471, 705, 831, 20 |
| 仅在 Python 启用候选，仍回放原图 | 12fe3aabe8 | 471, 705, 831, 20 |
| 置零 Attention 输出 | fcf86d8d76 | 471, 376, 954, 954 |
| 置零 MLP 或 MoE 输出 | 670414694d | 471, 336, 1007, 705 |
| 联合置零 | 5825960068 | 471, 989, 948, 303 |
| 每次恢复原图 | 12fe3aabe8 | 471, 705, 831, 20 |

- 真实模型绑定第 3 层 self_attn 和第 0 层 mlp，层号从 0 开始。小模型绑定第 0 层 self_attn 和稀疏 MoE 块。小模型仅供验证路径，不能说明生产 MoE 的性能。
- 真实模型上述三处干预的输出 token 始终为 220, 16, 15, 15。额外的批量 1 实验 c 将最终解码隐藏状态置零，输出依次为 **[220, 16, 15, 15] → [220, 0, 0, 0] → [220, 16, 15, 15]**。这是输出投影前的干预，未替换 LM Head 内核。
- 每个实验阶段的单次批处理必须恰好回放三次，图描述符依次为 [1,1,1] 或 [2,2,2]。记录真实 run_fullgraph 调用和候选里的 NPU 张量加一操作。仅换 Python 后标记增量为 0。重捕获及复用时每个被修改位置的增量为 3，未修改位置为 0。回滚后所有增量均为 0。单 token 或双 token 的 Python 方法分支在解码回放时均没有执行。
- 同一进程内，PID、参数数量和名称与地址摘要保持一致。同一图再用时，图对象 ID、输出 token 及记录的整条隐藏状态摘要一致。地址没有改变只能证明未观察到重新分配，未检查权重内容。
- 探针有意破坏中间结果。以上数据验证热更新和回滚机制，不能证明候选的精度或推理收益。

## 运行机制

1. 独占离线引擎。仅在上一轮同步 generate 返回后受理控制命令，禁用前缀缓存，使用 NPU 同步屏障。
2. 原始解码图已在模型加载后由 vLLM 捕获。Worker 扩展在真实模型上绑定指定方法。对照实验让候选在 Python 中可见，保留原图。已有图回放绕过 Python，输出和图内标记均未变化。
3. prepare 为新版本建立独立图表、图池、输出缓冲区和后端图参数，临时选择候选执行表，调用 runner.capture_model()。验证全部规格及目标方法确实被捕获，再还原原始引用。发生捕获异常时禁止继续切换并要求退出 Worker。
4. activate 在独占窗口切换执行表、图管理器和后端参数。commit 将版本决定和回执写入 SQLite。restore 新建逆向事务，按完整清单哈希选回旧图。图对象仅驻留在当前进程，数据库无法在进程退出后直接还原 NPU 图。
5. 每次切换后运行见证请求。失败时脚本退出并关闭引擎。当前没有在生产流量下实现无中断验证或自动故障切换。

## 复现

镜像 `quay.io/ascend/vllm-ascend:v0.34.0rc1-a5-openeuler`，ID 前缀 `d85708de25c6`。在已有使用权且确认空闲的隔离单卡容器内，加载镜像提供的 CANN 9.2 和 ATB 环境。在项目根目录执行，真实权重只读挂载到 /model，随机小模型挂载到 /tiny。每轮使用全新的 SQLite 路径。小模型由 [tiny_moe.py](../examples/tiny_moe.py) 在此前 SGLang 实验中生成。

```bash
export PYTHONPATH="$PWD" HF_HUB_OFFLINE=1 VLLM_HOST_IP=127.0.0.1
export VLLM_USE_V2_MODEL_RUNNER=1 VLLM_WORKER_MULTIPROC_METHOD=spawn
export ASCEND_USE_FIA=1 VLLM_ENABLE_V1_MULTIPROCESSING=0
python examples/graph_probe.py --batch-size 2 --db dense.sqlite
python examples/graph_probe.py --batch-size 2 --tiny --db moe.sqlite
python -m rsinner.graph_audit dense.sqlite > dense.json
python -m rsinner.graph_audit moe.sqlite > moe.json
VLLM_ENABLE_V1_MULTIPROCESSING=1 python examples/graph_probe.py --sites output --db output.sqlite
```

[Worker 扩展](../rsinner/aclgraph.py) · [实机探针](../examples/graph_probe.py) · [只读审计工具](../rsinner/graph_audit.py)

## 边界与异常

- a、b、c 使用独立 EngineCore 进程，批量 1 的实测均完成，退出阶段有 EngineCore 退出警告。d、h 在多进程模式下未通过批量 2 基线门槛，h 记录到 [2,2,1]。调度器可能动态拆分请求。这两轮未进入切换测试，不计入成功统计。
- f、g 使用进程内引擎并关闭异步调度，固定批量验证通过。进程退出时曾出现 HCCL 进程组清理异常。显式调用 engine_core.shutdown() 后复测得到 i、j，均正常退出。表中主结果只取 i、j。由于调度配置不同，不能把它们作为多进程动态并发通过的证据。
- 使用特定版本私有接口、单卡、纯文本、无投机解码。适配器依靠固定输入长度区分预填充和解码。禁用于任意请求，尤其是短预填充、混合批次和在途会话。未测 TP、EP、PIECEWISE、torch.compile、完整预填充图或 SGLang 图。
- 实验限制最多 5 份驻留版本，未实现淘汰。新版本仍需重新捕获完整解码图。后续应将批次类型判断接到调度元数据，按显存预算保留原图和热点候选，逐项验证动态批次、缓存失效、多 Rank 一致性及捕获失败后的恢复。
