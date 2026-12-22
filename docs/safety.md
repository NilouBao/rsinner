# RSInner 静默错误防护与实测

**用于常驻推理的等价优化。** 只有固定输入的输出、实际执行路径和已登记资源都通过验证，控制器才会提交。恢复旧版本同样需要验证。不能证明当前状态可信时，保留未决事务，隔离进程组并丢弃本次测量。面向独占、可信代码的离线实验。

## 2026-12-22 实测结论

使用 Ascend 950DT。SGLang 0.5.21 单卡，镜像 7dad98fc9b8f，真实 Qwen3.5-4B，语言模型路径，前向绑定第 3 层 self_attention 和输出投影。vLLM 0.34.0+empty / vLLM-Ascend 0.34.0rc1 双卡 TP=2，镜像 d85708de25c6，V2 FULL_DECODE_ONLY，随机两层 Qwen3MoE，H=512，8 个专家，Top-2。硬件实测的控制器和探针代码保存在提交 `a054123`。

| 记录 | 测试 | 观察结果 | 最终状态 |
|---|---|---|---|
| sg1 | SGLang 开启 Radix Cache | 首次和第二次原版执行的第一个请求在 LM Head 首次调用处摘要不同。没有进入候选 prepare | 隔离，未记成绩 |
| sg2 | SGLang 关闭 Radix Cache | 拒绝 logits ×2，等价 Attention 更新两次，正常恢复一次。最后主动改写回滚响应以测试隔离 | 先有一条已验证测量，最后隔离 |
| sg3 | 重新启动，再开启 Radix Cache | 与 sg1 在相同位置触发原版基线差异，仍未进入候选 prepare | 隔离，未记成绩 |
| g1 | vLLM-Ascend 双卡解码图 | 批量 1 置零候选因隐藏状态不同被拒。等价图预热后复用，两卡各命中 3 次，测后复核通过，恢复初始版本 | 已结束，未决事务 0 |

**基线异常的证据边界。** SGLang 两条输入分别为 [67, 23, 55, 11] 和 [11, 55, 23, 67]，贪心生成 3 个 token。三次启动的首次参考摘要相同，第一条响应均为 [220, 16, 15]。两次开启缓存时，都在第二次基线重放触发保护。记录显示 LM Head 输出未逐位匹配，未记录这两次偏差的幅度，无法据此认定根因、断言文本改变或重现历史的 [220, 15, 87]。sg2 末尾由测试程序在控制端将 [220, 16, 15] 改为 [220, 16, 16]，模拟回滚后的响应污染。只有这一步修改了回滚响应。故障被检测后仍保留上一次提交的 head，进程被隔离。sg2 的脚本返回 0 表示故障按预期被阻止，数据库中的 pending 必须保留。

**性能代价。** sg2 两次等价应用的流量隔离窗口分别为 15.101 和 15.078 秒，正常恢复为 19.986 秒。含整模型参数和注册缓冲区的多次内容摘要、缓存清理及两条请求重放。g1 的预热、缓存应用、恢复分别为 726.4、113.1、123.4 毫秒。两种模型和测试条件差异较大，每个数字是单次观测。早期实验中的毫秒级函数切换未包含这一整套检查。此处未测推理吞吐。

**CPU 张量故障实验。** 在同一 SGLang 镜像中禁用设备，使用 PyTorch 2.13、Transformers 的随机 Qwen3MoE 和模拟调度器。等价变更通过。投影值放大两倍后，生成 token 保持相同，逐层摘要捕获差异并成功撤销。注入错误回滚响应时会话隔离。通过 Tensor.data 原地改变一个权重时，地址保持不变，但内容摘要改变，系统拒绝继续使用模型。每组从只读权重重新加载。此处未在 NPU 上写坏真实权重。

实测后增强了失败摘要记录、旧进程禁止自证重启、CPU 全新进程验证及离线审计。后续增强经本地回归验证，未再次执行 NPU 实验。

## 检查顺序

参考 [RSInfer 502a47a 的清单检查](https://github.com/open-agent-infra/RSInfer/blob/502a47ae650de0e687385711d2a744b38a0fd1c8/engine/core/manifest/checks.py)、[依赖规划](https://github.com/open-agent-infra/RSInfer/blob/502a47ae650de0e687385711d2a744b38a0fd1c8/engine/core/deps/planner.py)、[事务协调](https://github.com/open-agent-infra/RSInfer/blob/502a47ae650de0e687385711d2a744b38a0fd1c8/engine/core/change/coordinator.py) 和技术报告 §6.4。实现范围针对 RSInner 的函数执行表和外部宿主。

1. **入口检查。** `Loop` 默认拒绝没有 `SafetyPolicy` 的变更。源码只接受受信任的单一 build 工厂和静态字面量依赖。变更和传递消费者先做 AST 检查，拒绝导入、可变模块状态、动态依赖、典型原地写入和显式通信操作。工厂构建后检查可判定的参数契约。变参方法由真实请求补检。新增槽位、拓扑变更、原生库及有状态资源变更需要隔离重建。
2. **基线及资源。** 从可信权重启动，先固定输入、模型和并行配置。首次基线连续运行两次，任意后续变更也要先确认当前版本。容差、新旧版本证据、Rank 集合和输入套件摘要写入独占 SQLite。候选始终与初始可信输出比较，禁止逐轮放宽标准。恢复、撤销、测后复核与历史版本逐位比较。设备端对参数及注册缓冲区的名称、形状、dtype 和全部字节计算 SHA-256，另查地址。摘要不能恢复被破坏的权重。
3. **执行证据。** 隔离外部流量，准备并核对完整 Rank 回执。激活暂存版本后运行内部请求，只有各卡都命中变更路径、数值正确且资源保持不变才提交。SGLang 对所有已绑定返回张量做有限值检查及内容摘要。图扩展为重捕获的解码图写入独立于候选的计数标记，核对批量、图对象、重放次数、标记、生成 token 和最后解码步所有有效行的隐藏状态。固定批量 1、2，每个批量贪心生成 4 个 token，含 3 次回放。初始图使用原始对象身份加回放证据。
4. **撤销和回滚。** 可确定的候选错误先整组撤销、清除临时状态并复测旧版本，再恢复调用。恢复请求本身失败、原版不稳定、内容污染、未知交付状态或不完整回执均进入 `RecoveryRequired`。此时只读保留数据库，退役全组并用可信权重和新数据库重建。不要手动清除 pending。跨进程可比的宿主可使用 `confirm_restart`，不得复用出错进程。
5. **性能登记。** 严格模式必须调用 `await loop.certify(version, **metrics)`。它重新确认运行版本、资源与结果，再写 evaluation。可选冷验证回调在提交、恢复和测后复核时从指定版本独立重建，要求与常驻结果完全一致。没有冷验证的评测明确标记 cold=false。指标值由宿主提供，系统不能证明任意外部基准的输入、算法或计时方式正确。

## 接入

- SGLang 使用 [Session](../rsinner/sglang.py)，默认开启严格验证并禁用 Radix Cache。以 `prompts=` 指定真实工作负载的固定 token 序列。支持 `session.apply`、`session.restore` 和带测后验证的 `session.record`。入口在 [SGLang 文档](sglang.md)。
- vLLM-Ascend V2 图模式使用 `state=replica.verified_policy()`，并指定 `timeout=180` 等符合模型规模的值。完整示例见 [安全探针](../examples/safety_npu.py)。EP 尚未通过前序基线验证，严格策略拒绝该配置。
- vLLM Eager 单卡方法绑定使用 `state=adapter.verified_policy(suite, internal_request, invalidate)`。宿主提供可在暂停期间运行的私有异步请求和清理函数。不要把等待已暂停公共调度器的普通请求当作内部探针。该接入点未做在线部署实测。
- CPU 参考实现见 [demo.py](../demo.py)。给 Local.policy 传入 `cold_manifest=lambda key: loop.version(key)` 会为冷对照启动全新进程组。NPU 适配器默认未启用第二套冷实例。
- 通用宿主的 `SafetyPolicy` 接收固定 suite、稳定且非空的 JSON 资源摘要 snapshot、返回 True 的 invalidate(changed)、replay(version) 和可选 cold_replay(version)。重放返回每卡一条记录，包含 rank、真正观测到的 version、按执行点统计的 hits 和具名 outputs。固定输入必须覆盖所有要变更的路径，certify 要求覆盖全部已注册槽位。标量浮点数可使用有限的 atol 和 rtol，默认均为 0。整型 token、形状、类型和张量字节摘要始终精确匹配。默认设备实现不允许用浮点容差放宽哈希比较。
- `diagnostic=True` 留给会主动改变输出的历史实验，不能认证成绩或降级已经启用安全策略的库。lab2 的旧采样实验还需显式指定 `RSINNER_DIAGNOSTIC=1`。不要对正式优化使用这个选项。

## 复现及审计

本地 Python 3.10+ 可运行下列命令。审计只读检查版本链、参考摘要、命中记录、提交顺序和未决状态，不执行数据库中的源码。审计成功表示记录内部一致，最终会话是否可用请看 state 和 pending。

```bash
python -m unittest discover -s tests -v
python demo.py
python -m rsinner.safety_audit results/safety06/sg2.sqlite
python -m rsinner.safety_audit results/safety06/g1.sqlite
```

[CPU 测试](../examples/safety_cpu.py) 使用本地生成的 Qwen3MoE。设备探针仅在已获授权、空闲、隔离的 Ascend 容器内运行。将真实权重只读映射到 /model，随机模型只读映射到 /tiny。每次新建库。使用 [SGLang 环境](sglang.md) 或 [V2 图模式环境](verified-updates.md)。

```bash
export PYTHONPATH="$PWD" HF_HUB_OFFLINE=1
python examples/safety_cpu.py --model /tiny
# SGLang 容器。异常隔离后退役进程，保留原始库。
python examples/safety_npu.py --db sg1.sqlite --radix --inject-rollback
python examples/safety_npu.py --db sg2.sqlite --inject-rollback
python examples/safety_npu.py --db sg3.sqlite --radix
# vLLM-Ascend 容器
export VLLM_USE_V2_MODEL_RUNNER=1 VLLM_ENABLE_V1_MULTIPROCESSING=0
export ASCEND_USE_FIA=1 VLLM_WORKER_MULTIPROC_METHOD=spawn
python examples/safety_npu.py --db g1.sqlite --graph --tiny --tp 2
```

## 限制

固定请求只能保护覆盖到的路径。精确摘要可能拒绝可接受的数值噪声。未登记的全局状态、算子内部持久状态、任意动态合批、KV 内容逐字节回滚、跨节点拓扑和所有集合通信序列均没有完备证明。Python AST 检查无法隔离不可信代码，源码仍在 Worker 里执行。同步设备调用可能不响应 asyncio 的超时，宿主还需进程外超时和全组退出机制。SQLite 不是防篡改账本。未移植 RSInfer 的完整单元运行时、形式化模型和所有模型专用参考检查。
