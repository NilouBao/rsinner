# DeepSeek-V4.1-Flash 八卡安全热更新

2026-12-22 在 Ascend 950DT × 8 实测。RSInner 核心为 a0e21f2，使用 Loop、Slots 和 SafetyPolicy，未启用 diagnostic。为 vLLM V2 的 DP8 + EP 增加了一个[专用 Worker](../examples/dsv41_worker.py)和[独占控制器](../examples/dsv41_run.py)。结论限于这个接入点和请求集。

## 测了什么

在同一常驻引擎内，模型先完成原有解码图和 LM Head 计算，再由 compute_sample_logits 的返回值经过 post_logits 插槽，最后采样。基线为原样返回，等价候选为 clone，均使用私有副本。重复切换同一对版本五次。没有改权重、改图内算子或测推理加速。图捕获期间命中插槽会抛错。

* 模型 DeepSeek-V4.1-Flash-1017，镜像 quay.io/ascend/vllm-ascend:v0.34.0rc1-a5-openeuler，ID 前缀 d85708de25c6。vLLM 0.34.0+empty，vLLM-Ascend 0.34.0rc1。FP8，DP8，EP8，TP1，FULL_DECODE_ONLY，DSpark 5，关闭前缀缓存。详细参数见 [config.py](../lab2/config.py) 和数据库版本清单。
* 从引入推理框架到 AsyncLLM 就绪用时 466.77 秒。然后预热 8 个请求。19:11:02 至 19:13:01（UTC+8）执行 16 个事务，共 31 轮八卡重放。每轮按 rank 顺序串行提交相同输入 [67, 23, 55, 11, 17, 26, 44, 31]，贪心生成 4 个 token，结果均为 [26, 44, 31, 26]。
* 独占引擎暂停接单，验证时只允许控制器自己恢复引擎并发出请求，完成后再暂停。未接入生产流量。每次验证在原始 logits 上检查有限性，并比较同一次调用的原始与候选张量的形状、类型、设备和内容。内容摘要覆盖所有字节。验证期间若候选不一致，采样使用原始结果，失败标记参与严格验收。非验证时没有这层逐请求保护。
* 另行比较每卡 LM Head 全量权重摘要、全模型 1,604 个命名参数的地址签名与可读版本计数摘要、Worker 身份和实际执行次数。未逐字节检查全部模型权重和 KV，版本计数无法发现所有写入。未运行独立冷引擎对照。

## 性能和恢复

下表均为毫秒。完整事务按控制器调用到返回计时，包含暂停、重放、资源检查、持久化和恢复。激活是八卡 activate 阶段，切换 RPC 是 inspect、prepare、activate、commit 四次 collective RPC 的合计。两列有包含关系。

| 轮次 | 更新完整事务 | 回滚完整事务 | 更新激活 | 回滚激活 |
| --- | ---: | ---: | ---: | ---: |
| 1 | 10128.97 | 8109.37 | 1.03 | 1.05 |
| 2 | 7364.25 | 7946.20 | 1.13 | 1.05 |
| 3 | 7477.38 | 8359.72 | 1.04 | 0.99 |
| 4 | 7480.41 | 8281.75 | 1.32 | 1.10 |
| 5 | 7597.57 | 8166.48 | 0.99 | 1.10 |
| 中位数 | 7480.41 | 8166.48 | 1.04 | 1.05 |

首轮额外登记基线，后四次更新中位数 7478.90 ms。切换 RPC 中位数为更新 6.78 ms、回滚 6.94 ms。按五轮总时长计算，重放及资源检查占更新 98.99%、回滚 99.25%。可优先试验按 rank 并发重放，保持逐卡覆盖且监测 EP 同步、输出与执行路径是否发生变化。本轮未验证并发。

| 故障 | 结果 | 完整耗时 |
| --- | --- | ---: |
| 原地 zero_ | 静态拒绝，未执行 | 1.93 ms |
| logits 乘 2 | 32/32 次比对失败，自动撤销并重放 | 11.00 s |
| rank 7 在 activate 抛错 | 7 卡已切换，1 卡仍在原版，八卡撤销后重放通过 | 8.02 s |
| logits 乘 NaN | 32/32 次比对失败，自动撤销并重放 | 10.76 s |

两次数值故障触发的是同次调用配对不一致，有限性字段仅指原始 logits。三次撤销都恢复到了基线。单卡故障是注入的可返回异常，未模拟掉卡、进程死亡或通信挂死。安全检查只覆盖已执行的路径与允许的候选。探针的白名单和配对保护属于本次适配代码，不能直接推断通用适配器会自动覆盖其他模型、MoE 或 Attention。

离线复核将 129 条事件对齐至 16 个事务，逐卡核对 PID、Worker ID、版本、命中次数和输出证明。248 个验证请求共 992 次原始 logits 摘要与首次同卡同位置记录相同，候选不一致的 64 次全部来自预设故障。最终 head 回到 6acc5ec8cc46，待决事务为零。数据库中的输出证明绑定 token、配对标记和布局，原始 logits 摘要另存于控制器日志。两份文件都应保留，校验和无法替代可信签名。

## 复核与复跑

在证据包根目录使用 Python 3.10+，离线复核仅用标准库。

```bash
python -m rsinner.safety_audit results/ds07/a.sqlite
python -m examples.audit_dsv41 results/ds07/a.sqlite
```

要重新做硬件实验，请在已分配的独占八卡容器内将代码放在 /lab，可信的对应模型只读挂载到 /model，确保 Engram 共享内存和驱动可用。使用新前缀，勿覆盖旧库。预留完整启动和校验时间，外部控制器负责超时与退出。若有 deadline 文件且剩余不足 95 秒，探针会提前结束剩余轮次，离线复核将拒绝不足五轮的记录。

```bash
cd /lab
source lab2/env.sh
mkdir -p results/repeat
export DS_RUN=results/repeat/a
test ! -e "$DS_RUN.sqlite" && test ! -e "$DS_RUN.log" || exit 1
python -u -m examples.dsv41_start > "$DS_RUN.log" 2>&1 || exit 1
grep -E '^(CONFIG |READY |DS7 )' "$DS_RUN.log" > "$DS_RUN.records"
python -m examples.audit_dsv41 "$DS_RUN.sqlite"
```
