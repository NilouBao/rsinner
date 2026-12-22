# 写出第一个等价变更

示例使用本地两个 Worker。每次运行创建临时数据库。建议先照 [README](../README.md) 跑一遍带 `--db` 的示例，熟悉正常输出和审计结果。

## 可运行示例

安装后将下面的代码保存为 `trial.py`，运行 `python trial.py`。多进程使用 spawn，入口保护必须保留。

```python
import asyncio
from pathlib import Path
from tempfile import TemporaryDirectory
from rsinner import Loop
from rsinner.local import Local


async def experiment(db):
    initial = {
        "host": {"engine": "cpu-example", "revision": 1},
        "slots": {
            "offset": {"source": "def build(d): return lambda x: x + 1", "deps": []},
            "forward": {
                "source": "def build(d): return lambda x: d['offset'](x) * 2",
                "deps": ["offset"],
            },
        },
    }
    engine = Local(initial, count=2)
    try:
        cases = [("forward", [5]), ("forward", [-3])]
        loop = Loop(db, engine, initial, state=engine.policy(cases))
        try:
            base = loop.head
            patch = {"offset": "def build(d): return lambda x: 1 + x"}
            _, affected = loop.preview(base, patch)
            print("affected", affected)
            candidate = await loop.apply(base, patch)
            results = await engine.call("forward", 5)
            print("outputs", results)
            await loop.certify(candidate, outputs=results)
            restored = await loop.restore(candidate, base)
            print("restored", restored == base)
        finally:
            loop.db.close()
    finally:
        engine.close()


if __name__ == "__main__":
    with TemporaryDirectory() as folder:
        asyncio.run(experiment(Path(folder) / "trial.sqlite"))
```

输出应显示 `['offset', 'forward']`、`[12, 12]` 和 `True`。把候选中的 `1 + x` 改成 `3 + x` 可以观察拒绝。示例让异常直接退出，[完整演示](../rsinner/demo.py)展示如何处理预期拒绝和校验新进程。

## 把示例替换成自己的模型

1. **定义清单。** `host` 记录框架和模型版本、权重来源与摘要、硬件、拓扑、执行模式和验证选项。它由宿主填写，版本号是完整清单的 SHA-256。改变拓扑、执行点集合或外部资源时重建会话。
2. **绑定执行点。** 每个 `slot` 的源码提供 `build(deps)`，返回签名兼容的函数。通过字符串常量访问直接依赖，例如 `d['offset']`。依赖构成有向无环图。宿主负责让真实请求经过它，已捕获的图需要额外处理。[接入示例](adapters.md)
3. **独占入口。** 适配器实现 [Adapter](../rsinner/control.py)。`pause` 先禁止新请求，排空现有请求与设备任务。`broadcast` 收齐所有预期 rank 的回执，交付状态未知时抛出 ConnectionError 或 TimeoutError。`resume` 只在确认一致后放行。
4. **定义验证。** 给 [SafetyPolicy](../rsinner/safety.py) 提供固定请求集 `suite`、稳定资源指纹 `snapshot`、清理临时状态的 `invalidate` 和真实重放 `replay`。每个 rank 返回 `rank/version/hits/outputs`，覆盖所有变更点。不要把时间戳、计数增量等动态指标写进资源指纹。必要时提供 `cold_replay` 独立验证。
5. **更新和评估。** `preview` 只给出影响范围。用当前 `head` 发起 `apply`，然后执行性能测量，调用 `certify` 复查并登记指标。复核不能证明用户传入的耗时测量方法正确。性能不达标时，调用 `restore(当前版本, 目标版本)` 创建反向事务。

## 故障排查

| 现象 | 处理 |
| --- | --- |
| `ModuleNotFoundError` | 在运行控制器和 Worker 的 Python 环境分别执行 `python -m pip install .`。从根目录用 `python -m examples.模块名` 运行源码示例 |
| `Rejected` 或 `aborted` | 查看 `loop.history()` 的拒绝阶段、原因和各卡回执。确认无 pending 且原版复核通过后再试 |
| `stale base` | 重新读取 head 并对照清单，避免用过期版本覆盖其他事务 |
| `missing execution` | 检查请求是否实际走过已绑定方法，排查图回放和前缀缓存绕过 |
| `RecoveryRequired`、未知交付、控制器中断 | 保持入口关闭。保留数据库和日志，停止整组旧进程，按可信清单和权重重建。不要清空 pending |
| 审计显示 `recovery_required` | 审计是只读操作。进程内地址绑定的适配器通常需要新库。仅在可验证跨进程恢复的适配器中，重建全部 Worker 后才使用 `confirm_restart()` |

重新打开旧库时，控制器读取持久化的 head。数据库不能重建存活进程或恢复被写坏的模型。不要把旧库直接连接到另一组初始状态不同的 Worker。
