# RSInner

[![Tests](https://github.com/NilouBao/rsinner/actions/workflows/ci.yml/badge.svg)](https://github.com/NilouBao/rsinner/actions/workflows/ci.yml)
[使用指南](docs/guide.md) · [框架接入](docs/adapters.md) · [安全检查](docs/safety.md) · [性能复测](docs/performance.md) · [变更记录](CHANGELOG.md)

RSInner 帮你在**同一个常驻推理进程**里反复试验等价代码变更。例如，保留已经加载的权重，切换一个算子包装函数，检查每个 Worker 是否实际执行了新代码，再根据输出和性能决定保留或回滚。

核心使用 Python 3.10+ 标准库，设计参考 RSInfer 的 ChangeSet、Planner、Coordinator 和 Unit Runtime，无需安装 RSInfer。当前适合**独占引擎、可信候选、离线实验**。首次接入需注册执行点，并提供宿主侧的排空、状态检查与推理重放。编辑磁盘上的任意 Python 文件不会自动改变正在执行的代码。

## 五分钟跑通一次更新

准备 Python 3.10 或更高版本。以下命令使用两个 CPU 子进程，无需模型、显卡或 PyTorch。在新的虚拟环境中执行即可。

```bash
git clone https://github.com/NilouBao/rsinner.git
cd rsinner
python -m pip install .
python -m rsinner.demo --db results/first.sqlite
python -m rsinner.safety_audit results/first.sqlite
```

只想从源码体验时，在仓库根目录直接运行 `python demo.py`。默认使用临时库。指定 `--db` 后会保留证据，再次运行请换新文件名。

| 看到的输出 | 含义 |
| --- | --- |
| `base … [12, 12]` | 两个 Worker 计算 (5 + 1) × 2 |
| `affected ['kernel', 'forward']` | 变更影响 kernel 及调用它的 forward，无关执行点继续使用 |
| `blocked …` | 故意把 +1 改成 +3，验证发现异常并撤销。看到这行是预期结果 |
| `candidate … [12, 12]` | 等价写法 1 + x 通过常驻和新进程验证，随后登记测量 |
| `restored … [12, 12]` | 主动回滚后，版本前缀应与 base 相同 |

审计 JSON 中应看到 `state` 为 `settled`、`pending` 为空、`head` 与 `root` 相等、`verified_records` 为 1。只读审计不会执行数据库中的候选代码。[完整示例源码](rsinner/demo.py)可直接改成自己的实验。

## 从哪里开始接入

| 目标 | 入口 | 已验证的边界 |
| --- | --- | --- |
| 编写自己的等价候选 | [最小示例与故障恢复](docs/guide.md) | 多进程 CPU、依赖更新、重放、撤销、主动回滚 |
| 在 vLLM-Ascend 上试 DeepSeek-V4.1-Flash | [八卡实测](docs/dsv41-safety.md) · [复测参数](docs/performance.md) | DP8、EP8、TP1，LM Head 后、采样前的图外插槽 |
| 替换已捕获图内的操作 | [双卡图实验](docs/verified-updates.md) · [严格验证](docs/safety.md) | 指定批量重捕获与复用。图内 EP 路径尚未通过基线 |
| 接入 SGLang | [方法绑定](docs/sglang.md) · [缓存限制](docs/safety.md) | 单卡离线模式。开启 Radix Cache 的实测发生基线漂移 |
| 自定义 vLLM Worker | [接口与约束](docs/adapters.md) | 需明确接入真实调用路径，适配器不会自动改写模型 |

### 每笔变更经历什么

```mermaid
flowchart LR
    A[预览依赖和静态检查] --> B[暂停入口并重放原版]
    B --> C[各卡准备并激活候选]
    C --> D{验证命中、输出与资源}
    D -->|通过| E[持久化决定并提交]
    D -->|不通过| F[撤销并复核原版]
    E --> G[恢复入口]
    F -->|通过| G
    F -->|无法确认| H[隔离进程组]
```

- **严格验证**默认要求 `SafetyPolicy`。固定请求只能覆盖实际走到的路径。展示输出变化的旧示例使用 `diagnostic=True`，不得用作精度验收。
- **可追溯**依靠 SQLite 保存版本清单、事务决定、各卡回执和已验证测量。只有通过 `loop.certify` 的评测才有复核记录。库中不保存模型权重。
- **遇到异常**先核对 `pending`。看到 `RecoveryRequired` 时保持入口关闭并重建进程组，禁止手动清空未决事务。候选拥有 Worker 权限，使用前请读[安全边界](SECURITY.md)。

## 开发与复核

```bash
python -m unittest discover -s tests -v
```

`rsinner/` 是可安装的核心和适配器，`examples/` 提供框架探针，`lab2/` 存档早期实验，`tests/` 包含回归与故障注入。硬件示例需从源码仓库运行，另备兼容镜像、权重和独占设备。参阅[贡献指南](CONTRIBUTING.md)和[安全问题报告](SECURITY.md)。
