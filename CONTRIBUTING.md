# 贡献指南

从仓库根目录开始，使用 Python 3.10+ 的独立虚拟环境。

```bash
python -m venv .venv
# Linux / macOS
source .venv/bin/activate
# Windows PowerShell 使用 .\.venv\Scripts\Activate.ps1
python -m pip install -e .
python -m unittest discover -s tests -v
python -m rsinner.demo
```

核心不依赖其他运行库。装有 PyTorch 和 NumPy 时还会运行完整张量测试。真实后端请使用匹配的框架环境，勿在共享服务上注入故障。CI 会检查 CPU 回归、文档内示例和安装后的演示，硬件结果另行报告。

## 提交前

- 提交聚焦一项改动。修改事务协议时覆盖正常提交、部分激活、撤销、丢失回执及恢复。关注版本、Worker 身份、输出证据和 pending。
- 保持核心模块可以在无 torch 的环境中导入。改变验证协议时明确旧库兼容性，补充离线审计和新旧格式测试。
- 性能报告写明模型、精度、框架版本、卡数、并行拓扑、执行模式、请求、样本量和计时范围。单列首次运行及稳态统计。注明结果来自真机、模拟或估算。
- 修改接口时同步更新指南和 CHANGELOG。请勿提交原始数据库、权重、凭据、用户输入、内部路径或未经授权的代码和日志。

提交问题前先查 [故障排查](docs/guide.md) 和 [安全报告流程](SECURITY.md)。
