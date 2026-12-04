# AGENTS.md

> 给在本仓库工作的 AI 会话。只有这几条，别再加。

## 记忆

- **默认不写**：不写日报、不追加日志、不「顺手记一条」。只有用户明说「记住」才写。
- 只写下个会话**不写就会做错**的判据；禁写收益数字、参数值、进度、待办、排查流水。
- 记忆只保留一份 `MEMORY.md`，不拆分卷、不建索引表。

## 待办与报告

- 活跃待办 = `TODO.md`，收口的移 `TODO_ARCHIVE.md`。做完只回写「结论 + 证据路径」一行。
- 报告只写「结论 / 口径 / 证据路径」，不写过程、不写迭代史。
- 新实验目录用 `python -m scripts.data_tools.new_experiment`，别手搓。
- 不为「完整」补字数，不建空文件，不做顺手文档。

## 运行与架构边界

- Python 解释器以 `.env` 的 `YQ_PYTHON` 为准；跑单测带 `-o addopts=""`，按域执行 `tests/<域>/`。
- 前端控制台在 `web/`（React + Vite + ECharts），与 Python 仅经 `scripts.reporting.export_site_data` 导出的纯 JSON 通信；不再新增内联 HTML 报告页，监控模块只输出 JSON。
- 库层与 `scripts/{reporting,live,builders}` 不得反向 import `pipelines`/`portfolio` CLI（由 `tests/pipelines_ops/test_layering.py` 守卫）。

## 收尾

- 改完只跑受影响的测试，不跑全量、不重复跑已绿的。
- 不主动跑 docs_lint / memory_lint。用户要检查时再跑。
- 一次性脚本放 `scripts/oneoff/`，用完删；跑第二遍才固化。
