# 智阅开发约定

- 仅实现当前阶段；总体约定以 `docs/M0-总体约定.md` 为准。
- Python 3.11+；在仓库根目录运行 `uv sync --python 3.12`，自动创建 `.venv`。
- 将 `.env.example` 复制为 `.env`，填写需要的模型 key；不要提交 `.env` 或任何密钥。
- PowerShell 起库：`wsl -d Debian -u root -- bash -c "cd /mnt/d/grok/k/zhiyue && docker compose up -d db"`。
- 默认端口 55432（本机 5432 已占用），Windows 用 localhost 连接；改端口时同步 DATABASE_URL/TEST_DATABASE_URL。
- 若 WSL 空闲后退出，另开终端保持 `wsl -d Debian -u root -- sleep infinity` 运行，再执行迁移/测试。
- 迁移：`uv run python -m app.core.db`；再归档配置：`uv run python -m app.core.config default`。
- 启动：`uv run uvicorn app.api.main:app --host 127.0.0.1 --port 8000 --no-access-log`。
- 健康检查：`GET /healthz`，响应带 `X-Request-ID`，应用日志为 JSON 行。
- 全测：`uv run pytest`；真实模型测试缺对应 key 时 skip，`-ra` 显示原因。
- 数据库测试需要可连接数据库，以随机临时 schema 隔离，结束清理；连接失败不得 skip。
- 表定义只维护 `migrations/*.sql`（psycopg，无 ORM）；已应用迁移不可修改，新增 SQL 迁移。
- 维度默认 1024、范围 1..2000（vector HNSW）；改模型/维度必须显式迁移并重建。
- 所有业务参数、解析后的模型名/维度、引用 Prompt 均参与 config_id；快照不可修改。
- 不用 LangChain；模型调用只走 providers，超时/429/5xx 最多额外重试 3 次。
- M0 只交付数据库和基础设施；Worker、解析、问答、评测逻辑由后续阶段实现。
- 提交信息用中文；不将本地原始文件、模型输入或密钥写入日志。
