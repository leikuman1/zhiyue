# 智阅

论文 PDF 知识库问答。当前完成 M0 基础设施，阶段约定见 [docs/M0-总体约定.md](docs/M0-总体约定.md)。

Python 3.11+，安装 `uv` 后在仓库根目录执行：

```powershell
uv sync --python 3.12
Copy-Item .env.example .env
wsl -d Debian -u root -- bash -c "cd /mnt/d/grok/k/zhiyue && docker compose up -d db"
uv run python -m app.core.db
uv run python -m app.core.config default
uv run pytest
```

本机 5432 已占用，Compose 默认映射到 `localhost:55432`。若 WSL 在会话结束后自动退出，另开终端保持 `wsl -d Debian -u root -- sleep infinity` 运行。数据库连接失败会在 10 秒内报错。数据库测试在随机临时 schema 中执行新环境迁移并清理，不删除业务表。

启动 HTTP 服务：

```powershell
uv run uvicorn app.api.main:app --host 127.0.0.1 --port 8000 --no-access-log
```

`GET /healthz` 返回存活状态与 `X-Request-ID`，应用日志为 JSON 行，数据库迁移与配置归档需显式执行。`/healthz` 不检测数据库或模型连通性。

模型客户端使用 `from app.providers import EmbeddingClient, RerankClient, LLMClient`，各自提供 `from_env()` 与上下文管理器，读取 `.env` 中的 base_url、API key 和 model。LLM 支持 `complete` 和 `stream`；stream 最后一帧 `is_final=True`，含累计 usage 与完整耗时，提前结束消费时使用 `contextlib.closing`。厂商没有提供 usage 时返回空字典，不虚构 token 数。

配置文件只支持 EMBEDDING_MODEL/EMBEDDING_DIM/RERANK_MODEL/LLM_MODEL 的整值占位符，加载后将解析出的值与引用 Prompt 一起计算哈希。密钥、地址不进入配置快照。`uv run python -m app.core.config default` 幂等归档不可变快照。

`EMBEDDING_DIM` 默认 1024；vector HNSW 支持本项目范围 1..2000。首次迁移后修改维度会被拒绝，需要新增迁移并重建索引。更换模型也必须重建；示例模型仅用于接线，正式厂商/模型与拒答阈值仍待后续评测选定。

真实模型冒烟测试使用 `pytest -m smoke`；缺少对应 key 自动 skip，配置 key 后会发生真实 API 调用。无 key 时可验证接口协议、模拟超时/429/5xx、错误类型、重试、流式行为和用量解析，真实供应商可用性仍待验证。

M0 不交付解析、上传、Worker 消费、问答或评测功能，Compose 目前仅启动 pgvector 数据库，后续阶段再添加应用与 Worker 容器。
