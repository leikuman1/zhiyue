# Phase 1 重构：存储相对路径与统一领域异常

## 1. 阶段目标与背景问题

本阶段针对 `zhiyue` 仓库中的领域异常分层、配置环境加载及 PDF 存储路径持久化进行小步解耦重构，解决以下背景问题：

1. **领域异常归属错位**：HTTP 领域异常 `IngestError` 原先定义在 `app/ingest/service.py` 中，导致非入库模块（如 `app/qa/service.py`、`app/api/qa.py`、`app/api/batches.py`、`app/api/main.py`）也需反向依赖入库服务层。
2. **高频重复磁盘 I/O 与存储目录硬编码**：`Settings.from_env()` 在每次请求或调用时都会重复执行 `load_dotenv(ROOT / ".env")` 读盘；同时 `LocalFileStore` 默认存储路径硬编码为 `ROOT / "data/files"`，无法通过环境变量 `DATA_DIR` 灵活切换数据目录。
3. **PDF 落库路径耦合宿主环境**：`ingest_one` 将 `LocalFileStore.install` 返回的 `Path` 直接 `str(path)` 写入 `document_version.file_path`，导致数据库记录绑定本机绝对路径（例如 Windows 盘符路径），在跨机器、容器化或 Windows/Linux 迁移后，Worker 解析（原先为 `ROOT / version["file_path"]`）与孤儿文件清理（原先为 `Path(row[0]).resolve()`）会失效或误判。

---

## 2. 重构设计与关键改动

### 2.1 统一领域异常 `AppError`
- 在 `app/core/errors.py` 中新增通用领域异常基类 `AppError(Exception)`，完整保留 `code: str`、`status: int = 400` 及 `detail()` 方法（包含 `previous_attempt_failed` 的固定提示文案）。
- 在 `app/ingest/service.py` 中改为导入 `AppError` 并导出别名 `IngestError = AppError`，使所有既有引用与 FastAPI 异常处理逻辑零改动兼容。

### 2.2 `.env` 进程级单次加载与 `DATA_DIR` 配置
- 在 `app/core/settings.py` 引入模块级标志 `_DOTENV_LOADED` 与线程锁 `_DOTENV_LOCK`，通过 `_load_dotenv_once()` 确保 `load_dotenv(ROOT / ".env")` 在进程生命周期内仅读盘一次。
- `Settings.from_env()` 保持每次实时读取 `os.getenv(...)`，确保测试中 `monkeypatch.setenv` 动态覆写环境变量即时生效。
- 在 `Settings` 数据类末尾新增带默认值的字段 `data_dir: Path = ROOT / "data/files"`，由 `_resolve_data_dir(os.getenv("DATA_DIR"))` 解析：
  - 未设置或仅空白时默认 `ROOT / "data/files"`；
  - 设置为相对路径时按 `(ROOT / candidate).resolve()` 解析；
  - 设置为绝对路径时直接使用该路径。

### 2.3 PDF 相对路径落库与跨环境路径解析
- 在 `app/ingest/service.py` 新增 `resolve_stored_path(file_path: str, data_dir: Path | None = None) -> Path`：
  - **空或相对路径**：优先定位 `ROOT / file_path`；若不存在且有效文件名在 `data_dir`（未传时取 `Settings.from_env().data_dir`）下存在，则回退至该目录对应文件。
  - **绝对路径**（兼容 Windows 盘符/UNC、POSIX 根目录及测试 `tmp_path`）：若原路径存在直接返回；否则同时按 `/` 与 `\` 提取末段文件名，仅当匹配 `^[0-9a-f]{64}\.pdf$` 且在当前 `data_dir` 下存在对应哈希文件时回退至 `data_dir / name`。
- 更新 `LocalFileStore`：
  - `__init__(self, root: Path | None = None)`：未显式传入 `root` 时默认读取 `Settings.from_env().data_dir`。
  - 新增 `storage_path(self, target: Path) -> str`：目标路径位于 `ROOT.resolve()` 下时输出 POSIX 相对路径（如 `data/files/<sha256>.pdf`）；位于 `ROOT` 之外（如测试 `tmp_path`）时保留解析后的绝对路径字符串 `str(resolved)`。
  - `ingest_one` 改为将 `store.storage_path(path)` 传入 `enqueue` 写入 `document_version.file_path`。
- 更新 `app/worker.py`：解析阶段改为调用 `resolve_stored_path(version["file_path"])`，移除原 `ROOT / version["file_path"]` 拼接。
- 更新 `app/ingest/cleanup.py`：`unreferenced_files(conn, store)` 改为通过 `resolve_stored_path(file_path, store.root).resolve()` 归一化数据库中的引用路径（同时兼容 `tuple_row` 与 `dict_row`），准确识别相对路径、现存绝对路径及历史跨环境绝对路径，避免误删仍在引用的文件。

---

## 3. 修改文件清单

| 文件 | 变更类型 | 关键改动说明 |
| --- | --- | --- |
| `app/core/errors.py` | 修改 | 新增 `AppError` 领域异常类，保留原有 `ModelError` 异常体系 |
| `app/core/settings.py` | 修改 | 增加 `_DOTENV_LOADED` + `_DOTENV_LOCK` 单次读盘控制；`Settings` 新增 `data_dir` 字段并支持 `DATA_DIR` |
| `app/ingest/service.py` | 修改 | 导出 `IngestError = AppError`；新增 `resolve_stored_path`；`LocalFileStore` 支持默认 `DATA_DIR` 与 `storage_path()`；`ingest_one` 使用 `store.storage_path(path)` 落库 |
| `app/ingest/cleanup.py` | 修改 | `unreferenced_files` 使用 `resolve_stored_path(..., store.root).resolve()` 归一化引用路径 |
| `app/worker.py` | 修改 | 解析 PDF 时改用 `resolve_stored_path(version["file_path"])` |
| `tests/test_refactor_phase1.py` | 新建 | 覆盖 Phase 1 全部 5 类核心场景及 Worker 跨环境集成测试（共 6 个测试函数） |
| `docs/refactor/phase-1-storage-and-errors.md` | 新建 | Phase 1 重构设计与验收留档 |

---

## 4. 向后兼容与边界说明

1. **异常类型完全等价**：`IngestError is AppError`，所有仍从 `app.ingest.service` 导入 `IngestError` 的模块及 FastAPI 异常处理器无需修改即可同时捕获 `AppError` 与 `IngestError`。
2. **配置构造兼容**：`Settings.data_dir` 带有默认值并位于 dataclass 字段末尾，不影响既有按位置或关键字构造 `Settings(...)` 及 `dataclasses.replace(...)` 的调用。
3. **测试隔离路径兼容**：当 `LocalFileStore(tmp_path / "files")` 指向 `ROOT` 外部目录时，`storage_path()` 返回可解析的绝对路径，不破坏既有单测与验收测试。
4. **历史数据零迁移兼容**：数据库中已有的旧版 Windows/Linux 绝对路径记录无需批量改表即可被 `Worker` 与 `unreferenced_files` 通过 `DATA_DIR` / `store.root` 自动回退解析；同时对非 64 位 SHA-256 哈希命名的缺失绝对路径不做盲目回退，防止误读无关文件。
5. **变更边界**：本次重构严格限定在上述 7 个文件内，未改动 API 路由层、连接池或 `pyproject.toml`。

---

## 5. 验证命令与实测结果

在 `d:\grok\k\zhiyue` 目录（本地 PostgreSQL 运行于 `localhost:55432`）执行：

```powershell
uv run pytest tests/test_refactor_phase1.py tests/test_config.py tests/test_ingest_api.py tests/test_worker.py tests/test_m2_worker.py tests/test_m8_acceptance.py -q
```

实测结果：

```text
......................................................................   [100%]
70 passed, 1 warning in 45.72s
```

（唯一 warning 为第三方 `starlette.testclient` 的既有 deprecation warning，全部 70 项测试通过。）
