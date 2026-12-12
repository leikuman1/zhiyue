"""手动清理未被任何版本引用的哈希 PDF。默认只列出，--delete 才删除。"""
import argparse
import re

import psycopg

from app.core.settings import Settings
from app.ingest.service import LocalFileStore, resolve_stored_path


def unreferenced_files(conn, store):
    referenced = {
        resolve_stored_path(row["file_path"] if isinstance(row, dict) else row[0], store.root).resolve()
        for row in conn.execute("SELECT DISTINCT file_path FROM document_version")
    }
    return sorted(path for path in store.root.glob("*.pdf")
                  if re.fullmatch(r"[0-9a-f]{64}\.pdf", path.name) and path.resolve() not in referenced)


def main():
    parser = argparse.ArgumentParser(description="Clean unreferenced PDF files; stop API and workers before --delete")
    parser.add_argument("--delete", action="store_true", help="API 与 Worker 停止后执行；默认仅列出")
    args = parser.parse_args()
    with psycopg.connect(Settings.from_env().database_url) as conn:
        for path in unreferenced_files(conn, LocalFileStore()):
            if args.delete:
                path.unlink()
            print(path.name)


if __name__ == "__main__":
    main()
