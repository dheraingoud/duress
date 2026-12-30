"""SQLite log of gateway replies."""
import json
import sqlite3
import time

COLUMNS = ("created", "model", "status", "attempts", "latency_ms", "tokens", "cost", "request", "reply", "cuts", "forced")
JSON_COLUMNS = ("request", "cuts", "forced")


class Traces:
    def __init__(self, path: str, keep_content: bool = True):
        self.keep_content = keep_content
        self.database = sqlite3.connect(path, check_same_thread=False)
        self.database.row_factory = sqlite3.Row
        self.database.execute(f"CREATE TABLE IF NOT EXISTS traces (id INTEGER PRIMARY KEY, {', '.join(COLUMNS)})")
        self.database.commit()

    def add(self, **values) -> int:
        if not self.keep_content:
            values["request"], values["reply"] = None, None
            values["cuts"] = [{"message": "content not stored"} for _ in values["cuts"]]
        row = {"created": time.time(), "forced": None, **values}
        encoded = [json.dumps(row[c], ensure_ascii=False) if c in JSON_COLUMNS else row[c] for c in COLUMNS]
        marks = ", ".join("?" * len(COLUMNS))
        cursor = self.database.execute(f"INSERT INTO traces ({', '.join(COLUMNS)}) VALUES ({marks})", encoded)
        self.database.commit()
        return cursor.lastrowid

    def set_forced(self, trace_id: int, forced: dict) -> None:
        if not self.keep_content:
            forced = {path: {"rate": found["rate"], "wanted": []} for path, found in forced.items()}
        self.database.execute("UPDATE traces SET forced = ? WHERE id = ?", (json.dumps(forced, ensure_ascii=False), trace_id))
        self.database.commit()

    def latest(self, limit: int = 200) -> list[dict]:
        rows = self.database.execute("SELECT * FROM traces ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        return [{key: json.loads(row[key]) if key in JSON_COLUMNS else row[key] for key in row.keys()} for row in rows]
