"""
db/persistence.py

SQLite-backed persistence for:
  - employees    (seeded from JSON files)
  - submissions  (one per employee trip)
  - line_items   (one per receipt)
  - overrides    (reviewer override with comment + timestamp)

Survives server restarts.
"""

from __future__ import annotations
import json
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
load_dotenv()

DB_PATH = os.getenv("SQLITE_DB_PATH", "./northwind.db")


# ── connection ────────────────────────────────────────────────────────────────
@contextmanager
def _conn():
    con = sqlite3.connect(DB_PATH, check_same_thread=False)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA journal_mode=WAL")
    try:
        yield con
        con.commit()
    finally:
        con.close()


# ── schema ────────────────────────────────────────────────────────────────────
_DDL = """
CREATE TABLE IF NOT EXISTS employees (
    id            TEXT PRIMARY KEY,
    name          TEXT NOT NULL,
    email         TEXT,
    grade         TEXT,
    manager       TEXT,
    department    TEXT,
    trip_purpose  TEXT,
    trip_start    TEXT,
    trip_end      TEXT,
    raw_json      TEXT
);

CREATE TABLE IF NOT EXISTS submissions (
    id            TEXT PRIMARY KEY,
    employee_id   TEXT NOT NULL,
    created_at    TEXT NOT NULL,
    status        TEXT NOT NULL DEFAULT 'pending',
    FOREIGN KEY(employee_id) REFERENCES employees(id)
);

CREATE TABLE IF NOT EXISTS line_items (
    id             TEXT PRIMARY KEY,
    submission_id  TEXT NOT NULL,
    filename       TEXT,
    vendor         TEXT,
    date           TEXT,
    amount         REAL,
    currency       TEXT DEFAULT 'USD',
    category       TEXT,
    verdict        TEXT,
    confidence     REAL,
    reasoning      TEXT,
    cited_clauses  TEXT,   -- JSON list
    retrieved_chunks TEXT, -- JSON list
    low_retrieval  INTEGER DEFAULT 0,
    parse_method   TEXT,
    raw_text       TEXT,
    created_at     TEXT NOT NULL,
    FOREIGN KEY(submission_id) REFERENCES submissions(id)
);

CREATE TABLE IF NOT EXISTS overrides (
    id            TEXT PRIMARY KEY,
    line_item_id  TEXT NOT NULL,
    reviewer      TEXT,
    new_verdict   TEXT,
    comment       TEXT,
    created_at    TEXT NOT NULL,
    FOREIGN KEY(line_item_id) REFERENCES line_items(id)
);
"""


def init_db():
    with _conn() as con:
        for stmt in _DDL.strip().split(";"):
            stmt = stmt.strip()
            if stmt:
                con.execute(stmt)


# ── employees ─────────────────────────────────────────────────────────────────
def upsert_employee(emp: dict[str, Any]) -> str:
    emp_id = emp.get("id") or emp.get("employee_id") or emp.get("email") or emp["name"].lower().replace(" ", "_")
    with _conn() as con:
        con.execute("""
            INSERT OR REPLACE INTO employees
              (id, name, email, grade, manager, department, trip_purpose, trip_start, trip_end, raw_json)
            VALUES (?,?,?,?,?,?,?,?,?,?)
        """, (
            emp_id,
            emp.get("name", ""),
            emp.get("email", ""),
            str(emp.get("grade", "")),
            emp.get("manager", ""),
            emp.get("department", ""),
            emp.get("trip_purpose", emp.get("purpose", "")),
            emp.get("trip_start", emp.get("start_date", "")),
            emp.get("trip_end",   emp.get("end_date", "")),
            json.dumps(emp),
        ))
    return emp_id


def get_all_employees() -> list[dict]:
    with _conn() as con:
        rows = con.execute("SELECT * FROM employees ORDER BY name").fetchall()
    return [dict(r) for r in rows]


def get_employee(emp_id: str) -> dict | None:
    with _conn() as con:
        row = con.execute("SELECT * FROM employees WHERE id=?", (emp_id,)).fetchone()
    return dict(row) if row else None


# ── submissions ───────────────────────────────────────────────────────────────
def create_submission(employee_id: str) -> str:
    import uuid
    sub_id = str(uuid.uuid4())
    now    = datetime.now(timezone.utc).isoformat()
    with _conn() as con:
        con.execute(
            "INSERT INTO submissions (id, employee_id, created_at, status) VALUES (?,?,?,?)",
            (sub_id, employee_id, now, "pending"),
        )
    return sub_id


def get_submissions(employee_id: str | None = None) -> list[dict]:
    with _conn() as con:
        if employee_id:
            rows = con.execute("""
                SELECT s.*, e.name as employee_name
                FROM submissions s JOIN employees e ON s.employee_id=e.id
                WHERE s.employee_id=?
                ORDER BY s.created_at DESC
            """, (employee_id,)).fetchall()
        else:
            rows = con.execute("""
                SELECT s.*, e.name as employee_name
                FROM submissions s JOIN employees e ON s.employee_id=e.id
                ORDER BY s.created_at DESC
            """).fetchall()
    return [dict(r) for r in rows]


def get_submission(sub_id: str) -> dict | None:
    with _conn() as con:
        row = con.execute("SELECT * FROM submissions WHERE id=?", (sub_id,)).fetchone()
    return dict(row) if row else None


def update_submission_status(sub_id: str, status: str):
    with _conn() as con:
        con.execute("UPDATE submissions SET status=? WHERE id=?", (status, sub_id))


# ── line items ────────────────────────────────────────────────────────────────
def save_line_item(
    submission_id: str,
    filename:      str,
    receipt,                # ReceiptData
    verdict_result,         # VerdictResult
) -> str:
    import uuid
    item_id = str(uuid.uuid4())
    now     = datetime.now(timezone.utc).isoformat()

    cited_json    = json.dumps([
        {"doc_id": c.doc_id, "section": c.section, "quote": c.quote}
        for c in verdict_result.cited_clauses
    ])
    chunks_json   = json.dumps(verdict_result.retrieved_chunks)

    with _conn() as con:
        con.execute("""
            INSERT INTO line_items
              (id, submission_id, filename, vendor, date, amount, currency,
               category, verdict, confidence, reasoning, cited_clauses,
               retrieved_chunks, low_retrieval, parse_method, raw_text, created_at)
            VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
        """, (
            item_id, submission_id, filename,
            receipt.vendor, receipt.date, receipt.amount, receipt.currency,
            verdict_result.category, verdict_result.verdict,
            verdict_result.confidence, verdict_result.reasoning,
            cited_json, chunks_json,
            int(verdict_result.low_retrieval), receipt.parse_method, receipt.raw_text[:2000],
            now,
        ))
    return item_id


def get_line_items(submission_id: str) -> list[dict]:
    with _conn() as con:
        rows = con.execute(
            "SELECT * FROM line_items WHERE submission_id=? ORDER BY created_at",
            (submission_id,)
        ).fetchall()
    items = []
    for r in rows:
        d = dict(r)
        d["cited_clauses"]    = json.loads(d.get("cited_clauses") or "[]")
        d["retrieved_chunks"] = json.loads(d.get("retrieved_chunks") or "[]")
        items.append(d)
    return items


# ── overrides ─────────────────────────────────────────────────────────────────
def save_override(
    line_item_id: str,
    reviewer:     str,
    new_verdict:  str,
    comment:      str,
) -> str:
    import uuid
    ov_id = str(uuid.uuid4())
    now   = datetime.now(timezone.utc).isoformat()
    with _conn() as con:
        con.execute("""
            INSERT INTO overrides (id, line_item_id, reviewer, new_verdict, comment, created_at)
            VALUES (?,?,?,?,?,?)
        """, (ov_id, line_item_id, reviewer, new_verdict, comment, now))
    return ov_id


def get_overrides(line_item_id: str) -> list[dict]:
    with _conn() as con:
        rows = con.execute(
            "SELECT * FROM overrides WHERE line_item_id=? ORDER BY created_at DESC",
            (line_item_id,)
        ).fetchall()
    return [dict(r) for r in rows]


def get_all_overrides_for_submission(submission_id: str) -> list[dict]:
    with _conn() as con:
        rows = con.execute("""
            SELECT o.* FROM overrides o
            JOIN line_items li ON o.line_item_id = li.id
            WHERE li.submission_id=?
            ORDER BY o.created_at DESC
        """, (submission_id,)).fetchall()
    return [dict(r) for r in rows]


# ── seed employees from data/ folder ─────────────────────────────────────────
def seed_employees_from_dir(submissions_dir: str | Path):
    """
    Walk submissions_dir, find employee_info.json in each subfolder,
    and upsert into DB.
    """
    submissions_dir = Path(submissions_dir)
    count = 0
    for emp_json in submissions_dir.rglob("employee_info.json"):
        try:
            data = json.loads(emp_json.read_text())
            upsert_employee(data)
            count += 1
        except Exception as e:
            print(f"[seed] Error with {emp_json}: {e}")
    return count
