"""Read-only natural-language querying for SQLite database files."""
from __future__ import annotations
import re, sqlite3
from pathlib import Path
from . import llm

MAX_ROWS = 100
_BLOCKED = {sqlite3.SQLITE_INSERT, sqlite3.SQLITE_UPDATE, sqlite3.SQLITE_DELETE,
 sqlite3.SQLITE_CREATE_INDEX, sqlite3.SQLITE_CREATE_TABLE, sqlite3.SQLITE_CREATE_TEMP_INDEX,
 sqlite3.SQLITE_CREATE_TEMP_TABLE, sqlite3.SQLITE_CREATE_TEMP_TRIGGER, sqlite3.SQLITE_CREATE_TEMP_VIEW,
 sqlite3.SQLITE_CREATE_TRIGGER, sqlite3.SQLITE_CREATE_VIEW, sqlite3.SQLITE_DROP_INDEX,
 sqlite3.SQLITE_DROP_TABLE, sqlite3.SQLITE_DROP_TEMP_INDEX, sqlite3.SQLITE_DROP_TEMP_TABLE,
 sqlite3.SQLITE_DROP_TEMP_TRIGGER, sqlite3.SQLITE_DROP_TEMP_VIEW, sqlite3.SQLITE_DROP_TRIGGER,
 sqlite3.SQLITE_DROP_VIEW, sqlite3.SQLITE_ALTER_TABLE, sqlite3.SQLITE_ATTACH, sqlite3.SQLITE_DETACH,
 sqlite3.SQLITE_PRAGMA}

def _connect(path: Path):
    conn = sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True, timeout=5)
    conn.set_authorizer(lambda action, a1, a2, db, trigger: sqlite3.SQLITE_DENY if action in _BLOCKED else sqlite3.SQLITE_OK)
    conn.set_progress_handler(lambda: 1, 1_000_000)
    return conn

def schema_for(path: Path) -> str:
    with _connect(path) as conn:
        rows = conn.execute("SELECT name, sql FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'").fetchall()
    return "\n".join(f"{name}: {sql}" for name, sql in rows)

def ask_database(path: Path, question: str) -> dict:
    if not path.is_file() or path.suffix.lower() not in {'.db', '.sqlite', '.sqlite3'}:
        raise ValueError('Please select a valid SQLite database file.')
    schema = schema_for(path)
    if not schema:
        raise ValueError('This database has no user tables.')
    prompt = ("Generate exactly one SQLite SELECT query. Return only SQL, no markdown. Never modify data. "
              "Use only this schema:\n" + schema + "\nQuestion: " + question[:1000])
    sql = llm.generate("You generate safe, read-only SQLite SELECT statements.", prompt).strip()
    sql = re.sub(r'^```(?:sql)?\s*|\s*```$', '', sql, flags=re.I).strip()
    if not re.match(r'^(SELECT|WITH)\b', sql, flags=re.I) or ';' in sql.rstrip(';'):
        raise ValueError('Generated SQL was rejected: only one read-only SELECT query is allowed.')
    sql = sql.rstrip(';')
    if not re.search(r'\bLIMIT\b', sql, flags=re.I):
        sql += f' LIMIT {MAX_ROWS}'
    with _connect(path) as conn:
        cursor = conn.execute(sql)
        columns = [item[0] for item in cursor.description or []]
        rows = cursor.fetchmany(MAX_ROWS)
    return {'sql': sql, 'columns': columns, 'rows': [list(row) for row in rows], 'truncated': len(rows) == MAX_ROWS}
