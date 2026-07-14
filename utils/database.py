import sqlite3
import os
from datetime import datetime

DB_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "drowsiness.db")


def init_db():
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("""
        CREATE TABLE IF NOT EXISTS events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            event_type TEXT NOT NULL,   -- BLINK, MICROSLEEP, YAWN, HEAD_DROP, ALERT
            ear REAL,
            mar REAL,
            perclos REAL,
            duration_ms INTEGER
        )
    """)
    c.execute("""
        CREATE TABLE IF NOT EXISTS sessions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            started_at TEXT NOT NULL,
            ended_at TEXT,
            total_alerts INTEGER DEFAULT 0,
            total_yawns INTEGER DEFAULT 0
        )
    """)
    conn.commit()
    conn.close()


def log_event(event_type, ear=None, mar=None, perclos=None, duration_ms=None):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute(
        "INSERT INTO events (timestamp, event_type, ear, mar, perclos, duration_ms) VALUES (?, ?, ?, ?, ?, ?)",
        (datetime.now().isoformat(), event_type, ear, mar, perclos, duration_ms)
    )
    conn.commit()
    conn.close()


def start_session():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("INSERT INTO sessions (started_at) VALUES (?)", (datetime.now().isoformat(),))
    session_id = c.lastrowid
    conn.commit()
    conn.close()
    return session_id


def end_session(session_id, total_alerts, total_yawns):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute(
        "UPDATE sessions SET ended_at = ?, total_alerts = ?, total_yawns = ? WHERE id = ?",
        (datetime.now().isoformat(), total_alerts, total_yawns, session_id)
    )
    conn.commit()
    conn.close()


def get_recent_events(limit=50):
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    c = conn.cursor()
    c.execute("SELECT * FROM events ORDER BY id DESC LIMIT ?", (limit,))
    rows = [dict(r) for r in c.fetchall()]
    conn.close()
    return rows


def get_sessions(limit=20):
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    c = conn.cursor()
    c.execute("SELECT * FROM sessions ORDER BY id DESC LIMIT ?", (limit,))
    rows = [dict(r) for r in c.fetchall()]
    conn.close()
    return rows
