"""
db_manager.py - ChordLab SQLite Database Initializer & Admin Monitoring CLI.

Database file: chordlab.db (next to app.py)
Tables:
  - users           (id, full_name, email, password_hash, is_admin, created_at)
  - password_resets (id, user_id, code_hash, token, expires_at, used, created_at)
  - analyses        (id, user_id, filename, key_name, tempo, time_signature, total_chords, unique_chords, duration, model_used, created_at)
  - activity_logs   (id, user_id, email, action, detail, created_at)

Usage:
  python db_manager.py --summary
  python db_manager.py --users
  python db_manager.py --analyses
  python db_manager.py --logs
  python db_manager.py --create-admin admin@chordlab.local AdminChordLab1! --name "ChordLab Admin"
  python db_manager.py --export-csv exports
"""

import os
import csv
import time
import sqlite3
import argparse
from datetime import datetime
from pathlib import Path
from werkzeug.security import generate_password_hash

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "chordlab.db"


def connect(db_path=DB_PATH):
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    return conn


def init_schema(db_path=DB_PATH):
    """Create or safely migrate all ChordLab monitoring & user tables."""
    conn = connect(db_path)
    try:
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                full_name TEXT NOT NULL,
                email TEXT NOT NULL UNIQUE,
                password_hash TEXT NOT NULL,
                is_admin INTEGER NOT NULL DEFAULT 0,
                created_at REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS password_resets (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                code_hash TEXT NOT NULL,
                token TEXT NOT NULL UNIQUE,
                expires_at REAL NOT NULL,
                used INTEGER NOT NULL DEFAULT 0,
                created_at REAL NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users(id)
            );
            CREATE TABLE IF NOT EXISTS analyses (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER,
                filename TEXT NOT NULL,
                key_name TEXT,
                tempo REAL,
                time_signature TEXT,
                total_chords INTEGER,
                unique_chords INTEGER,
                duration REAL,
                model_used TEXT,
                created_at REAL NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users(id)
            );
            CREATE TABLE IF NOT EXISTS activity_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER,
                email TEXT,
                action TEXT NOT NULL,
                detail TEXT,
                created_at REAL NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users(id)
            );
        """)
        # Safe migration for existing chordlab.db files created before is_admin existed
        cols = [r["name"] for r in conn.execute("PRAGMA table_info(users)").fetchall()]
        if "is_admin" not in cols:
            conn.execute("ALTER TABLE users ADD COLUMN is_admin INTEGER NOT NULL DEFAULT 0")
        conn.commit()
    finally:
        conn.close()


def ensure_admin(email, password, full_name="ChordLab Admin", db_path=DB_PATH):
    """Create an admin user or promote an existing user to admin."""
    init_schema(db_path)
    email = email.strip().lower()
    conn = connect(db_path)
    try:
        row = conn.execute("SELECT id, full_name FROM users WHERE email = ?", (email,)).fetchone()
        if row:
            conn.execute(
                "UPDATE users SET is_admin = 1, password_hash = ? WHERE id = ?",
                (generate_password_hash(password), row["id"])
            )
            uid = row["id"]
            status = "updated & promoted to admin"
        else:
            cur = conn.execute(
                "INSERT INTO users (full_name, email, password_hash, is_admin, created_at) VALUES (?, ?, ?, 1, ?)",
                (full_name, email, generate_password_hash(password), time.time())
            )
            uid = cur.lastrowid
            status = "created"
        conn.execute(
            "INSERT INTO activity_logs (user_id, email, action, detail, created_at) VALUES (?, ?, ?, ?, ?)",
            (uid, email, "admin_init", f"Admin account {status}", time.time())
        )
        conn.commit()
        return uid, status
    finally:
        conn.close()


def _fmt_ts(ts):
    if not ts:
        return "-"
    return datetime.fromtimestamp(float(ts)).strftime("%Y-%m-%d %H:%M:%S")


def print_summary(db_path=DB_PATH):
    init_schema(db_path)
    conn = connect(db_path)
    try:
        size_kb = os.path.getsize(db_path) / 1024.0
        users_n = conn.execute("SELECT COUNT(*) FROM users").fetchone()[0]
        admins_n = conn.execute("SELECT COUNT(*) FROM users WHERE is_admin = 1").fetchone()[0]
        analyses_n = conn.execute("SELECT COUNT(*) FROM analyses").fetchone()[0]
        resets_n = conn.execute("SELECT COUNT(*) FROM password_resets").fetchone()[0]
        logs_n = conn.execute("SELECT COUNT(*) FROM activity_logs").fetchone()[0]
        print(f"=== ChordLab Database Summary ({db_path}) ===")
        print(f"  File size       : {size_kb:.1f} KB")
        print(f"  Users           : {users_n} ({admins_n} admin)")
        print(f"  Song analyses   : {analyses_n}")
        print(f"  Password resets : {resets_n}")
        print(f"  Activity logs   : {logs_n}")
    finally:
        conn.close()


def print_users(db_path=DB_PATH):
    init_schema(db_path)
    conn = connect(db_path)
    try:
        rows = conn.execute("""
            SELECT u.id, u.full_name, u.email, u.is_admin, u.created_at,
                   COUNT(a.id) AS analyses_count
            FROM users u
            LEFT JOIN analyses a ON a.user_id = u.id
            GROUP BY u.id
            ORDER BY u.created_at DESC
        """).fetchall()
        print("\n--- Registered Users ---")
        print(f"{'ID':<4} {'Role':<6} {'Name':<20} {'Email':<28} {'Songs':<6} {'Created'}")
        for r in rows:
            role = "ADMIN" if r["is_admin"] else "USER"
            print(f"{r['id']:<4} {role:<6} {r['full_name'][:19]:<20} {r['email'][:27]:<28} {r['analyses_count']:<6} {_fmt_ts(r['created_at'])}")
    finally:
        conn.close()


def print_analyses(db_path=DB_PATH, limit=20):
    init_schema(db_path)
    conn = connect(db_path)
    try:
        rows = conn.execute("""
            SELECT a.id, COALESCE(u.email, 'guest') AS email, a.filename,
                   a.key_name, a.tempo, a.total_chords, a.model_used, a.created_at
            FROM analyses a
            LEFT JOIN users u ON u.id = a.user_id
            ORDER BY a.created_at DESC LIMIT ?
        """, (limit,)).fetchall()
        print(f"\n--- Recent Analyses (latest {limit}) ---")
        for r in rows:
            print(f"  #{r['id']} | {r['email']} | {r['filename']} | {r['key_name']} | {r['tempo']} BPM | {r['total_chords']} chords ({r['model_used']}) | {_fmt_ts(r['created_at'])}")
    finally:
        conn.close()


def print_logs(db_path=DB_PATH, limit=25):
    init_schema(db_path)
    conn = connect(db_path)
    try:
        rows = conn.execute(
            "SELECT id, email, action, detail, created_at FROM activity_logs ORDER BY created_at DESC LIMIT ?",
            (limit,)
        ).fetchall()
        print(f"\n--- Activity Logs (latest {limit}) ---")
        for r in rows:
            print(f"  [{_fmt_ts(r['created_at'])}] {r['action']:<16} | {r['email'] or 'guest':<24} | {r['detail'] or ''}")
    finally:
        conn.close()


def export_csvs(out_dir, db_path=DB_PATH):
    init_schema(db_path)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    conn = connect(db_path)
    try:
        for table, sql in [
            ("users.csv", "SELECT id, full_name, email, is_admin, created_at FROM users ORDER BY id"),
            ("analyses.csv", "SELECT * FROM analyses ORDER BY created_at DESC"),
            ("activity_logs.csv", "SELECT * FROM activity_logs ORDER BY created_at DESC"),
        ]:
            cur = conn.execute(sql)
            headers = [d[0] for d in cur.description]
            rows = cur.fetchall()
            dest = out_path / table
            with open(dest, "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(headers)
                for r in rows:
                    w.writerow([r[h] for h in headers])
            print(f"Exported {len(rows)} rows -> {dest}")
    finally:
        conn.close()


def main():
    ap = argparse.ArgumentParser(description="ChordLab SQLite Admin Monitoring Utility")
    ap.add_argument("--summary", action="store_true", help="Print database counts and size")
    ap.add_argument("--users", action="store_true", help="List all registered users")
    ap.add_argument("--analyses", action="store_true", help="List recent song analyses")
    ap.add_argument("--logs", action="store_true", help="List recent activity logs")
    ap.add_argument("--create-admin", nargs=2, metavar=("EMAIL", "PASSWORD"), help="Create or promote an admin account")
    ap.add_argument("--name", default="ChordLab Admin", help="Display name for --create-admin")
    ap.add_argument("--export-csv", metavar="DIR", help="Export users, analyses, and logs to CSV files")
    args = ap.parse_args()

    init_schema()
    ran = False
    if args.create_admin:
        uid, status = ensure_admin(args.create_admin[0], args.create_admin[1], full_name=args.name)
        print(f"Admin account #{uid} ({args.create_admin[0]}) {status}.")
        ran = True
    if args.export_csv:
        export_csvs(args.export_csv)
        ran = True
    if args.summary or not (ran or args.users or args.analyses or args.logs):
        print_summary()
    if args.users or not (ran or args.summary or args.analyses or args.logs):
        print_users()
    if args.analyses:
        print_analyses()
    if args.logs:
        print_logs()


if __name__ == "__main__":
    main()
