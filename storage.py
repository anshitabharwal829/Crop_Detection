"""SQLite storage for user accounts and prediction history."""
import hashlib
import hmac
import json
import os
import re
import secrets
import sqlite3
from contextlib import closing
from datetime import datetime
from pathlib import Path

MIN_PASSWORD = 8


def _connect():
    db = sqlite3.connect(os.environ.get("CROP_DB", Path(__file__).parent / "app.db"))
    db.execute("CREATE TABLE IF NOT EXISTS users (username TEXT PRIMARY KEY COLLATE NOCASE,"
               " salt BLOB NOT NULL, hash BLOB NOT NULL)")
    db.execute("CREATE TABLE IF NOT EXISTS history (id INTEGER PRIMARY KEY, username TEXT NOT NULL,"
               " created TEXT NOT NULL, kind TEXT NOT NULL, inputs TEXT NOT NULL,"
               " result TEXT NOT NULL, confidence REAL NOT NULL)")
    return db


def _hash(password, salt):
    return hashlib.scrypt(password.encode(), salt=salt, n=2**14, r=8, p=1)


def create_user(username, password):
    """Return None on success, otherwise a message explaining the rejection."""
    if not re.fullmatch(r"[A-Za-z0-9_.-]{3,32}", username):
        return "Username must be 3-32 characters: letters, numbers, '.', '_' or '-'."
    if len(password) < MIN_PASSWORD:
        return f"Password must be at least {MIN_PASSWORD} characters."
    salt = secrets.token_bytes(16)
    try:
        with closing(_connect()) as db, db:
            db.execute("INSERT INTO users VALUES (?, ?, ?)", (username, salt, _hash(password, salt)))
    except sqlite3.IntegrityError:
        return "Username already exists."
    return None


def authenticate(username, password):
    """Return the stored username if the password matches, otherwise None."""
    with closing(_connect()) as db:
        row = db.execute("SELECT username, salt, hash FROM users WHERE username = ?",
                         (username,)).fetchone()
    if row and hmac.compare_digest(row[2], _hash(password, row[1])):
        return row[0]
    return None


def add_history(username, kind, inputs, result, confidence):
    with closing(_connect()) as db, db:
        db.execute("INSERT INTO history (username, created, kind, inputs, result, confidence)"
                   " VALUES (?, ?, ?, ?, ?, ?)",
                   (username, datetime.now().isoformat(sep=" ", timespec="seconds"), kind,
                    json.dumps(inputs), result, confidence))


def get_history(username):
    with closing(_connect()) as db:
        rows = db.execute("SELECT created, kind, result, confidence, inputs FROM history"
                          " WHERE username = ? ORDER BY id DESC", (username,)).fetchall()
    return [{"Date": c, "Type": k, "Result": r, "Confidence": p, **json.loads(i)}
            for c, k, r, p, i in rows]


def clear_history(username):
    with closing(_connect()) as db, db:
        db.execute("DELETE FROM history WHERE username = ?", (username,))
