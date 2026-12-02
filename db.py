"""SQLite storage: users (with hashed passwords) and incidents."""
import hashlib
import hmac
import os
import re
import sqlite3
from contextlib import closing

import pandas as pd

DB = "incidents.db"


def _conn():
    c = sqlite3.connect(DB)
    c.row_factory = sqlite3.Row
    c.execute("""CREATE TABLE IF NOT EXISTS users (
        id INTEGER PRIMARY KEY AUTOINCREMENT, username TEXT UNIQUE NOT NULL, email TEXT UNIQUE NOT NULL,
        salt TEXT NOT NULL, password_hash TEXT NOT NULL, role TEXT DEFAULT 'user',
        created_at TEXT DEFAULT CURRENT_TIMESTAMP)""")
    c.execute("""CREATE TABLE IF NOT EXISTS incidents (
        id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT DEFAULT CURRENT_TIMESTAMP,
        user_id INTEGER, reporter TEXT, title TEXT, description TEXT, category TEXT, category_conf REAL,
        priority TEXT, priority_conf REAL, summary TEXT, summary_source TEXT)""")
    return c


# ---------- authentication ----------
def _hash(password: str, salt: bytes) -> str:
    return hashlib.pbkdf2_hmac("sha256", password.encode(), salt, 200_000).hex()


def register_user(username: str, email: str, password: str, confirm: str):
    """Returns (ok, message). The very first registered user becomes the admin."""
    username, email = username.strip(), email.strip().lower()
    if len(username) < 3:
        return False, "Username must be at least 3 characters."
    if not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", email):
        return False, "Enter a valid email address."
    if len(password) < 6:
        return False, "Password must be at least 6 characters."
    if password != confirm:
        return False, "Passwords do not match."
    salt = os.urandom(16)
    with closing(_conn()) as c:
        if c.execute("SELECT 1 FROM users WHERE username=? OR email=?", (username, email)).fetchone():
            return False, "Username or email is already registered."
        role = "admin" if c.execute("SELECT COUNT(*) FROM users").fetchone()[0] == 0 else "user"
        c.execute("INSERT INTO users (username,email,salt,password_hash,role) VALUES (?,?,?,?,?)",
                  (username, email, salt.hex(), _hash(password, salt), role))
        c.commit()
    return True, f"Account created ({role}). You can log in now."


def authenticate(identifier: str, password: str):
    """identifier = username or email. Returns a user dict or None."""
    with closing(_conn()) as c:
        row = c.execute("SELECT * FROM users WHERE username=? OR email=?",
                        (identifier.strip(), identifier.strip().lower())).fetchone()
    if row and hmac.compare_digest(row["password_hash"], _hash(password, bytes.fromhex(row["salt"]))):
        return {"id": row["id"], "username": row["username"], "email": row["email"], "role": row["role"]}
    return None


# ---------- incidents ----------
def save_incident(**f):
    with closing(_conn()) as c:
        c.execute("""INSERT INTO incidents (user_id,reporter,title,description,category,category_conf,
                     priority,priority_conf,summary,summary_source) VALUES
                     (:user_id,:reporter,:title,:description,:category,:category_conf,
                      :priority,:priority_conf,:summary,:summary_source)""", f)
        c.commit()


def load_incidents(user_id=None) -> pd.DataFrame:
    """user_id=None -> all incidents (admin); otherwise only that user's."""
    q, params = "SELECT * FROM incidents", ()
    if user_id is not None:
        q, params = q + " WHERE user_id=?", (user_id,)
    with closing(_conn()) as c:
        return pd.read_sql_query(q + " ORDER BY id DESC", c, params=params)
