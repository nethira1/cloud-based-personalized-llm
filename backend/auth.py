"""
Authentication: password hashing (PBKDF2-HMAC-SHA256, stdlib only, no extra
dependency), user signup/login, and session token management. Sessions are
stored server-side in SQLite and referenced by an HttpOnly cookie -- the
frontend never handles the password after signup/login, and never sees the
raw session token in JS-accessible storage.
"""

import hashlib
import secrets
from typing import Optional

import db

SESSION_LIFETIME_SECONDS = 30 * 24 * 60 * 60  # 30 days
PBKDF2_ITERATIONS = 200_000


def hash_password(password: str, salt_hex: Optional[str] = None) -> tuple[str, str]:
    """Returns (hash_hex, salt_hex). Generates a new random salt if none given."""
    salt = bytes.fromhex(salt_hex) if salt_hex else secrets.token_bytes(16)
    derived = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, PBKDF2_ITERATIONS)
    return derived.hex(), salt.hex()


def verify_password(password: str, salt_hex: str, expected_hash_hex: str) -> bool:
    candidate_hash, _ = hash_password(password, salt_hex)
    return secrets.compare_digest(candidate_hash, expected_hash_hex)


class AccountExistsError(Exception):
    pass


class InvalidCredentialsError(Exception):
    pass


def create_user(email: str, password: str) -> int:
    email = email.strip().lower()
    if not email or "@" not in email:
        raise ValueError("Please enter a valid email address.")
    if len(password) < 6:
        raise ValueError("Password must be at least 6 characters.")

    password_hash, salt = hash_password(password)

    with db.get_connection() as conn:
        existing = conn.execute("SELECT id FROM users WHERE email = ?", (email,)).fetchone()
        if existing:
            raise AccountExistsError(
                "An account with this email already exists. Please log in instead."
            )
        cursor = conn.execute(
            "INSERT INTO users (email, password_hash, password_salt, created_at) VALUES (?, ?, ?, ?)",
            (email, password_hash, salt, db.now()),
        )
        return cursor.lastrowid


def authenticate_user(email: str, password: str) -> int:
    email = email.strip().lower()
    with db.get_connection() as conn:
        row = conn.execute(
            "SELECT id, password_hash, password_salt FROM users WHERE email = ?", (email,)
        ).fetchone()
    if not row or not verify_password(password, row["password_salt"], row["password_hash"]):
        raise InvalidCredentialsError("Incorrect email or password.")
    return row["id"]


def create_session(user_id: int) -> str:
    token = secrets.token_urlsafe(32)
    created = db.now()
    with db.get_connection() as conn:
        conn.execute(
            "INSERT INTO sessions (token, user_id, created_at, expires_at) VALUES (?, ?, ?, ?)",
            (token, user_id, created, created + SESSION_LIFETIME_SECONDS),
        )
    return token


def get_user_from_session(token: Optional[str]) -> Optional[dict]:
    if not token:
        return None
    with db.get_connection() as conn:
        row = conn.execute(
            """
            SELECT users.id AS id, users.email AS email, sessions.expires_at AS expires_at
            FROM sessions JOIN users ON sessions.user_id = users.id
            WHERE sessions.token = ?
            """,
            (token,),
        ).fetchone()
    if not row or row["expires_at"] < db.now():
        return None
    return {"id": row["id"], "email": row["email"]}


def delete_session(token: str):
    with db.get_connection() as conn:
        conn.execute("DELETE FROM sessions WHERE token = ?", (token,))
