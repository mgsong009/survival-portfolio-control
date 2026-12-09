"""
db_config.py — MySQL connection settings (no passwords in code).

Set environment variables before running:
  DB_HOST=127.0.0.1
  DB_PORT=3307
  DB_USER=root
  DB_PASSWORD=your_password
  DB_NAME=capstone
"""

import os


def get_db_config() -> dict:
    """Return MySQL connection config from environment variables."""
    return {
        "host": os.getenv("DB_HOST", "127.0.0.1"),
        "port": int(os.getenv("DB_PORT", "3307")),
        "user": os.getenv("DB_USER", "root"),
        "password": os.getenv("DB_PASSWORD", ""),
        "database": os.getenv("DB_NAME", "capstone"),
        "charset": "utf8mb4",
        "autocommit": True,
    }
