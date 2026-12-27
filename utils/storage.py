"""SQLCipher connection shared by the existing patient, referral and history stores."""

import os
import re
import secrets
from pathlib import Path
import sqlcipher3 as sql
from config import PROJECT_DIR


def key():
    value = os.getenv("RETINAAI_DB_KEY")
    if value is None:
        path = Path(os.getenv("RETINAAI_KEY_FILE", PROJECT_DIR / ".private/local.key"))
        path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        if not path.exists():
            try:
                with os.fdopen(
                    os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "w"
                ) as f:
                    f.write(secrets.token_hex(32))
            except FileExistsError:
                pass
        value = path.read_text().strip()
    if not re.fullmatch(r"[0-9a-fA-F]{64}", value):
        raise RuntimeError("Expected a 32-byte hex database key.")
    return value


def connect(path):
    db = sql.connect(str(path), timeout=10)
    try:
        db.execute(f'''PRAGMA key="x'{key()}'"''')
        if not db.execute("PRAGMA cipher_version").fetchone():
            raise RuntimeError("SQLCipher is required.")
        db.execute("SELECT count(*) FROM sqlite_master")
        db.execute("PRAGMA foreign_keys=ON")
        db.row_factory = sql.Row
        return db
    except Exception:
        db.close()
        raise
