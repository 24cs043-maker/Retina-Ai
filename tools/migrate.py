"""Copy one closed legacy SQLite database into a new encrypted file."""

from pathlib import Path
from argparse import ArgumentParser
from utils.storage import key, sql, connect


def migrate(source, target):
    if not source.is_file() or target.exists():
        raise ValueError("Supply a legacy database and a fresh destination.")
    db = sql.connect(str(source))
    try:
        tables = db.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        ).fetchall()
        if not ({"patients", "screenings"} & {t[0] for t in tables}):
            raise ValueError("Not a legacy RetinaAI store.")
        db.execute(
            f"""ATTACH DATABASE ? AS encrypted KEY "x'{key()}'" """, (str(target),)
        )
        db.execute("SELECT sqlcipher_export('encrypted')").fetchone()
        db.execute("DETACH DATABASE encrypted")
    finally:
        db.close()
    copy = connect(target)
    try:
        if copy.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
            raise RuntimeError("Integrity check failed.")
    finally:
        copy.close()


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    args = parser.parse_args()
    migrate(args.source, args.target)
