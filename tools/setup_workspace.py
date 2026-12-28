"""Generate private settings for one isolated, trusted staff installation outside the repository."""

import argparse, getpass, os, re, secrets, json
from pathlib import Path
from cryptography.hazmat.primitives.kdf.scrypt import Scrypt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("account")
    parser.add_argument("role", choices=["Clinician", "Operator"])
    parser.add_argument(
        "directory", type=Path, help="Private directory outside the source tree"
    )
    args = parser.parse_args()
    dest = args.directory.resolve()
    if dest.is_relative_to(Path(__file__).resolve().parents[1]) or not re.fullmatch(
        "[a-zA-Z0-9_-]{3,48}", args.account
    ):
        parser.error(
            "Choose a private directory and a 3–48 character account ID using letters, numbers, dashes or underscores."
        )
    dest.mkdir(mode=0o700, parents=True, exist_ok=True)
    if (dest / "records.sqlite").exists():
        parser.error(
            "Keep the existing workspace key. Do not overwrite an existing installation."
        )
    pw = getpass.getpass("New password (at least 14 characters): ")
    if len(pw) < 14 or pw != getpass.getpass("Repeat password: "):
        parser.error("Check length and confirmation.")
    salt = secrets.token_bytes(16)
    verifier = (
        salt.hex()
        + "."
        + Scrypt(salt=salt, length=32, n=2**15, r=8, p=1).derive(pw.encode()).hex()
    )
    with open(
        dest / "workspace.toml",
        "x",
        encoding="utf-8",
        opener=lambda name, flags: os.open(name, flags, 0o600),
    ) as f:
        f.write(
            f'[workspace]\nkey = "{secrets.token_hex(32)}"\ndatabase = {json.dumps(str(dest / "records.sqlite"))}\n'
        )
        f.write(
            f'[workspace.staff.{args.account}]\nrole = "{args.role}"\nverifier = "{verifier}"\n'
        )
    print(
        "Keep workspace.toml private and back up the key separately. Use a persistent volume for records."
    )


if __name__ == "__main__":
    main()
