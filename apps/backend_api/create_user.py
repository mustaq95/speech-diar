"""Create an account, or set a new password on an existing one.

    uv run python -m apps.backend_api.create_user you@example.com

Prompts for the password so it never lands in shell history. Run it with
`dev@example.com` to give the seeded dev user a password and keep every
recording it already owns.
"""

import getpass
import sys

from apps.backend_api.auth import MIN_PASSWORD_LENGTH, hash_password, normalize_email
from packages.database.models import AuthSession, User
from packages.database.session import SessionLocal, init_db


def main() -> int:
    if len(sys.argv) != 2 or "@" not in sys.argv[1]:
        print("usage: python -m apps.backend_api.create_user <email>", file=sys.stderr)
        return 2
    email = normalize_email(sys.argv[1])
    password = getpass.getpass("Password: ")
    if len(password) < MIN_PASSWORD_LENGTH:
        print(f"Password must be at least {MIN_PASSWORD_LENGTH} characters.", file=sys.stderr)
        return 1
    if getpass.getpass("Repeat password: ") != password:
        print("Passwords do not match.", file=sys.stderr)
        return 1

    init_db()
    with SessionLocal() as db:
        user = db.query(User).filter_by(email=email).one_or_none()
        created = user is None
        if created:
            user = User(email=email)
            db.add(user)
        user.password_hash = hash_password(password)
        db.flush()
        # A password change signs every device out.
        db.query(AuthSession).filter_by(user_id=user.id).delete()
        db.commit()
    print(f"{'Created' if created else 'Updated password for'} {email}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
