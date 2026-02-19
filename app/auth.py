from __future__ import annotations

import os
import secrets
from pathlib import Path

_SECRET_FILE = Path(".chainlit") / ".jwt_secret"


def ensure_chainlit_auth_secret() -> str:
    """
    Ensure CHAINLIT_AUTH_SECRET is available before Chainlit validates auth.

    When the secret is missing we read a persisted value from .chainlit/.jwt_secret
    or create a new one if necessary.
    """
    secret = os.getenv("CHAINLIT_AUTH_SECRET")
    if secret:
        return secret

    if _SECRET_FILE.exists():
        secret = _SECRET_FILE.read_text().strip()
    else:
        secret = secrets.token_hex(32)
        _SECRET_FILE.parent.mkdir(parents=True, exist_ok=True)
        _SECRET_FILE.write_text(secret)

    os.environ["CHAINLIT_AUTH_SECRET"] = secret
    return secret


__all__ = ["ensure_chainlit_auth_secret"]
