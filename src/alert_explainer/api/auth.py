"""Passwords and tokens (blueprint §9 "Security controls checklist").

- Passwords: **Argon2id** via pwdlib (``PasswordHash.recommended()``), as in FastAPI's tutorial.
  A login for an unknown user still verifies against a dummy hash, so response time does not
  reveal which usernames exist; the error message is the same either way.
- Tokens: **HS256 JWTs** signed with ``JWT_SECRET`` (≥ 32 bytes, refused if it is the
  ``.env.example`` placeholder). Claims ``sub``, ``role``, ``iss``, ``aud``, ``iat``, ``exp`` and
  ``jti`` are all required and verified; lifetime 20 minutes by default (``AE_JWT_EXPIRE_MINUTES``).
  Only HS256 is accepted, so a token with ``alg: none`` or another algorithm is rejected.
- The role in the token is checked against the database on every request (``deps.py``): a
  demoted or disabled user loses access immediately, not when the token expires.
"""

from __future__ import annotations

import secrets
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

import jwt
from pwdlib import PasswordHash

ALGORITHM = "HS256"
MIN_SECRET_BYTES = 32
PLACEHOLDER_SECRETS = {"", "replace-with-32-byte-random-string", "change-me"}
MIN_PASSWORD_LENGTH = 12

password_hash = PasswordHash.recommended()
_DUMMY_HASH = password_hash.hash(secrets.token_urlsafe(16))


class AuthConfigError(RuntimeError):
    pass


def check_secret(secret: str) -> str:
    if secret in PLACEHOLDER_SECRETS or len(secret.encode()) < MIN_SECRET_BYTES:
        raise AuthConfigError(
            "JWT_SECRET must be a random string of at least 32 bytes. Generate one with: "
            'python -c "import secrets; print(secrets.token_urlsafe(32))"'
        )
    return secret


def hash_password(password: str) -> str:
    if len(password) < MIN_PASSWORD_LENGTH:
        raise ValueError(f"password must be at least {MIN_PASSWORD_LENGTH} characters")
    return password_hash.hash(password)


def verify_password(password: str, hashed: str | None) -> bool:
    """Constant-work check: an unknown user (``hashed=None``) costs one Argon2 verify too."""
    if hashed is None:
        password_hash.verify(password, _DUMMY_HASH)
        return False
    return password_hash.verify(password, hashed)


@dataclass(frozen=True)
class TokenConfig:
    secret: str
    issuer: str
    audience: str
    expire_minutes: int = 20


@dataclass(frozen=True)
class TokenClaims:
    sub: str
    role: str
    jti: str
    exp: datetime


def create_access_token(cfg: TokenConfig, username: str, role: str) -> tuple[str, int]:
    now = datetime.now(UTC)
    exp = now + timedelta(minutes=cfg.expire_minutes)
    claims: dict[str, Any] = {
        "sub": username,
        "role": role,
        "iss": cfg.issuer,
        "aud": cfg.audience,
        "iat": now,
        "nbf": now,
        "exp": exp,
        "jti": uuid.uuid4().hex,
    }
    return jwt.encode(claims, cfg.secret, algorithm=ALGORITHM), cfg.expire_minutes * 60


def decode_access_token(cfg: TokenConfig, token: str) -> TokenClaims:
    """Raises ``jwt.InvalidTokenError`` (or a subclass) on any problem."""
    data = jwt.decode(
        token,
        cfg.secret,
        algorithms=[ALGORITHM],
        audience=cfg.audience,
        issuer=cfg.issuer,
        options={"require": ["exp", "iat", "nbf", "sub", "iss", "aud", "jti", "role"]},
        leeway=5,
    )
    return TokenClaims(
        sub=str(data["sub"]),
        role=str(data["role"]),
        jti=str(data["jti"]),
        exp=datetime.fromtimestamp(int(data["exp"]), UTC),
    )
