"""Fernet-encrypted pseudonym vault (blueprint §8; Day 10).

Table ``pseudonym_vault(token, entity_type, seq, value_encrypted, value_index, created_at)``:

- ``value_encrypted``: the real value, encrypted with **Fernet** (AES-128-CBC + HMAC-SHA256,
  authenticated). The key comes from the ``FERNET_KEY`` environment variable, never the repo.
  ``FERNET_KEY`` may hold several comma-separated keys: the first encrypts, all decrypt
  (``MultiFernet``), which is how a key is rotated (``ae vault-rotate``).
- ``value_index``: HMAC-SHA256 of ``entity|value`` under a key derived from the primary Fernet
  key. Fernet ciphertexts are randomised, so this keyed "blind index" is what lets the same value
  get the same token again without decrypting the table. Without the key it reveals nothing
  but equality.
- ``seq``: the token's number. ``(entity_type, seq)`` and ``(entity_type, value_index)`` are
  unique, so two API workers cannot hand out the same token or two tokens for one value; a
  collision is retried.
- Retention **shreds** an entry (ciphertext and index set to NULL) instead of deleting the row,
  so a token number is never reused: an old explanation that says ``IP_07`` can never come to
  mean a different address. A value seen again after shredding gets a new token.

The vault implements ``TokenStore``, so ``TokenMap(store=Vault(...))`` makes tokens persistent.
Only ``reveal`` decrypts, and the API only calls it for the ``analyst`` role, audit-logged.
"""

from __future__ import annotations

import hashlib
import hmac
from collections.abc import Iterable
from datetime import datetime, timedelta

from cryptography.fernet import Fernet, InvalidToken, MultiFernet
from sqlalchemy import Integer, LargeBinary, String, UniqueConstraint, func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Mapped, Session, mapped_column, sessionmaker

from alert_explainer.db import Base, UTCDateTime, session_scope, utcnow
from alert_explainer.privacy.pseudonymise import ENTITY_PREFIX, PREFIX_ENTITY, canonical

INDEX_KEY_CONTEXT = b"alert-explainer/pseudonym-vault/index/v1"
PLACEHOLDER_KEYS = {"replace-with-fernet-key", "", "change-me"}


class VaultError(RuntimeError):
    pass


class VaultEntry(Base):
    __tablename__ = "pseudonym_vault"
    __table_args__ = (
        UniqueConstraint("entity_type", "seq", name="uq_vault_entity_seq"),
        UniqueConstraint("entity_type", "value_index", name="uq_vault_entity_index"),
    )

    token: Mapped[str] = mapped_column(String(24), primary_key=True)
    entity_type: Mapped[str] = mapped_column(String(16))
    seq: Mapped[int] = mapped_column(Integer)
    value_encrypted: Mapped[bytes | None] = mapped_column(LargeBinary, nullable=True)
    value_index: Mapped[str | None] = mapped_column(String(64), nullable=True)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime, default=utcnow, index=True)


def parse_keys(keys: str | Iterable[str]) -> list[bytes]:
    items = [k.strip() for k in keys.split(",")] if isinstance(keys, str) else list(keys)
    items = [k for k in items if k]
    if not items or any(k in PLACEHOLDER_KEYS for k in items):
        raise VaultError(
            "FERNET_KEY is not set. Generate one with: "
            'python -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"'
        )
    try:
        for k in items:
            Fernet(k)
    except (ValueError, TypeError) as e:
        raise VaultError("FERNET_KEY is not a valid Fernet key (32 url-safe base64 bytes)") from e
    return [k.encode() for k in items]


class Vault:
    def __init__(self, sessions: sessionmaker[Session], keys: str | Iterable[str]) -> None:
        raw = parse_keys(keys)
        self.sessions = sessions
        self.fernet = MultiFernet([Fernet(k) for k in raw])
        self._index_key = hmac.new(raw[0], INDEX_KEY_CONTEXT, hashlib.sha256).digest()

    # ------------------------------------------------------------------ helpers
    def index(self, entity: str, value: str) -> str:
        msg = f"{entity}|{canonical(entity, value)}".encode()
        return hmac.new(self._index_key, msg, hashlib.sha256).hexdigest()

    def _encrypt(self, value: str) -> bytes:
        return self.fernet.encrypt(value.encode("utf-8"))

    def _decrypt(self, blob: bytes) -> str:
        try:
            return self.fernet.decrypt(blob).decode("utf-8")
        except InvalidToken as e:
            raise VaultError("vault entry cannot be decrypted with the configured keys") from e

    # ------------------------------------------------------------------ TokenStore
    def lookup(self, entity: str, value: str) -> str | None:
        with session_scope(self.sessions) as s:
            return s.scalar(
                select(VaultEntry.token).where(
                    VaultEntry.entity_type == entity,
                    VaultEntry.value_index == self.index(entity, value),
                )
            )

    def get_or_create(self, entity: str, value: str, retries: int = 5) -> str:
        if entity not in ENTITY_PREFIX:
            raise ValueError(f"unknown entity type {entity!r}")
        value = canonical(entity, value)
        idx = self.index(entity, value)
        for _ in range(retries):
            existing = self.lookup(entity, value)
            if existing is not None:
                return existing
            try:
                with session_scope(self.sessions) as s:
                    seq = (
                        s.scalar(
                            select(func.max(VaultEntry.seq)).where(VaultEntry.entity_type == entity)
                        )
                        or 0
                    ) + 1
                    token = f"{ENTITY_PREFIX[entity]}_{seq:02d}"
                    s.add(
                        VaultEntry(
                            token=token,
                            entity_type=entity,
                            seq=seq,
                            value_encrypted=self._encrypt(value),
                            value_index=idx,
                        )
                    )
                return token
            except IntegrityError:
                continue  # another writer took this seq or this value; look again
        raise VaultError(f"could not allocate a {entity} token after {retries} attempts")

    def reveal(self, token: str) -> str | None:
        with session_scope(self.sessions) as s:
            row = s.get(VaultEntry, token)
            if row is None or row.value_encrypted is None:
                return None
            return self._decrypt(row.value_encrypted)

    # ------------------------------------------------------------------ maintenance
    def count(self) -> dict[str, int]:
        with session_scope(self.sessions) as s:
            rows = s.execute(
                select(VaultEntry.entity_type, func.count())
                .where(VaultEntry.value_encrypted.is_not(None))
                .group_by(VaultEntry.entity_type)
            ).all()
            return {str(e): int(n) for e, n in rows}

    def rotate(self) -> int:
        """Re-encrypt every value with the primary key and recompute the blind index.

        Run right after putting a new key first in ``FERNET_KEY`` (old keys after it); once it
        has run, the old keys can be removed.
        """
        n = 0
        with session_scope(self.sessions) as s:
            for row in s.scalars(select(VaultEntry).where(VaultEntry.value_encrypted.is_not(None))):
                assert row.value_encrypted is not None  # noqa: S101 - filtered above
                value = self._decrypt(row.value_encrypted)
                row.value_encrypted = self._encrypt(value)
                row.value_index = self.index(PREFIX_ENTITY[row.token.split("_")[0]], value)
                n += 1
        return n

    def purge(
        self, older_than: timedelta, keep: set[str] | None = None, now: datetime | None = None
    ) -> int:
        """Retention (blueprint §8): shred entries created before ``now - older_than`` that no
        retained alert or explanation still refers to (``keep``)."""
        cutoff = (now or utcnow()) - older_than
        keep = keep or set()
        n = 0
        with session_scope(self.sessions) as s:
            rows = s.scalars(
                select(VaultEntry).where(
                    VaultEntry.created_at < cutoff, VaultEntry.value_encrypted.is_not(None)
                )
            )
            for row in rows:
                if row.token in keep:
                    continue
                row.value_encrypted = None
                row.value_index = None
                n += 1
        return n
