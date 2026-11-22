"""Day 10: the Fernet vault: persistent tokens, encryption at rest, rotation, retention."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest
from cryptography.fernet import Fernet
from sqlalchemy import select, text

from alert_explainer.db import create_all, make_engine, session_factory, session_scope
from alert_explainer.privacy.pseudonymise import TokenMap
from alert_explainer.privacy.vault import Vault, VaultEntry, VaultError


@pytest.fixture
def sessions():  # type: ignore[no-untyped-def]
    engine = make_engine("sqlite://")
    create_all(engine)
    return session_factory(engine)


def test_tokens_persist_across_processes(sessions) -> None:  # type: ignore[no-untyped-def]
    key = Fernet.generate_key().decode()
    a = TokenMap(store=Vault(sessions, key))
    assert a.token("ip", "192.168.10.50") == "IP_01"
    assert a.token("host", "web-01") == "HOST_01"
    assert a.token("ip", "172.16.0.1") == "IP_02"
    b = TokenMap(store=Vault(sessions, key))  # a new process, same database and key
    assert b.token("ip", "172.16.0.1") == "IP_02"
    assert b.token("host", "WEB-01") == "HOST_01"
    assert b.token("ip", "10.0.0.1") == "IP_03"  # numbering continues, never restarts
    assert b.reveal("HOST_01") == "web-01"


def test_values_are_encrypted_at_rest(sessions) -> None:  # type: ignore[no-untyped-def]
    vault = Vault(sessions, Fernet.generate_key().decode())
    vault.get_or_create("user", "j.smith")
    with session_scope(sessions) as s:
        raw = s.execute(text("SELECT value_encrypted, value_index FROM pseudonym_vault")).one()
    assert b"j.smith" not in raw[0] and "j.smith" not in raw[1]
    assert len(raw[1]) == 64  # HMAC-SHA256 blind index


def test_wrong_key_cannot_reveal_and_bad_keys_are_refused(sessions) -> None:  # type: ignore[no-untyped-def]
    Vault(sessions, Fernet.generate_key().decode()).get_or_create("host", "dc-01")
    other = Vault(sessions, Fernet.generate_key().decode())
    with pytest.raises(VaultError):
        other.reveal("HOST_01")
    assert other.lookup("host", "dc-01") is None  # the blind index is keyed too
    for bad in ("", "replace-with-fernet-key", "not-a-key"):
        with pytest.raises(VaultError):
            Vault(sessions, bad)


def test_rotation(sessions) -> None:  # type: ignore[no-untyped-def]
    old, new = Fernet.generate_key().decode(), Fernet.generate_key().decode()
    Vault(sessions, old).get_or_create("ip", "192.168.10.3")
    rotating = Vault(sessions, f"{new},{old}")
    assert rotating.rotate() == 1
    after = Vault(sessions, new)  # old key removed
    assert after.reveal("IP_01") == "192.168.10.3"
    assert after.get_or_create("ip", "192.168.10.3") == "IP_01"


def test_purge_shreds_and_never_reuses_a_token(sessions) -> None:  # type: ignore[no-untyped-def]
    vault = Vault(sessions, Fernet.generate_key().decode())
    vault.get_or_create("ip", "1.1.1.1")
    vault.get_or_create("ip", "2.2.2.2")
    later = datetime.now(UTC) + timedelta(days=40)
    assert vault.purge(timedelta(days=30), keep={"IP_02"}, now=later) == 1
    assert vault.reveal("IP_01") is None and vault.reveal("IP_02") == "2.2.2.2"
    assert vault.count() == {"ip": 1}
    assert vault.get_or_create("ip", "1.1.1.1") == "IP_03"  # a new token, not IP_01 again
    with session_scope(sessions) as s:
        assert (
            s.scalar(select(VaultEntry.value_encrypted).where(VaultEntry.token == "IP_01")) is None
        )
