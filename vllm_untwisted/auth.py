"""Who may use the appliance: accounts for the management interface, and API keys for the
router and for the CLI (`docs/design/engines.md`, "Accounts and keys").

The secrets themselves never reach the store. A password is kept as scrypt's hash of it
with a salt of its own; a session token or API key -- random, 256 bits -- as its SHA-256,
which is enough for something nobody chose and nobody could guess. Each is shown once,
when made: a key cannot be read back, only replaced.

Pure apart from the randomness: the store keeps what this makes, the API checks with it.
"""

from __future__ import annotations

import hashlib
import hmac
import secrets

#: What every API key starts with: says what it is wherever it is pasted -- a log, a
#: config file, a secret scanner's pattern.
KEY_PREFIX = "utw_"
#: Of a key, what is kept in the clear to tell keys apart in a list: the prefix and a few
#: characters -- not enough to narrow a guess at the rest.
SHOWN = len(KEY_PREFIX) + 6

#: scrypt's cost: 2^15 x 8 x 1 takes ~50 ms and 32 MiB here -- slow for a guesser, quick
#: enough for a login.
SCRYPT_N, SCRYPT_R, SCRYPT_P = 2**15, 8, 1
SCRYPT_MAXMEM = 64 * 2**20

#: Shorter than this is refused: an account on a box that may be reachable from a network.
MIN_PASSWORD = 10


def hash_password(password: str) -> str:
    """scrypt$n$r$p$salt$hash, in hex: everything needed to check it again, and to raise
    the cost later without losing what was kept at the old one."""
    if len(password) < MIN_PASSWORD:
        raise ValueError(f"a password is at least {MIN_PASSWORD} characters")
    salt = secrets.token_bytes(16)
    digest = hashlib.scrypt(password.encode(), salt=salt, n=SCRYPT_N, r=SCRYPT_R,
                            p=SCRYPT_P, maxmem=SCRYPT_MAXMEM)
    return f"scrypt${SCRYPT_N}${SCRYPT_R}${SCRYPT_P}${salt.hex()}${digest.hex()}"


def check_password(password: str, kept: str) -> bool:
    try:
        kind, n, r, p, salt, digest = kept.split("$")
    except ValueError:
        return False
    if kind != "scrypt":
        return False
    got = hashlib.scrypt(password.encode(), salt=bytes.fromhex(salt), n=int(n), r=int(r),
                         p=int(p), maxmem=SCRYPT_MAXMEM)
    return hmac.compare_digest(got.hex(), digest)


#: A hash to check against when there is no such account, so that a wrong name takes as
#: long to refuse as a wrong password.
DECOY = None


def decoy() -> str:
    global DECOY
    if DECOY is None:
        DECOY = hash_password(secrets.token_urlsafe(16))
    return DECOY


def token() -> str:
    """A session token: 256 random bits."""
    return secrets.token_urlsafe(32)


def new_key() -> str:
    """An API key: the prefix and 256 random bits."""
    return KEY_PREFIX + secrets.token_urlsafe(32)


def digest(secret: str) -> str:
    """What is kept of a token or key, and looked up by."""
    return hashlib.sha256(secret.encode()).hexdigest()


def shown(key: str) -> str:
    """The part of a key a list shows, to tell it from the others."""
    return key[:SHOWN] + "…"
