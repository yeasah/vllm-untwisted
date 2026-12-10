"""Ids for the machine, names for people, handles for clients (`docs/design/identity.md`,
"Identity").

Ids are opaque and kind-prefixed, so one in a log line says what it is and a reference to
the wrong kind of thing is visible without a lookup. A name or a handle that is exactly
id-shaped is refused, which is what lets a lookup by "id or name" never confuse the two;
the rule is generic over the prefix, so a new kind needs no change here.
"""

from __future__ import annotations

import re
import uuid

#: The kinds there are. A prefix is the kind; nothing else about an id means anything.
CONFIGURATION, RUN, INTENT, SLOT, KEY, CATALOGUE = "cfg", "run", "int", "slot", "key", "cat"
USER = "user"

ID_SHAPE = re.compile(r"[a-z]+_[0-9a-f]{12}")
HANDLE = re.compile(r"[A-Za-z0-9._-]{1,64}")


def mint(kind: str) -> str:
    return f"{kind}_{uuid.uuid4().hex[:12]}"


def kind_of(ref: str) -> str | None:
    """The kind an id names, or None for anything that is not an id."""
    return ref.split("_", 1)[0] if ID_SHAPE.fullmatch(ref) else None


def check_name(name: str) -> str:
    """A name: anything a person finds descriptive, except empty or shaped like an id."""
    if not name or not name.strip():
        raise ValueError("a name cannot be empty")
    if ID_SHAPE.fullmatch(name):
        raise ValueError(f"{name!r} is shaped like an id, and a name may not be")
    return name


def check_handle(handle: str) -> str:
    """A handle: what a client sends as its model. Short, typeable, never id-shaped."""
    if not HANDLE.fullmatch(handle):
        raise ValueError(f"{handle!r} is not a handle: letters, digits, '.', '_' and '-', "
                         f"at most 64")
    if ID_SHAPE.fullmatch(handle):
        raise ValueError(f"{handle!r} is shaped like an id, and a handle may not be")
    return handle


def handle_key(handle: str) -> str:
    """What handles are unique by. Matching is exact; two handles differing only in case
    are refused, as a trap for the people typing them."""
    return handle.lower()
