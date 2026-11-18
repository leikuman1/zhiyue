from uuid import UUID

from uuid6 import uuid7

PREFIXES = frozenset("kb doc ver chk ses msg task qa run cfg case bat".split())


def new_id() -> UUID:
    return uuid7()


def display_id(kind: str, value: UUID) -> str:
    if kind not in PREFIXES:
        raise ValueError("Unknown ID kind")
    return f"{kind}_{value}"
