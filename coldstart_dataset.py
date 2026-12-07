"""Derive numeric features when a Tree-Bloom query supplies only its key."""

from string import ascii_lowercase, digits


def lexical_features(key: str) -> tuple[float, ...]:
    folded = key.casefold()
    unsigned_bytes = (0,) * 8
    if len(key) <= 20 and key.isascii() and key.isdecimal():
        value = int(key)
        if value < 2**64:
            unsigned_bytes = tuple(value.to_bytes(8, byteorder="big"))
    return (
        len(key), sum(char.isupper() for char in key), sum(char.isdigit() for char in key),
        sum(not char.isascii() for char in key), len(set(folded)),
        *(folded.count(char) for char in ascii_lowercase + digits + "-_.:/?@%"),
        *unsigned_bytes,
    )
