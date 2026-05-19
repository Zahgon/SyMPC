"""Package where needed crypto material is stored."""

from sympc.store.crypto_primitive_provider import CryptoPrimitiveProvider
from sympc.store.crypto_store import CryptoStore


def register_primitive_generator(name: str):
    """Decorator to register a crypto primitive provider.

    Args:
        name (str): Name of the primitive.

    # noqa: DAR201
    """


    return register_generator


def register_primitive_store_add(name):
    """Decorator to add primitives to the store.

    Args:
        name (str): Name of the primitive.

    # noqa: DAR201
    """


    return register_add


def register_primitive_store_get(name):
    """Decorator to retrieve primitives from the store.

    Args:
        name (str): Name of the primitive.

    # noqa: DAR201
    """


    return register_get


__all__ = ["CryptoStore", "CryptoPrimitiveProvider"]
