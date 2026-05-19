"""Beaver Triples Protocol.

D. Beaver. *Efficient multiparty protocols using circuit randomization*.
In J. Feigenbaum, editor, CRYPTO, volume **576** of Lecture Notes in
Computer Science, pages 420–432. Springer, 1991.
"""


# stdlib
import operator
from typing import Any
from typing import Dict
from typing import Iterable
from typing import List
from typing import Optional
from typing import Tuple

# third party
import torch
import torchcsprng as csprng  # type: ignore

from sympc.config import Config
from sympc.session import Session
from sympc.store import register_primitive_generator
from sympc.store import register_primitive_store_add
from sympc.store import register_primitive_store_get
from sympc.store.exceptions import EmptyPrimitiveStore
from sympc.tensor import MPCTensor
from sympc.tensor import ReplicatedSharedTensor
from sympc.tensor import ShareTensor
from sympc.utils import count_wraps

ttp_generator = csprng.create_random_device_generator()

""" Those functions should be executed by the Trusted Party """


def _get_triples(
    op_str: str,
    nr_parties: int,
    a_shape: Tuple[int],
    b_shape: Tuple[int],
    session: Session,
    ring_size: Optional[int] = None,
    config: Optional[Config] = None,
    **kwargs: Dict[Any, Any],
) -> List[Tuple[Tuple[ShareTensor, ShareTensor, ShareTensor]]]:
    """Get triples.

    The Trusted Third Party (TTP) or Crypto Provider should provide this triples Currently,
    the one that orchestrates the communication provides those triples.".

    Args:
        op_str (str): Operator string.
        nr_parties (int): Number of parties
        a_shape (Tuple[int]): Shape of a from beaver triples protocol.
        b_shape (Tuple[int]): Shape of b part from beaver triples protocol.
        session (Session) : Session to generate the triples for.
        ring_size (int) : Ring Size of the triples to generate.
        config (Config) : The configuration(base,precision) of the shares to generate.
        kwargs: Arbitrary keyword arguments for commands.

    Returns:
        List[List[3 x List[ShareTensor, ShareTensor, ShareTensor]]]:
        The generated triples a,b,c for each party.

    Raises:
        ValueError: If the triples are not consistent.
        ValueError: If the share class is invalid.
    """
    pass


""" Beaver Operations defined for Multiplication """


@register_primitive_generator("beaver_mul")
def get_triples_mul(
    *args: List[Any], **kwargs: Dict[Any, Any]
) -> Tuple[List[ShareTensor], List[ShareTensor], List[ShareTensor]]:
    """Get the beaver triples for the multiplication operation.

    Args:
        *args (List[ShareTensor]): Named arguments of :func:`beaver.__get_triples`.
        **kwargs (List[ShareTensor]): Keyword arguments of :func:`beaver.__get_triples`.

    Returns:
        Tuple[Tuple[ShareTensor, ShareTensor, ShareTensor]]: The generated triples a,b,c
        for the mul operation.
    """
    pass


@register_primitive_store_add("beaver_mul")
def mul_store_add(
    store: Dict[Any, Any],
    primitives: Iterable[Any],
    a_shape: Tuple[int],
    b_shape: Tuple[int],
) -> None:
    """Add the primitives required for the "mul" operation to the CryptoStore.

    Arguments:
        store (Dict[Any, Any]): the CryptoStore
        primitives (Iterable[Any]): the list of primitives
        a_shape (Tuple[int]): the shape of the first operand
        b_shape (Tuple[int]): the shape of the second operand
    """
    pass


@register_primitive_store_get("beaver_mul")
def mul_store_get(
    store: Dict[Tuple[int, int], List[Any]],
    a_shape: Tuple[int, ...],
    b_shape: Tuple[int, ...],
    remove: bool = True,
) -> Any:
    """Retrieve the primitives from the CryptoStore.

    Those are needed for executing the "mul" operation.

    Args:
        store (Dict[Tuple[int, int], List[Any]]): The CryptoStore.
        a_shape (Tuple[int]): The shape of the first operand.
        b_shape (Tuple[int]): The shape of the second operand.
        remove (bool): True if the primitives should be removed from the store.

    Returns:
        Any: The primitives required for the "mul" operation.

    Raises:
        EmptyPrimitiveStore: If no primitive in the store for config_key.
    """
    config_key = f"beaver_mul_{tuple(a_shape)}_{tuple(b_shape)}"

    try:
        primitives = store[config_key]
    except KeyError:
        raise EmptyPrimitiveStore(f"{config_key} does not exists in the store")

    try:
        primitive = primitives[0]
    except Exception:
        raise EmptyPrimitiveStore(f"No primitive in the store for {config_key}")

    if remove:
        del primitives[0]

    return primitive


""" Beaver Operations defined for Matrix Multiplication """


@register_primitive_generator("beaver_matmul")
def get_triples_matmul(
    *args: List[Any], **kwargs: Dict[Any, Any]
) -> Tuple[List[ShareTensor], List[ShareTensor], List[ShareTensor]]:
    """Get the beaver triples for the matmul  operation.

    Args:
        *args (List[ShareTensor]): Named arguments of :func:`beaver.__get_triples`.
        **kwargs (List[ShareTensor]): Keyword arguments of :func:`beaver.__get_triples`.

    Returns:
        Tuple[Tuple[ShareTensor, ShareTensor, ShareTensor]]: The generated triples a,b,c
        for the matmul operation.
    """
    pass


@register_primitive_store_add("beaver_matmul")
def matmul_store_add(
    store: Any,
    primitives: Iterable[Any],
    a_shape: Tuple[int],
    b_shape: Tuple[int],
) -> None:
    """Add the primitives required for the "matmul" operation to the CryptoStore.

    Args:
        store (Any): The CryptoStore.
        primitives (Iterable[Any]): The list of primitives
        a_shape (Tuple[int]): The shape of the first operand.
        b_shape (Tuple[int]): The shape of the second operand.

    """
    pass


@register_primitive_store_get("beaver_matmul")
def matmul_store_get(
    store: Dict[Tuple[int, int], List[Any]],
    a_shape: Tuple[int, ...],
    b_shape: Tuple[int, ...],
    remove: bool = True,
) -> Any:
    """Retrieve the primitives from the CryptoStore.

    Those are needed for executing the "matmul" operation.

    Args:
        store (Dict[Tuple[int, int], List[Any]]): The CryptoStore.
        a_shape (Tuple[int]): The shape of the first operand.
        b_shape (Tuple[int]): The shape of the second operand.
        remove (bool): True if the primitives should be removed from the store.

    Returns:
        Any: The primitives required for the "matmul" operation.

    Raises:
        EmptyPrimitiveStore: If no primitive in the store for config_key.
    """
    config_key = f"beaver_matmul_{tuple(a_shape)}_{tuple(b_shape)}"

    try:
        primitives = store[config_key]
    except KeyError:
        raise EmptyPrimitiveStore(f"{config_key} does not exists in the store")

    try:
        primitive = primitives[0]
    except Exception:
        raise EmptyPrimitiveStore(f"No primitive in the store for {config_key}")

    if remove:
        del primitives[0]

    return primitive


""" Beaver Operations defined for Convolution 2D """


@register_primitive_generator("beaver_conv2d")
def get_triples_conv2d(
    *args: List[Any], **kwargs: Dict[Any, Any]
) -> Tuple[List[ShareTensor], List[ShareTensor], List[ShareTensor]]:
    """Get the beaver triples for the conv2d operation.

    Args:
        *args: Arguments for _get_triples.
        **kwargs: Keyword arguments for _get_triples.

    Returns:
        Tuple[List[ShareTensor], List[ShareTensor], List[ShareTensor]]: The generated
        triples a,b,c for each party.
    """
    pass


@register_primitive_store_add("beaver_conv2d")
def conv2d_store_add(
    store: Any,
    primitives: Iterable[Any],
    a_shape: Tuple[int],
    b_shape: Tuple[int],
) -> None:
    """Add the primitives required for the "conv2d" operation to the CryptoStore.

    Args:
        store (Any): The CryptoStore.
        primitives (Iterable[Any]): The list of primitives.
        a_shape (Tuple[int]): The shape of the first operand.
        b_shape (Tuple[int]): The shape of the second operand.
    """
    pass


@register_primitive_store_get("beaver_conv2d")
def conv2d_store_get(
    store: Dict[Tuple[int, int], List[Any]],
    a_shape: Tuple[int, ...],
    b_shape: Tuple[int, ...],
    remove: bool = True,
) -> Any:
    """Retrieve the primitives from the CryptoStore.

    Those are needed for executing the "conv2d" operation.

    Args:
        store: the CryptoStore
        a_shape (Tuple[int]): The shape of the first operand.
        b_shape (Tuple[int]): The shape of the second operand.
        remove (bool): True if the primitives should be removed from the store.

    Returns:
        Any: The primitives required for the "conv2d" operation.

    Raises:
        EmptyPrimitiveStore: If no primitive in the store for config_key.
    """
    config_key = f"beaver_conv2d_{tuple(a_shape)}_{tuple(b_shape)}"

    try:
        primitives = store[config_key]
    except KeyError:
        raise EmptyPrimitiveStore(f"{config_key} does not exists in the store")

    try:
        primitive = primitives[0]
    except Exception:
        raise EmptyPrimitiveStore(f"No primitive in the store for {config_key}")

    if remove:
        del primitives[0]

    return primitive


""" Beaver Operations defined for Convolution Transpose 2D """


@register_primitive_generator("beaver_conv_transpose2d")
def get_triples_transpose2d(
    *args: List[Any], **kwargs: Dict[Any, Any]
) -> Tuple[List[ShareTensor], List[ShareTensor], List[ShareTensor]]:
    """Get the beaver triples for the conv_transpose2d operation.

    Args:
        *args: Arguments for _get_triples.
        **kwargs: Keyword arguments for _get_triples.

    Returns:
        Tuple[List[ShareTensor], List[ShareTensor], List[ShareTensor]]: The generated
        triples a,b,c for each party.
    """
    pass


@register_primitive_store_add("beaver_conv_transpose2d")
def conv_transpose2d_store_add(
    store: Any,
    primitives: Iterable[Any],
    a_shape: Tuple[int],
    b_shape: Tuple[int],
) -> None:
    """Add the primitives required for the "conv_transpose2d" operation to the CryptoStore.

    Args:
        store (Any): The CryptoStore.
        primitives (Iterable[Any]): The list of primitives.
        a_shape (Tuple[int]): The shape of the first operand.
        b_shape (Tuple[int]): The shape of the second operand.
    """
    pass


@register_primitive_store_get("beaver_conv_transpose2d")
def conv_transpose2d_store_get(
    store: Dict[Tuple[int, int], List[Any]],
    a_shape: Tuple[int, ...],
    b_shape: Tuple[int, ...],
    remove: bool = True,
) -> Any:
    """Retrieve the primitives from the CryptoStore.

    Those are needed for executing the "conv_transpose2d" operation.

    Args:
        store: the CryptoStore
        a_shape (Tuple[int]): The shape of the first operand.
        b_shape (Tuple[int]): The shape of the second operand.
        remove (bool): True if the primitives should be removed from the store.

    Returns:
        Any: The primitives required for the "conv2d" operation.

    Raises:
        EmptyPrimitiveStore: If no primitive in the store for config_key.
    """
    pass


""" Beaver Operations defined for Counting the Wrap-Arounds """


@register_primitive_generator("beaver_wraps")
def count_wraps_rand(
    nr_parties: int, shape: Tuple[int]
) -> Tuple[List[ShareTensor], List[ShareTensor]]:
    """Count wraps random.

    The Trusted Third Party (TTP) or Crypto provider should generate:

    - a set of shares for a random number
    - a set of shares for the number of wraparounds for that number

    Those shares are used when doing a public division, such that the
    end result would be the correct one.

    Args:
        nr_parties (int): Number of parties
        shape (Tuple[int]): The shape for the random value

    Returns:
        List[List[List[ShareTensor, ShareTensor]]: a list of instaces with the shares
        for a random integer value and shares for the number of wraparounds that are done when
        reconstructing the random value
    """
    pass
