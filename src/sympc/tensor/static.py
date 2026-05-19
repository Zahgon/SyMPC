"""Module to keep static function that should usually stay in the library module.

Examples: torch.stack, torch.argmax
"""
# stdlib
from typing import Callable
from typing import Dict
from typing import List
from typing import Optional
from typing import Tuple
from typing import Union
from uuid import UUID

# third party
import numpy as np
import torch

import sympc.protocol as protocol
from sympc.session import get_session
from sympc.tensor.mpc_tensor import MPCTensor
from sympc.tensor.replicatedshare_tensor import ReplicatedSharedTensor
from sympc.tensor.share_tensor import ShareTensor
from sympc.utils import parallel_execution


def stack(tensors: List, dim: int = 0) -> MPCTensor:
    """Concatenates a sequence of tensors along a new dimension.

    Args:
        tensors (List): sequence of tensors to stacks
        dim (int): dimension to insert. Has to be between 0 and the number of
            dimensions of concatenated tensors (inclusive)

    Returns:
        MPCTensor: calculated MPCTensor
    """
    session = tensors[0].session

    args = list(
        zip(
            [str(uuid) for uuid in session.rank_to_uuid.values()],
            *[tensor.share_ptrs for tensor in tensors]
        )
    )

    stack_shares = parallel_execution(stack_share_tensor, session.parties)(args)
    from sympc.tensor import MPCTensor

    expected_shape = torch.stack(
        [torch.empty(each_tensor.shape) for each_tensor in tensors], dim=dim
    ).shape
    result = MPCTensor(shares=stack_shares, session=session, shape=expected_shape)

    return result


def stack_share_tensor(
    session_uuid_str: str, *shares: Tuple[ShareTensor]
) -> ShareTensor:
    """Helper method that performs torch.stack on the shares of the Tensors.

    Args:
        session_uuid_str (str): UUID to identify the session on each party side.
        shares (Tuple[ShareTensor]) : Shares of the tensors to be stacked

    Returns:
        ShareTensor: Respective shares after stacking
    """
    pass


def cat(tensors: List, dim: int = 0) -> MPCTensor:
    """Concatenates the given sequence of seq tensors in the given dimension.

    Args:
        tensors (List): sequence of tensors to concatenate
        dim (int): the dimension over which the tensors are concatenated

    Returns:
        MPCTensor: calculated MPCTensor
    """
    session = tensors[0].session

    args = list(
        zip(
            [str(uuid) for uuid in session.rank_to_uuid.values()],
            *[tensor.share_ptrs for tensor in tensors]
        )
    )

    if isinstance(session.protocol, protocol.FSS):
        stack_shares = parallel_execution(cat_share_tensor, session.parties)(args)
    elif isinstance(session.protocol, protocol.Falcon):
        stack_shares = parallel_execution(cat_replicatedShare_tensor, session.parties)(
            args
        )

    expected_shape = torch.cat(
        [torch.empty(each_tensor.shape) for each_tensor in tensors], dim=dim
    ).shape
    result = MPCTensor(shares=stack_shares, session=session, shape=expected_shape)

    return result


def cat_share_tensor(session_uuid_str: str, *shares: Tuple[ShareTensor]) -> ShareTensor:
    """Helper method that performs torch.cat on the shares of the Tensors.

    Args:
        session_uuid_str (str): UUID to identify the session on each party side.
        shares (Tuple[ShareTensor]): Shares of the tensors to be concatenated

    Returns:
        ShareTensor: Respective shares after concatenation
    """
    pass


def cat_replicatedShare_tensor(
    session_uuid_str: str, *shares: Tuple[ReplicatedSharedTensor]
) -> ReplicatedSharedTensor:
    """Helper method that performs torch.cat on the replicated shares of the Tensors.

    Args:
        session_uuid_str (str): UUID to identify the session on each party side.
        shares (Tuple[ReplicatedSharedTensor]): Replicated shares of the tensors to be concatenated.

    Returns:
        ReplicatedSharedTensor: Respective replicated shares after concatenation
    """
    pass


def helper_argmax(
    x: MPCTensor,
    dim: Optional[Union[int, Tuple[int]]] = None,
    keepdim: bool = False,
    one_hot: bool = False,
) -> MPCTensor:
    """Compute argmax using pairwise comparisons. Makes the number of rounds fixed, here it is 2.

    This is inspired from CrypTen.

    Args:
        x (MPCTensor): the MPCTensor on which to compute helper_argmax on
        dim (Union[int, Tuple[int]): compute argmax over a specific dimension(s)
        keepdim (bool): when one_hot is true, keep all the dimensions of the tensor
        one_hot (bool): return the argmax as a one hot vector

    Returns:
        Given the args, it returns a one hot encoding (as an MPCTensor) or the index
        of the maximum value

    Raises:
        ValueError: In case more max values are found and we need to return the index
    """
    pass


def argmax(
    x: MPCTensor,
    dim: Optional[Union[int, Tuple[int]]] = None,
    keepdim=False,
) -> MPCTensor:
    """Compute argmax using pairwise comparisons. Makes the number of rounds fixed, here it is 2.

    This is inspired from CrypTen.

    Args:
        x (MPCTensor): the MPCTensor that argmax will be computed on
        dim (Union[int, Tuple[int]): compute argmax over a specific dimension(s)
        keepdim (bool): when one_hot is true and dim is set, keep all the dimensions of the tensor

    Returns:
        The index of the maximum value as an MPCTensor
    """
    pass


def max_mpc(
    x: MPCTensor,
    dim: Optional[Union[int, Tuple[int]]] = None,
    keepdim: bool = False,
    one_hot: bool = False,
) -> Union[MPCTensor, Tuple[MPCTensor, MPCTensor]]:
    """Compute the maximum value for an MPCTensor.

    Args:
        x (MPCTensor): MPCTensor to be computed the maximum value on.
        dim (Optional[Union[int, Tuple[int]]]): The dimension over which to compute the maximum.
        keepdim (bool): when one_hot is true and dim is set, keep all the dimensions of the tensor
        one_hot (bool): to return the maximum indices as a one hot tensor

    Returns:
        A tuple representing (max MPCTensor, indices_max MPCTensor)
    """
    pass


def helper_argmax_pairwise(
    session_uuid_str, share: ShareTensor, dim: Optional[Union[int, Tuple[int]]] = None
) -> ShareTensor:
    """Helper function that would compute the difference between all the elements in a tensor.

    Credits goes to the CrypTen team.

    Args:
        session_uuid_str (str): UUID to identify the session on each party side.
        share (ShareTensor): Share tensor
        dim (Optional[Union[int, Tuple[int]]]): dimension to compute over

    Returns:
        A ShareTensor that represents the difference between each "row" in the ShareTensor.
    """
    pass


STATIC_FUNCS: Dict[str, Callable] = {
    "argmax": argmax,
    "max": max_mpc,
    "stack": stack,
    "cat": cat,
}
