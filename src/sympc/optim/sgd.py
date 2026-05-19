"""Stochastic Gradient Descent."""

# stdlib
from typing import List

from sympc.tensor import MPCTensor


class SGD:
    """The SGD Optimizer Class."""

    __slots__ = ["_lr", "_parameters"]

    def __init__(self, parameters: List[MPCTensor], lr: float) -> None:
        """Initialize a new SGD optimizer.

        Args:
            parameters (List[MPCTensor]): Parameters of the module to optimize
            lr (float): learning rate
        """
        self._lr = lr
        self._parameters = parameters

    def step(self):
        """Perform one step of gradient descent."""
        pass

    def zero_grad(self):
        """Set the gradients from the parameters to to zero/None."""
        pass
