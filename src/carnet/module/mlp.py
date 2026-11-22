"""Multi-layer perceptron (MLP) module."""

from torch import Tensor, nn


class MLP(nn.Module):
    """MLP with SiLU activation.

    Total number of layers is ``len(hidden_features) + 1``.

    Args:
        in_features: Size of each input sample.
        out_features: Size of each output sample.
        hidden_features: List of hidden layer sizes. If ``None``, no hidden layers.
        activation: Activation function applied between layers. Default is SiLU.
        bias: Whether every linear layer includes a bias.
        out_activation: Whether to apply the activation function after the last layer.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        hidden_features: list[int] = None,
        activation: nn.Module = nn.SiLU(),
        out_activation: bool = False,
        bias: bool = True,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.hidden_features = hidden_features
        self.out_activation = out_activation

        sizes = [in_features]
        if hidden_features is not None:
            sizes += list(hidden_features)
        sizes += [out_features]

        layers = []
        for i in range(len(sizes) - 1):
            layers.append(nn.Linear(sizes[i], sizes[i + 1], bias=bias))
            layers.append(activation)

        if not out_activation:
            layers.pop()

        self.layers = nn.Sequential(*layers)

    def forward(self, input: Tensor) -> Tensor:
        """
        Args:
            input: tensor of shape (..., in_features).

        Returns:
            tensor of shape (..., out_features).
        """
        return self.layers(input)
