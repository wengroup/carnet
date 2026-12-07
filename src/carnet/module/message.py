"""Receiver accumulation for compact CarNet messages."""

from natto.ops import EdgeTP
from natto.ops.message import resolve_weight_rows
from torch import nn


class SpatialMessage(nn.Module):
    """Apply one shared edge product to messages and accumulate by receiver."""

    def __init__(self, *args, **kwargs):
        super().__init__()
        self.edge = EdgeTP(*args, **kwargs)

    @property
    def strategy(self):
        return self.edge.strategy

    def forward(self, x, y, W, sender, receiver, num_receivers, *, weight_rows=None):
        """Sum weighted sender products into the specified receiver rows."""
        rows = resolve_weight_rows(weight_rows, sender.numel(), W.shape[0], W.device)
        if self.edge.supports_indexed:
            return self.edge.indexed(
                x, y, W, sender, receiver, num_receivers, weight_rows=rows
            )
        if rows is not None:
            W = W.index_select(0, rows)
        messages = self.edge(x[sender], y, W)
        out = messages.new_zeros((num_receivers, *messages.shape[1:]))

        return out.index_add_(0, receiver, messages)
