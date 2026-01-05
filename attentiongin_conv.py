# attentiongin_conv.py
# Attention-based Graph Isomorphism Network Convolution Layer

from typing import Callable, Optional, Union

import torch
from torch import Tensor
import torch.nn.functional as F

from torch_geometric.nn.conv import MessagePassing
from torch_geometric.nn.inits import reset
from torch_geometric.typing import (
    Adj,
    OptPairTensor,
    Size,
)
from torch_geometric.utils import add_self_loops, softmax


class GINConvWithAttention(MessagePassing):
    """
    Graph Isomorphism Network with Attention mechanism.
    
    Combines GIN's expressive power with attention-based message weighting.
    """
    def __init__(self, nn: Callable, in_channels: int, eps: float = 0.,
                 train_eps: bool = False, negative_slope: float = 0.2,
                 dropout: float = 0., **kwargs):
        kwargs.setdefault('aggr', 'add')
        super().__init__(**kwargs)
        self.nn = nn
        self.initial_eps = eps
        self.negative_slope = negative_slope
        self.dropout = dropout

        if train_eps:
            self.eps = torch.nn.Parameter(torch.empty(1))
        else:
            self.register_buffer('eps', torch.empty(1))

        self.att_lin = torch.nn.Linear(2 * in_channels, 1, bias=False)

        self.edge_src_out: Optional[Tensor] = None
        self.edge_dst_out: Optional[Tensor] = None
        self.alpha_out: Optional[Tensor] = None
        self.e_out: Optional[Tensor] = None

        self.reset_parameters()

    def reset_parameters(self):
        reset(self.nn)
        reset(self.att_lin)
        self.eps.data.fill_(self.initial_eps)

    def forward(self, x: Union[Tensor, OptPairTensor], edge_index: Adj,
                size: Size = None) -> Tensor:

        if isinstance(x, Tensor):
            x = (x, x)

        edge_index, _ = add_self_loops(edge_index, num_nodes=x[0].size(0))

        out = self.propagate(edge_index, x=x, size=size)

        x_r = x[1]
        if x_r is not None:
            out = out + (1 + self.eps) * x_r

        return self.nn(out)

    def message(self, x_j: Tensor, x_i: Tensor, edge_index_i: Tensor, edge_index_j: Tensor) -> Tensor:
        cat_features = torch.cat([x_i, x_j], dim=-1)
        e_ij = self.att_lin(cat_features)
        e_ij = F.leaky_relu(e_ij, negative_slope=self.negative_slope)

        alpha = softmax(e_ij, edge_index_i)
        alpha = F.dropout(alpha, p=self.dropout, training=self.training)

        self.edge_src_out = edge_index_j.detach().cpu()
        self.edge_dst_out = edge_index_i.detach().cpu()
        self.alpha_out = alpha.detach().cpu()
        self.e_out = e_ij.detach().cpu()

        return alpha * x_j

    def __repr__(self) -> str:
        return f'{self.__class__.__name__}(nn={self.nn})'
