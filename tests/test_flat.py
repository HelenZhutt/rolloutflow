import copy

import numpy as np
import torch
from torch import nn

from rolloutflow.flat import flatten_parameters


def test_flat_layout_is_bitwise_equivalent():
    torch.manual_seed(0)
    reference = nn.Sequential(nn.Linear(4, 64), nn.ReLU(), nn.Linear(64, 2))
    model = copy.deepcopy(reference)
    flat = flatten_parameters(model)
    left = torch.optim.Adam(reference.parameters(), lr=1e-3)
    right = torch.optim.Adam([flat], lr=1e-3)
    data = torch.rand(64, 4)
    for _ in range(200):
        left.zero_grad()
        (reference(data) - 1).pow(2).mean().backward()
        left.step()
        flat.grad.zero_()
        (model(data) - 1).pow(2).mean().backward()
        right.step()
    for a, b in zip(reference.parameters(), model.parameters()):
        np.testing.assert_array_equal(a.detach().numpy(), b.detach().numpy())
    # Views must still alias the flat tensor after loading external state.
    model.load_state_dict({k: torch.zeros_like(v) for k, v in model.state_dict().items()})
    assert not flat.detach().any()
