"""Contiguous parameter storage for small learners."""


def flatten_parameters(model):
    """Alias every parameter and gradient of *model* into one flat Parameter.

    Clipping and Adam cost a fixed number of tensor operations per tensor, and
    for a 4.6k-parameter network that dispatch overhead dominates the
    arithmetic. Optimizing one flat tensor performs the same element-wise
    arithmetic with one sixth of the dispatches. Gradients must be cleared with
    ``flat.grad.zero_()``: ``zero_grad(set_to_none=True)`` breaks the aliasing.
    """
    import torch

    parameters = list(model.parameters())
    flat = torch.nn.Parameter(torch.cat([p.detach().ravel() for p in parameters]))
    flat.grad = torch.zeros_like(flat)
    offset = 0
    for parameter in parameters:
        end = offset + parameter.numel()
        parameter.data = flat.data[offset:end].view_as(parameter)
        parameter.grad = flat.grad[offset:end].view_as(parameter)
        offset = end
    return flat
