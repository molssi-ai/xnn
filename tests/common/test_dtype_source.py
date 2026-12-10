"""The model dtype that ForceStressOutput and DomainParallel read from a model."""
import torch
from torch import nn

from xnn.common.deploy.domain import _model_dtype
from xnn.common.models.outputs import dtype_source


class _Fixed(nn.Module):
    computes_in_float64 = True

    def __init__(self, parameter=True):
        super().__init__()
        if parameter:
            self.p = nn.Parameter(torch.zeros(2, dtype=torch.float64))
        self.register_buffer("table", torch.zeros(2, dtype=torch.float64))


class _Pair(nn.Module):
    def __init__(self, fixed, other):
        super().__init__()
        self.fixed, self.other = fixed, other


def test_float64_submodules_are_passed_over():
    """A float64-only submodule does not set the dtype while another module has a floating tensor."""
    model = _Pair(_Fixed(), nn.Linear(2, 2).float())
    owner, name, t = dtype_source(model)
    assert owner is None and name is None and t is model.other.weight
    assert _model_dtype(model) == torch.float32
    buffered = _Pair(_Fixed(), nn.BatchNorm1d(2, affine=False).float())
    owner, name, t = dtype_source(buffered)
    assert owner is buffered.other and t.dtype == torch.float32 and owner._buffers[name] is t


def test_float64_models_alone_keep_their_dtype():
    """A float64-only model, alone or holding the only floating tensors, gives float64."""
    assert dtype_source(_Fixed())[2].dtype == torch.float64
    model = _Pair(_Fixed(parameter=False), nn.Identity())
    owner, name, t = dtype_source(model)
    assert owner is model.fixed and name == "table" and t.dtype == torch.float64
    assert dtype_source(nn.Identity()) is None and _model_dtype(nn.Identity()) is None
