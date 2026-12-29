"""Fast path of UMA's edge sums (Triton kernels).

The reference layer gathers the features of both atoms of an edge, rotates them into
the edge frame and multiplies them with the radial weights as separate operations, and
after the convolutions rotates the messages back and adds them per atom. Autograd keeps
the tensors in between, one row per edge and coefficient. Here one kernel gathers, rotates
and weighs, another applies the gated activation between the SO(2) maps, and a third rotates
back and adds. The maps are matrix products that write into one tensor per edge set.

Every step has a backward of its own that is differentiable once more (the linear ones through
:mod:`xnn.common.models.multilinear`): a force loss trains through them. Third derivatives are not supported.
"""
import torch

from xnn.common.models.fast import AutoPolicy

#: Edge counts above which ``use_fast="auto"`` takes the kernels in evaluation mode (energy and forces).
#: With reduced-precision matrix products the kernels gain from somewhat larger graphs on.
AUTO_POLICY = AutoPolicy(
    min_edges={"H200": 12_000, "A100": 7_000, "L40S": 7_000, "V100": 5_000, "A30": 3_000, "T4": 2_000},
    min_edges_float64={"H200": 9_000, "A100": 4_500, "L40S": 2_000, "V100": 2_500, "A30": 2_000, "T4": 250},
    default_min_edges=7_000, default_min_edges_float64=4_500)

#: The same for training mode (a step with a force loss, second derivatives included).
AUTO_POLICY_TRAINING = AutoPolicy(
    min_edges={"H200": 9_000, "A100": 7_000, "L40S": 5_000, "V100": 5_000, "A30": 2_000, "T4": 2_000},
    min_edges_float64={"H200": 7_000, "A100": 4_500, "L40S": 2_000, "V100": 2_000, "A30": 2_000, "T4": 250},
    default_min_edges=7_000, default_min_edges_float64=4_500)


def supported(device: torch.device, dtype: torch.dtype) -> bool:
    """Triton kernels on a CUDA device in float32 or float64."""
    from xnn.common.models.dispersion_fast._triton import supported as triton_supported
    return triton_supported(device, dtype)
