"""The float32 criterion of the weight-transplant fidelity tests against upstream codes.

xnn in float32 is compared with the upstream model in float32, both carrying the same weights:
energies relative to ``max(|E|, 1)``, forces relative to their largest component. A quantity
passes within :data:`F32_BOUND`, or within :data:`FLOOR_FACTOR` times the upstream's own float32
error (its float32 result against its float64 result) where that is larger. All three evaluations
see the same geometry: the positions and cell rounded to float32.
"""
import contextlib
import dataclasses

import torch

from xnn.common.data import structure_to_graph

#: float32 errors pass within this bound, or within FLOOR_FACTOR times the upstream's own float32
#: error where that is larger
F32_BOUND = 1e-5
FLOOR_FACTOR = 4.0


@contextlib.contextmanager
def default_dtype(dtype):
    """Make ``dtype`` the default dtype inside the block (upstream pipelines build their tensors in it)."""
    old = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        yield
    finally:
        torch.set_default_dtype(old)


def rounded_graphs(g, cutoff):
    """``g`` rebuilt at its positions and cell rounded to float32: its float64 and float32 forms, on the same edges."""
    s = {"pos": g.pos.detach().float().double(), "atomic_numbers": g.atomic_numbers}
    if g.cell is not None:
        s["cell"] = g.cell[0].float().double()
        s["pbc"] = g.pbc[0]
    wide = structure_to_graph(s, cutoff)
    narrow = dataclasses.replace(wide, pos=wide.pos.float(),
                                 cell=None if wide.cell is None else wide.cell.float())
    return wide, narrow


def _wide(x):
    return x.detach().double() if isinstance(x, torch.Tensor) else torch.tensor(x, dtype=torch.float64)


def float32_scores(mine, upstream32, upstream64):
    """The error of every quantity of ``upstream32`` in units of its bound: each passes at most 1."""
    scores = {}
    for key, value in upstream32.items():
        ref = _wide(value)
        scale = ref.abs().max().item()
        if key == "energy":
            scale = max(scale, 1.0)
        error = (_wide(mine[key]) - ref).abs().max().item() / scale
        floor = (ref - _wide(upstream64[key])).abs().max().item() / scale
        scores[key] = error / max(F32_BOUND, FLOOR_FACTOR * floor)
    return scores


def nequip_energy_forces(model, g, cutoff, chemical_symbols):
    """Energy and forces of a model of the upstream nequip framework on the structure of ``g``.

    The input data is built through the upstream pipeline, which takes the default dtype; that is
    the dtype of ``g.pos`` throughout, as in an upstream run in that dtype.
    """
    from nequip.data import AtomicData, AtomicDataDict
    from nequip.data.transforms import TypeMapper

    with default_dtype(g.pos.dtype):
        tm = TypeMapper(chemical_symbols=chemical_symbols)
        data = AtomicData.to_AtomicDataDict(tm(AtomicData.from_points(
            pos=g.pos.detach().clone(), r_max=cutoff, atomic_numbers=g.atomic_numbers)))
        data[AtomicDataDict.POSITIONS_KEY].requires_grad_(True)
        energy = model(data)[AtomicDataDict.TOTAL_ENERGY_KEY].sum()
        forces = -torch.autograd.grad(energy, data[AtomicDataDict.POSITIONS_KEY])[0]
    return {"energy": energy.detach(), "forces": forces}
