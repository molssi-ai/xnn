"""Fidelity of the xnn Cormorant to the authors' code (risilab/cormorant), used as an external oracle only.

    python cormorant_fidelity.py [float32|float64]

The authors' code is only run: models are built from its public classes with every parameter moved off its
initial value, batches come from its own dataset and collate functions, the parameters are loaded into the
xnn model by name and the energies of the same molecules are compared. The reference couples all atom pairs
of a molecule, so the xnn neighbor-list radius is wider than the molecules. Its gradient with respect to
the positions is not defined (it evaluates ``r^-p`` at the self pairs), so in float64 the xnn forces are
compared with a five-point finite difference of the reference energies.

Covered: the MD17 model at the example's defaults and at a smaller setting (two layers, degree 2, other
radial basis and charge power), hard and fixed soft cutoffs, and the QM9 model (the message passing input
and the two-network readout) at two cutoff settings. The hard cutoffs make the energy jump; coordinates
whose finite-difference steps would cross one are left out of the force comparison. The last printed line
is the worst relative energy error; in float32, the worst error in units of its bound (see
:data:`F32_BOUND`).
"""
import sys

import numpy as np
import torch

from xnn.common.data import collate, structure_to_graph
from xnn.common.models import ForceStressOutput
from xnn.gnn.models.cormorant import Cormorant

SYMBOLS = ["C", "C", "O", "H", "H", "H", "H", "H", "H"]
POS = np.array([[0.0, 0.0, 0.0], [1.52, 0.0, 0.0], [2.0, 1.35, 0.0], [-0.39, 1.03, 0.0], [-0.39, -0.51, 0.89],
                [-0.39, -0.51, -0.89], [1.9, -0.5, 0.89], [1.9, -0.5, -0.89], [2.95, 1.3, 0.0]])
ZOF = {"H": 1, "C": 6, "O": 8}

#: reference model settings (the reference argument names) and the matching xnn options
CASES = {
    "md17": ({}, {}),
    "md17-small": (dict(num_cg_levels=2, maxl=[2], max_sh=[2], num_channels=[6], basis_set=[2, 4], charge_power=1),
                   dict(n_interactions=2, l_max=2, sh_l_max=2, n_features=6, max_frequency=2, max_power=4,
                        charge_power=1)),
    "md17-hard": (dict(cutoff_type=["learn", "hard"], hard_cut_rad=3.2),
                  dict(cutoff_types=["learn", "hard"], hard_cutoff=3.2)),
    "md17-soft-fixed": (dict(cutoff_type=["soft"], soft_cut_rad=2.1, soft_cut_width=0.3),
                        dict(cutoff_types=["soft"], soft_cutoff=2.1, soft_width=0.3)),
    "qm9": ({}, dict(input_featurization="mpnn", readout="pmlp")),
    "qm9-cutoffs": (dict(soft_cut_rad=2.3, soft_cut_width=0.45, hard_cut_rad=2.9),
                    dict(input_featurization="mpnn", readout="pmlp", soft_cutoff=2.3, soft_width=0.45,
                         hard_cutoff=2.9)),
}
F32_BOUND = 1e-5
FLOOR_FACTOR = 4.0


def reference_available() -> bool:
    try:
        import cormorant.models  # noqa: F401
    except Exception:  # noqa: BLE001 - absent or broken install
        return False
    return True


def frames(seed=3, n=3):
    """Displaced copies of a small molecule and a five-atom fragment of the first."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        out.append(POS + 0.05 * rng.standard_normal(POS.shape))
    return [(SYMBOLS, p) for p in out] + [(SYMBOLS[:5], out[0][:5])]


def reference_batch(mols, dtype):
    """The reference batch dict through its own dataset and collate functions."""
    from cormorant.data.collate import batch_stack, collate_fn
    from cormorant.data.dataset import ProcessedDataset

    raw = [{"num_atoms": len(s), "energy": 0.0, "charges": np.array([ZOF[x] for x in s]), "positions": p,
            "forces": np.zeros_like(p)} for s, p in mols]
    data = {k: batch_stack([torch.as_tensor(np.asarray(m[k])) for m in raw]) if np.ndim(raw[0][k]) >= 1
            else torch.as_tensor([m[k] for m in raw]) for k in raw[0]}
    ds = ProcessedDataset(data, included_species=None, normalize=False, shuffle=False, subtract_thermo=False)
    batch = collate_fn([ds[i] for i in range(len(ds))])
    return ds, {k: (v.to(dtype) if v.is_floating_point() else v) for k, v in batch.items()}


def reference_model(kind, ds, dtype, overrides, seed=0):
    """A reference model from the example's argument defaults, every parameter moved off its initial value."""
    from cormorant.engine.utils import init_argparse

    argv, sys.argv = sys.argv, ["fidelity"]
    try:
        args = init_argparse(kind)
    finally:
        sys.argv = argv
    for k, v in overrides.items():
        setattr(args, k, v)
    if kind == "md17":
        from cormorant.models.cormorant_md17 import CormorantMD17 as cls
    else:
        from cormorant.models.cormorant_qm9 import CormorantQM9 as cls
    torch.manual_seed(seed)
    model = cls(args.maxl, args.max_sh, args.num_cg_levels, args.num_channels, ds.num_species, args.cutoff_type,
                args.hard_cut_rad, args.soft_cut_rad, args.soft_cut_width, args.weight_init, args.level_gain,
                args.charge_power, args.basis_set, ds.max_charge, args.gaussian_mask, args.top, args.input,
                args.num_mpnn_levels, device=torch.device("cpu"), dtype=dtype, cg_dict=None)
    g = torch.Generator().manual_seed(seed + 1)
    with torch.no_grad():
        for n, p in model.named_parameters():
            noise = torch.randn(p.shape, generator=g, dtype=torch.float64).to(dtype)
            if "scales" in n or "phases" in n:
                p.add_(0.2 * noise)
            elif "soft_cut_rad" in n:
                p.add_(1.0 + 0.3 * noise.abs())
            elif "soft_cut_width" in n:
                p.mul_(1.0 + 0.5 * noise.abs())
            else:
                p.add_(0.1 * float(p.std() if p.numel() > 1 else 0.01) * noise)
    return model.eval()


def transplant(ref, xnn_model):
    """Load the reference parameters into the xnn model (names and layouts)."""
    sd = ref.state_dict()
    out = {}
    for k, v in sd.items():
        parts = k.split(".")
        if k.startswith("rad_funcs.rad_funcs."):
            name = {"scales": "frequencies", "phases": "phases"}[parts[-1]]
            out[f"layers.{parts[2]}.radial.{name}"] = v.reshape(-1)
        elif k.startswith("cormorant_cg.atom_levels."):
            out[f"layers.{parts[2]}.vertex_mix.{parts[-1]}.weight"] = v
        elif k.startswith("cormorant_cg.edge_levels.") and "mix_reps" in k:
            out[f"layers.{parts[2]}.edge_mix.{parts[-1]}.weight"] = v
        elif k.startswith("cormorant_cg.edge_levels.") and "mask_layer" in k:
            name = {"soft_cut_rad": "radius", "soft_cut_width": "width"}[parts[-1]]
            out[f"layers.{parts[2]}.cutoff.{name}"] = v.reshape(-1)
        elif k.startswith("input_func_atom.lin."):
            out[f"embedding.linear.{parts[-1]}"] = v
        elif k.startswith("input_func_atom.rad_filts.0.linear.0."):
            out[f"embedding.filter.{parts[-1]}"] = v
        elif k.startswith("input_func_atom.rad_filts.0."):
            name = {"scales": "frequencies", "phases": "phases"}[parts[-1]]
            out[f"embedding.radial.{name}"] = v.reshape(-1)
        elif k.startswith("input_func_atom.mlps.0.linear."):
            out[f"embedding.mlp.{2 * int(parts[4])}.{parts[-1]}"] = v
        elif k.startswith("output_layer_atom.lin."):
            out[f"readout.linear.{parts[-1]}"] = v
        elif k.startswith("output_layer_atom.mlp"):
            block = "atom" if parts[1] == "mlp1" else "structure"
            out[f"readout.{block}.{2 * int(parts[3])}.{parts[-1]}"] = v
        else:
            raise KeyError(f"unmapped reference parameter {k}")
    missing, unexpected = xnn_model.load_state_dict(out, strict=False)
    missing = [m for m in missing if not m.startswith(("atom_ref", "energy_"))]
    radius_buffers = [m for m in missing if m.endswith(("cutoff.radius", "cutoff.width"))]
    if [m for m in missing if m not in radius_buffers] or unexpected:
        raise KeyError(f"missing {missing}, unexpected {unexpected}")
    return xnn_model


def xnn_graphs(mols, dtype):
    return collate([structure_to_graph({"pos": torch.tensor(p, dtype=dtype),
                                        "atomic_numbers": [ZOF[x] for x in s]}, 12.0) for s, p in mols])


def run_case(name, dtype):
    """Energies of the xnn model with the transplanted float64 parameters (cast to ``dtype``) and of the
    float64 reference; the xnn forces against the reference's finite differences in float64."""
    ref_over, xnn_over = CASES[name]
    kind = "qm9" if name.startswith("qm9") else "md17"
    mols = frames()
    ds, batch = reference_batch(mols, torch.float64)
    ref = reference_model(kind, ds, torch.float64, ref_over)
    opts = dict(cutoff=12.0, species=[int(z) for z in ds.included_species], charge_scale=float(ds.max_charge))
    opts.update(xnn_over)
    model = transplant(ref, Cormorant(**opts).double()).to(dtype).eval()
    with torch.no_grad():
        e_ref = ref(batch)
    out = ForceStressOutput(model)(xnn_graphs(mols, dtype))
    e = out["energy"].detach().to(torch.float64)
    scale = float(e_ref.abs().max())
    e_err = float((e - e_ref).abs().max()) / scale
    # the QM9 networks are piecewise linear (LeakyReLU): a small central step stays clear of their kinks
    fd_opts = dict(h=1e-6, central=True) if kind == "qm9" else {}
    f_err = (force_error(ref, batch, out["forces"].detach(), mols, hard_steps(name), **fd_opts)
             if dtype == torch.float64 else float("nan"))
    return e_err, f_err, scale


def hard_steps(name):
    """The distances at which the reference energy of a case jumps."""
    ref_over, xnn_over = CASES[name]
    steps = []
    if "hard" in ref_over.get("cutoff_type", []) or name.startswith("qm9"):
        steps.append(ref_over.get("hard_cut_rad", 1.73))
    return steps


def force_error(ref, batch, forces, mols, steps=(), h=2e-3, central=False):
    """Worst xnn force error relative to the largest force, against the Richardson-extrapolated five-point
    finite difference of the reference energy (or a central difference of step ``h``, for networks with
    kinks); coordinates near a hard cutoff are skipped."""
    worst, fmax = 0.0, float(forces.abs().max())
    offset = 0

    def five_point(b, a, c, step):
        vals = []
        for k in (-2, -1, 1, 2):
            pos = batch["positions"].clone()
            pos[b, a, c] += k * step
            with torch.no_grad():
                vals.append(float(ref(dict(batch, positions=pos))[b]))
        return -(vals[0] - 8 * vals[1] + 8 * vals[2] - vals[3]) / (12 * step)

    def central_difference(b, a, c, step):
        vals = []
        for k in (-1, 1):
            pos = batch["positions"].clone()
            pos[b, a, c] += k * step
            with torch.no_grad():
                vals.append(float(ref(dict(batch, positions=pos))[b]))
        return -(vals[1] - vals[0]) / (2 * step)

    for b, (s, p) in enumerate(mols):
        dist = np.linalg.norm(p[:, None] - p[None], axis=-1)
        for a in range(len(s)):
            others = np.delete(dist[a], a)
            if any(np.abs(others - c).min() < 5 * h for c in steps):
                continue
            for c in range(3):
                if central:
                    fd = central_difference(b, a, c, h)
                else:
                    fd = (64 * five_point(b, a, c, h / 2) - five_point(b, a, c, h)) / 63
                worst = max(worst, abs(fd - float(forces[offset + a, c])))
        offset += len(s)
    return worst / fmax


def main(dtype_name="float64"):
    dtype = getattr(torch, dtype_name)
    worst = 0.0
    for name in CASES:
        e_err, f_err, scale = run_case(name, dtype)
        if dtype == torch.float64:
            print(f"{name:20s} energy {e_err:.2e} (scale {scale:.3g})  forces vs FD {f_err:.2e}")
            worst = max(worst, e_err)
        else:
            ref32_err = reference_float32_error(name)
            bound = max(F32_BOUND, FLOOR_FACTOR * ref32_err)
            print(f"{name:20s} energy {e_err:.2e} (reference float32 {ref32_err:.2e}, bound {bound:.2e})")
            worst = max(worst, e_err / bound)
    print(f"{worst:.6e}")


def reference_float32_error(name):
    """The reference's own float32 energy error against its float64 energy (same parameters)."""
    ref_over, _ = CASES[name]
    kind = "qm9" if name.startswith("qm9") else "md17"
    mols = frames()
    ds64, b64 = reference_batch(mols, torch.float64)
    ds32, b32 = reference_batch(mols, torch.float32)
    r64 = reference_model(kind, ds64, torch.float64, ref_over)
    r32 = reference_model(kind, ds32, torch.float32, ref_over)
    r32.load_state_dict({k: v.float() for k, v in r64.state_dict().items()})
    del ds32
    with torch.no_grad():
        e64, e32 = r64(b64), r32(b32).double()
    return float((e32 - e64).abs().max()) / float(e64.abs().max())


if __name__ == "__main__":
    torch.set_default_dtype(torch.float64)
    main(sys.argv[1] if len(sys.argv) > 1 else "float64")
