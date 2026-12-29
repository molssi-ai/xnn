"""Fidelity of the xnn UMA to the reference code (fairchem-core 2.x, an external oracle).

    python uma_fidelity.py [float64|float32] [numbers of the variants]

Weights of randomly initialized xnn models are copied into the reference backbone and
heads; both evaluate the xnn neighbor list. Energies, forces and the stress of random
molecules, a mixed-task batch and a periodic cell are compared, with the frames of the
reference replaced by those of xnn (the same roll about every edge) and, for the gated
activation, also with the reference's own frames, on which the model does not depend.
The last printed line is the worst relative error (energies relative to ``max(|E|, 1)``,
forces and stress to their largest component).
"""
import contextlib
import re
import sys

import numpy as np
import torch

from xnn.common.data import collate, structure_to_graph
from xnn.common.models import ForceStressOutput
from xnn.common.models.escn import EdgeFrames
from xnn.gnn.models.uma import UMA

SMALL = dict(n_features=16, n_interactions=2, cutoff=4.0, n_rbf=12, hidden_channels=12, edge_channels=10,
             num_experts=4, tasks=["oc20", "omol", "omat"], expert_dropout=0.0)

VARIANTS = [
    ("UMA-S layout, L=2 M=2", {}),
    ("dense, L=4 M=2", dict(l_max=4, num_experts=0)),
    ("experts, L=3 M=1", dict(l_max=3, m_max=1)),
    ("grid MLP, Fourier embeddings", dict(feed_forward="grid", charge_spin_embedding="fourier")),
    ("S2 activation, separable norm, L=3 M=2", dict(l_max=3, activation="s2", norm_type="layer_norm_sh")),
    ("degree norm, no composition", dict(norm_type="layer_norm", use_composition=False)),
    ("charge and spin channels", dict(charge_channels=3, spin_channels=2)),
    ("direct forces", dict(direct_forces=True)),
]


class _Batch(dict):
    """The reference's input: a dictionary with attribute access."""

    __getattr__ = dict.__getitem__

    def get(self, key, default=None):
        return self[key] if key in self else default


def random_structure(n, seed, periodic=False, elements=(1, 1, 6, 7, 8)):
    rng = np.random.default_rng(seed)
    if periodic:
        cell = np.diag(rng.uniform(5.5, 7.0, 3)) + rng.uniform(-0.4, 0.4, (3, 3))
        s = {"pos": rng.uniform(0, 1, (n, 3)) @ cell, "cell": cell, "pbc": [True, True, True]}
    else:
        s = {"pos": rng.uniform(-2.2, 2.2, (n, 3))}
    s["atomic_numbers"] = rng.choice(elements, size=n)
    return s


def graphs(cutoff, dtype):
    """The test cases: ions of the molecular task, a batch of several tasks and a triclinic cell."""
    cases = [("cation 9", [random_structure(9, 2)], [1], [2], [1]),
             ("batch of tasks 5+9+4", [random_structure(5, 3), random_structure(9, 4), random_structure(4, 6)],
              [0, -2, 0], [1, 3, 1], [0, 1, 2]),
             ("periodic cell 8", [random_structure(8, 5, periodic=True)], [0], [1], [2])]
    for label, structures, charge, spin, head in cases:
        graph = collate([structure_to_graph(s, cutoff) for s in structures])
        graph.pos = graph.pos.to(dtype)
        if graph.cell is not None:
            graph.cell = graph.cell.to(dtype)
        graph.total_charge = torch.tensor(charge, dtype=dtype)
        graph.spin_multiplicity = torch.tensor(spin, dtype=dtype)
        graph.head = torch.tensor(head)
        yield label, graph


def randomize(model, seed=1):
    """Random biases, norms and embeddings of the edges, which start at or near zero."""
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith("bias") or "norm" in name or name.startswith("edges."):
                p.add_(0.1 * torch.randn(p.shape, generator=gen, dtype=p.dtype))


def small_uma(options, seed=0, sizes=SMALL):
    torch.manual_seed(seed)
    model = UMA(**{**sizes, **options})
    randomize(model)
    return model.eval()


def _key(name, tasks):
    """The xnn parameter (and its row, if any) of a reference parameter."""
    row = None
    match = re.fullmatch(r"dataset_embedding\.dataset_emb_dict\.(\w+)\.weight", name)
    if match:
        return "task_embedding.weight", tasks.index(match.group(1))
    for old, new in ((".rand_emb.weight", ".weight"), ("_embedding.W", "_embedding.weight"),
                     ("mix_csd.", "mix_system."), ("source_embedding.", "edges.source_embedding."),
                     ("target_embedding.", "edges.target_embedding."), ("edge_degree_embedding.", "degree_embedding."),
                     ("routing_mlp.", "routing.mlp."), ("composition_embedding.", "routing.composition_embedding."),
                     (".weights", ".weight"), ("linear.", "force_block.")):
        if name.startswith(old) or not old[0].isalpha() or old == "_embedding.W":
            name = name.replace(old, new)
    return name, row


def build_reference(model, options, sizes=SMALL, stress=False, **extra):
    """The reference backbone and heads with the weights of ``model``."""
    from fairchem.core.models.uma.escn_md import Linear_Force_Head, MLP_EFS_Head, MLP_Energy_Head
    from fairchem.core.models.uma.escn_moe import eSCNMDMoeBackbone
    o = {**sizes, **options}
    nq, ns = o.get("charge_channels", 0), o.get("spin_channels", 0)
    direct = o.get("direct_forces", False)
    backbone = eSCNMDMoeBackbone(
        num_experts=o["num_experts"], moe_dropout=0.0, use_composition_embedding=o.get("use_composition", True),
        max_num_elements=100, sphere_channels=o["n_features"], lmax=o.get("l_max", 2), mmax=o.get("m_max", 2),
        otf_graph=False, cutoff=model.cutoff, edge_channels=o["edge_channels"], num_distance_basis=o["n_rbf"],
        direct_forces=direct, regress_forces=True, regress_stress=stress and not direct,
        num_layers=o["n_interactions"], hidden_channels=o["hidden_channels"],
        norm_type=o.get("norm_type", "rms_norm_sh"), act_type=o.get("activation", "gate"),
        ff_type=o.get("feed_forward", "spectral"),
        chg_spin_emb_type={"table": "rand_emb", "fourier": "pos_emb"}[o.get("charge_spin_embedding", "table")],
        cs_emb_grad=True, dataset_list=list(o["tasks"]), always_use_pbc=False,
        charge_balanced_channels=list(range(nq)), spin_balanced_channels=list(range(nq, nq + ns)), **extra)
    energy = (MLP_Energy_Head if direct else MLP_EFS_Head)(backbone, wrap_property=False)
    force = Linear_Force_Head(backbone) if direct else None
    dtype, device = model.mix_system.weight.dtype, model.mix_system.weight.device
    mine, copied = dict(model.named_parameters()), set()
    for module in (backbone, energy, force):
        if module is None:
            continue
        module.to(device=device, dtype=dtype).eval()
        for name, p in module.named_parameters():
            key, row = _key(name, list(o["tasks"]))
            assert key in mine, (name, key)
            value = mine[key].detach() if row is None else mine[key].detach()[row]
            assert value.numel() == p.numel(), (name, tuple(p.shape), tuple(value.shape))
            with torch.no_grad():
                p.copy_(value.reshape(p.shape))
            copied.add(key)
    missing = [k for k in mine if k not in copied and k != "atom_ref.weight"]
    assert not missing, missing
    return backbone, energy, force


def reference_input(model, graph):
    n, device = graph.num_graphs, graph.pos.device
    cell = graph.cell if graph.cell is not None else torch.eye(3, dtype=graph.pos.dtype, device=device).expand(n, 3, 3)
    shift = graph.cell_shifts if graph.cell is not None else torch.zeros(graph.num_edges, 3, device=device)
    charge, spin, task = model._labels(graph)
    return _Batch(
        pos=graph.pos.detach().clone(), cell=cell.detach().clone(), atomic_numbers=graph.atomic_numbers,
        batch=graph.batch, natoms=torch.bincount(graph.batch, minlength=n), edge_index=graph.edge_index,
        nedges=torch.bincount(graph.batch[graph.edge_index[1]], minlength=n), cell_offsets=-shift,
        charge=charge, spin=spin, dataset=[model.tasks[t] for t in task.tolist()])


@contextlib.contextmanager
def xnn_frames(backbone, active=True):
    """Give the reference the edge frames of xnn."""
    if active:
        frames = EdgeFrames(backbone.lmax)

        def rotations(vec):
            frames.to(vec.device, vec.dtype)
            blocks = frames(vec)
            size = (backbone.lmax + 1) ** 2
            full = torch.cat([torch.nn.functional.pad(d, (l * l, size - (l + 1) ** 2))
                              for l, d in enumerate(blocks)], dim=1)
            return full, full.transpose(1, 2).contiguous()

        backbone._get_rotmat_and_wigner = rotations
    try:
        yield
    finally:
        if active:
            del backbone._get_rotmat_and_wigner


def reference_outputs(parts, data):
    backbone, energy_head, force_head = parts
    emb = backbone(data)
    out = energy_head(data, emb)
    result = {"energy": out["energy"].detach().reshape(-1)}
    if force_head is not None:
        result["forces"] = force_head(data, emb)["forces"].detach()
        return result
    result["forces"] = out["forces"].detach()
    if "stress" in out:
        result["stress"] = out["stress"].detach().reshape(-1, 3, 3)
    return result


def xnn_outputs(model, graph, stress):
    out = ForceStressOutput(model, compute_stress=stress)(graph)
    return {k: out[k].detach() for k in ("energy", "forces", "stress") if k in out and (k != "stress" or stress)}


def compare(a, b, label):
    worst = 0.0
    for key in a:
        x, y = a[key].double(), b[key].double()
        assert x.shape == y.shape, (key, x.shape, y.shape)
        scale = max(x.abs().max().item(), 1.0) if key == "energy" else x.abs().max().item()
        error = (x - y).abs().max().item() / scale
        print(f"  {label:78s} {key:7s} max rel error {error:.3e}")
        worst = max(worst, error)
    return worst


def run(dtype, variants):
    worst = 0.0
    for name, options in variants:
        model = small_uma(options)
        own = [True] if options.get("activation") == "s2" else [True, False]
        for label, graph in graphs(model.cutoff, dtype):
            stress = graph.cell is not None and not model.direct_forces
            parts = build_reference(model, options, stress=stress)
            mine = xnn_outputs(model, graph, stress)
            for frames in own:
                with xnn_frames(parts[0], frames):
                    theirs = reference_outputs(parts, reference_input(model, graph))
                kind = "xnn frames" if frames else "own frames"
                worst = max(worst, compare(mine, theirs, f"{name} | {label} | {kind}"))
    return worst


def main():
    dtype = {"float32": torch.float32, "float64": torch.float64}[sys.argv[1] if len(sys.argv) > 1 else "float64"]
    variants = [VARIANTS[int(k)] for k in sys.argv[2:]] or VARIANTS
    torch.set_default_dtype(dtype)
    print(f"{run(dtype, variants):.6e}")


if __name__ == "__main__":
    main()
