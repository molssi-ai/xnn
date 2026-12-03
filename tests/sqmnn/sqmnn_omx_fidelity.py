"""Fidelity harness: xnn's OM2, OM3, ODM2 and ODM3 against SCINE Sparrow.

The reference energies are SCF energies (hartree) from the OMx implementation of SCINE Sparrow (BSD-3-Clause),
development snapshot 7b41c57 (doi 10.5281/zenodo.7362586), whose ODM2 and ODM3 carry no dispersion term; the
structures are slightly distorted from symmetry, and the radicals are unrestricted. xnn uses the same unit
constants, so the energies agree to round-off. Run directly for a table::

    python tests/sqmnn/sqmnn_omx_fidelity.py
"""
from __future__ import annotations

from typing import Dict, List

import numpy as np
import torch

from xnn.common.data import collate, structure_to_graph
from xnn.common.data.elements import CHEMICAL_SYMBOLS
from xnn.sqmnn.models import ODM2, ODM3, OM2, OM3
from xnn.sqmnn.models.omx import HARTREE

MODELS = {"OM2": OM2, "OM3": OM3, "ODM2": ODM2, "ODM3": ODM3}

#: Structures: symbols, positions (Angstrom), total charge, spin multiplicity.
STRUCTURES = {
    "water": (["O", "H", "H"], [[-0.0182054732, -0.0012367712, 0.1044717188],
                                [-0.0221328232, 0.7507377270, -0.4705470512],
                                [-0.0277797354, -0.7785997449, -0.4749696338]], 0, 1),
    "formaldehyde": (["C", "O", "H", "H"], [[0.0008558875, 0.0102984791, 0.0074463201],
                                            [-0.0201427920, -0.0001393427, 1.2182093535],
                                            [-0.0054940655, 0.9453368997, -0.5985253602],
                                            [-0.0137333038, -0.9335337505, -0.5998623834]], 0, 1),
    "formic_acid": (["C", "O", "O", "H", "H"], [[0.0124315112, 0.4286928085, 0.0030742051],
                                                [1.0393498139, 1.0422161560, -0.0088241307],
                                                [-1.1909087613, 1.0783808620, 0.0179138869],
                                                [0.0514444634, -0.6915382541, -0.0287483276],
                                                [-1.8894610520, 0.4212405744, 0.0058518499]], 0, 1),
    "formamide": (["C", "O", "N", "H", "H", "H"], [[0.0228614035, 0.4363601225, 0.0100736082],
                                                   [1.0174002885, 1.0731915507, 0.0145668543],
                                                   [-1.2297136834, 1.0295348771, 0.0200181690],
                                                   [0.0682784925, -0.6542894168, -0.0222810156],
                                                   [-2.0476812860, 0.4458621475, 0.0179626409],
                                                   [-1.2640701413, 1.9916105643, 0.0126847692]], 0, 1),
    "fluoromethane": (["C", "F", "H", "H", "H"], [[-0.0161980923, 0.0230265645, 0.0072579494],
                                                  [0.0074999566, 0.0227994306, 1.3825211355],
                                                  [1.0414178290, -0.0181662056, -0.3823523287],
                                                  [-0.4911349741, 0.8756520130, -0.3850758871],
                                                  [-0.4966283026, -0.8750743386, -0.3688994073]], 0, 1),
    "ammonium": (["N", "H", "H", "H", "H"], [[0.0095245438, -0.0077671337, 0.0066697636],
                                             [0.5667449043, 0.5989889522, 0.5897256478],
                                             [-0.5739942293, -0.5894548742, 0.5784885533],
                                             [-0.6190775815, 0.5743325356, -0.5874507859],
                                             [0.5930647609, -0.5959192500, -0.6054778184]], 1, 1),
    "hydroxide": (["O", "H"], [[0.0043967812, 0.0233288275, 0.0159598544],
                               [-0.0188691330, 0.0034423691, 0.9654288784]], -1, 1),
    "methyl": (["C", "H", "H", "H"], [[-0.0082426545, -0.0212375854, -0.0073677378],
                                      [1.0870600979, 0.0158586162, -0.0095114692],
                                      [-0.5234029386, 0.9547167940, -0.0252099592],
                                      [-0.5649811240, -0.9070745056, 0.0204564440]], 0, 2),
    "amino": (["N", "H", "H"], [[-0.0090319468, -0.0129441324, 0.0210339478],
                                [0.0088751813, 0.8270497777, 0.5991770126],
                                [0.0211338554, -0.8090511004, 0.6297773471]], 0, 2),
}

#: Sparrow's SCF energies (hartree) of the structures, in the order of ``STRUCTURES``.
REFERENCE: Dict[str, List[float]] = {
    "OM2": [-13.287855007873965, -17.941190109519923, -30.118958277235354, -26.344576402532667,
            -23.484367113065044, -9.8180609409034876, -12.688387077611642, -6.2844124772665086,
            -8.8711006207833556],
    "OM3": [-13.562429424521664, -18.126757116065892, -30.590277621552779, -26.619958011210784,
            -23.411660036741271, -9.8782583023029442, -12.976334613711794, -6.1710619697517224,
            -8.9620675407546742],
    "ODM2": [-13.332236758335384, -17.926068360981336, -30.143478361820499, -26.280207208895902,
             -23.191465723390813, -9.7721272712297953, -12.724783357180696, -6.2325628339861581,
             -8.823990179115496],
    "ODM3": [-13.492716153877819, -18.030721940441843, -30.421424527755271, -26.593770417448212,
             -23.386683450355427, -9.9517472247935608, -12.897407015355505, -6.1527260662964931,
             -9.0331748712955964],
}


def batch(dtype: torch.dtype = torch.float64):
    """All structures in one batch, positions in ``dtype``."""
    graphs = []
    for symbols, pos, charge, mult in STRUCTURES.values():
        z = np.array([CHEMICAL_SYMBOLS.index(s) for s in symbols])
        graphs.append(structure_to_graph({"pos": torch.tensor(pos, dtype=dtype), "atomic_numbers": z,
                                          "total_charge": float(charge), "spin_multiplicity": float(mult)}, 0.1))
    return collate(graphs)


def compare(dtype: torch.dtype = torch.float64) -> List[dict]:
    """One row per method and structure: xnn's SCF energy, Sparrow's, and their difference (hartree)."""
    data = batch(dtype)
    rows = []
    for method, cls in MODELS.items():
        out = cls(dispersion=False, tol_density=1e-12, tol_energy=1e-12)(data)
        energies = (out["scf_energy"].detach() / HARTREE).tolist()
        for name, e, ref, conv in zip(STRUCTURES, energies, REFERENCE[method], out["scf_converged"].tolist()):
            rows.append({"method": method, "structure": name, "energy": e, "reference": ref, "deviation": e - ref,
                         "converged": bool(conv)})
    return rows


if __name__ == "__main__":
    for dtype in (torch.float64, torch.float32):
        print(f"positions in {dtype}")
        for row in compare(dtype):
            print(f"  {row['method']:5s} {row['structure']:14s} {row['energy']:+.12f} {row['reference']:+.12f}"
                  f" {row['deviation']:+.2e} {'' if row['converged'] else 'not converged'}")
