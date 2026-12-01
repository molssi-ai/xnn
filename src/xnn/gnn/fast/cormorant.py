"""Fast path of the Cormorant vertex network (one Triton kernel per layer).

In the reference, every CG layer couples the products summed over the neighbors and the CG square
``F (x) F`` block by block: one small product with a Clebsch-Gordan matrix per pair of degrees, then a
concatenation per output degree before the vertex weights. Each block is a few tensor operations, so a layer
spends most of its time launching them. The coupling is a fixed sparse linear map, the same for every atom
and channel: here one kernel applies it to all blocks at once and writes the inputs of the vertex weights in
their final layout. Its derivative is the same kernel with the transposed map, so forces, stress and the
second derivatives of force training run through it, with the reference's numbers to round-off.
"""
from __future__ import annotations

from typing import Dict, List, Tuple

import torch

from xnn.common.models.fast import AutoPolicy

#: Edge counts above which ``use_fast="auto"`` takes the kernel in evaluation mode, per GPU model and precision.
#: The kernel replaces most of the launches of a layer, so on A100, V100, A30, L40S and T4 GPUs it wins from a single
#: small molecule on, in both precisions and modes, and stays ahead up to the largest systems measured; other GPUs
#: take the same default.
AUTO_POLICY = AutoPolicy(min_edges={}, min_edges_float64={}, default_min_edges=0, default_min_edges_float64=0)

#: The same for training mode (a step with a force loss, second derivatives included).
AUTO_POLICY_TRAINING = AutoPolicy(min_edges={}, min_edges_float64={}, default_min_edges=0,
                                  default_min_edges_float64=0)


def supported(device: torch.device, dtype: torch.dtype) -> bool:
    """Triton kernels on a CUDA device in float32 or float64."""
    from xnn.common.models.dispersion_fast._triton import supported as triton_supported
    return triton_supported(device, dtype)


class CouplingMap:
    """The sparse linear map from the coupling inputs of one layer to the inputs of its vertex weights.

    Per atom and channel the input is the complex vector ``[K, P, F]``: the products summed over the slots,
    ``K[(l1, m1), (l2, m2)]`` (``L_e^2 x p^2``), the CG square ``P[(l1, m1), (l2, m2)]`` (``p^2 x p^2``) and the
    packed parts ``F`` (``p^2``). The output of every atom is, for each degree ``L``, the vertex input
    ``(n_in_L, 2L + 1)`` of the reference: the aggregated blocks, the identity and the CG-square blocks, in that
    order, each ``C`` channels. Every output is a sum ``sum_k w_k x[i_k]`` over a list of the map (rows in
    compressed form), and its transpose is a map of the same form. The three inputs stay separate tensors:
    every entry names its source (0: ``K``, 1: ``P``, 2: ``F``), its offset there and its channel stride.

    Parameters
    ----------
    n_channels : int
        Channels ``C``.
    n_parts : int
        Parts ``p`` of the layer's input atom vectors.
    l_max : int
        Largest output degree.
    sh_l_max : int
        Largest degree of the edge vectors.
    """

    def __init__(self, n_channels: int, n_parts: int, l_max: int, sh_l_max: int):
        from xnn.gnn.models.cormorant import clebsch_gordan

        C, p, n_e = int(n_channels), int(n_parts), int(sh_l_max) + 1
        k_size, p_size = n_e * n_e * p * p, p ** 4
        self.n_in = k_size + p_size + p * p
        agg: List[List[Tuple[int, int, int]]] = [[] for _ in range(l_max + 1)]
        power: List[List[Tuple[int, int, int]]] = [[] for _ in range(l_max + 1)]
        for l1 in range(n_e):
            for l2 in range(p):
                if abs(l1 - l2) > l_max:
                    continue
                for L in range(abs(l1 - l2), min(l1 + l2, l_max) + 1):
                    agg[L].append((l1, l2, 0))
                    if l1 < p:
                        power[L].append((l1, l2, k_size))
        # output columns: (degree, block, order), channel offset c * (2L + 1) added by the kernel
        rows: List[List[Tuple[int, float]]] = []
        offsets: List[int] = []
        strides: List[int] = []
        self.sizes: List[Tuple[int, int]] = []
        base = 0
        for L in range(l_max + 1):
            d = 2 * L + 1
            blocks: List[Tuple[str, Tuple[int, int, int]]] = [("cg", b) for b in agg[L]]
            if L < p:
                blocks.append(("id", (L, 0, 0)))
            blocks += [("cg", b) for b in power[L]]
            n_in_l = C * len(blocks)
            self.sizes.append((n_in_l, d))
            for b, (kind, (l1, l2, start)) in enumerate(blocks):
                for M in range(-L, L + 1):
                    entries: List[Tuple[int, float]] = []
                    if kind == "id":
                        entries.append((k_size + p_size + L * L + L + M, 1.0))
                    else:
                        width = p * p
                        for m1 in range(-l1, l1 + 1):
                            m2 = M - m1
                            if abs(m2) <= l2:
                                w = clebsch_gordan(l1, m1, l2, m2, L, M)
                                if w != 0.0:
                                    entries.append((start + (l1 * l1 + l1 + m1) * width + l2 * l2 + l2 + m2, w))
                    rows.append(entries)
                    offsets.append(base + b * C * d + L + M)
                    strides.append(d)
            base += n_in_l * d
        self.n_out = base
        self.n_channels = C
        self.segment_sizes = (k_size, p_size, p * p)
        # the transpose: one column per input entry
        columns: List[List[Tuple[int, int, float]]] = [[] for _ in range(self.n_in)]
        for j, entries in enumerate(rows):
            for i, w in entries:
                columns[i].append((offsets[j], strides[j], w))
        self._tables: Dict[Tuple[str, torch.device, torch.dtype], Tuple[torch.Tensor, ...]] = {}
        self._rows = rows
        self._offsets = offsets
        self._strides = strides
        self._columns = columns

    def _source(self, i: int) -> Tuple[int, int, int]:
        """Source, offset and static channel stride of input ``i`` (``K`` is read channel-major, its channel
        stride depends on the number of atoms and is given at launch)."""
        k_size, p_size, f_size = self.segment_sizes
        if i < k_size:
            return 0, i, 0
        if i < k_size + p_size:
            return 1, i - k_size, p_size
        return 2, i - k_size - p_size, f_size

    def tables(self, transpose: bool, device: torch.device, dtype: torch.dtype) -> Tuple[torch.Tensor, ...]:
        """The compressed rows of the map (or of its transpose) on ``device``: row starts; source, offset and
        static channel stride of every row's output; source, offset and static channel stride of every entry;
        the weights."""
        key = ("T" if transpose else "F", device, dtype)
        cached = self._tables.get(key)
        if cached is not None:
            return cached
        if transpose:
            out = [self._source(i) for i in range(self.n_in)]
            entries = self._columns
            ent = [(0, o, s, w) for col in entries for (o, s, w) in col]
        else:
            out = [(0, o, s) for o, s in zip(self._offsets, self._strides)]
            entries = self._rows
            ent = [(*self._source(i), w) for row in entries for (i, w) in row]
        starts = [0]
        for row in entries:
            starts.append(starts[-1] + len(row))
        as_long = dict(dtype=torch.long, device=device)
        tables = (torch.tensor(starts, **as_long), *(torch.tensor([o[k] for o in out], **as_long) for k in range(3)),
                  *(torch.tensor([e[k] for e in ent], **as_long) for k in range(3)),
                  torch.tensor([e[3] for e in ent], dtype=torch.float64).to(device=device, dtype=dtype))
        self._tables[key] = tables
        return tables
