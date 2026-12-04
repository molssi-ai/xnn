"""Weighted energy / force / stress (and dipole / polarizability / charge) loss."""
from __future__ import annotations

from typing import Mapping, Optional, Sequence

import torch
from torch import Tensor

from ..data import AtomicGraph


def _residual_sq(diff: Tensor, delta: float) -> Tensor:
    """Element-wise squared error, optionally with linear tails beyond ``delta``.

    With ``delta <= 0`` this is plain ``diff ** 2``. Otherwise it is the Huber
    function **scaled to agree with the squared error** in the quadratic
    region, ``diff ** 2`` for ``|diff| <= delta`` and
    ``2 * delta * |diff| - delta ** 2`` beyond it. That scaling (twice the
    textbook Huber, which uses ``0.5 * diff ** 2``) is deliberate: it keeps
    ``energy_weight`` / ``force_weight`` and the learning rate meaning the same
    thing whether or not the tails are clipped, so switching a run to Huber
    does not silently halve its loss. Compare with MACE, which uses the
    textbook form, if you port ``delta`` values between the two.

    Parameters
    ----------
    diff : Tensor
        Residuals ``pred - target``, any shape.
    delta : float
        Crossover from quadratic to linear. ``<= 0`` disables the tails.

    Returns
    -------
    Tensor
        Element-wise error, the same shape as ``diff``.
    """
    if delta <= 0:
        return diff ** 2
    a = diff.abs()
    return torch.where(a <= delta, diff ** 2, 2.0 * delta * a - delta ** 2)


#: Values of the loss options ``optim.loss_energy``, ``optim.loss_error`` and ``optim.loss_average``.
LOSS_ENERGIES = ("per_atom", "total")
LOSS_ERRORS = ("squared", "absolute", "norm")
LOSS_AVERAGES = ("weights", "count")


def check_loss_form(energy: str = "per_atom", error: str = "squared", average: str = "weights",
                    huber: bool = False) -> None:
    """Check the loss options of :func:`weighted_loss`.

    Parameters
    ----------
    energy, error, average : str, optional
        The values of ``loss_energy``, ``loss_error`` and ``loss_average``.
    huber : bool, optional
        Whether a Huber crossover is set; it needs the squared error.

    Raises
    ------
    ValueError
        For an unknown value, or Huber tails with another error than ``"squared"``.
    """
    for name, value, allowed in (("loss_energy", energy, LOSS_ENERGIES), ("loss_error", error, LOSS_ERRORS),
                                 ("loss_average", average, LOSS_AVERAGES)):
        if value not in allowed:
            raise ValueError(f"{name} must be one of {', '.join(allowed)}, got {value!r}")
    if huber and error != "squared":
        raise ValueError(f"huber_delta needs loss_error='squared', got {error!r}")


def _error(diff: Tensor, delta: float, error: str) -> Tensor:
    """The error of every element (``"squared"``, ``"absolute"``) or of every row (``"norm"``).

    Parameters
    ----------
    diff : Tensor
        Residuals ``pred - target``; the first axis indexes atoms or structures.
    delta : float
        Huber crossover of the squared error (see :func:`_residual_sq`).
    error : str
        ``"squared"``, ``"absolute"``, or ``"norm"``: the Euclidean length of each
        row (a force vector, a stress tensor), and the absolute value of a scalar.

    Returns
    -------
    Tensor
        The same shape as ``diff``, or ``(len(diff),)`` for ``"norm"``.
    """
    if error == "squared":
        return _residual_sq(diff, delta)
    if error == "absolute" or diff.dim() == 1:
        return diff.abs()
    sq = (diff * diff).flatten(1).sum(-1)
    # a zero residual has length 0 and no gradient (the square root has none to give there)
    nonzero = sq > 0
    return torch.where(nonzero, torch.sqrt(torch.where(nonzero, sq, torch.ones_like(sq))), torch.zeros_like(sq))


def _root(term: Tensor) -> Tensor:
    """The square root of a loss term; 0, with no gradient, where the term is 0."""
    pos = term > 0
    return torch.where(pos, torch.sqrt(torch.where(pos, term, torch.ones_like(term))), torch.zeros_like(term))


def _first_output(pred: dict[str, Tensor]) -> Tensor:
    """The energy, or the property of a model without one: the dtype and device of the loss."""
    return pred["energy"] if "energy" in pred else pred["properties"]


def _masked(w: Optional[Tensor], mask: Optional[Tensor], like: Tensor,
            term: Optional[Tensor] = None) -> Optional[Tensor]:
    """Per-structure weights restricted to the structures that carry a label.

    Parameters
    ----------
    w : Tensor or None
        Per-structure weights ``(B,)``; ``None`` means all equal.
    mask : Tensor or None
        Bool ``(B,)``, the structures with the label; ``None`` means all.
    like : Tensor
        Gives the dtype of the result.
    term : Tensor or None, optional
        Per-structure weights ``(B,)`` of this one term (``energy_weight``,
        ``force_weight`` or ``stress_weight``); ``None`` means 1.

    Returns
    -------
    Tensor or None
        ``w`` times ``term`` with the unlabelled structures at zero, or
        ``None`` when no weights and no mask apply (the plain mean).
    """
    if term is not None:
        term = term.to(like.dtype)
        w = term if w is None else w * term
    if mask is None:
        return w
    m = mask.to(like.dtype)
    return m if w is None else w * m


def _mean(err: Tensor, w: Optional[Tensor], sync: bool = True, n=None) -> Tensor:
    """Mean of ``err``, weighted by ``w`` broadcast over the trailing axes.

    Parameters
    ----------
    err : Tensor
        Element-wise errors whose first axis indexes the weighted unit
        (structures for energy and stress, atoms for forces).
    w : Tensor or None
        Non-negative weights of shape ``(len(err),)``. ``None`` gives the plain
        mean, which is what uniform weights reduce to exactly.
    sync : bool, optional
        ``False``: a zero weight sum gives 0 instead of 0 / 0 (see
        :func:`weighted_loss`).
    n : float or Tensor, optional
        Divide by ``n`` units (the labelled ones, ``loss_average="count"``)
        instead of the sum of the weights.

    Returns
    -------
    Tensor
        Scalar weighted mean.
    """
    if w is None:
        return err.mean()
    shape = (-1,) + (1,) * (err.dim() - 1)
    per_element = err.numel() / err.shape[0]          # 1 for energy, 3 for forces
    total = w.sum() if n is None else torch.as_tensor(n, dtype=err.dtype, device=err.device)
    if not sync:
        # a term without labelled structures is 0, not 0 / 0 (the host cannot check)
        total = total.clamp_min(torch.finfo(err.dtype).tiny)
    return (w.reshape(shape) * err).sum() / (total * per_element)


def _count(err: Tensor, w: Optional[Tensor], sync: bool = True, n=None):
    """The weight :func:`_mean` divides by, in units of its first axis.

    Parameters
    ----------
    err : Tensor
        Element-wise errors, as passed to :func:`_mean`.
    w : Tensor or None
        Their weights, as passed to :func:`_mean`.
    n : float or Tensor, optional
        The count passed to :func:`_mean`, returned as it is.

    Returns
    -------
    float
        ``len(err)`` when unweighted, ``w.sum()`` otherwise, so that a mean
        over several batches is the sum of ``mean * count`` over the sum of
        ``count``.
    """
    if w is None:
        return float(err.shape[0])
    if n is not None:
        return float(n) if sync else torch.as_tensor(n, dtype=err.dtype, device=err.device)
    return float(w.sum().detach()) if sync else w.sum().detach()


def _terms(pred: dict[str, Tensor], data: AtomicGraph, w: Optional[Tensor],
           energy_weight: float, force_weight: float, stress_weight: float,
           d_e: float, d_f: float, d_s: float,
           dipole_weight: float = 0.0, polarizability_weight: float = 0.0,
           d_t: float = 0.0, charge_weight: float = 0.0,
           counts: Optional[dict] = None, les_dipole_weight: float = 0.0,
           les_charge_weight: float = 0.0, sync: bool = True,
           property_weight: float = 0.0, parts: Optional[dict] = None,
           latent_force_weight: float = 0.0, dipole_magnitude_weight: float = 0.0,
           ionization_weight: float = 0.0, sel: Optional[Tensor] = None,
           loss_energy: str = "per_atom", loss_error: str = "squared",
           loss_average: str = "weights", loss_root: bool = False) -> tuple[Tensor, dict[str, float]]:
    """The weighted energy, force, stress, dipole, polarizability, charge, latent-force and property
    terms over the structures weighted by ``w``.

    Parameters
    ----------
    pred, data
        As in :func:`weighted_loss`.
    w : Tensor or None
        Per-structure weights ``(B,)`` (``None`` = uniform). A zero weight
        drops a structure from every term, so a head's terms are the means
        over its own structures.
    counts : dict or None, optional
        Filled, when given, as described in :func:`weighted_loss`.
    sync : bool, optional
        As in :func:`weighted_loss`.
    parts : dict or None, optional
        Filled, when given, with every included term times its weight, under
        its log key.
    sel : Tensor or None, optional
        Bool or 0/1 ``(B,)``, the structures of this head (``None`` = all).
        ``loss_average="count"`` counts only these.
    loss_energy, loss_error, loss_average, loss_root
        As in :func:`weighted_loss`.

    Returns
    -------
    tuple of (Tensor, dict of str to float)
        The summed loss and the detached values of the included terms.
    """
    logs: dict[str, float] = {}
    loss = _first_output(pred).new_zeros(())

    def present(w_t: Optional[Tensor]) -> bool:
        return w_t is None or not sync or bool(w_t.any())

    def value(t: Tensor):
        return float(t.detach()) if sync else t.detach()

    def labelled(mask: Optional[Tensor], like: Tensor) -> Optional[Tensor]:
        # the structures that carry the label (within the head), 0/1 per structure
        if loss_average != "count":
            return None
        m = like.new_ones(data.n_atoms.shape[0])
        if mask is not None:
            m = m * mask.to(like.dtype)
        if sel is not None:
            m = m * sel.to(like.dtype)
        return m

    def add(key: str, err: Tensor, w_t: Optional[Tensor], weight: float, n=None, root: bool = loss_root):
        # one term: its mean, the optional root, logs and counts
        nonlocal loss
        mean = _mean(err, w_t, sync, n)
        term = _root(mean) if root else mean
        loss = loss + weight * term
        logs[key] = value(mean)
        if parts is not None:
            parts[key] = weight * term
        if counts is not None:
            counts[key] = (_count(err, w_t, sync, n), weight)

    if data.energy is not None and energy_weight > 0 and "energy" in pred:
        w_e = _masked(w, getattr(data, "energy_mask", None), pred["energy"],
                      getattr(data, "energy_weight", None))
        m = labelled(getattr(data, "energy_mask", None), pred["energy"])
        if present(w_e if m is None else m):
            diff = pred["energy"] - data.energy
            if loss_energy == "per_atom":
                # per-atom energy error -> size-extensive, well-scaled across structures
                diff = diff / data.n_atoms.to(diff.dtype)
            add("energy_mse", _error(diff, d_e, loss_error), w_e, energy_weight, None if m is None else m.sum())

    if data.forces is not None and force_weight > 0 and "forces" in pred:
        w_f = _masked(w, getattr(data, "forces_mask", None), pred["forces"],
                      getattr(data, "force_weight", None))
        # a structure's weights (and label mask) apply to each of its atoms,
        # times the atom's own weight
        w_atom = None if w_f is None else w_f[data.batch]
        a = getattr(data, "atom_force_weight", None)
        if a is not None:
            a = a.to(pred["forces"].dtype)
            w_atom = a if w_atom is None else w_atom * a
        m = labelled(getattr(data, "forces_mask", None), pred["forces"])
        if present(w_atom if m is None else m):
            diff = pred["forces"] - data.forces
            add("force_mse", _error(diff, d_f, loss_error), w_atom, force_weight,
                None if m is None else m[data.batch].sum())

    if data.stress is not None and stress_weight > 0 and "stress" in pred:
        w_s = _masked(w, getattr(data, "stress_mask", None), pred["stress"],
                      getattr(data, "stress_weight", None))
        m = labelled(getattr(data, "stress_mask", None), pred["stress"])
        if present(w_s if m is None else m):
            diff = pred["stress"] - data.stress
            add("stress_mse", _error(diff, d_s, loss_error), w_s, stress_weight, None if m is None else m.sum())

    # the tensorial labels of molecules (PaiNN, PhysNet, AIMNet2 dipoles, the
    # LES latent dipole): per-structure means over the 3 (dipole) or 9
    # (polarizability) components
    for key, label, weight in (("dipole", "dipole", dipole_weight),
                               ("polarizability", "polarizability", polarizability_weight),
                               ("les_dipole", "dipole", les_dipole_weight)):
        target = getattr(data, label, None)
        if target is None or weight <= 0 or key not in pred:
            continue
        w_t = _masked(w, getattr(data, label + "_mask", None), pred[key])
        if present(w_t):
            add(key + "_mse", _residual_sq(pred[key] - target, d_t), w_t, weight)

    # scalar labels of molecules: the magnitude of the dipole (labels without a direction) and the ionization
    # potential, per-structure means over the labelled structures
    for key, label, weight in (("dipole_magnitude", "dipole_magnitude", dipole_magnitude_weight),
                               ("ionization", "ionization_potential", ionization_weight)):
        target = getattr(data, label, None)
        source = "dipole" if key == "dipole_magnitude" else "ionization_potential"
        if target is None or weight <= 0 or source not in pred:
            continue
        w_t = _masked(w, getattr(data, label + "_mask", None), pred[source])
        if present(w_t):
            if key == "dipole_magnitude":
                # the length of the predicted dipole; a zero dipole has length 0 and no gradient
                mu2 = (pred["dipole"] * pred["dipole"]).sum(-1)
                nonzero = mu2 > 0
                value_t = torch.where(nonzero, torch.sqrt(torch.where(nonzero, mu2, torch.ones_like(mu2))),
                                      torch.zeros_like(mu2))
            else:
                value_t = pred[source]
            add(key + "_mse", _residual_sq(value_t - target.to(value_t.dtype), d_t), w_t, weight)

    # per-atom partial charges (the charge networks of the 3G / 4G HDNNPs, the
    # LES latent charges), averaged over the atoms of the labelled structures
    # like the forces
    for key, name, weight in (("charges", "charge_mse", charge_weight),
                              ("les_charges", "les_charge_mse", les_charge_weight)):
        if data.charges is None or weight <= 0 or key not in pred:
            continue
        w_q = _masked(w, getattr(data, "charges_mask", None), pred[key])
        if present(w_q):
            w_atom = None if w_q is None else w_q[data.batch]
            add(name, _residual_sq(pred[key] - data.charges, d_t), w_atom, weight)

    # the direction of the latent forces (NewtonNet): 1 - cos of the angle to the reference force of
    # every atom, averaged over the atoms like the force term
    if data.forces is not None and latent_force_weight > 0 and "latent_forces" in pred:
        lat = pred["latent_forces"]
        w_l = _masked(w, getattr(data, "forces_mask", None), lat, getattr(data, "force_weight", None))
        w_atom = None if w_l is None else w_l[data.batch]
        if present(w_atom):
            ref = data.forces.to(lat.dtype)
            # a zero latent or reference force (an isolated atom) counts as 1, with no gradient
            norms = (lat * lat).sum(-1) * (ref * ref).sum(-1)
            ok = norms > torch.finfo(lat.dtype).tiny
            safe = torch.where(ok, norms, torch.ones_like(norms))
            err = 1.0 - torch.where(ok, (lat * ref).sum(-1) / safe.sqrt(), torch.zeros_like(norms))
            # not a squared error, so never under a root
            add("latent_force_dir", err, w_atom, latent_force_weight, root=False)

    # intensive per-structure targets (MEGNet): the plain mean over the labelled
    # structures and the components of each, with no division by the atom count
    if data.properties is not None and property_weight > 0 and "properties" in pred:
        w_p = _masked(w, getattr(data, "properties_mask", None), pred["properties"])
        if present(w_p):
            target = data.properties.to(pred["properties"].dtype)
            add("property_mse", _residual_sq(pred["properties"] - target.reshape(pred["properties"].shape), d_t),
                w_p, property_weight)
    return loss, logs


def weighted_loss(pred: dict[str, Tensor], data: AtomicGraph,
                  energy_weight: float, force_weight: float,
                  stress_weight: float, *,
                  dipole_weight: float = 0.0,
                  polarizability_weight: float = 0.0,
                  charge_weight: float = 0.0,
                  les_dipole_weight: float = 0.0,
                  les_charge_weight: float = 0.0,
                  property_weight: float = 0.0,
                  latent_force_weight: float = 0.0,
                  dipole_magnitude_weight: float = 0.0,
                  ionization_weight: float = 0.0,
                  huber_delta: float = 0.0,
                  huber_delta_energy: Optional[float] = None,
                  huber_delta_forces: Optional[float] = None,
                  huber_delta_stress: Optional[float] = None,
                  head_weights: Optional[Mapping[int, Sequence[float]]] = None,
                  head_names: Optional[Sequence[str]] = None,
                  counts: Optional[dict] = None,
                  sync: bool = True,
                  parts: Optional[dict] = None,
                  loss_energy: str = "per_atom",
                  loss_error: str = "squared",
                  loss_average: str = "weights",
                  loss_root: bool = False,
                  ) -> tuple[Tensor, dict[str, float]]:
    """Compute a weighted sum of energy, force and stress loss terms.

    Each term is included only when the target is present in ``data`` and its
    weight is positive (and, for forces and stress, when the corresponding key
    is present in ``pred``). The individual terms are:

    - Energy: per-atom energy error, i.e. the difference between the predicted
      and target total energy divided by the number of atoms in each structure,
      then averaged over structures. Dividing by the atom count makes the term
      size-extensive and well-scaled across structures of different sizes.
    - Forces: per-atom force error, averaged over every atom and Cartesian
      component in the batch.
    - Stress: error between predicted and target stress tensors.
    - Dipole and polarizability (``dipole_weight`` /
      ``polarizability_weight`` > 0): the mean squared error over the three
      (nine) components of the predicted and target ``dipole``
      (``polarizability``) of each structure, the tensorial targets of PaiNN
      (and the dipoles of PhysNet and AIMNet2). These terms take the global
      ``huber_delta`` and are not weighted per head.
    - Charges (``charge_weight`` > 0): the squared error of the predicted
      ``charges`` of every atom against ``data.charges``, averaged over the
      atoms like the force term (the charge networks of the 3G and 4G
      HDNNPs, and any model with a ``"charges"`` output). It takes the global
      ``huber_delta`` and is not weighted per head.
    - Dipole magnitude and ionization potential (``dipole_magnitude_weight``
      / ``ionization_weight`` > 0): the squared error of the length of the
      predicted ``dipole`` against ``data.dipole_magnitude``, and of the
      predicted ``ionization_potential`` against
      ``data.ionization_potential``, averaged over the labelled structures.
    - LES charges and dipole (``les_charge_weight`` / ``les_dipole_weight``
      > 0): the same two terms for the ``les_charges`` and ``les_dipole``
      outputs of :class:`~xnn.common.models.les.LatentEwald`, against the
      same ``charges`` and ``dipole`` labels.
    - Properties (``property_weight`` > 0): the squared error of the
      predicted ``properties`` of every structure against
      ``data.properties``, averaged over the structures and the components,
      without division by the atom count (intensive targets such as a band
      gap). It takes the global ``huber_delta`` and is not weighted per head.

    **Per-structure weighting.** When ``data.weight`` is set (shape ``(B,)``),
    every term becomes a weighted mean instead of a plain one: structure ``b``
    contributes in proportion to ``weight[b]``, and for the force term that
    weight is spread to each of its atoms. Uniform weights reproduce the
    unweighted loss exactly, so this is a no-op unless the dataset asks for it.
    It exists because the two terms otherwise disagree about what a sample is:
    energy counts each *structure* once while forces count each *atom* once, so
    a set mixing small and large structures, or dense scans with sparse
    sampling, silently allocates the fit. Set ``weight`` in the structure dicts
    (see :func:`~xnn.common.data.dataset.to_graph`) to allocate it on purpose.

    **Term and atom weights.** ``data.energy_weight`` / ``force_weight`` /
    ``stress_weight`` (shape ``(B,)``) multiply ``weight`` for one term only,
    and ``data.atom_force_weight`` (shape ``(N,)``) multiplies the weight of
    each atom's force error. The force term is then
    ``sum_i u_i |dF_i|^2 / (3 sum_i u_i)`` with
    ``u_i = weight * force_weight * atom_force_weight``, so a weighted atom
    counts like an atom of an unweighted structure. An atom of weight 0 stays
    in the graph as environment; only its force label is dropped. A term
    whose weights are all zero in a batch is skipped.

    **Partially labelled batches.** A batch may mix structures with and without
    energy, force or stress labels (``data.energy_mask`` /
    ``data.forces_mask`` / ``data.stress_mask``, set by
    :func:`~xnn.common.data.dataset.collate`): those terms then average over
    the labelled structures only, and a batch without any is skipped for that
    term.

    **Several heads.** When the batch carries ``data.head`` with more than one
    head, the loss is the sum over heads of that head's weighted terms, each
    averaged over the head's own structures (the multi-head replay objective,
    Tompa *et al.* eq. 3), and ``head_weights`` gives a head its own energy,
    force and stress weights (eq. 4). A single-head batch reduces to the plain
    loss above; with ``head_names`` given, its logs still carry the head's
    prefix, so every batch of a multi-head run logs its terms under the same
    keys.

    **Dataset-level metrics.** Each term is a weighted mean, and a mean over
    batches of unequal size (or with unequal numbers of labels) is not the
    mean of the batch means. Pass a dict as ``counts`` to have it filled with
    ``{key: (count, term_weight)}`` for every term key of ``logs``: the
    weight the term's mean divides by (structures, atoms or their summed
    weights) and the term's loss weight. The mean of a term over many batches
    is then ``sum(logs[key] * count) / sum(count)``, exactly the value one
    batch holding all the structures would give, and the loss over them is
    ``sum(term_weight * mean)`` over the keys.

    **Huber tails.** With ``huber_delta > 0`` the squared error is replaced by
    a Huber-like function that is quadratic up to ``delta`` and linear beyond,
    which caps the pull of a few large residuals. The three residuals have very
    different natural scales (per-atom energies in eV, forces in eV/A), so a
    single ``huber_delta`` is rarely right for all of them; the per-term
    arguments override it. See :func:`_residual_sq` for the exact form and how
    it compares with MACE's.

    **Form of the terms.** Four options set it; their defaults give the form
    above. The first three act on the energy, force and stress terms.

    - ``loss_energy="total"`` compares total energies instead of energies per
      atom.
    - ``loss_error="absolute"`` takes the absolute error of every component.
      ``"norm"`` takes the length of every force vector and stress tensor (and
      the absolute energy error), and divides by the summed weights alone.
    - ``loss_average="count"`` divides each weighted sum by the number of
      labelled structures (energy, stress) or of their atoms (forces), instead
      of by the summed weights.
    - ``loss_root=True`` takes the square root of every squared-error term
      (root-mean-square terms), the dipole, charge and property terms
      included. ``logs`` and ``counts`` keep the means under the root, so the
      root of a dataset-level mean is taken after averaging.

    Parameters
    ----------
    pred : dict of str to Tensor
        Model outputs. Must contain ``"energy"``; may also contain
        ``"forces"`` and ``"stress"``.
    data : AtomicGraph
        The (possibly batched) target graph. Reads ``energy``, ``forces``,
        ``stress``, ``n_atoms`` (per-structure atom counts), ``batch`` (the
        structure index of every atom), the optional ``weight`` and the
        optional ``head``.
    energy_weight : float
        Weight applied to the energy term. The term is skipped when this is
        not positive or ``data.energy`` is ``None``.
    force_weight : float
        Weight applied to the force term. The term is skipped when this is
        not positive, ``data.forces`` is ``None``, or ``pred`` lacks
        ``"forces"``.
    stress_weight : float
        Weight applied to the stress term. The term is skipped when this is
        not positive, ``data.stress`` is ``None``, or ``pred`` lacks
        ``"stress"``.
    dipole_weight, polarizability_weight : float, optional
        Weights of the dipole and polarizability terms, skipped the same way
        (``data.dipole`` / ``data.polarizability`` and the ``"dipole"`` /
        ``"polarizability"`` predictions). Default ``0.0``.
    charge_weight : float, optional
        Weight of the partial-charge term, skipped the same way
        (``data.charges`` and the ``"charges"`` prediction). Default ``0.0``.
    les_dipole_weight, les_charge_weight : float, optional
        Weights of the LES dipole and charge terms (``data.dipole`` /
        ``data.charges`` against the ``"les_dipole"`` / ``"les_charges"``
        predictions). Default ``0.0``.
    property_weight : float, optional
        Weight of the property term (``data.properties`` against the
        ``"properties"`` prediction). Default ``0.0``.
    latent_force_weight : float, optional
        Weight of the force-direction term of NewtonNet: the mean over the atoms of
        ``1 - cos`` of the angle between the ``"latent_forces"`` prediction and ``data.forces``.
        Default ``0.0``.
    dipole_magnitude_weight : float, optional
        Weight of the dipole-magnitude term: the length of the ``"dipole"``
        prediction against ``data.dipole_magnitude``, for dipoles known
        without a direction. Default ``0.0``.
    ionization_weight : float, optional
        Weight of the ionization-potential term: the
        ``"ionization_potential"`` prediction against
        ``data.ionization_potential`` (eV). Default ``0.0``.
    huber_delta : float, optional
        Default crossover from quadratic to linear for every term. ``0.0``
        (the default) means plain squared error throughout.
    huber_delta_energy, huber_delta_forces, huber_delta_stress : float, optional
        Per-term overrides of ``huber_delta``. ``None`` falls back to it.
    head_weights : mapping of int to sequence of float, optional
        ``{head_index: (energy_weight, force_weight, stress_weight)}`` for the
        heads whose weights differ from the global ones.
    head_names : sequence of str, optional
        Head names for the per-head log keys (``"<head>/energy_mse"``);
        indices are used when omitted.
    counts : dict or None, optional
        When given, filled with ``{key: (count, term_weight)}`` for every term
        key of ``logs`` (see *Dataset-level metrics* above). Defaults to
        ``None``.
    sync : bool, optional
        ``True`` (the default): terms without a labelled structure are left
        out and ``logs`` and ``counts`` hold Python numbers. ``False``: no
        value is read back to the host, so the loss can run inside a captured
        CUDA graph. Every term whose labels the batch carries is included (one
        whose structures are all masked out is exactly 0) and ``logs`` and
        ``counts`` hold 0-dimensional tensors. Single-head batches only.
    parts : dict or None, optional
        When given, filled with every included term times its weight (the
        summands of ``loss``) under its log key, for :class:`UncertaintyWeights`.
        Batches of one head only.
    loss_energy : {"per_atom", "total"}, optional
        Energy residual per atom (the default) or of the whole structure.
    loss_error : {"squared", "absolute", "norm"}, optional
        The error of the energy, force and stress residuals. Default
        ``"squared"``; Huber tails need it.
    loss_average : {"weights", "count"}, optional
        Divide by the summed weights (the default) or by the number of labelled
        structures or atoms.
    loss_root : bool, optional
        Take the square root of every term but ``latent_force_dir`` (see
        :data:`ROOT_TERMS`). Default ``False``.

    Returns
    -------
    tuple of (Tensor, dict of str to float)
        A pair ``(loss, logs)`` where ``loss`` is the scalar weighted total
        loss (a 0-dim tensor carrying gradients) and ``logs`` maps ``"loss"``
        to the detached total plus, for each included term, its detached value
        under ``"energy_mse"``, ``"force_mse"``, ``"stress_mse"``,
        ``"dipole_mse"``, ``"polarizability_mse"``, ``"charge_mse"``,
        ``"les_dipole_mse"``, ``"les_charge_mse"``, ``"dipole_magnitude_mse"``,
        ``"ionization_mse"`` and/or ``"latent_force_dir"`` (with a
        ``"<head>/"`` prefix per head in a multi-head batch). Those keys keep
        their names when Huber tails are on, where they hold the Huber value
        rather than a mean square.
    """
    d_e = huber_delta if huber_delta_energy is None else huber_delta_energy
    d_f = huber_delta if huber_delta_forces is None else huber_delta_forces
    d_s = huber_delta if huber_delta_stress is None else huber_delta_stress
    check_loss_form(loss_energy, loss_error, loss_average, max(d_e, d_f, d_s) > 0)
    form = dict(loss_energy=loss_energy, loss_error=loss_error, loss_average=loss_average, loss_root=loss_root)
    weights = (energy_weight, force_weight, stress_weight)

    if not sync:
        if data.head is not None:
            raise ValueError("weighted_loss(sync=False) takes single-head batches only")
        loss, logs = _terms(pred, data, data.weight, energy_weight, force_weight, stress_weight,
                            d_e, d_f, d_s, dipole_weight, polarizability_weight, huber_delta,
                            charge_weight, counts, les_dipole_weight, les_charge_weight, sync=False,
                            property_weight=property_weight, parts=parts,
                            latent_force_weight=latent_force_weight,
                            dipole_magnitude_weight=dipole_magnitude_weight, ionization_weight=ionization_weight,
                            **form)
        logs["loss"] = loss.detach()
        return loss, logs

    heads = [] if data.head is None else [int(h) for h in torch.unique(data.head).tolist()]
    def _name(h):
        return head_names[h] if head_names is not None and h < len(head_names) else str(h)

    if len(heads) <= 1:
        w_e, w_f, w_s = (head_weights or {}).get(heads[0], weights) if heads else weights
        part_counts = {} if counts is not None else None
        loss, logs = _terms(pred, data, data.weight, w_e, w_f, w_s, d_e, d_f, d_s,
                            dipole_weight, polarizability_weight, huber_delta,
                            charge_weight, part_counts, les_dipole_weight,
                            les_charge_weight, property_weight=property_weight, parts=parts,
                            latent_force_weight=latent_force_weight,
                            dipole_magnitude_weight=dipole_magnitude_weight, ionization_weight=ionization_weight,
                            **form)
        if heads and head_names is not None:
            # one head of a multi-head run: log under its name, like mixed batches
            name = _name(heads[0])
            logs = {f"{name}/{k}": v for k, v in logs.items()}
            logs[f"{name}/loss"] = float(loss.detach())
            if part_counts is not None:
                part_counts = {f"{name}/{k}": v for k, v in part_counts.items()}
        if counts is not None:
            counts.update(part_counts)
        logs["loss"] = float(loss.detach())
        return loss, logs

    if parts is not None:
        raise ValueError("weighted_loss(parts=...) takes batches of one head only")
    loss = _first_output(pred).new_zeros(())
    logs: dict[str, float] = {}
    for h in heads:
        mask = (data.head == h).to(_first_output(pred).dtype)
        w = mask if data.weight is None else data.weight * mask
        w_e, w_f, w_s = (head_weights or {}).get(h, weights)
        part_counts = {} if counts is not None else None
        part, part_logs = _terms(pred, data, w, w_e, w_f, w_s, d_e, d_f, d_s,
                                 dipole_weight, polarizability_weight, huber_delta,
                                 charge_weight, part_counts, les_dipole_weight,
                                 les_charge_weight, property_weight=property_weight,
                                 latent_force_weight=latent_force_weight,
                                 dipole_magnitude_weight=dipole_magnitude_weight,
                                 ionization_weight=ionization_weight, sel=mask, **form)
        loss = loss + part
        name = _name(h)
        logs.update({f"{name}/{k}": v for k, v in part_logs.items()})
        if counts is not None:
            counts.update({f"{name}/{k}": v for k, v in part_counts.items()})
        logs[f"{name}/loss"] = float(part.detach())
    logs["loss"] = float(loss.detach())
    return loss, logs


#: The terms that ``loss_root`` takes the square root of: every squared error of :func:`weighted_loss`.
ROOT_TERMS = ("energy_mse", "force_mse", "stress_mse", "dipole_mse", "polarizability_mse", "les_dipole_mse",
              "dipole_magnitude_mse", "ionization_mse", "charge_mse", "les_charge_mse", "property_mse")

#: Loss terms and the config weights that switch them on.
LOSS_TERMS = {"energy_mse": "energy_weight", "force_mse": "force_weight", "stress_mse": "stress_weight",
              "dipole_mse": "dipole_weight", "polarizability_mse": "polarizability_weight",
              "charge_mse": "charge_weight", "les_dipole_mse": "les_dipole_weight",
              "les_charge_mse": "les_charge_weight", "property_mse": "property_weight",
              "dipole_magnitude_mse": "dipole_magnitude_weight", "ionization_mse": "ionization_weight",
              "reaction_mse": "reaction_weight"}


class UncertaintyWeights(torch.nn.Module):
    """Learned weights of the loss terms, after Kendall, Gal and Cipolla (CVPR 2018).

    Every term ``L_k`` (already times its config weight) enters the training
    objective as ``L_k / (2 sigma_k^2) + log sigma_k`` with a trainable
    ``log sigma_k``, which starts at zero. The weights settle where each term
    is balanced by its own noise level, so they need no hand tuning.

    Parameters
    ----------
    names : sequence of str
        The log keys of the weighted terms (``"energy_mse"``, ``"charge_mse"``,
        ...).

    Attributes
    ----------
    log_sigma : torch.nn.ParameterDict
        ``log sigma_k`` per term.
    """

    def __init__(self, names: Sequence[str]):
        super().__init__()
        self.log_sigma = torch.nn.ParameterDict({n: torch.nn.Parameter(torch.zeros(())) for n in names})

    def forward(self, parts: dict) -> Tensor:
        """The objective of the terms in ``parts`` (a term without a weight adds as it is).

        Parameters
        ----------
        parts : dict of str to Tensor
            The weighted terms of :func:`weighted_loss` (its ``parts``).

        Returns
        -------
        Tensor
            The scalar objective.
        """
        total = None
        for name, term in parts.items():
            if name in self.log_sigma:
                s = self.log_sigma[name].to(term.dtype)
                term = 0.5 * torch.exp(-2.0 * s) * term + s
            total = term if total is None else total + term
        if total is None:
            return next(iter(self.log_sigma.values())).new_zeros(())
        return total

    def sigmas(self) -> dict[str, float]:
        """``sigma_k`` of every term."""
        return {name: float(torch.exp(s.detach())) for name, s in self.log_sigma.items()}
