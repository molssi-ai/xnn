"""Typed configuration schema.

A single nested dataclass tree is the *one* internal representation. Every
frontend (YAML, argparse, Hydra) is just a different loader that produces
this same `Config`. That is what makes the formats interchangeable -- see
`loaders.py`.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional


def _default_mace_extra() -> dict[str, Any]:
    """MACE architecture options carried in :attr:`ModelConfig.extra` by default.

    Mirrors the canonical MACE defaults (see ``configs/model/mace.yaml``); every
    value matches what ``MACE.from_config`` would otherwise fall back to, so
    building the default model reproduces stock MACE.

    Returns
    -------
    dict[str, Any]
        The default ``extra`` payload for a MACE model.
    """
    return {
        "species": [1, 6, 8],          # H, C, O
        "max_ell": 3,                  # spherical-harmonic degree on edges
        "max_L": 0,                    # max angular momentum of hidden node features
        "correlation": 3,              # symmetric-contraction body order
        "num_polynomial_cutoff": 5,
        "MLP_irreps": "16x0e",
        "radial_MLP": [64, 64, 64],
        "gate": "silu",
        "avg_num_neighbors": 1.0,
    }


@dataclass
class ModelConfig:
    """Model architecture and hyperparameters.

    Attributes
    ----------
    name : str
        Registry key selecting the model family (``schnet``/``hdnnp``/``ani``/
        ``nequip``/``mace``/``allegro``). Defaults to ``"mace"``.
    cutoff : float
        Interaction/neighbor-list radius in the same length units as the data.
        MACE ``r_max``. Defaults to ``4.0``.
    n_features : int
        Width of the per-atom feature (embedding) channels. MACE
        ``num_channels``. Defaults to ``32``.
    n_interactions : int
        Number of message-passing / interaction blocks. MACE
        ``num_interactions``. Defaults to ``2``.
    n_rbf : int
        Number of radial basis functions used to expand interatomic distances.
        MACE ``num_bessel``/``num_radial_basis``. Defaults to ``8``.
    extra : dict[str, Any]
        Model-specific options (e.g. the species list, correlation order, and
        irreps for MACE). Options the model does not use are ignored with a
        warning when it is built. When not given: the canonical MACE
        architecture options for ``name="mace"`` (see
        :func:`_default_mace_extra`), none for the other models.
    """

    name: str = "mace"             # registry key: schnet/hdnnp/ani/nequip/mace/allegro
    cutoff: float = 4.0            # MACE r_max
    n_features: int = 32           # MACE num_channels
    n_interactions: int = 2        # MACE num_interactions
    n_rbf: int = 8                 # MACE num_bessel / num_radial_basis
    # model-specific options (the MACE architecture defaults for MACE)
    extra: Optional[dict[str, Any]] = None

    def __post_init__(self):
        if self.extra is None:
            self.extra = _default_mace_extra() if self.name.lower() == "mace" else {}


@dataclass
class DataConfig:
    """Dataset paths and data-loading options.

    Attributes
    ----------
    train_path : Optional[str]
        Path to the training set (``.xyz`` / ``.extxyz`` / ``.npz`` / any
        ASE-readable file). Defaults to ``None``.
    val_path : Optional[str]
        Path to the validation set. If ``None``, a validation split is carved
        out of the training set using ``val_fraction``. Defaults to ``None``.
    test_path : Optional[str]
        Path to a held-out test set, evaluated once after training. If
        ``None``, a test split is carved out of the training set when
        ``test_fraction > 0``; otherwise no test evaluation is performed.
        Defaults to ``None``.
    cutoff : float
        Neighbor-list cutoff radius; must match ``model.cutoff`` and is kept in
        lockstep by :meth:`Config.__post_init__`. Defaults to ``4.0``.
    batch_size : int
        Mini-batch size; set to ``1`` to disable batch training. Defaults to ``16``.
    num_workers : int
        Number of dataloader worker processes. Defaults to ``0``.
    val_fraction : float
        Fraction of the training set held out for validation when ``val_path``
        is ``None``. Defaults to ``0.1``.
    test_fraction : float
        Fraction of the training set held out as a test set when ``test_path``
        is ``None``. Defaults to ``0.0`` (no test split).
    energy_key : str
        Name under which the reference energy is stored in the file
        (``atoms.info``), e.g. ``"REF_energy"`` for MACE-convention datasets.
        Defaults to ``"energy"`` (also read from the frame's calculator).
    forces_key : str
        Name under which the reference forces are stored (``atoms.arrays``).
        Defaults to ``"forces"``.
    stress_key : str
        Name under which the reference stress is stored (``atoms.info``).
        Defaults to ``"stress"``.
    energy_unit : str
        Unit of the data's energies, printed with the training losses and
        errors (nothing is converted). Defaults to ``"eV"``.
    length_unit : str
        Unit of the data's positions, likewise. Defaults to ``"A"`` (Angstrom).
    head : Optional[str]
        For a multi-head model (``model.extra["heads"]``): the head the
        training, validation and test structures belong to. ``None`` (the
        default) takes the first head that is not ``replay_head``.
    replay_path : Optional[str]
        Structures of the pretraining distribution that train the replay
        head of a multi-head model (multi-head replay fine-tuning). ``None``
        (default) means no replay set.
    replay_head : str
        The head the replay structures belong to. Defaults to ``"pt_head"``.
    replay_samples : Optional[int]
        Random subsample size of the replay set (seeded by ``seed``); ``None``
        (default) keeps every structure that passes the filter.
    replay_filter : str
        Element filter of the replay set relative to the elements of the
        training set: ``"none"``, ``"subset"`` (only training-set elements,
        the default), ``"exact"`` or ``"superset"``; see
        :data:`~xnn.common.finetune.REPLAY_FILTERS`.
    replay_pseudolabel : bool
        Replace the replay labels by the pretrained model's own predictions
        (pseudolabel replay). Defaults to ``False``.
    """

    train_path: Optional[str] = None   # .xyz / .extxyz / .npz / ASE-readable
    val_path: Optional[str] = None
    test_path: Optional[str] = None    # held-out test set, evaluated after training
    cutoff: float = 4.0                # must match model.cutoff for neighbor lists
    batch_size: int = 16               # set to 1 to disable batch training
    num_workers: int = 0
    val_fraction: float = 0.1          # used if val_path is None
    test_fraction: float = 0.0         # used if test_path is None; 0 = no test split
    energy_key: str = "energy"         # MACE-CLI spelling; e.g. "REF_energy"
    forces_key: str = "forces"
    stress_key: str = "stress"
    energy_unit: str = "eV"            # labels only: printed with the losses and errors
    length_unit: str = "A"
    # multi-head fine-tuning (model.extra["heads"]): which head the training,
    # validation and test structures belong to (None = the first head that is
    # not the replay head), and the replay set of the pretraining distribution
    head: Optional[str] = None
    replay_path: Optional[str] = None  # structures of the replay head
    replay_head: str = "pt_head"       # the head the replay structures train
    replay_samples: Optional[int] = None  # random subsample size; None = all
    replay_filter: str = "subset"      # none / subset / exact / superset (elements vs the training set)
    replay_pseudolabel: bool = False   # relabel the replay set with the pretrained model


@dataclass
class OptimConfig:
    """Optimizer, schedule, and loss-weighting settings.

    Attributes
    ----------
    lr : float
        Learning rate. Defaults to ``1e-3``.
    weight_decay : float
        L2 weight-decay coefficient. Defaults to ``0.0``.
    epochs : int
        Number of training epochs. MACE ``max_num_epochs``. Defaults to ``100``.
    energy_weight : float
        Weight of the energy term in the loss. MACE ``energy_weight``. Defaults
        to ``1.0``.
    force_weight : float
        Weight of the force term in the loss. Defaults to ``10.0``.
    stress_weight : float
        Weight of the stress term; values ``> 0`` enable stress training for
        periodic systems. Defaults to ``0.0``.
    dipole_weight : float
        Weight of the dipole-moment term, for models with a dipole output
        (PaiNN, PhysNet, AIMNet2) on data with ``dipole`` labels. Defaults to
        ``0.0``.
    polarizability_weight : float
        Weight of the polarizability-tensor term (PaiNN). Defaults to ``0.0``.
    dipole_magnitude_weight : float
        Weight of the dipole-magnitude term: the length of the predicted
        dipole against ``dipole_magnitude`` labels in e Angstrom (dipoles known
        without a direction). Defaults to ``0.0``.
    ionization_weight : float
        Weight of the ionization-potential term: the ``ionization_potential``
        output (the semiempirical methods: minus the HOMO energy) against
        ``ionization_potential`` labels (eV). Defaults to ``0.0``.
    charge_weight : float
        Weight of the per-atom partial-charge term, for models with a
        ``charges`` output (the 3G / 4G HDNNP charge networks, PhysNet,
        AIMNet2) on data with ``charges`` labels. Defaults to ``0.0``.
    les_dipole_weight : float
        Weight of the LES dipole term: the ``les_dipole`` of a model wrapped
        in :class:`~xnn.common.models.les.LatentEwald` against the ``dipole``
        labels. Defaults to ``0.0``.
    les_charge_weight : float
        Weight of the LES charge term: ``les_charges`` against the
        ``charges`` labels. Defaults to ``0.0``.
    latent_force_weight : float
        Weight of the force-direction term of NewtonNet (eq 23 of the paper):
        ``1 - cos`` of the angle between the ``latent_forces`` output and the
        ``forces`` labels. Defaults to ``0.0``.
    property_weight : float
        Weight of the property term: the ``properties`` output of a property
        model (MEGNet) against the ``properties`` labels, without division by
        the atom count. Defaults to ``0.0``.
    reaction_weight : float
        Weight of the reaction-energy term: the errors of reaction energies
        (differences of the energies of several structures, a
        :class:`~xnn.common.train.reactions.ReactionSet` given to the
        trainer), in eV squared. Defaults to ``0.0``.
    reaction_batch_size : int
        Reactions per training step of that term. Defaults to ``16``.
    reaction_proton_energy : float
        Energy (eV) of every bare proton a reaction leaves out (proton
        affinities of GMTKN55, see
        :attr:`~xnn.common.train.reactions.ReactionSet.protons`). ``0``
        suits models of total energies; models whose energy is a heat of
        formation (the NDDO methods) take
        :data:`~xnn.common.train.reactions.PROTON_HEAT_OF_FORMATION`
        (15.86 eV). Defaults to ``0.0``.
    scheduler : str
        Learning-rate scheduler (``none`` / ``cosine`` / ``plateau``). MACE uses
        ``ReduceLROnPlateau``. Defaults to ``"plateau"``.
    huber_delta : float
        Crossover from quadratic to linear in the loss, which caps the pull of
        a few large residuals. ``0.0`` (the default) is plain squared error.
        Note xnn scales the Huber function to agree with the squared error
        below ``delta``, so the loss weights keep their meaning when it is
        switched on; MACE uses the textbook half-square form.
    huber_delta_energy : float, optional
        Per-term override of ``huber_delta`` for the energy term. ``None``
        (default) falls back to it. Energies (eV per atom) and forces (eV/A)
        differ in scale by an order of magnitude, so one delta rarely suits
        both.
    huber_delta_forces : float, optional
        Per-term override of ``huber_delta`` for the force term.
    huber_delta_stress : float, optional
        Per-term override of ``huber_delta`` for the stress term.
    huber_delta_reactions : float, optional
        Per-term override of ``huber_delta`` for the reaction-energy term.
    loss_energy : str
        ``"per_atom"`` (the default) compares energies per atom, ``"total"``
        the total energies of the structures.
    loss_error : str
        Error of the energy, force and stress residuals: ``"squared"`` (the
        default), ``"absolute"`` (of every component) or ``"norm"`` (the length
        of every force vector and stress tensor). Huber tails need
        ``"squared"``.
    loss_average : str
        ``"weights"`` (the default) divides each term by the sum of its
        weights, ``"count"`` by the number of labelled structures or atoms.
    loss_root : bool
        Take the square root of every squared-error term, the dipole, charge
        and property terms included (a root-mean-square loss). Defaults to
        ``False``.
    optimizer : str
        ``"adam"`` (default; ``weight_decay`` is an L2 penalty), ``"amsgrad"``
        (Adam with the AMSGrad maximum of the second moment, whose steps
        shrink as training settles; the DimeNet papers' choice) or
        ``"adamw"`` (decoupled weight decay, the fine-tuning protocols'
        choice).
    clip_grad : float
        Maximum gradient norm per step (``torch.nn.utils.clip_grad_norm_``);
        ``0.0`` (default) disables clipping.
    ema_decay : float
        Decay of an exponential moving average of the weights, updated after
        every optimizer step and used for validation, testing and the saved
        checkpoints (``0.99``-``0.9999`` in the fine-tuning protocols).
        ``0.0`` (default) trains and saves the raw weights.
    head_weights : dict, optional
        Per-head loss weights of a multi-head model, e.g.
        ``{"pt_head": {"energy_weight": 1.0, "force_weight": 10.0}}``; a head
        not listed uses the global weights. Each head's terms are averaged
        over its own structures and the heads are summed.
    freeze : list of str
        ``fnmatch`` patterns of parameter names to freeze (layer-freezing
        fine-tuning), e.g. ``["model.node_embedding*", "model.interactions.0.*"]``.
    train_only : list of str
        Patterns of the only parameters to train; everything else is frozen
        (``["*readouts*", "*atom_ref*"]`` trains the readout alone).
    prior_weight : float
        Weight of a quadratic pull of every trainable parameter toward its
        value at the start of the run, ``prior_weight * sum((p - p0)^2)`` in
        the parameter's own units, added to the training loss and logged as
        ``prior``. It keeps an ill-conditioned refit (a few dozen force-field
        parameters against a short scan) from drifting along the directions
        the data does not fix. Defaults to ``0.0``.
    prior_weights : dict, optional
        Per-parameter pulls: ``fnmatch`` patterns of parameter names mapped
        to weights, e.g. ``{"*dihedral_v": 0.1, "*charge": 10.0}``. The
        first pattern that matches a parameter sets its weight; the others
        take ``prior_weight``.
    loss_weighting : str
        ``"fixed"`` (the default) sums the terms with their weights.
        ``"uncertainty"`` also learns a scale ``sigma_k`` per term: the training
        steps minimize ``sum_k L_k / (2 sigma_k^2) + log sigma_k`` (Kendall *et
        al.*, CVPR 2018), where ``L_k`` is the term times its weight. The
        logged ``loss`` stays the fixed-weight sum, and ``sigma_<term>`` gives
        each scale. Single-head training without ``trainer.cuda_graph``.
    """

    lr: float = 1e-3
    weight_decay: float = 0.0
    epochs: int = 100                  # MACE max_num_epochs
    energy_weight: float = 1.0
    force_weight: float = 10.0
    stress_weight: float = 0.0         # > 0 enables stress training (periodic)
    dipole_weight: float = 0.0         # > 0 trains a dipole head on dipole labels
    polarizability_weight: float = 0.0  # > 0 trains a polarizability head (PaiNN)
    dipole_magnitude_weight: float = 0.0  # > 0 trains the dipole's length on dipole_magnitude labels (e A)
    ionization_weight: float = 0.0     # > 0 trains the ionization potential on ionization_potential labels (eV)
    charge_weight: float = 0.0         # > 0 trains the predicted partial charges on charges labels
    les_dipole_weight: float = 0.0     # > 0 trains the LES latent dipole on dipole labels
    les_charge_weight: float = 0.0     # > 0 trains the LES latent charges on charges labels
    latent_force_weight: float = 0.0   # > 0 trains the direction of NewtonNet's latent forces on forces labels
    property_weight: float = 0.0       # > 0 trains a property model (MEGNet) on properties labels
    reaction_weight: float = 0.0       # > 0 trains on reaction energies (a ReactionSet given to the trainer)
    reaction_batch_size: int = 16      # reactions per training step
    reaction_proton_energy: float = 0.0  # eV per bare proton a reaction leaves out (heats of formation: 15.86)
    scheduler: str = "plateau"         # none / cosine / plateau (MACE: ReduceLROnPlateau)
    huber_delta: float = 0.0           # > 0 clips the loss tails; 0 = squared error
    huber_delta_energy: Optional[float] = None   # per-term overrides of huber_delta
    huber_delta_forces: Optional[float] = None
    huber_delta_stress: Optional[float] = None
    huber_delta_reactions: Optional[float] = None
    loss_energy: str = "per_atom"      # per_atom / total energy residual
    loss_error: str = "squared"        # squared / absolute / norm (length of each force vector)
    loss_average: str = "weights"      # weights / count: divide by summed weights or by labelled structures/atoms
    loss_root: bool = False            # square root of every squared-error term (root-mean-square loss)
    optimizer: str = "adam"            # adam / amsgrad / adamw (decoupled weight decay)
    clip_grad: float = 0.0             # max gradient norm per step; 0 = no clipping
    ema_decay: float = 0.0             # > 0: exponential moving average of the weights for validation and checkpoints
    # per-head loss weights of a multi-head model, {head: {energy_weight, force_weight, stress_weight}}
    head_weights: Optional[dict[str, dict[str, float]]] = None
    freeze: list[str] = field(default_factory=list)       # parameter-name patterns to freeze
    train_only: list[str] = field(default_factory=list)   # patterns of the only parameters to train
    prior_weight: float = 0.0          # > 0 pulls every trainable parameter toward its starting value
    prior_weights: Optional[dict[str, float]] = None   # per-parameter-pattern pulls, {pattern: weight}
    loss_weighting: str = "fixed"      # fixed / uncertainty (learned weight per loss term)


@dataclass
class TrainerConfig:
    """Logging, error metrics, checkpointing and stopping of a training run.

    Attributes
    ----------
    loggers : list of str
        Where the metrics go: any of ``console``, ``csv`` (``metrics.csv`` in
        ``output_dir``) and ``tensorboard`` (``output_dir/tensorboard``).
        Defaults to ``["console"]``.
    log_every_n_epochs : int
        Log the epoch metrics every n epochs (and after the last). Defaults to ``1``.
    log_every_n_steps : int
        When ``> 0``, also log the training values every n optimizer steps.
        Defaults to ``0``.
    step_average : str
        What a step value is: ``"batch"`` (that step's batch) or
        ``"running"`` (the epoch so far). Defaults to ``"batch"``.
    metrics : list of str
        Error metrics computed besides the loss terms, from ``mae`` and
        ``rmse``, for every labelled property (energy per atom, forces,
        stress, dipole, polarizability, charges). Defaults to both.
    monitor : str
        The logged value that picks ``best.pt``, drives the plateau scheduler
        and early stopping, e.g. ``val/forces_mae``. A ``val/`` monitor falls
        back to ``train/`` without a validation set. Defaults to ``"val/loss"``.
    mode : str
        ``"min"`` or ``"max"``: whether a lower or a higher monitored value is
        better. Defaults to ``"min"``.
    val_every_n_epochs : int
        Validate every n epochs (and after the last). Defaults to ``1``.
    save_every_n_epochs : int
        When ``> 0``, also keep ``epoch_<n>.pt`` every n epochs. Defaults to ``0``.
    early_stopping_patience : int
        Stop after this many validations without improvement of the
        monitored value; ``0`` (default) never stops early.
    early_stopping_min_delta : float
        The least change that counts as an improvement. Defaults to ``0.0``.
    early_stopping_threshold : float, optional
        Stop as soon as the monitored value is better than this. Defaults to
        ``None``.
    progress_bar : bool
        Show a progress bar over each epoch's batches. Defaults to ``False``.
    cuda_graph : bool
        Replay every training step as one CUDA graph (DimeNet, DimeNet++,
        GemNet, PhysNet and SpookyNet on one GPU, single head): faster where a step is bound by kernel launches,
        as with small molecules. Batches are padded to fixed counts and the
        last, smaller batch of an epoch is dropped. Where the model's fast
        kernels take the batches (``use_fast``), the first steps time ordinary
        steps on them against captured ones and training goes on with the
        faster. Defaults to ``False``.
    """

    loggers: list[str] = field(default_factory=lambda: ["console"])   # console / csv / tensorboard
    log_every_n_epochs: int = 1
    log_every_n_steps: int = 0         # > 0 also logs the training values every n steps
    step_average: str = "batch"        # batch / running (the epoch so far)
    metrics: list[str] = field(default_factory=lambda: ["mae", "rmse"])
    monitor: str = "val/loss"          # picks best.pt, drives plateau and early stopping
    mode: str = "min"                  # min / max
    val_every_n_epochs: int = 1
    save_every_n_epochs: int = 0       # > 0 keeps epoch_<n>.pt
    early_stopping_patience: int = 0   # validations without improvement; 0 = off
    early_stopping_min_delta: float = 0.0
    early_stopping_threshold: Optional[float] = None   # stop once better than this
    progress_bar: bool = False
    cuda_graph: bool = False           # one CUDA graph per step (DimeNet(++), GemNet, PhysNet, SpookyNet, MACE)

    def validate(self) -> None:
        """Normalize the list options and reject unknown names."""
        from ..train.loggers import LOGGERS
        for key, known in (("loggers", LOGGERS), ("metrics", ("mae", "rmse"))):
            value = getattr(self, key)
            value = [value] if isinstance(value, str) else list(value or [])
            value = [str(x).lower() for x in value]
            unknown = [x for x in value if x not in known]
            if unknown:
                raise ValueError(f"trainer.{key}: unknown {unknown}; use any of {sorted(known)}")
            setattr(self, key, value)
        if self.mode not in ("min", "max"):
            raise ValueError(f"trainer.mode must be min or max, got {self.mode!r}")
        if self.step_average not in ("batch", "running"):
            raise ValueError(f"trainer.step_average must be batch or running, got {self.step_average!r}")
        for key in ("log_every_n_epochs", "val_every_n_epochs"):
            if int(getattr(self, key)) < 1:
                raise ValueError(f"trainer.{key} must be at least 1")


_RECORD_NOTES = ("dataset", "note")   # free-text annotations allowed in the record


def normalize_subtracted_dispersion(spec: Any, model: ModelConfig) -> Optional[dict[str, Any]]:
    """Validate and normalize :attr:`Config.subtracted_dispersion`.

    A bare name (``"d4"``) or ``True`` becomes ``{"name": "d4"}``; ``None``
    and ``False`` mean no record. The keys must be the constructor options of
    the named term (:class:`~xnn.common.models.d4.DFTD4` /
    :class:`~xnn.common.models.d3.DFTD3`) plus the annotations ``dataset``
    and ``note``, so a misspelled option is caught here rather than dropped
    silently at run time. A record contradicts a model that includes the
    term itself (``model.extra["dispersion"]``): the labels cannot both have
    had it subtracted and be fitted with it.

    Parameters
    ----------
    spec : dict, str, bool or None
        The record as given in the config.
    model : ModelConfig
        The model section, checked for a built-in dispersion term.

    Returns
    -------
    dict or None
        The normalized record, with ``name`` set.

    Raises
    ------
    ValueError
        For an unknown term name, an unknown option key, or a model that
        already includes dispersion.
    """
    if spec is None or spec is False:
        return None
    if spec is True:
        spec = {}
    if isinstance(spec, str):
        spec = {"name": spec}
    if not isinstance(spec, dict):
        raise ValueError(f"subtracted_dispersion must be a mapping or a name, got {spec!r}")
    record = dict(spec)
    name = str(record.get("name", "d4")).lower()
    record["name"] = name
    if name not in ("d3", "d4"):
        raise ValueError(f"subtracted_dispersion: unknown term {name!r} (use 'd3' or 'd4')")
    if (model.extra or {}).get("dispersion"):
        raise ValueError(
            "subtracted_dispersion records that the labels had dispersion removed, "
            "but model.extra['dispersion'] includes it in the model; use one or the other")
    from ..models.d3 import d3_options_from_extra
    from ..models.d4 import d4_options_from_extra
    known = (d4_options_from_extra if name == "d4" else d3_options_from_extra)
    options = {k: v for k, v in record.items() if k != "name" and k not in _RECORD_NOTES}
    unknown = sorted(set(options) - set(known(options)))
    if unknown:
        raise ValueError(f"subtracted_dispersion: unknown {name} option(s) {unknown}")
    return record


@dataclass
class Config:
    """Top-level experiment configuration.

    This nested dataclass tree is the single internal representation that every
    frontend loader (YAML, argparse, Hydra) produces; see ``loaders.py``.

    Attributes
    ----------
    model : ModelConfig
        Model architecture and hyperparameters. Defaults to a fresh
        :class:`ModelConfig`.
    data : DataConfig
        Dataset paths and data-loading options. Defaults to a fresh
        :class:`DataConfig`.
    optim : OptimConfig
        Optimizer and loss settings. Defaults to a fresh :class:`OptimConfig`.
    device : str
        Compute device (``auto`` / ``cpu`` / ``cuda`` / ``cuda:0`` ...).
        Defaults to ``"auto"``.
    seed : int
        Random seed for reproducibility. MACE ``seed``. Defaults to ``1234``.
    output_dir : str
        Directory for run outputs (checkpoints, logs). Defaults to ``"runs/exp"``.
    trainer : TrainerConfig
        Logging, error metrics, checkpointing and stopping. Defaults to a
        fresh :class:`TrainerConfig`.
    subtracted_dispersion : dict, optional
        What was subtracted from the training labels before fitting, so that
        a deployment adds it back: ``{"name": "d4", "s6": ..., "s8": ...,
        "a1": ..., "a2": ..., "s9": ..., "alp": ...}`` with the exact
        functional parameters used for the labels, plus the settings the
        term should run with when added back (``cutoff_pair``,
        ``switch_width_pair``, ``cutoff_triple``, ``switch_width_triple``,
        ``cutoff_eeq``, ``regime``, ...), and optionally a ``dataset`` tag
        or a ``note``. The record travels in the checkpoint, and
        ``xnn mdi`` / ``xnn export`` add the term automatically. ``None``
        (the default) records nothing. See
        :func:`normalize_subtracted_dispersion` for the validation.
    """

    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    optim: OptimConfig = field(default_factory=OptimConfig)
    trainer: TrainerConfig = field(default_factory=TrainerConfig)
    device: str = "auto"               # auto / cpu / cuda / cuda:0 ...
    seed: int = 1234                   # MACE seed
    output_dir: str = "runs/exp"
    subtracted_dispersion: Optional[dict[str, Any]] = None   # what deployment adds back

    def __post_init__(self):
        """Synchronize the data cutoff with the model cutoff and validate the
        recorded subtraction.

        Overwrites ``data.cutoff`` with ``model.cutoff`` so the neighbor-list
        radius and the model interaction radius stay in lockstep, drops the
        MACE default options when the model is not MACE, and normalizes
        :attr:`subtracted_dispersion`.
        """
        # keep the neighbor-list cutoff and the model cutoff in lockstep
        self.data.cutoff = self.model.cutoff
        # the MACE defaults of a default config do not follow a change of model
        if self.model.name.lower() != "mace" and self.model.extra == _default_mace_extra():
            self.model.extra = {}
        from ..finetune.replay import REPLAY_FILTERS
        if self.data.replay_filter not in REPLAY_FILTERS:
            raise ValueError(f"data.replay_filter must be one of {REPLAY_FILTERS}, "
                             f"got {self.data.replay_filter!r}")
        from ..train.losses import check_loss_form
        o = self.optim
        deltas = (o.huber_delta_energy, o.huber_delta_forces, o.huber_delta_stress)
        check_loss_form(o.loss_energy, o.loss_error, o.loss_average,
                        any((o.huber_delta if d is None else d) > 0 for d in deltas))
        if self.optim.optimizer.lower() not in ("adam", "amsgrad", "adamw"):
            raise ValueError(f"optim.optimizer must be adam, amsgrad or adamw, got {self.optim.optimizer!r}")
        self.trainer.validate()
        self.subtracted_dispersion = normalize_subtracted_dispersion(
            self.subtracted_dispersion, self.model)
