"""MDI engine serving any trained xnn model to an external driver.

The `MolSSI Driver Interface <https://github.com/MolSSI-MDI/MDI_Library>`_
(MDI) lets simulation codes (LAMMPS, QCEngine, SEAMM, ...) drive an external
"engine" through a small command protocol. :class:`MDIEngine` implements the
engine side for xnn: the driver sends the system (``>NATOMS``, ``>ELEMENTS``,
``>CELL``, ``>COORDS``, optionally ``>TOTCHARGE``) and requests results
(``<ENERGY``, ``<FORCES``, ``<STRESS``), and the engine evaluates the wrapped
model each time the geometry changes.

The engine is model agnostic: it speaks to the model exclusively through the
:class:`~xnn.common.data.AtomicGraph` contract shared by every model in the
library (the same contract :class:`XNNCalculator` uses), so any registered
family (MACE, NequIP, Allegro, CACE, SchNet, ANI, PhysNet, HDNNP, BAMBOO, ...)
works unchanged. Graphs are built with the library's own
:func:`~xnn.common.data.structure_to_graph`; forces and stress come from the
:class:`~xnn.common.models.ForceStressOutput` wrapper.

Typical use, from a trainer checkpoint::

    from xnn.common.deploy import MDIEngine
    engine = MDIEngine.from_checkpoint("runs/exp/best.pt", device="cuda")
    engine.run("-role ENGINE -name xnn -method TCP -port 8021 -hostname localhost")

or from the command line (see :func:`main`)::

    xnn mdi --ckpt runs/exp/best.pt -mdi "-role ENGINE -name xnn -method TCP ..."

A checkpoint trained without dispersion can be served with a D3 / D4
correction added on top (``--dispersion d4`` or a YAML mapping such as
``"{name: d4, cutoff_pair: 12.0, switch_width_pair: 2.0}"``), and the
system's net charge (used by D4's EEQ charges and by charge-aware models)
is set with ``--total-charge`` or by the driver through ``>TOTCHARGE``.

Requires the ``pymdi`` package (``pip install pymdi``); MPI communication
additionally requires ``mpi4py``.

Units: MDI communicates in atomic units (Bohr / Hartree) while xnn models
follow the library's ASE-style convention of angstrom / eV (the units of the
training data). The engine converts at the boundary in both directions.
"""
from __future__ import annotations

import logging
import time
from typing import Any

import numpy as np
import torch

from ..data import structure_to_graph
from ..models.base import is_pure_float32
from ..models.hub.checkpoint import float_dtype
from .step_graph import TERMS, StepGraph, plan_core

try:
    import mdi
    _HAS_MDI = True
except ModuleNotFoundError:  # keep import-safe without pymdi
    mdi, _HAS_MDI = None, False

logger = logging.getLogger(__name__)

# Wire conversion constants (CODATA 2018, the values used in
# xnn.common.data.hub). Public on purpose: a driver that converts with the
# same constants gets bit-clean round trips. Codes with a different CODATA
# vintage (e.g. ase.units, CODATA 2014) differ at the 1e-8 relative level.
BOHR_TO_ANGSTROM = 0.529177210903
HARTREE_TO_EV = 27.211386245988

# MDI commands the engine understands, registered on the @DEFAULT node.
_COMMANDS = (
    ">NATOMS", ">COORDS", ">CELL", ">ELEMENTS", ">TOTCHARGE",
    "<ENERGY", "<FORCES", "<STRESS",
    "SCF", "EXIT",
)


class MDIEngine:
    """MDI engine exposing a trained xnn model to an external driver.

    Holds the driver-supplied system state (atom count, elements, cell,
    coordinates) and lazily re-evaluates the model whenever a result is
    requested after the geometry changed. Each evaluation converts the MDI
    atomic-unit inputs to angstrom, builds an
    :class:`~xnn.common.data.AtomicGraph` via
    :func:`~xnn.common.data.structure_to_graph` (which handles molecular and
    periodic systems alike), runs the model, and converts the eV / angstrom
    outputs back to Hartree / Bohr.

    Parameters
    ----------
    model : torch.nn.Module
        A trained model. It is moved to ``device``, put in ``eval`` mode and
        its parameter gradients are disabled. Its forward must accept an
        ``AtomicGraph`` and return a dict with an ``"energy"`` key and, for
        the ``<FORCES`` / ``<STRESS`` commands, ``"forces"`` / ``"stress"``
        keys; wrap a bare model in
        :class:`~xnn.common.models.ForceStressOutput` to provide them (as
        :meth:`from_checkpoint` does).
    cutoff : float
        Neighbor-list cutoff radius in angstrom used when building the graph.
        Use the model's own ``cutoff`` (a dispersion wrapper widens it beyond
        the core model's radius), as :meth:`from_checkpoint` does.
    device : str, optional
        Torch device the model runs on. Defaults to ``"cpu"``.
    total_charge : float, optional
        Net charge of the system in units of e, passed to the model as
        :attr:`~xnn.common.data.AtomicGraph.total_charge` (D4's EEQ charges
        and charge-aware models such as PhysNet use it). Defaults to 0; a
        driver can change it at run time with ``>TOTCHARGE``.
    dipole_predictor : str or None, optional
        For polarizable models (AMOEBA, HIPPO): the scheme that predicts each
        step's induced dipoles from the last steps as the start of the
        solve, ``"aspc"`` (default), ``"gear"``, ``"previous"`` or ``None``
        (see :class:`~xnn.ffnn.models.DipolePredictor`). The dipoles are
        converged to the model's tolerance either way. Other models ignore it.
    step_graph : bool or str, optional
        For models with step plans (AMOEBA, HIPPO): evaluate the steps on a
        plan with a Verlet pair list and, on a GPU, replay them as one CUDA
        graph (see :class:`~xnn.common.deploy.step_graph.StepGraph`).
        ``"auto"`` (default) does so on a GPU, ``True`` also on the CPU,
        ``False`` never. Other models ignore it.
    skin : float, optional
        The margin of the Verlet pair list in angstrom, by default 1.
    late_checks : bool or str, optional
        Read each step's status during the next step (see
        :class:`~xnn.common.deploy.step_graph.StepGraph`). ``"auto"``
        (default) follows the model (ByteFF-Pol on, AMOEBA and HIPPO off).
        On a step plan the positions of a cell are unwrapped against the
        last step either way, so an atom the driver wraps back into the cell
        keeps its pair list.
    terms : str, optional
        The terms served, for multiple time step integrators (RESPA) in the
        driver: ``"all"`` (default), ``"valence"`` (the bonded terms) or
        ``"nonbonded"`` (pairs, meshes, induction and the ion terms), the
        split of :class:`~xnn.common.deploy.step_graph.StepGraph`. Energy,
        forces and stress are those of the subset. A subset needs a model
        with step plans (AMOEBA, HIPPO) and evaluates on them on any device.
    mixed_precision : bool, optional
        Serve a float32 HIPPO model with its ``mixed_precision``
        option on (the radial ladders of the fast pair terms in float32), by
        default ``False``.

    Attributes
    ----------
    model : torch.nn.Module
        The wrapped model (on ``device``, in eval mode).
    cutoff : float
        The neighbor-list cutoff radius in angstrom.
    device : torch.device
        The torch device.
    total_charge : float
        The current net charge (e).
    dtype : torch.dtype
        Floating-point dtype of the model parameters; graph tensors are built
        in this dtype.
    energy, forces, stress
        Results of the latest evaluation, in MDI atomic units (Hartree,
        Hartree/Bohr, Hartree/Bohr^3). ``None`` before the first evaluation
        (``stress`` also for non-periodic systems).
    """

    def __init__(self, model: torch.nn.Module, cutoff: float,
                 device: str = "cpu", total_charge: float = 0.0,
                 dipole_predictor: str | None = "aspc", step_graph: bool | str = "auto",
                 skin: float = 1.0, late_checks: bool | str = "auto", terms: str = "all",
                 mixed_precision: bool = False):
        self.device = torch.device(device)
        self.model = model.to(self.device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        if terms not in TERMS:
            raise ValueError(f"terms must be one of {TERMS} (got {terms!r})")
        self.terms = terms
        if mixed_precision:
            cores = [m for m in self.model.modules() if getattr(m, "supports_mixed_precision", False)]
            if not cores:
                raise ValueError("mixed precision needs a model with a mixed-precision option (HIPPO)")
            if float_dtype(self.model) != torch.float32:
                raise ValueError("mixed precision serves a float32 model")
            for m in cores:
                m.mixed_precision = True
        # the engine persists over the run, so the induced dipoles of a polarizable model
        # are predicted from the last steps
        self.dipole_predictor = dipole_predictor
        for module in self.model.modules():
            if hasattr(module, "set_dipole_predictor"):
                module.set_dipole_predictor(dipole_predictor)
        self.cutoff = float(cutoff)
        self.total_charge = float(total_charge)
        self.dtype = float_dtype(model)
        self.steps = None
        if step_graph not in (True, False, "auto"):
            raise ValueError(f"step_graph must be True, False or 'auto' (got {step_graph!r})")
        if late_checks not in (True, False, "auto"):
            raise ValueError(f"late_checks must be True, False or 'auto' (got {late_checks!r})")
        if terms != "all":
            # the subsets are evaluated on a step plan
            if plan_core(self.model) is None:
                raise ValueError(f"terms={terms!r} needs a model with step plans (AMOEBA, HIPPO)")
            if step_graph is False:
                raise ValueError(f"terms={terms!r} is evaluated on step plans: it needs step_graph")
            step_graph = True
        if step_graph == "auto":
            # replaying the step pays on a GPU at every size measured; the CPU keeps the plain step
            step_graph = self.device.type == "cuda" and plan_core(self.model) is not None
        if step_graph:
            if plan_core(self.model) is None:
                logger.info("the model records no step plans: the steps are evaluated as usual")
            else:
                if late_checks == "auto":
                    late_checks = bool(getattr(plan_core(self.model), "late_checks", False))
                self.steps = StepGraph(self.model, self.cutoff, skin=skin, compute_dtype=self.dtype,
                                       late_checks=late_checks)
        # on a step plan in a cell: the positions of the last step, unwrapped (angstrom)
        self._unwrapped: np.ndarray | None = None

        # system state, set by driver commands (MDI atomic units)
        self.natoms: int | None = None
        self.atomic_numbers: np.ndarray | None = None
        self.coords_bohr: np.ndarray | None = None   # (N, 3)
        self.cell_bohr: np.ndarray | None = None     # (3, 3); None => molecular

        # results of the latest evaluation (MDI atomic units)
        self.energy: float | None = None
        self.forces: np.ndarray | None = None
        self.stress: np.ndarray | None = None
        self._needs_calculation = True

        # timing
        self._n_calc = 0
        self._t_total = 0.0
        self._t_graph = 0.0     # neighbour list + tensor assembly
        self._t_model = 0.0     # the forward pass
        self._t_extract = 0.0   # pulling results back to the host
        self._n_edges = 0       # from the most recent graph

    @classmethod
    def from_checkpoint(cls, path: str, device: str = "cpu",
                        dtype: torch.dtype | None = None,
                        dispersion: Any = None,
                        total_charge: float = 0.0,
                        eeq_reuse: bool = False,
                        cache_dir: str | None = None,
                        use_fast: bool | str = "auto",
                        head: str | None = None,
                        dipole_predictor: str | None = "aspc",
                        step_graph: bool | str = "auto",
                        skin: float = 1.0,
                        late_checks: bool | str = "auto",
                        terms: str = "all",
                        mixed_precision: bool = False) -> "MDIEngine":
        """Build an engine from a checkpoint or a pre-trained model.

        ``path`` is anything :func:`~xnn.common.models.from_pretrained`
        loads: a trainer checkpoint (``best.pt``, the ``{"model":
        state_dict, "cfg": Config}`` dictionary written by
        :meth:`~xnn.common.train.Trainer.save`), a portable model directory,
        a registered model name such as ``mace-off23-small``, a URL or a
        Zenodo DOI. The model is rebuilt with
        :func:`~xnn.common.models.build_model` from the stored config,
        wrapped in :class:`~xnn.common.models.ForceStressOutput` with the
        stress head enabled, and the weights are loaded.

        The model is built in float64, so the constant tables of the
        physics terms (D3 / D4 reference data, LES kernels) hold their exact
        values, and cast once afterwards, to ``dtype`` or to the
        checkpoint's own floating-point dtype. Building in float32 and
        upcasting would keep float32-rounded tables, which costs about
        5e-8 hartree in a D4 energy even when serving in float64.

        Parameters
        ----------
        path : str
            Path to the checkpoint file.
        device : str, optional
            Torch device the model runs on. Defaults to ``"cpu"``.
        dtype : torch.dtype, optional
            Floating-point dtype to serve in (``torch.float64`` for NVE energy
            conservation with a float32-trained model, ``torch.float32`` for
            speed). Defaults to the dtype of the checkpoint's weights.
        dispersion : dict, str, bool or None, optional
            Add a D3 / D4 dispersion correction to a checkpoint that was
            trained without one: ``"d4"`` / ``"d3"`` for the defaults or a
            mapping as in the config's ``extra["dispersion"]`` (see
            :func:`~xnn.common.models.add_dispersion`). A checkpoint whose
            config records ``subtracted_dispersion`` (what the labels had
            removed) gets that term added by default, ``None``; an explicit
            mapping then overrides the recorded keys it names, and
            ``False`` serves the checkpoint as is. Refused when the
            checkpoint already carries dispersion, which would count it
            twice.
        total_charge : float, optional
            Net charge of the system in units of e, by default 0. A driver can
            change it at run time with ``>TOTCHARGE``.
        eeq_reuse : bool, optional
            Carry the large-regime D4 EEQ solve over from one step to the next
            (:meth:`~xnn.common.models.d4.DFTD4.enable_eeq_reuse`), for
            molecular dynamics and optimizations where each structure follows
            the previous one closely. Results agree with the fresh solve to
            the solver tolerance (1e-9 relative residual in float64). By
            default ``False``.
        cache_dir : str, optional
            Model hub cache for a registered name, URL or DOI (see
            :func:`~xnn.common.models.hub.cache.default_model_cache_dir`).
        use_fast : bool or str, optional
            ``"auto"`` (default), ``True`` or ``False``: the fused GPU kernels
            or the reference implementation (see :mod:`xnn.common.models.fast`).
        head : str, optional
            The head of a multi-head (replay fine-tuned) checkpoint to serve.
        dipole_predictor : str or None, optional
            The induced-dipole predictor of polarizable models (see the class).
        step_graph : bool or str, optional
            Steps on a plan, replayed as a CUDA graph; ``"auto"`` (default) on
            a GPU (see the class).
        skin : float, optional
            The margin of the Verlet pair list in angstrom (see the class).
        late_checks : bool or str, optional
            Read each step's status during the next step (see the class).
        terms : str, optional
            The terms served, ``"all"`` (default), ``"valence"`` or
            ``"nonbonded"`` (see the class).
        mixed_precision : bool, optional
            Serve a HIPPO model in float32 with its mixed-precision
            option on (see the class); ``dtype`` then defaults to float32.

        Returns
        -------
        MDIEngine
            An engine wrapping the restored model, with the neighbor-list
            cutoff taken from the built model (a dispersion wrapper widens it
            beyond the config's core-model radius).

        Raises
        ------
        ValueError
            If ``dispersion`` is given for a checkpoint whose model already
            includes a dispersion correction.
        """
        from ..models.hub import load_pretrained
        if mixed_precision and dtype is None:
            dtype = torch.float32
        loaded = load_pretrained(path, cache_dir=cache_dir, dtype=dtype,
                                 dispersion=dispersion, compute_stress=True,
                                 eeq_reuse=eeq_reuse, use_fast=use_fast, head=head)
        model, cfg, cutoff = loaded.model, loaded.config, loaded.cutoff
        logger.info("Loaded %s checkpoint %s (cutoff=%.3f A, %s, total charge %g)",
                    cfg.model.name, path, cutoff,
                    str(float_dtype(model)).replace("torch.", ""), total_charge)
        return cls(model, cutoff=cutoff, device=device, total_charge=total_charge,
                   dipole_predictor=dipole_predictor, step_graph=step_graph, skin=skin,
                   late_checks=late_checks, terms=terms, mixed_precision=mixed_precision)

    def _positions(self) -> np.ndarray:
        """The positions in angstrom; on a step plan in a cell, unwrapped against the last step (an atom moves
        by much less than half a cell per step), so an atom the driver wraps back into the cell keeps the plan's
        pair list instead of rebuilding it."""
        pos = self.coords_bohr * BOHR_TO_ANGSTROM
        if self.steps is None or self.cell_bohr is None:
            return pos
        last = self._unwrapped
        if last is not None and last.shape == pos.shape:
            cell = self.cell_bohr * BOHR_TO_ANGSTROM
            jumps = np.round((pos - last) @ np.linalg.inv(cell))
            pos = pos - jumps @ cell
        self._unwrapped = pos
        return pos

    # evaluation

    def calculate(self) -> None:
        """Evaluate the model on the current system state.

        Converts positions and cell from Bohr to angstrom, builds the graph
        with :func:`~xnn.common.data.structure_to_graph` (positions and cell
        in float64, the model computing in its own dtype; the current
        ``total_charge`` rides along), runs the model and stores
        ``energy`` (Hartree), ``forces`` (Hartree/Bohr) and, for periodic
        systems, ``stress`` (Hartree/Bohr^3).

        Raises
        ------
        RuntimeError
            If no coordinates or elements have been received yet.
        """
        if self.coords_bohr is None or self.atomic_numbers is None:
            raise RuntimeError(
                "cannot calculate: driver has not sent >ELEMENTS/>COORDS yet")
        t0 = time.perf_counter()

        # Build the graph on the device the model runs on, rather than on the
        # CPU and moving it afterwards. The neighbour list is the expensive
        # part and it is rebuilt every step, so where it runs decides the cost
        # of the step: on 5001 atoms this was 1.8 s of CPU per step against
        # 36 ms on the GPU, and 0.6 ms once vesin's cell list is available.
        # positions and cell in float64 whatever the model's dtype: edge vectors
        # formed from float32 absolute coordinates carry an error that grows
        # with the box (graph.compute_dtype gives the model its own dtype); a pure
        # float32 model takes them in float32
        geo = self.dtype if is_pure_float32(self.model) else torch.float64
        struct = {
            "pos": torch.as_tensor(self._positions(), dtype=geo, device=self.device),
            "atomic_numbers": torch.as_tensor(self.atomic_numbers,
                                              dtype=torch.long,
                                              device=self.device),
            "cell": (torch.as_tensor(self.cell_bohr * BOHR_TO_ANGSTROM,
                                     dtype=geo, device=self.device)
                     if self.cell_bohr is not None else None),
            "pbc": (torch.ones(3, dtype=torch.bool, device=self.device)
                    if self.cell_bohr is not None else None),
            "total_charge": self.total_charge,
        }
        if self.steps is not None:
            # the step plan keeps its own pair list
            t_graph = t0
            out = self._step(struct)
            n_edges = 2 * self.steps.plan.capacity
        else:
            graph = structure_to_graph(struct, self.cutoff, device=self.device)
            graph.compute_dtype = self.dtype
            n_edges = int(graph.edge_index.shape[1])
            self._sync()
            t_graph = time.perf_counter()
            out = self.model(graph)
        self._sync()
        t_model = time.perf_counter()

        self.energy = float(out["energy"].sum().detach()) / HARTREE_TO_EV
        if "forces" in out:
            self.forces = (out["forces"].detach().cpu().double().numpy()
                           / (HARTREE_TO_EV / BOHR_TO_ANGSTROM))
        if "stress" in out and self.cell_bohr is not None:
            # MDI expects the pressure-sign convention (negated vs the
            # dE/d(strain)/V tensor the model returns), as in reference MDI
            # engines.
            self.stress = (-out["stress"][0].detach().cpu().double().numpy()
                           / (HARTREE_TO_EV / BOHR_TO_ANGSTROM**3))
        else:
            self.stress = None

        t_end = time.perf_counter()
        self._n_calc += 1
        self._t_graph += t_graph - t0
        self._t_model += t_model - t_graph
        self._t_extract += t_end - t_model
        self._t_total += t_end - t0
        self._n_edges = n_edges

        if self._n_calc % 100 == 0:
            n = self._n_calc
            ms = 1000.0 / n
            # katom-step/s makes runs of different size comparable, which
            # ms/step on its own does not.
            rate = self.natoms * n / self._t_total / 1000.0
            logger.info(
                "step %d: graph=%.1f model=%.1f extract=%.1f total=%.1f ms/step"
                "  %.1f katom-step/s  %d edges",
                n, self._t_graph * ms, self._t_model * ms,
                self._t_extract * ms, self._t_total * ms, rate, self._n_edges,
            )

    def _step(self, struct: dict) -> dict:
        """One step on the step plan, of the terms served. The valence terms alone follow the plan of the
        last nonbonded step, so a valence engine refreshes it with a nonbonded step (discarded) when an atom
        has moved, up to the lattice, by more than half the skin."""
        if self.terms != "valence":
            return self.steps(struct, terms=self.terms)
        plan, pos = self.steps.plan, struct["pos"]
        fresh = plan is None or plan.reference is None or plan.reference.shape != pos.shape
        if not fresh:
            step = pos.to(plan.reference.dtype) - plan.reference
            cell = struct.get("cell")
            if cell is not None:
                cell = cell.to(step.dtype)
                step = step - torch.round(step @ torch.linalg.inv(cell)) @ cell
            fresh = bool((step * step).sum(-1).max() > (0.5 * plan.skin) ** 2)
        if fresh:
            self.steps(struct, terms="nonbonded")
        return self.steps(struct, terms="valence")

    def _sync(self) -> None:
        """Wait for queued device work to finish.

        GPU work is asynchronous, so a timestamp taken without this records
        when a kernel was *launched*, not when it finished -- which would put
        the model's cost into whatever ran next and make the breakdown
        meaningless. Costs a little per step and is worth it only because the
        numbers are then attributable.
        """
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        elif self.device.type == "mps":
            torch.mps.synchronize()

    def _ensure_results(self) -> None:
        """Re-evaluate the model if the geometry changed since the last call."""
        if self._needs_calculation:
            self.calculate()
            self._needs_calculation = False

    # MDI communication loop

    def run(self, mdi_options: str, mpi_comm=None) -> None:
        """Run the MDI engine loop until the driver sends ``EXIT``.

        Initializes the MDI library, registers the supported commands on the
        ``@DEFAULT`` node, accepts the driver connection and then services
        commands: system updates (``>NATOMS``, ``>ELEMENTS``, ``>CELL``,
        ``>COORDS``, ``>TOTCHARGE``) mark the results stale, result requests (``<ENERGY``,
        ``<FORCES``, ``<STRESS``) trigger a model evaluation when needed and
        send the values in MDI atomic units. ``<STRESS`` sends zeros for
        non-periodic systems. ``SCF`` forces an immediate evaluation.

        Parameters
        ----------
        mdi_options : str
            The MDI option string, e.g.
            ``"-role ENGINE -name xnn -method TCP -port 8021 -hostname
            localhost"``.
        mpi_comm : mpi4py.MPI.Comm, optional
            MPI communicator to hand to ``MDI_Init`` (required for
            ``-method MPI``). Defaults to ``None`` (TCP method).

        Raises
        ------
        ImportError
            If the ``pymdi`` package is not installed.
        RuntimeError
            If the driver sends a command this engine does not support, or
            requests forces/stress from a model that does not produce them.
        """
        if not _HAS_MDI:
            raise ImportError("the MDI library is required: pip install pymdi")

        if mpi_comm is not None:
            mdi.MDI_Init(mdi_options, mpi_comm)
        else:
            mdi.MDI_Init(mdi_options)

        mdi.MDI_Register_Node("@DEFAULT")
        for cmd in _COMMANDS:
            mdi.MDI_Register_Command("@DEFAULT", cmd)

        comm = mdi.MDI_Accept_Communicator()
        logger.info("MDI connection established")

        while True:
            command = mdi.MDI_Recv_Command(comm)
            logger.debug("MDI command: %s", command)

            if command == "EXIT":
                break

            elif command == ">NATOMS":
                self.natoms = mdi.MDI_Recv(1, mdi.MDI_INT, comm)
                if self.steps is not None:
                    self.steps.reset()
                    self._unwrapped = None

            elif command == ">ELEMENTS":
                elements = mdi.MDI_Recv(self.natoms, mdi.MDI_INT, comm)
                self.atomic_numbers = np.array(elements, dtype=np.int64)
                self._needs_calculation = True
                if self.steps is not None:
                    self.steps.reset()
                    self._unwrapped = None
                logger.info("received %d atoms, elements %s", self.natoms,
                            sorted(set(self.atomic_numbers.tolist())))

            elif command == ">CELL":
                cell = mdi.MDI_Recv(9, mdi.MDI_DOUBLE, comm)
                self.cell_bohr = np.array(cell, dtype=np.float64).reshape(3, 3)
                self._needs_calculation = True

            elif command == ">COORDS":
                coords = mdi.MDI_Recv(3 * self.natoms, mdi.MDI_DOUBLE, comm)
                self.coords_bohr = np.array(coords, dtype=np.float64).reshape(
                    self.natoms, 3)
                self._needs_calculation = True

            elif command == ">TOTCHARGE":
                self.total_charge = float(mdi.MDI_Recv(1, mdi.MDI_DOUBLE, comm))
                self._needs_calculation = True
                logger.info("total charge set to %g e", self.total_charge)

            elif command == "<ENERGY":
                self._ensure_results()
                mdi.MDI_Send(self.energy, 1, mdi.MDI_DOUBLE, comm)

            elif command == "<FORCES":
                self._ensure_results()
                if self.forces is None:
                    raise RuntimeError(
                        "model produced no forces; wrap it in "
                        "ForceStressOutput before serving over MDI")
                mdi.MDI_Send(self.forces.flatten(), 3 * self.natoms,
                             mdi.MDI_DOUBLE, comm)

            elif command == "<STRESS":
                self._ensure_results()
                stress = (self.stress if self.stress is not None
                          else np.zeros(9))
                mdi.MDI_Send(stress.flatten(), 9, mdi.MDI_DOUBLE, comm)

            elif command == "SCF":
                self.calculate()
                self._needs_calculation = False

            else:
                raise RuntimeError(f"unhandled MDI command: {command}")

        n = max(self._n_calc, 1)
        ms = 1000.0 / n
        logger.info(
            "engine finished: %d calculations, avg %.1f ms/step "
            "(graph %.1f, model %.1f, extract %.1f)",
            self._n_calc, self._t_total * ms, self._t_graph * ms,
            self._t_model * ms, self._t_extract * ms,
        )


def main(argv=None) -> None:
    """Command-line entry point serving a checkpoint as an MDI engine.

    Invoked as ``xnn mdi ...`` or
    ``python -m xnn.common.deploy.mdi_engine ...``::

        xnn mdi --ckpt runs/exp/best.pt \\
            -mdi "-role ENGINE -name xnn -method TCP -port 8021 -hostname localhost"

    Serve a plain checkpoint with D4 added and a net charge of -1::

        xnn mdi --ckpt best.pt --dispersion "{name: d4, cutoff_pair: 12.0}" \\
            --total-charge -1 -mdi "..."

    A checkpoint whose config records ``subtracted_dispersion`` gets that
    term added without any option (``--dispersion`` then overrides the keys
    it names; ``--no-dispersion`` serves the checkpoint as is).

    For the MPI communication method, launch under ``mpirun`` alongside the
    driver (``mpi4py`` required)::

        mpirun -np 1 xnn mdi --ckpt best.pt -mdi "-role ENGINE -name xnn -method MPI" \\
            : -np 1 lmp -mdi "-role DRIVER -name LAMMPS -method MPI" -in input.dat

    Parameters
    ----------
    argv : list of str or None, optional
        Argument vector excluding the program name. When ``None`` (the
        default), ``sys.argv[1:]`` is used.
    """
    import argparse
    p = argparse.ArgumentParser(
        prog="xnn mdi",
        description="Serve a trained xnn checkpoint as an MDI engine.")
    p.add_argument("--ckpt", required=True,
                   help="trainer checkpoint (best.pt) holding model + config, a "
                        "portable model directory, or a pre-trained model name, "
                        "URL or Zenodo DOI (see `xnn models list`)")
    p.add_argument("--cache-dir", default=None,
                   help="model hub cache for a name, URL or DOI (default: "
                        "$XNN_MODELS, else the repository's models/ directory)")
    p.add_argument("-mdi", "--mdi", dest="mdi_options", required=True,
                   help='MDI option string, e.g. "-role ENGINE -name xnn '
                        '-method TCP -port 8021 -hostname localhost"')
    p.add_argument("--device", default="cpu",
                   help='torch device, e.g. "cpu" or "cuda:0" (default: cpu)')
    p.add_argument("--dtype", choices=["float32", "float64", "mixed"], default=None,
                   help="dtype to serve in (default: the checkpoint's own); 'mixed' serves a "
                        "HIPPO model in float32 with its mixed-precision option on")
    p.add_argument("--terms", choices=list(TERMS), default="all",
                   help="terms served, for RESPA in the driver: 'all' (default), 'valence' (the bonded "
                        "terms) or 'nonbonded' (pairs, meshes, induction, ion terms); a subset needs a "
                        "model with step plans (AMOEBA, HIPPO)")
    p.add_argument("--dispersion", default=None,
                   help="add D3/D4 dispersion to a checkpoint trained without "
                        "it: 'd4', 'd3', or a YAML mapping as in the config's "
                        "extra.dispersion, e.g. \"{name: d4, cutoff_pair: 12.0, "
                        "switch_width_pair: 2.0}\" (refused if the checkpoint "
                        "already carries dispersion); a checkpoint that records "
                        "subtracted_dispersion gets it added by default, and the "
                        "mapping given here overrides the recorded keys it names")
    p.add_argument("--no-dispersion", action="store_true",
                   help="serve the checkpoint as is, ignoring a recorded "
                        "subtracted_dispersion")
    p.add_argument("--head", default=None,
                   help="head of a multi-head (replay fine-tuned) checkpoint to "
                        "serve; LoRA updates are always folded in")
    p.add_argument("--total-charge", type=float, default=0.0,
                   help="net charge of the system in e (default 0); the driver "
                        "can change it with >TOTCHARGE")
    p.add_argument("--eeq-reuse", action="store_true",
                   help="carry the large-regime D4 EEQ solve over between steps "
                        "(MD, optimization); results agree with the fresh solve "
                        "to the solver tolerance")
    p.add_argument("--dipole-predictor", choices=["aspc", "gear", "previous", "none"], default="aspc",
                   help="polarizable models (AMOEBA, HIPPO): predict each step's induced dipoles "
                        "from the last steps as the start of the solve (default aspc)")
    p.add_argument("--fast", choices=["auto", "on", "off"], default="auto",
                   help="fused GPU kernels (cuEquivariance, compiled AMOEBA/HIPPO pair terms) for the "
                        "blocks that have them: 'auto' (default) where available and faster for the "
                        "system size, 'on' wherever available, 'off' never; in "
                        "float32 they agree with the reference to about 1e-6")
    p.add_argument("--step-graph", choices=["auto", "on", "off"], default="auto",
                   help="models with step plans (AMOEBA, HIPPO): evaluate the steps on a plan with a "
                        "Verlet pair list and, on a GPU, replay them as one CUDA graph: 'auto' "
                        "(default) on a GPU, 'on' also on the CPU, 'off' never")
    p.add_argument("--skin", type=float, default=1.0,
                   help="margin of the Verlet pair list of --step-graph in angstrom (default 1)")
    p.add_argument("--late-checks", choices=["auto", "on", "off"], default="auto",
                   help="--step-graph reads each step's status during the next step, so the GPU never "
                        "waits for the host: 'auto' (default) as the model prefers (ByteFF-Pol on, "
                        "AMOEBA and HIPPO off), 'on', 'off'")
    args = p.parse_args(argv)

    logging.basicConfig(level=logging.INFO)

    mpi_comm = None
    if "MPI" in args.mdi_options.split():
        from mpi4py import MPI
        mpi_comm = MPI.COMM_WORLD

    mixed = args.dtype == "mixed"
    dtype = torch.float32 if mixed else (getattr(torch, args.dtype) if args.dtype else None)
    dispersion = None
    if args.dispersion and args.no_dispersion:
        p.error("--dispersion and --no-dispersion exclude each other")
    if args.dispersion:
        import yaml
        dispersion = yaml.safe_load(args.dispersion)
    elif args.no_dispersion:
        dispersion = False
    engine = MDIEngine.from_checkpoint(args.ckpt, device=args.device,
                                       dtype=dtype, dispersion=dispersion,
                                       total_charge=args.total_charge,
                                       eeq_reuse=args.eeq_reuse,
                                       cache_dir=args.cache_dir,
                                       use_fast={"auto": "auto", "on": True,
                                                 "off": False}[args.fast],
                                       head=args.head,
                                       dipole_predictor=None if args.dipole_predictor == "none"
                                       else args.dipole_predictor,
                                       step_graph={"auto": "auto", "on": True,
                                                   "off": False}[args.step_graph],
                                       skin=args.skin,
                                       late_checks={"auto": "auto", "on": True,
                                                    "off": False}[args.late_checks],
                                       terms=args.terms, mixed_precision=mixed)
    engine.run(args.mdi_options, mpi_comm=mpi_comm)


if __name__ == "__main__":
    main()
