.. _howto-lammps:

**********************************
Export to LAMMPS and TorchScript
**********************************

SchNet, DimeNet, DimeNet++, GemNet, PaiNN, NewtonNet, Cormorant, TensorNet, NequIP, MACE, Allegro,
CACE, AIMNet2, UMA, ANI, PhysNet, HDNNP, QRNN, ET, Equiformer, EquiformerV2, BAMBOO,
SpookyNet, GFN-FF, PM3 / PM6 / PM6-ORG / PM7 and PM6-ML export to a self-contained
TorchScript file that needs nothing but ``libtorch`` or ``torch.jit.load``: no
xnn, no Python model code, no config. The scripted models match their eager
variants to about 1e-15.

Export
======

You can export a model checkpoint to its TorchScript format using the command
line interface:

.. code-block:: bash

   xnn export --ckpt runs/exp/best.pt --out deployed.pt
   xnn export --ckpt mace-off23-small --out mace_off.pt     # Any valid model hub name works

or using the Python API:

.. code-block:: python

   from xnn.common.deploy import export_torchscript_potential

   export_torchscript_potential(model, cutoff=5.0, path="deployed.pt")

Options: ``--head`` picks the head of a multi-head checkpoint (LoRA adapters
are always folded in), ``--total-charge`` and ``--spin-multiplicity`` fix
the charge state of the deployed system, and ``--no-dispersion`` leaves out
a dispersion term the checkpoint records as subtracted from its labels
(:ref:`deployment`).

Using the exported model
========================
The export framework offers two entry points for inference. The ``forward``
function, which takes the whole system and builds its own neighbor list from it:

.. code-block:: python

   import torch

   model = torch.jit.load("deployed.pt")

   # cell / pbc optional for molecules
   out = model(pos, atomic_numbers, cell, pbc)

   energy, forces, stress = out["energy"], out["forces"], out["stress"]

The ``forward_lammps(pos, edge_index, cell_shifts, atomic_numbers, cell)``
function, which implements the pair-style interface of the ``pair_nequip`` /
``pair_allegro`` / ``pair_mace`` pattern where the MD engine supplies the
neighbor list. One structure is processed per call with no batch dimension.
Using ``torch.no_grad()`` is fine but using ``torch.inference_mode()`` is not
(because forces are computed with autograd).

Semiempirical methods
=====================
PM3, PM6, PM6-ORG and PM7 export the same way, from the Python API:

.. code-block:: python

   from xnn.common.deploy import export_torchscript_potential
   from xnn.sqmnn.models import PM7

   export_torchscript_potential(PM7(), cutoff=6.0, path="pm7.pt", total_charge=0.0, spin_multiplicity=1.0)

The file holds the tables of every element of the parameter set and runs the
SCF of the reference implementation, with its corrections. It evaluates one
molecule per call and uses every atom pair, so the whole molecule must be on
one rank. Periodic cells are refused. The neighbor list and the cutoff are not
used by the energy. Each call starts its SCF from the previous density when the
atoms are the same and have moved by less than 0.3 Angstrom, as in a
molecular dynamics run. The energy is the heat of formation in eV, and the
charges are the Mulliken charges.

PM6-ML exports the same way, with its D3 term and its correction. Pass its
``cutoff`` (the reach of the D3 term) as the cutoff. PM6 computes in float64
in a float32 file too, as in the eager model.

The graph executor's optimizations take several seconds on the first calls
and do not make later calls faster. In Python, call the model inside
``torch.jit.optimized_execution(False)`` to skip them.

Classical force fields
======================
OPLS, AMBER, CHARMM, DREIDING, ByteFF and classical ReaxFF models export to LAMMPS's
own styles instead of a TorchScript file. :func:`~xnn.ffnn.models.write_lammps_input`
writes a data file with the bound topology and an input script with the
model's parameters, trained ones included:

.. code-block:: python

   from xnn.ffnn.models import write_lammps_input

   script = write_lammps_input(model, pos, cell, "lammps_run", name="box")
   # lammps_run/box.data and lammps_run/in.box; run with: lmp -in in.box

LAMMPS then evaluates the same energy function to round-off. The charges
are scaled so that LAMMPS's Coulomb constant reproduces the model's. The
cell must be orthorhombic, and a structure without a cell becomes a
shrink-wrapped box no smaller than its extent plus the cutoff. A switched cutoff (``switch_width > 0``) has no LAMMPS
style and is refused. OPLS's torsion constants ``V0`` have no LAMMPS term:
the script states their sum as an energy offset. A ReaxFF model with
``conventions="lammps"`` also writes its field as ``<name>.ffield`` and needs
the atomic numbers (``atomic_numbers=z``). LAMMPS solves its charges with
``fix qeq/reaxff`` for a neutral system. ByteFF writes the parameters of the
system it is bound to. Without a cutoff, its pair cutoff covers the whole
structure, so every pair interacts as in xnn.

ByteFF-Pol
==========
A bound ByteFF-Pol model exports as TorchScript with the same function as the
neural network potentials:

.. code-block:: python

   from xnn.common.deploy import export_torchscript_potential

   export_torchscript_potential(model, cutoff=10.0, path="byteff_pol.pt")

The file holds the parameters of the system the model is bound to, so the
whole system must be on one rank, with its atoms in the bound order. A model
without a cutoff evaluates molecules and clusters, every pair at once. A
model with a cutoff evaluates periodic cells at least twice the cutoff wide.
It takes its pairs from the neighbor list, sums the charges and induced
dipoles by particle mesh Ewald on the model's mesh for each cell, and solves
the dipoles as the model does.

GFN-FF
======
A bound GFN-FF model exports as TorchScript in the same way:

.. code-block:: python

   export_torchscript_potential(model, cutoff=1.0, path="gfnff.pt")

The file holds the topology and parameters of the system the model is bound
to, so the whole system must be on one rank, with its atoms in the bound order.
It uses every pair, not the neighbor list. Molecules and clusters choose their
hydrogen and halogen bonds at every call. A periodic cell keeps the rows of the
model at export, valid while every atom stays within half the model's ``skin``
of the positions they were chosen at.

AMOEBA and HIPPO
================
AMOEBA and HIPPO models export to LAMMPS's AMOEBA package with the same
function:

.. code-block:: python

   script = write_lammps_input(model, pos, cell, "lammps_run", name="box")

It writes the parameters (``box.prm``), the coordinates (``box.xyz``), the
settings (``box.key``) and the input script (``in.box``). Make the data file
first with LAMMPS's ``tools/tinker/tinker2lmp.py``. The header of ``in.box``
gives the command.

LAMMPS then reproduces the model's energy, with two limits:

- LAMMPS has no charge flux and no exchange polarization. The export refuses
  a library with either term. Pass ``drop=("cflux",)`` (or ``"exchpol"``)
  to write the model without it. LAMMPS then runs a different model.
- In a cell, the forces of LAMMPS 29Aug2024 do not match its energy.
