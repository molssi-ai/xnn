.. _howto-weight-force-labels:

******************************
Weight Energy and Force Labels
******************************

Every structure, label and atom can carry its own weight in the training loss.
Use the weights to train on part of a structure, to mix data of different
quality, or to match the loss of another code.

The weights
===========
Every weight is optional and defaults to 1, so weighted and unweighted
structures mix freely.

.. code-block:: python

   {
       "weight": 1.0,                  # the structure, every term
       "energy_weight": 1.0,           # its energy only
       "force_weight": 1.0,            # its forces only
       "stress_weight": 1.0,           # its stress only
       "atom_force_weight": [...],     # (N,), the force of each atom
   }

In an extxyz file, the structure weights are ``info`` keys and the atom weights
are a per-atom column:

.. code-block:: text

   Properties=species:S:1:pos:R:3:forces:R:3:atom_force_weight:R:1 energy=-1234.5 energy_weight=0.0 pbc="F F F"
   Li   0.000  0.000  0.000    0.012 -0.034  0.101    1.0
   O    2.010  0.130 -0.220    0.150  0.020 -0.090    0.7
   C    9.870  1.040  0.330   -0.410  0.270  0.060    0.0

The loss
========
Structure :math:`b` has :math:`N_b` atoms and the weights :math:`w_b`,
:math:`e_b`, :math:`f_b` and :math:`s_b` (``weight``, ``energy_weight``,
``force_weight``, ``stress_weight``). Atom :math:`i` has the weight
:math:`a_i`. The loss is
:math:`\lambda_E \mathcal{L}_E + \lambda_F \mathcal{L}_F + \lambda_S \mathcal{L}_S`,
with the :math:`\lambda` set by ``optim.energy_weight``, ``force_weight`` and
``stress_weight``:

.. math::

   \mathcal{L}_E &= \frac{\sum_b w_b e_b \, \big((E_b - E_b^\text{ref}) / N_b\big)^2}{\sum_b w_b e_b}, \\
   \mathcal{L}_F &= \frac{\sum_i u_i \, |\mathbf{F}_i - \mathbf{F}_i^\text{ref}|^2}{3 \sum_i u_i},
   \qquad u_i = w_b f_b a_i, \\
   \mathcal{L}_S &= \frac{\sum_b w_b s_b \, |\boldsymbol{\sigma}_b - \boldsymbol{\sigma}_b^\text{ref}|^2}{9 \sum_b w_b s_b}.

- Each term divides by the sum of its weights, so the :math:`\lambda` keep
  their meaning whatever the weights.
- An atom of weight 0 stays in the graph for its neighbors. Only its force
  label is dropped.
- A structure without a label drops out of that term.
- Validation and test losses use the same weights. Benchmark metrics and fitted
  reference energies skip labels of weight 0.

Options
=======
Four ``optim`` options change the form of the loss. Their defaults give the
loss above.

.. list-table::
   :header-rows: 1
   :widths: 22 78

   * - Option
     - Effect
   * - ``loss_energy``
     - ``per_atom`` (default) or ``total`` energies.
   * - ``loss_error``
     - ``squared`` (default), ``absolute`` per component, or ``norm``, the
       length of each force vector and stress tensor.
   * - ``loss_average``
     - Divide by the summed ``weights`` (default), or by the ``count`` of
       labelled structures or atoms.
   * - ``loss_root``
     - ``true`` takes the square root of every squared-error term, dipoles and
       charges included. The logged values stay the means.

``loss_energy``, ``loss_error`` and ``loss_average`` act on the energy, force
and stress terms. ``optim.huber_delta`` gives the squared error a linear tail
beyond :math:`\delta`.

The losses of other codes
=========================
.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Code
     - Settings
   * - MACE
     - The defaults. With unequal weights, ``loss_average: count``.
   * - NequIP, Allegro
     - The defaults, or ``loss_energy: total``.
   * - SchNetPack, TorchMD-Net
     - ``loss_energy: total``.
   * - NewtonNet
     - ``loss_energy: total`` and ``force_weight`` :math:`= 1/N_b`.
   * - SpookyNet
     - ``loss_energy: total``, ``loss_root: true`` and ``force_weight``
       :math:`= 1/N_b`. Multiply its force and dipole weights by
       :math:`\sqrt{3}`, since it sums the three components.
   * - GemNet
     - ``loss_energy: total`` and ``loss_error: norm``.

``force_weight`` :math:`= 1/N_b` makes each structure count equally:

.. code-block:: python

   for atoms in frames:
       atoms.info["force_weight"] = 1.0 / len(atoms)

Example: clusters cut from a bulk
=================================
A cluster cut from a bulk snapshot is cheaper to label than the periodic cell,
but only its buried atoms see a bulk-like environment. Ramp their force weights
with depth, and leave the cluster's energy out:

.. code-block:: python

   import numpy as np
   from ase.io import read, write

   def depth_weights(atoms, d_buf, d_core):
       """0 within d_buf of the surface, 1 deeper than d_core, a cosine ramp between."""
       r = np.linalg.norm(atoms.positions - atoms.positions.mean(0), axis=1)
       x = np.clip((r.max() - r - d_buf) / (d_core - d_buf), 0.0, 1.0)
       return 0.5 * (1.0 - np.cos(np.pi * x))

   frames = read("clusters.extxyz", ":")
   for atoms in frames:
       atoms.arrays["atom_force_weight"] = depth_weights(atoms, d_buf=4.0, d_core=8.0)
       atoms.info["energy_weight"] = 0.0
   write("clusters_weighted.extxyz", frames)

- Choose ``d_buf`` and ``d_core`` by a convergence test: the depth at which the
  reference forces on a central atom match the periodic ones.
- Keep the energies and stress of the periodic cells to anchor the bulk
  energetics. If they cover too few compositions, give cluster energies a small
  weight (such as 0.1).
