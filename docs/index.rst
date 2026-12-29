.. _xnn-main:

****
xnn
****

Machine-Learning Interatomic Potentials in PyTorch
==================================================
**xnn** is a library of machine-learning interatomic potentials (MLIPs) for
molecules and materials. 

The *x* in **xnn** stands for the architecture family: graph neural networks
(``gnn``), dense neural networks (``dnn``), convolutional neural networks on
voxel grids (``cnn``), classical force field neural networks (``ffnn``),
semiempirical quantum mechanics (``sqmnn``), transformers (``trfnn``), hybrid models
(``hybnn``) and kernel-based models (``krnn``).
Every model is implemented using the same PyTorch ``nn.Module`` interface. Thus,
one data object, one trainer and one deployment path serve all model families.

Why xnn?
========

xnn offers several benefits out-of-the-box:

- **Faithful implementations.** Each model reproduces its reference code or
  paper to float32 and float64 round-off errors, verified block by block
  (:ref:`fidelity`). :ref:`model-support` rates their speed against the
  upstream codes.
- **Classical force fields and semiempirical methods, modernized.** ReaxFF,
  OPLS, DREIDING, AMBER, CHARMM, AMOEBA, HIPPO, GFN-FF, PM3 / PM6 / PM6-ORG
  / PM7 and GFN0-xTB / GFN1-xTB / GFN2-xTB use the same PyTorch interface as the
  MLIPs, so they train (reparameterize), evaluate and deploy the same way, on
  CPU or GPU.
- **One pipeline.** Shared data object, config schema, trainer and
  deployment to ASE, LAMMPS and the MolSSI Driver Interface.
- **Access pre-trained models and benchmark data in one line.** ``from_pretrained()`` loads
  the MACE and AIMNet2 foundation models and your own checkpoints;
  ``load_dataset()`` downloads and converts standard datasets into ML-ready
  formats.
- **Fine-tuning, benchmarking and multi-GPU training** from a config file
  and the ``xnn`` command.
- **Physics add-ons for any model.** Latent Ewald long-range electrostatics and
  D3 / D4 dispersion can be added to any short-range model.
- **Fast paths.** Fused GPU kernels, compiled blocks, CUDA graphs and CPU
  kernels give the reference's numbers and derivatives faster.
  ``use_fast="auto"`` takes them where they win, for evaluation and training.


.. grid:: 1 1 2 2

   .. grid-item-card:: Getting Started
      :margin: 0 3 0 0

      Installing xnn and a first training run

      .. button-link:: ./getting_started/index.html
         :color: primary
         :expand:

         To the Getting Started Guide

   .. grid-item-card:: How-To Guides
      :margin: 0 3 0 0

      Recipes for accomplishing common tasks

      .. button-link:: ./how_tos/index.html
         :color: primary
         :expand:

         To the How-To Guides

   .. grid-item-card:: Examples
      :margin: 0 3 0 0

      Executed example notebooks, rendered with their outputs

      .. button-link:: ./examples/index.html
         :color: primary
         :expand:

         To the Examples

   .. grid-item-card:: User Guide
      :margin: 0 3 0 0

      Reference information for using xnn

      .. button-link:: ./user_guide/index.html
         :color: primary
         :expand:

         To the User Guide

   .. grid-item-card:: Developer Guide
      :margin: 0 3 0 0

      Extending xnn with new models and featurizers

      .. button-link:: ./developer_guide/index.html
         :color: primary
         :expand:

         To the Developer Guide

   .. grid-item-card:: Background Information
      :margin: 0 3 0 0

      The design of xnn and the models it implements

      .. button-link:: ./background/index.html
         :color: primary
         :expand:

         To the Background Information

   .. grid-item-card:: API Reference
      :margin: 0 3 0 0

      Documentation of the xnn Python API

      .. button-link:: ./api/index.html
         :color: primary
         :expand:

         To the API Reference

   .. grid-item-card:: Equivariant GNNs with e3nn
      :margin: 0 3 0 0

      A hands-on course for developing equivariant GNN interatomic potentials

      .. button-link:: https://github.com/molssi-ai/e3nn-course
         :color: primary
         :expand:

         To the Equivariant GNN Course

Models at a glance
==================

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Family
     - Models
   * - Graph neural networks (``gnn``)
     - MACE, NequIP, Allegro, CACE, AIMNet2, UMA, SchNet, DimeNet, DimeNet++, GemNet, PaiNN,
       NewtonNet, Cormorant, TensorNet, QET, MEGNet (single- and multi-fidelity) and CGCNN (property models)
   * - Dense neural networks (``dnn``)
     - ANI (ANI-1, ANI-1x, ANI-1ccx, ANI-2x), PhysNet, HDNNP (generations 1 to 4), QRNN
   * - Convolutional neural networks (``cnn``)
     - SE(3) steerable CNN, 3D CNN, spherical CNN
   * - Classical force fields (``ffnn``)
     - ReaxFF / ReaxFF-nn, OPLS-AA / L-OPLS, DREIDING / X6, AMBER (ff94), CHARMM22, AMOEBA, HIPPO, GFN-FF
   * - Semi-empirical quantum mechanics (``sqmnn``)
     - PM3, PM6, PM6-ORG, PM7, OM2, OM3, ODM2, ODM3, GFN0-xTB, GFN1-xTB, GFN2-xTB, DFTB1, DFTB2 (SCC-DFTB),
       DFTB3
   * - Transformer neural networks (``trfnn``)
     - ET (the TorchMD-Net equivariant transformer), Equiformer, EquiformerV2
   * - Hybrid neural networks (``hybnn``)
     - BAMBOO, SpookyNet, ByteFF, ByteFF-Pol, PM6-ML
   * - Kernel-based neural networks (``krnn``)
     - GDML, sGDML
   * - Add-ons for any model (``common``)
     - LES long-range electrostatics, D3 and D4 dispersion

Each model matches its reference code or paper to round-off (:ref:`fidelity`);
the MACE and AIMNet2 foundation models load through the hub. Every potential trains,
evaluates and runs under ASE deployment interface. MEGNet and CGCNN predict a property per
structure instead of an energy surface. SchNet, DimeNet, GemNet,
PaiNN, NewtonNet, Cormorant, TensorNet, QET, ET, Equiformer, EquiformerV2, SpookyNet, BAMBOO, NequIP, MACE,
Allegro, CACE, AIMNet2, UMA, ANI, PhysNet, HDNNP, QRNN and PM3 / PM6 / PM6-ORG / PM7 also
export to TorchScript for
LAMMPS. OPLS, AMBER, CHARMM, DREIDING, classical ReaxFF, AMOEBA and HIPPO
deploy as LAMMPS inputs. Any checkpoint can also serve as an MDI engine
(:ref:`deployment`).

xnn is developed by Mohammad Mostafanejad at `The Molecular Sciences Software
Institute (MolSSI) <https://molssi.org>`_. Visit the `GitHub repository
<https://github.com/molssi-ai/xnn>`_ for the latest updates.

.. toctree::
   :maxdepth: 5
   :titlesonly:
   :hidden:

   getting_started/index
   how_tos/index
   examples/index
   user_guide/index
   developer_guide/index
   background/index
   api/index
