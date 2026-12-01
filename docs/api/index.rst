.. _api:

*************
API Reference
*************

Generated from the docstrings in ``src/xnn``. Start from the subpackage
matching what you need:

- :mod:`xnn.common`: data pipeline and hub, featurizer base, configuration,
  model registry, hub and add-ons (LES, D3, D4), fine-tuning, training,
  benchmarking, deployment, CLI
- :mod:`xnn.gnn`: SchNet, DimeNet, DimeNet++, GemNet, PaiNN, NewtonNet, Cormorant, TensorNet, QET, MEGNet, CGCNN, NequIP, MACE,
  Allegro, CACE, AIMNet2, their featurizers and fast paths (NequIP, MACE and Allegro need
  ``e3nn``)
- :mod:`xnn.cnn`: the SE(3) steerable CNN and the conventional 3D CNN over
  voxelized environments, the spherical CNN over spherical signals, their
  featurizers and fast paths
- :mod:`xnn.dnn`: HDNNP (generations 1 to 4), ANI, PhysNet, QRNN, the
  symmetry-function / AEV featurizers and the RuNNer model files
- :mod:`xnn.ffnn`: ReaxFF, OPLS, DREIDING, AMBER, CHARMM, AMOEBA, HIPPO, GFN-FF and the ``.frc`` force-field reader
- :mod:`xnn.trfnn`: ET (the TorchMD-Net equivariant transformer), Equiformer, EquiformerV2 and the
  edge attention primitive
- :mod:`xnn.hybnn`: BAMBOO, SpookyNet, ByteFF, ByteFF-Pol
- :mod:`xnn.krnn`: GDML and sGDML, their fit, symmetry search and model files

.. autosummary::
   :toctree: generated
   :recursive:

   xnn.common
   xnn.gnn
   xnn.cnn
   xnn.dnn
   xnn.ffnn
   xnn.trfnn
   xnn.hybnn
   xnn.krnn
