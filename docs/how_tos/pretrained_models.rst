.. _howto-pretrained-models:

*****************************
Load a Pre-trained Model
*****************************

The ``from_pretrained()`` function loads the model artifacts, including the
original foundation models pre-trained by their main developer teams (e.g., MACE
and AIMNet2), models trained with xnn, model artifacts from Zenodo and local
checkpoints. 

.. Note::

   - Package-specific model artifacts such as MatGL's TensorNet, QET and MEGNet
     models can be loaded with ``TensorNet.from_foundation()``,
     ``QET.from_foundation()`` and ``MEGNet.from_foundation()``. A local MatGL
     directory of any of these models can also be loaded with
     ``from_pretrained()``.
   - The pretrained CGCNN models load with ``CGCNN.from_foundation()``.

The :doc:`Pre-trained models tutorial </examples/nb/examples/common/models/pretrained_models_tutorial>`
provides a runnable tutorial for loading and using pre-trained models.

.. note::

   **xnn does not ship any pre-trained models or third-party weights.**
   Published models are downloaded from their developers' own release
   locations when you first ask for one, and they stay under their original
   licenses.

Inspect the model registry
==========================
All registered models can be listed and inspected with the
:func:`~xnn.common.models.list_models`. Each model has a model card with its
source, license, citation, cutoff, elements, heads and other information. 

.. code-block:: python

   from xnn.common.models import list_models, model_card

   # List all registered and cached models
   list_models()

   # ['aimnet2-b973c-2025-d3-0', ..., 'mace-off23-large', 'mace-off23-medium', 'mace-off23-small']
   list_models(tag="organic")

   # Source, license, citation, cutoff, elements, heads
   model_card("mace-off23-small")

The ``xnn models`` command does the same from a shell:

.. code-block:: bash

   # Models that load without a download
   xnn models list --cached

   # The model card
   xnn models info mace-mh-0

Load a model
============
The ``from_pretrained`` function returns a model object wrapped in the
:class:`~xnn.common.models.outputs.ForceStressOutput` class. This object is
already in the ``eval()`` mode and in the model checkpoint's ``dtype``.

.. code-block:: python

   from xnn.common.models import from_pretrained

   model = from_pretrained("mace-off23-small")                   # Registered name
   model = from_pretrained("mace-mh-0", head="omat_pbe")         # One head of a multi-head model
   model = from_pretrained("aimnet2")                            # AIMNet2 with its D3 term
   model = from_pretrained("pm6-ml")                             # PM6 + D3 + the published correction
   model = from_pretrained("doi:10.5281/zenodo.18957344",        # Zenodo DOI
                           filename="mace_csfapbbri_al_5_1_stagetwo.model")
   model = from_pretrained("runs/exp/best.pt")                   # Trainer checkpoint
   model = from_pretrained("path/to/model_dir")                  # Portable model directory


A checkpoint rebuilds the model it was trained, even when a later xnn version
changes that model's default configurations. The embedded config object records
every option of the model, including the defaults that were in effect when the
model was trained.

Here are some additional options for customizing the load behavior:

.. code-block:: python

   from_pretrained(name, wrap=False)              # The bare potential
   from_pretrained(name, dtype=torch.float64)     # Cast the weights
   from_pretrained(name, device="cuda")           # Move it
   from_pretrained(name, compute_stress=True)     # Add the stress head
   from_pretrained(name, dispersion="d4")         # Add D3 / D4 to a plain model
   from_pretrained(name, use_fast=True)           # Fast paths wherever available (default "auto")

The :func:`~xnn.common.models.hub.load_pretrained` function behaves similar to
``from_pretrained()`` but returns a
:class:`~xnn.common.models.hub.loader.PretrainedModel` which also provides its
config, model card and other information. For ASE, you can wrap the model in an
:class:`~xnn.common.deploy.XNNCalculator` using:

.. code-block:: python

   from xnn.common.deploy import XNNCalculator

   atoms.calc = XNNCalculator.from_pretrained("mace-mp-0-medium")

.. _howto-pretrained-uma:

Convert a UMA checkpoint
========================
The published UMA weights are under the FAIR Chemistry License, which you accept
before you download them. xnn neither ships nor downloads them. It converts a
checkpoint that you obtained from the `authors' release page
<https://huggingface.co/facebook/UMA>`_:

.. code-block:: python

   from xnn.common.models import from_pretrained, save_pretrained

   # Load the original file, and choose the task
   model = from_pretrained("uma-s-1p1.pt", model_options={"task": "omol"})

   # Or convert it once, and load the converted copy from then on
   save_pretrained("uma-s-1p1.pt", "uma-s-1p1")
   model = from_pretrained("uma-s-1p1", model_options={"task": "omol"})

- fairchem does not need to be installed.
- xnn shows the license terms when the model loads. The model card of the
  converted copy records the license, the release and the citation.
- The license also covers converted and fine-tuned copies. Share them only under
  the same license, with a copy of it.
- Prefer UMA 1.1 or UMA-S-1.2.1. In UMA 1.0 and UMA-S-1.2 the energy per atom
  depends slightly on the number of atoms.

The cache
=========
Each model is cached once into a portable directory with ``card.json``,
``config.yaml`` and ``model.pt`` (but with no pickled objects and no absolute
paths). An external format such as a ``mace-torch`` file is automatically
converted to an xnn-native format on the first load and subsequent loads can be
carried out offline.

.. code-block:: python

   from_pretrained("mace-off23-small", cache_dir="/scratch/me/xnn-models")

Without ``cache_dir`` function argument, the ``XNN_MODELS`` environment variable
sets the caching directory. The next priority can be set by
``$XNN_CACHE/models``, and then ``models/`` in a source checkout
(``~/.cache/xnn/models`` for an installed package).

.. Note::

   - Setting the ``XNN_OFFLINE=1`` or ``local_files_only=True`` variables forbid
     xnn to access the network. 
   - Setting ``force_download=True`` forces xnn to fetch the model over the
     network again.

Cached directories are designed to be portable and self-sufficient. You can copy
them to another machine and they can be loaded there by using the folder name,
in offline mode.

Share your own models
=====================
You can save a model using ``save_pretrained()`` and then upload the resulting
directory (or the compressed version of it) to Zenodo from either the Python API

.. code-block:: python

   trainer.save_pretrained("my-model", description="...", license="MIT")

or the command line:

.. code-block:: bash

   xnn models pack runs/exp/best.pt my-model --description "..." --license MIT --archive

Once the portable directory becomes accessible on Zenodo, the
``from_pretrained("doi:10.5281/zenodo.<id>")`` function call then works for
everyone with a network access. You can give the model a short name to register
it in your model registry for easier access:

.. code-block:: python

   from xnn.common.models import register_pretrained

   register_pretrained(name="lab-water", doi="10.5281/zenodo.<id>", license="CC-BY-4.0")

This short name will work like a shortcut for accessing the model. Registered
names work everywhere a checkpoint could otherwise be normally used. For
example, in command line ``xnn export --ckpt``, and ``xnn mdi --ckpt``, as a
``checkpoint`` in a benchmarking config file entry, and as a
``model.pretrained`` entry in a fine-tuning configuration file.
