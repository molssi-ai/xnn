"""Key-name translation registry: upstream GNN-code configs -> xnn names.

xnn keeps *one* canonical spelling for every option (the typed
:class:`~xnn.common.config.schema.ModelConfig` fields plus each model's
documented ``extra`` keys). Other codes spell the same knobs differently
(MACE-CLI ``r_max``/``num_radial_basis``/``E0s``, NequIP ``num_layers``, ...).
Rather than teaching every ``Model.from_config`` a pile of aliases, a per-model
translation table rewrites the foreign spellings to the canonical names once,
inside the :func:`~xnn.common.config.loaders.from_dict` funnel -- so keys
copied verbatim from an upstream MACE / NequIP / Allegro yaml just work, in
every frontend (YAML / argparse / Hydra).

Rules
-----
- Translation applies to the raw ``model:`` section only, selected by its
  ``name`` (models without a registered table pass through untouched).
- The xnn canonical spelling always wins when both spellings are present.
- Untranslated unknown keys are left as-is (they fold into
  ``ModelConfig.extra`` downstream).
- Only key *names* are rewritten; values pass through verbatim (each
  ``from_config`` coerces upstream value forms such as MACE's
  ``E0s: '{1: -13.6}'`` strings).

Add a table for a new model family (or extend an existing one) with
:func:`register_key_translation`.
"""
from __future__ import annotations

from typing import Any

# upstream spelling -> xnn canonical spelling, per model-registry name.
# Targets may be typed core fields (cutoff/n_features/n_interactions/n_rbf)
# or the model's documented `extra` keys.
# the Tinker key-file spellings of the AMOEBA / HIPPO periodic and cutoff options
_TINKER_KEYS = {
    "ewald-alpha": "ewald_alpha", "pewald-alpha": "pewald_alpha", "dewald-alpha": "dewald_alpha",
    "ewald-cutoff": "ewald_cutoff", "mpole-cutoff": "ewald_cutoff", "mpole_cutoff": "ewald_cutoff",
    "pme-grid": "pme_grid", "pme-order": "pme_order", "ppme-order": "ppme_order",
    "dpme-grid": "dpme_grid", "dpme-order": "dpme_order",
    "vdw-cutoff": "vdw_cutoff", "vdw-taper": "vdw_taper",
    "repuls-cutoff": "repulsion_cutoff", "repulsion-cutoff": "repulsion_cutoff",
    "chgtrn-cutoff": "chgtrn_cutoff", "ctrn-cutoff": "chgtrn_cutoff",
    "disp-cutoff": "dispersion_cutoff", "dispersion-cutoff": "dispersion_cutoff",
    "dewald-cutoff": "dispersion_cutoff", "polar-eps": "polar_eps", "polar-iter": "max_iter",
}

_KEY_TRANSLATIONS: dict[str, dict[str, str]] = {
    # original MACE: CLI/yaml spellings plus mace.modules.MACE constructor ones
    "mace": {
        "r_max": "cutoff",
        "num_channels": "n_features",
        "num_interactions": "n_interactions",
        "num_radial_basis": "n_rbf",
        "num_bessel": "n_rbf",
        "num_cutoff_basis": "num_polynomial_cutoff",
        "atomic_numbers": "species",
        "E0s": "atomic_energies",
        "atomic_inter_scale": "scale",
        "atomic_inter_shift": "shift",
        "interaction_cls": "interaction",
        "interaction_cls_first": "interaction_first",
        "foundation_model": "foundation",
        "foundation_head": "head",
    },
    # NequIP yaml spellings
    "nequip": {
        "r_max": "cutoff",
        "num_layers": "n_interactions",
        "num_features": "n_features",
        "num_basis": "n_rbf",
        "PolynomialCutoff_p": "num_polynomial_cutoff",
        "BesselBasis_trainable": "trainable_rbf",
        "conv_to_output_hidden_irreps_out": "conv_to_output_hidden",
        "chemical_symbols": "species",
        "per_species_rescale_shifts": "atomic_energies",
        "per_species_rescale_scales": "atomic_scales",
    },
    # CACE constructor spellings (BingqingCheng/cace `Cace(...)` kwargs),
    # plus the MACE/NequIP "l_max" spelling of CACE's max_l
    "cace": {
        "r_max": "cutoff",
        "zs": "species",
        "num_message_passing": "n_interactions",
        "type_message_passing": "message_types",
        "atomic_numbers": "species",
        "l_max": "max_l",
    },
    # schnetpack spellings (SchNet's reference code base) -- key names only;
    # the xnn SchNet itself is built from the papers, not from schnetpack
    "schnet": {
        "n_atom_basis": "n_features",
        "n_gaussians": "n_rbf",
        "n_radial_basis": "n_rbf",
        "atomref": "atomic_energies",
    },
    # the SpookyNet reference code's spellings; key names only
    "spookynet": {
        "num_features": "n_features",
        "num_modules": "n_interactions",
        "num_basis_functions": "n_rbf",
        "use_zbl_repulsion": "zbl_repulsion",
        "use_electrostatics": "electrostatics",
        "use_d4_dispersion": "d4_dispersion",
    },
    # the DimeNet reference code's config spellings (gasteigerjo/dimenet); key
    # names only, the xnn models are built from the papers
    "dimenet": {
        "emb_size": "n_features",
        "num_blocks": "n_interactions",
        "num_radial": "n_rbf",
        "num_spherical": "n_spherical",
        "num_bilinear": "n_bilinear",
        "num_before_skip": "n_before_skip",
        "num_after_skip": "n_after_skip",
        "num_dense_output": "n_output_layers",
    },
    "dimenet++": {
        "emb_size": "n_features",
        "num_blocks": "n_interactions",
        "num_radial": "n_rbf",
        "num_spherical": "n_spherical",
        "int_emb_size": "n_triplet_features",
        "basis_emb_size": "n_basis_features",
        "out_emb_size": "n_output_features",
        "num_before_skip": "n_before_skip",
        "num_after_skip": "n_after_skip",
        "num_dense_output": "n_output_layers",
    },
    # the GemNet reference code's spellings (TUM-DAML/gemnet_pytorch); key names
    # only (triplets_only and envelope_exponent are read by GemNet.from_config)
    "gemnet": {
        "emb_size_atom": "n_features",
        "emb_size_edge": "n_edge_features",
        "emb_size_trip": "n_triplet_features",
        "emb_size_quad": "n_quadruplet_features",
        "emb_size_rbf": "n_rbf_features",
        "emb_size_cbf": "n_cbf_features",
        "emb_size_sbf": "n_sbf_features",
        "emb_size_bil_trip": "n_bilinear_triplet",
        "emb_size_bil_quad": "n_bilinear_quadruplet",
        "num_blocks": "n_interactions",
        "num_radial": "n_rbf",
        "num_spherical": "n_spherical",
        "num_before_skip": "n_before_skip",
        "num_after_skip": "n_after_skip",
        "num_concat": "n_concat",
        "num_atom": "n_atom_residual",
        "scale_file": "scaling_factors",
    },
    # the PaiNN reference code's spellings (schnetpack); key names only
    "painn": {
        "n_atom_basis": "n_features",
        "n_gaussians": "n_rbf",
        "n_radial_basis": "n_rbf",
        "atomref": "atomic_energies",
    },
    # the NewtonNet reference code's spellings (current and paper-era); key names only
    "newtonnet": {
        "n_basis": "n_rbf",
        "resolution": "n_rbf",
        "cutoff_network": "cutoff_function",
    },
    # the Cormorant reference code's argument spellings; key names only
    "cormorant": {
        "num_cg_levels": "n_interactions",
        "num_channels": "n_features",
        "maxl": "l_max",
        "max_sh": "sh_l_max",
        "level_gain": "gain",
        "soft_cut_rad": "soft_cutoff",
        "soft_cut_width": "soft_width",
        "hard_cut_rad": "hard_cutoff",
        "cutoff_type": "cutoff_types",
        "input": "input_featurization",
        "top": "readout",
    },
    # the reference 3D steerable CNN (mariogeiger/se3cnn) block arguments;
    # the xnn models are built from the paper, these are key names only
    "se3cnn": {
        "size": "kernel_size",
        "features": "fields",
        "repr_out": "fields",
        "radial_window": "bandlimit",
    },
    "cnn3d": {
        "size": "kernel_size",
        "features": "channels",
    },
    # the reference spherical CNN (jonas-koehler/s2cnn) layer arguments
    "s2cnn": {
        "b_in": "bandwidth",
        "nfeature_out": "n_features",
    },
    # PhysNet train.py argument spellings (MMunibas/PhysNet)
    "physnet": {
        "num_features": "n_features",
        "num_basis": "n_rbf",
        "num_blocks": "n_interactions",
        "sr_cut": "cutoff",
        "lr_cut": "lr_cutoff",
        "use_electrostatic": "use_electrostatics",
        "use_dispersion": "use_dispersion",
        "grimme_s6": "s6",
        "grimme_s8": "s8",
        "grimme_a1": "a1",
        "grimme_a2": "a2",
        "Eshift": "energy_shift",
        "Escale": "energy_scale",
        "Qshift": "charge_shift",
        "Qscale": "charge_scale",
    },
    # ANI / torchani / NeuroChem spellings (torchani.AEVComputer kwargs and the
    # ANI-1 potential's config knobs).
    "ani": {
        "Rcr": "radial_cutoff",
        "Rca": "angular_cutoff",
        "atomic_numbers": "species",
        "self_energies": "atomic_energies",
        "sae": "atomic_energies",
        "network_dims": "hidden",
    },
    # RuNNer input.nn spellings of the HDNNP options
    "hdnnp": {
        "nnp_generation": "generation",
        "elements": "species",
        "atom_energy": "atomic_energies",
        "fixed_gausswidth": "gaussian_widths",
        "default_nodes": "hidden",
        "default_nodes_short": "hidden",
        "default_activation_nn": "activation",
        "default_activation_nn_short": "activation",
        "default_nodes_charge": "charge_hidden",
        "default_nodes_chi": "charge_hidden",
    },
    # TorchMD-Net (torchmd/torchmd-net) yaml and constructor spellings of the
    # equivariant transformer and TensorNet; key names only
    "et": {
        "embedding_dimension": "n_features",
        "hidden_channels": "n_features",
        "num_layers": "n_interactions",
        "num_rbf": "n_rbf",
        "cutoff_upper": "cutoff",
        "rbf_type": "radial_basis",
        "max_z": "n_elements",
    },
    # PM6-ML's correction (an ET); its checkpoints count atom types, not elements, in max_z
    "pm6_ml": {
        "embedding_dimension": "n_features",
        "hidden_channels": "n_features",
        "num_layers": "n_interactions",
        "num_rbf": "n_rbf",
        "cutoff_upper": "cutoff",
        "rbf_type": "radial_basis",
    },
    "tensornet": {
        "embedding_dimension": "n_features",
        "hidden_channels": "n_features",
        "num_layers": "n_interactions",
        "num_rbf": "n_rbf",
        "cutoff_upper": "cutoff",
        "rbf_type": "radial_basis",
        "max_z": "n_elements",
        "equivariance_invariance_group": "equivariance_group",
    },
    # MatGL QET constructor spellings; MatGL's Gaussian width is the exponent gamma
    "qet": {
        "units": "n_features",
        "nblocks": "n_interactions",
        "num_rbf": "n_rbf",
        "equivariance_invariance_group": "equivariance_group",
        "width": "gamma",
        "is_sigma_train": "trainable_widths",
    },
    # CGCNN (txie-93/cgcnn) argument spellings
    "cgcnn": {
        "atom_fea_len": "n_features",
        "n_conv": "n_interactions",
        "radius": "cutoff",
        "max_num_nbr": "max_neighbors",
        "dmin": "rbf_start",
    },
    # MatGL MEGNet constructor spellings; MatGL's gauss_width is the exponent gamma
    "megnet": {
        "dim_node_embedding": "n_features",
        "dim_edge_embedding": "n_rbf",
        "nblocks": "n_interactions",
        "dim_state_embedding": "state_dim",
        "ntypes_state": "n_state_types",
        "hidden_layer_sizes_input": "encoder_sizes",
        "hidden_layer_sizes_conv": "conv_sizes",
        "hidden_layer_sizes_output": "readout_sizes",
        "niters_set2set": "set2set_steps",
        "nlayers_set2set": "set2set_layers",
        "activation_type": "activation",
        "is_classification": "classification",
        "gauss_width": "gamma",
    },
    # Equiformer (atomicarchitects/equiformer) constructor spellings; key names only
    "equiformer": {
        "num_layers": "n_interactions",
        "max_radius": "cutoff",
        "number_of_basis": "n_rbf",
        "basis_type": "radial_basis",
        "fc_neurons": "radial_hidden",
    },
    # EquiformerV2 (fairchem equiformer_v2) yaml and constructor spellings
    "equiformer_v2": {
        "sphere_channels": "n_features",
        "num_layers": "n_interactions",
        "max_radius": "cutoff",
        "lmax_list": "l_max",
        "mmax_list": "m_max",
        "max_num_elements": "n_elements",
    },
    # UMA (fairchem escnmd backbones) yaml and constructor spellings; key names only
    "uma": {
        "sphere_channels": "n_features",
        "num_layers": "n_interactions",
        "num_distance_basis": "n_rbf",
        "lmax": "l_max",
        "mmax": "m_max",
        "dataset_list": "tasks",
        "ff_type": "feed_forward",
        "moe_dropout": "expert_dropout",
        "use_composition_embedding": "use_composition",
        "cs_emb_grad": "train_charge_spin_embedding",
        "dataset_emb_grad": "train_task_embedding",
        "max_num_elements": "n_elements",
    },
    # BAMBOO (bytedance/bamboo) nn_params / gnn_params spellings
    "bamboo": {
        "rcut": "cutoff",
        "dim": "n_features",
        "num_rbf": "n_rbf",
        "n_layers": "n_interactions",
    },
    # alternative ReaxFF spellings used by ReaxFF-nn training tools
    "reaxff": {
        "libfile": "ffield",
        "frc": "ffield",
        "forcefield": "ffield",
        "vdwcut": "cutoff",
        "hbshort": "hb_short",
        "hblong": "hb_long",
    },
    # OPLS spellings used by GROMACS / OpenMM-style inputs
    "opls": {
        "frc": "library",
        "forcefield": "library",
        "itp": "library",
        "prm": "library",
        "parameter_file": "library",
        "ffield": "library",
        "rvdw": "cutoff",
        "pair_cutoff": "cutoff",
        "fudgeLJ": "fudge_lj",
        "fudgeQQ": "fudge_qq",
    },
    # AMBER spellings used by LEaP / sander / OpenMM-style inputs
    "amber": {
        "frc": "library",
        "forcefield": "library",
        "parm": "library",
        "parameter_file": "library",
        "ffield": "library",
        "cut": "cutoff",
        "rvdw": "cutoff",
        "pair_cutoff": "cutoff",
        "scale_14_vdw": "fudge_lj",
        "scale_14_coulomb": "fudge_qq",
    },
    # CHARMM spellings used by the CHARMM program, NAMD and OpenMM-style inputs
    "charmm": {
        "frc": "library",
        "forcefield": "library",
        "prm": "library",
        "parameters": "library",
        "parameter_file": "library",
        "ffield": "library",
        "cutnb": "cutoff",
        "ctofnb": "cutoff",
        "rvdw": "cutoff",
        "pair_cutoff": "cutoff",
        "e14fac": "fudge_qq",
        "scale_14_coulomb": "fudge_qq",
        "1-4scaling": "fudge_qq",
        "ccelec": "coulomb_constant",
    },
    # AMOEBA / HIPPO spellings used by Tinker, OpenMM and LAMMPS-style inputs
    "amoeba": {
        "frc": "library",
        "forcefield": "library",
        "prm": "library",
        "parameters": "library",
        "parameter_file": "library",
        "ffield": "library",
        "xyz": "tinker_xyz",
        "pair_cutoff": "cutoff",
        **_TINKER_KEYS,
    },
    "hippo": {
        "frc": "library",
        "forcefield": "library",
        "prm": "library",
        "parameters": "library",
        "parameter_file": "library",
        "ffield": "library",
        "xyz": "tinker_xyz",
        "pair_cutoff": "cutoff",
        **_TINKER_KEYS,
    },
    # DREIDING spellings used by LAMMPS / Cerius2-style inputs
    "dreiding": {
        "forcefield": "ffield",
        "library": "ffield",
        "frc": "ffield",
        "r_max": "cutoff",
        "rcut": "cutoff",
        "pair_cutoff": "cutoff",
        "rvdw": "cutoff",
        "bond_form": "bond_style",
        "angle_form": "angle_style",
        "hbond_cut": "hbond_cutoff",
        "hbond_angle_cut": "hbond_angle",
        "orders": "bond_orders",
    },
    # AIMNet2 spellings (isayevlab/aimnetcentral model YAML and metadata)
    "aimnet2": {
        "nfeature": "n_features",
        "nshifts_s": "n_rbf",
        "rc_s": "cutoff",
        "rmin": "rbf_start",
        "eta_s": "gaussian_width",
        "ncomb_v": "n_vector_combinations",
        "num_charge_channels": "charge_channels",
        "implemented_species": "species",
        "atomic_numbers": "species",
        "atomic_shifts": "atomic_energies",
    },
    # Allegro yaml spellings
    "allegro": {
        "r_max": "cutoff",
        "num_layers": "n_interactions",
        "num_tensor_features": "n_features",
        "env_embed_multiplicity": "n_features",
        "num_bessels_per_basis": "n_rbf",
        "num_basis": "n_rbf",
        "PolynomialCutoff_p": "num_polynomial_cutoff",
        "two_body_latent_mlp_latent_dimensions": "two_body_latent",
        "latent_mlp_latent_dimensions": "latent",
        "env_embed_mlp_latent_dimensions": "env_embed",
        "edge_eng_mlp_latent_dimensions": "edge_eng",
        "chemical_symbols": "species",
        "per_species_rescale_shifts": "atomic_energies",
        "per_species_rescale_scales": "atomic_scales",
    },
}


def register_key_translation(name: str, table: dict[str, str]) -> None:
    """Register (or extend) the upstream -> xnn key table for one model family.

    Parameters
    ----------
    name : str
        Model-registry name the table applies to (e.g. ``"mace"``).
    table : dict[str, str]
        Mapping of upstream key spellings to xnn canonical spellings; merged
        into any existing table for ``name`` (new entries win).
    """
    _KEY_TRANSLATIONS.setdefault(name, {}).update(table)


def translate_model_keys(section: dict[str, Any]) -> dict[str, Any]:
    """Rewrite upstream key spellings in a raw ``model:`` section to xnn names.

    Looks up the translation table for ``section["name"]`` (defaulting to
    ``"mace"``, matching :class:`ModelConfig`) and returns a flat copy of the
    section with every foreign key renamed to its canonical spelling. An
    explicit ``extra:`` sub-dict is flattened first so its keys are translated
    too -- ``from_dict`` re-splits typed fields from ``extra`` afterwards.
    When both spellings of the same option are present, the canonical one wins.

    Parameters
    ----------
    section : dict[str, Any]
        The raw ``model:`` section as produced by any config frontend.

    Returns
    -------
    dict[str, Any]
        A new section dict with canonical key names only.
    """
    table = _KEY_TRANSLATIONS.get(str(section.get("name", "mace")))
    if not table:
        return dict(section)
    merged = {**(section.get("extra") or {}),
              **{k: v for k, v in section.items() if k != "extra"}}
    out = {k: v for k, v in merged.items() if k not in table}
    for k, v in merged.items():
        if k in table:
            out.setdefault(table[k], v)  # canonical spelling wins
    return out
