"""UMA checkpoints of fairchem, read by the model hub's ``"fairchem"`` format.

xnn neither ships nor downloads the published UMA weights. They are distributed by
their authors under the FAIR Chemistry License, which every user accepts before
downloading them. A checkpoint obtained that way loads by its path::

    from xnn.common.models import from_pretrained, save_pretrained

    model = from_pretrained("uma-s-1p1.pt", model_options={"task": "omol"})
    save_pretrained("uma-s-1p1.pt", "uma-s-1p1")     # the converted model, with its card

A checkpoint holds the architecture, the weights, their moving average (the ones used
here) and, for every task, the scale and the reference energies. The file is read
without fairchem and without running any code it may contain.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Optional

import torch

from xnn.common.config import ModelConfig
from xnn.common.models.hub import ModelCard, ModelFormat, register_format
from xnn.common.models.hub.formats import holds_class

from .uma import UMA

LICENSE = "FAIR-Chemistry-License-v1"
LICENSE_URL = "https://huggingface.co/facebook/UMA/blob/main/LICENSE"
CITATION = "B. M. Wood et al., UMA: A Family of Universal Models for Atoms, arXiv:2506.23971 (2025)"

#: The class a checkpoint is an instance of, as ``module.name``.
CHECKPOINT_CLASS = "fairchem.core.units.mlip_unit.api.inference.MLIPInferenceCheckpoint"


class _Stored:
    """Stands in for a class a checkpoint refers to: its attributes, no behavior."""

    def __new__(cls, *args):
        return super().__new__(cls)

    def __init__(self, *args) -> None:
        pass


def _stand_in(path: str) -> type:
    module, name = path.rsplit(".", 1)
    return type(name, (_Stored,), {"__module__": module, "__qualname__": name})


_Checkpoint = _stand_in(CHECKPOINT_CLASS)
#: The containers and values of the settings, with the attribute that holds their content.
_SETTINGS = {_stand_in(f"omegaconf.{name}"): content for name, content in (
    ("dictconfig.DictConfig", "_content"), ("listconfig.ListConfig", "_content"), ("nodes.AnyNode", "_val"),
    ("nodes.StringNode", "_val"), ("nodes.IntegerNode", "_val"), ("nodes.FloatNode", "_val"),
    ("nodes.BooleanNode", "_val"))}
#: What the settings record about their types, which is not used.
_TYPES = [_stand_in(name) for name in (
    "omegaconf.base.ContainerMetadata", "omegaconf.base.Metadata", "typing.Any", "collections.defaultdict",
    "builtins.dict", "builtins.list", "builtins.int", "builtins.float", "builtins.str", "builtins.bool")]


def _plain(value: Any) -> Any:
    """Settings as plain dicts, lists and values."""
    if type(value) in _SETTINGS:
        return _plain(getattr(value, _SETTINGS[type(value)], None))
    if isinstance(value, dict):
        return {_plain(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return value

#: Options of the architecture: name in the checkpoint -> name and values in xnn.
_OPTIONS = {
    "sphere_channels": "n_features", "num_layers": "n_interactions", "cutoff": "cutoff",
    "num_distance_basis": "n_rbf", "lmax": "l_max", "mmax": "m_max", "hidden_channels": "hidden_channels",
    "edge_channels": "edge_channels", "num_experts": "num_experts", "moe_dropout": "expert_dropout",
    "composition_dropout": "composition_dropout", "use_composition_embedding": "use_composition",
    "max_num_elements": "n_elements", "norm_type": "norm_type", "act_type": "activation",
    "ff_type": "feed_forward", "grid_resolution": "grid_resolution",
}
_CORE = ("n_features", "n_interactions", "cutoff", "n_rbf")
#: What an option means when the checkpoint does not record it.
_UNSET = {"cutoff": 5.0, "num_distance_basis": 512, "lmax": 2, "mmax": 2, "num_layers": 2, "sphere_channels": 128,
          "hidden_channels": 128, "edge_channels": 128, "moe_dropout": 0.0, "composition_dropout": 0.0,
          "use_composition_embedding": False, "max_num_elements": 100, "norm_type": "rms_norm_sh",
          "act_type": "gate", "ff_type": "grid", "num_experts": 8}
#: Settings xnn has no counterpart for: the only values it converts.
_FIXED = {"distance_function": ("gaussian",), "moe_expert_coefficient_norm": ("softmax",), "moe_type": ("so2",),
          "layers_moe": (None,), "moe_single": (False,), "use_dataset_embedding": (True,)}
_EMBEDDINGS = {"rand_emb": "table", "pos_emb": "fourier"}

#: Prefixes of the backbone's parameters, in xnn's names.
_RENAMED = (("charge_embedding.rand_emb.", "charge_embedding."), ("spin_embedding.rand_emb.", "spin_embedding."),
            ("charge_embedding.W", "charge_embedding.weight"), ("spin_embedding.W", "spin_embedding.weight"),
            ("mix_csd.", "mix_system."), ("source_embedding.", "edges.source_embedding."),
            ("target_embedding.", "edges.target_embedding."), ("edge_degree_embedding.", "degree_embedding."),
            ("routing_mlp.", "routing.mlp."), ("composition_embedding.", "routing.composition_embedding."))
#: Fixed tables of the rotations, the distance basis and the sphere grid, which xnn builds itself.
_TABLES = re.compile(r"backbone\.(Jd_\d+|wigner_data\..*|distance_expansion\..*|SO3_grid\..*|mappingReduced\..*)")


def _require(condition: bool, what: str) -> None:
    if not condition:
        raise NotImplementedError(f"this UMA checkpoint cannot be converted: {what}")


def read_checkpoint(path) -> Any:
    """Read a checkpoint file: plain containers and tensors only, no code of the file runs.

    Parameters
    ----------
    path : str or pathlib.Path
        The ``.pt`` file.

    Returns
    -------
    object
        With the attributes ``model_config``, ``model_state_dict``, ``ema_state_dict`` and ``tasks_config``.
    """
    with torch.serialization.safe_globals([_Checkpoint, *_SETTINGS, *_TYPES]):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, _Checkpoint):
        raise ValueError(f"{path} is not a fairchem inference checkpoint")
    checkpoint.model_config = _plain(checkpoint.model_config)
    checkpoint.tasks_config = _plain(checkpoint.tasks_config)
    return checkpoint


def _release(config: dict) -> str:
    """The release a checkpoint belongs to, such as ``"UMA-S-1.2.1"``."""
    backbone = config.get("backbone") or {}
    _require(str(backbone.get("model", "")).endswith(("escn_moe.eSCNMDMoeBackbone", "escnmd_moe_backbone"))
             and int(backbone.get("num_experts", _UNSET["num_experts"])) > 0, "it is not a UMA model with experts")
    release = str(config.get("model_id") or "").strip()
    if not release:  # the first releases give a version number, or nothing at all
        release = f"UMA-{float(backbone.get('model_version') or 1.0):.1f}"
        _require(release in ("UMA-1.0", "UMA-1.1"), f"the version {release} is unknown")
    return release


#: Releases that count one empty atom in the average of the composition.
_EXTRA_ATOM = ("UMA-1.0", "UMA-S-1.2")


def _balanced(channels, start: int, what: str) -> int:
    channels = list(channels or [])
    _require(channels == list(range(start, start + len(channels))), f"the {what} channels {channels}")
    return len(channels)


def _options(backbone: dict, tasks: list[str]) -> tuple[dict, dict]:
    """The core fields and the other options of the xnn model."""
    for name, allowed in _FIXED.items():
        _require(backbone.get(name, allowed[0]) in allowed, f"{name} = {backbone.get(name)!r}")
    embedding = backbone.get("chg_spin_emb_type", "pos_emb")
    _require(embedding in _EMBEDDINGS, f"chg_spin_emb_type = {embedding!r}")
    options = {new: backbone.get(old, _UNSET.get(old)) for old, new in _OPTIONS.items()}
    core = {k: options.pop(k) for k in _CORE}
    core["cutoff"] = float(core["cutoff"])
    options.update(tasks=tasks, direct_forces=bool(backbone.get("direct_forces", True)),
                   charge_spin_embedding=_EMBEDDINGS[embedding],
                   train_charge_spin_embedding=bool(backbone.get("cs_emb_grad", False)),
                   train_task_embedding=bool(backbone.get("dataset_emb_grad", False)))
    charge = _balanced(backbone.get("charge_balanced_channels"), 0, "charge")
    options.update(charge_channels=charge,
                   spin_channels=_balanced(backbone.get("spin_balanced_channels"), charge, "spin"))
    return core, {k: v for k, v in options.items() if v is not None}


def _number(value) -> float:
    return float(value.get("_args_", [None])[0] if isinstance(value, dict) else value)


def _energies(records, tasks: list[str]) -> tuple[float, dict[str, list[float]]]:
    """The common energy scale and the reference energies per task, indexed by atomic number."""
    scales, references = {}, {}
    for record in records:
        if record.get("property") not in ("energy", "forces", "stress"):
            continue
        normalizer = record.get("normalizer") or {}
        _require(_number(normalizer.get("mean", 0.0)) == 0.0, f"the mean of {record.get('name')} is not zero")
        scales[str(record.get("name"))] = _number(normalizer.get("rmsd", 1.0))
        if record["property"] == "energy":
            table = (record.get("element_references") or {}).get("element_references")
            table = table["_args_"][0] if isinstance(table, dict) else table
            for name in record["datasets"]:
                references[name] = [] if table is None else [float(v) for v in table]
    missing = [t for t in tasks if t not in references]
    _require(not missing, f"no energy record for the tasks {missing}")
    _require(len(set(scales.values())) == 1, f"the outputs have different scales {scales}")
    return next(iter(scales.values())), references


def _weights(checkpoint) -> dict[str, torch.Tensor]:
    """The averaged weights, without the prefix of the averaging wrapper."""
    source = checkpoint.ema_state_dict or checkpoint.model_state_dict
    out = {}
    for name, value in source.items():
        while name.startswith("module."):
            name = name[len("module."):]
        if name != "n_averaged":
            out[name] = value
    return out


def _task_rows(config: dict, source: dict[str, torch.Tensor], tasks: list[str]) -> Optional[list[int]]:
    """The entry of every task among the energy head's weights, or ``None`` when the tasks share one set.

    The entries follow the sorted names of the heads, which several tasks may share.
    """
    if not any(re.fullmatch(r"output_heads\..*energy_block\.\d+\.weights", name) for name in source):
        return None
    for head in (config.get("heads") or {}).values():
        names = head.get("dataset_mapping") or {name: name for name in head.get("dataset_names") or []}
        if set(tasks) <= set(names):
            order = sorted(set(names.values()))
            return [order.index(names[task]) for task in tasks]
    raise NotImplementedError("this UMA checkpoint cannot be converted: its energy head does not name every task")


def convert_checkpoint(checkpoint) -> tuple[UMA, ModelConfig]:
    """Build the xnn model of a checkpoint.

    Parameters
    ----------
    checkpoint : object
        What :func:`read_checkpoint` returns.

    Returns
    -------
    tuple
        The model and the config that rebuilds it. The weights keep their dtype; the
        reference energies and the constants are in float64, exact for a model that is
        loaded in float64. :func:`~xnn.common.models.hub.build_potential` casts them.

    Raises
    ------
    NotImplementedError
        If the checkpoint uses something xnn's UMA does not have.
    """
    release = _release(checkpoint.model_config)
    backbone = checkpoint.model_config["backbone"]
    mapping = backbone.get("dataset_mapping") or {name: name for name in backbone.get("dataset_list") or []}
    _require(bool(mapping), "it names no tasks")
    tasks = [str(t) for t in mapping]
    core, extra = _options(backbone, tasks)
    if release in _EXTRA_ATOM:
        extra["composition_extra_atoms"] = 1
    scale, references = _energies(checkpoint.tasks_config, tasks)
    source = _weights(checkpoint)
    heads = _task_rows(checkpoint.model_config, source, tasks)
    if heads is not None:
        extra["task_heads"] = True
    config = ModelConfig(name="uma", **core, extra={**extra, "energy_scale": scale})

    dtype = source["backbone.sphere_embedding.weight"].dtype
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        model = UMA.from_config(config).eval()
    finally:
        torch.set_default_dtype(previous)
    for name, parameter in model.named_parameters():
        if name != "atom_ref.weight":
            parameter.data = parameter.data.to(dtype)
    model._network_like = model._network_like.to(dtype)
    target = dict(model.named_parameters())
    outputs = {name.split(".")[1] for name in source if name.startswith("output_heads.")}
    # one head for the energy and, in a model that predicts forces directly, one for the forces
    _require(len(outputs) == 1 + model.direct_forces, f"it has {len(outputs)} output heads")
    head = re.compile(r"output_heads\.[^.]+\.(?:head\.)?(energy_block|linear)\.")
    copied, used = {"atom_ref.weight"}, set()

    def copy(name: str, key: str, value: torch.Tensor, row: Optional[int] = None) -> None:
        _require(name in target, f"the parameter {key}")
        place = target[name].data if row is None else target[name].data[row:row + 1]
        _require(place.shape == value.shape, f"{key} has the shape {tuple(value.shape)}, not {tuple(place.shape)}")
        place.copy_(value)
        copied.add(name)
        used.add(key)

    for row, task in enumerate(tasks):
        key = f"backbone.dataset_embedding.dataset_emb_dict.{mapping[task]}.weight"
        _require(key in source, f"no embedding of the task {task}")
        copy("task_embedding.weight", key, source[key], row)
        values = references[task][:model.n_elements]
        model.set_atomic_energies(range(len(values)), values, task)
    for key, value in source.items():
        if key in used or _TABLES.fullmatch(key):
            continue
        if head.match(key):
            block = "energy_block." if head.match(key).group(1) == "energy_block" else "force_block."
            name = block + head.sub("", key)
            if name.startswith("energy_block.") and name.endswith(".weights"):
                name, value = name[:-1], value[heads]
        else:
            name = key[len("backbone."):] if key.startswith("backbone.") else key
            for old, new in _RENAMED:
                if name.startswith(old):
                    name = new + name[len(old):]
                    break
            if name.endswith(".fc.weights") or name.endswith(".fc_m0.weights"):
                name = name[:-1]
        copy(name, key, value)
    missing = sorted(set(target) - copied)
    _require(not missing, f"it lacks the parameters {missing}")
    return model, config


def checkpoint_card(checkpoint, name: str) -> ModelCard:
    """The model card of a converted checkpoint.

    Parameters
    ----------
    checkpoint : object
        What :func:`read_checkpoint` returns.
    name : str
        Name of the model, usually the file name without its suffix.

    Returns
    -------
    ModelCard
        With the release, the tasks, the citation and the terms of the weights.
    """
    release = _release(checkpoint.model_config)
    backbone = checkpoint.model_config["backbone"]
    tasks = list(backbone.get("dataset_mapping") or backbone.get("dataset_list") or [])
    size = ("" if release not in _EXTRA_ATOM else
            f" The experts of {release} depend weakly on the number of atoms, so its energies are not exactly "
            f"extensive; later releases correct this.")
    return ModelCard(
        name=name, architecture="uma", license=LICENSE, citation=CITATION,
        tags=["foundation", "materials", "molecules"],
        description=f"{release}: molecules, materials and catalysts, tasks {', '.join(tasks)}",
        notes=f"Converted from a fairchem checkpoint of {release}. The weights and models derived from them, "
              f"converted and fine-tuned ones included, stay under the FAIR Chemistry License ({LICENSE_URL}), "
              f"with its acceptable use policy. Share them only under that license and with a copy of it." + size)


def _convert_file(path: Path, head: Optional[str]):
    """The model hub's converter: file -> (model, config, card)."""
    if head is not None:
        raise ValueError(f"UMA has tasks, not heads; choose one with model_options={{'task': {head!r}}}")
    checkpoint = read_checkpoint(path)
    model, config = convert_checkpoint(checkpoint)
    return model, config, checkpoint_card(checkpoint, Path(path).stem)


register_format(ModelFormat(name="fairchem", suffixes=(), convert=_convert_file,
                            detect=lambda path: holds_class(path, CHECKPOINT_CLASS)))

__all__ = ["CHECKPOINT_CLASS", "LICENSE", "LICENSE_URL", "read_checkpoint", "convert_checkpoint", "checkpoint_card"]
