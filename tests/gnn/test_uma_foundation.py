"""UMA checkpoints of fairchem: conversion, model card, license notice and the energies of fairchem itself."""
import contextlib
import copy
import importlib.util
import logging
import re
import sys
import types

import numpy as np
import pytest
import torch

pytest.importorskip("e3nn")

from uma_fidelity import small_uma  # noqa: E402
from xnn.common.data import collate, structure_to_graph  # noqa: E402
from xnn.common.models import ForceStressOutput, from_pretrained, save_pretrained  # noqa: E402
from xnn.common.models.hub import card as hub_card  # noqa: E402
from xnn.common.models.hub import load_pretrained, register_pretrained, registry  # noqa: E402
from xnn.common.models.hub.formats import detect_format, holds_class  # noqa: E402
from xnn.gnn.models import uma_foundation as uf  # noqa: E402

TASKS = ["oc20", "omol", "omat"]
OPTIONS = dict(moe_dropout=0.05, moe_layer_type="pytorch", num_experts=4, use_composition_embedding=True,
               max_num_elements=100, sphere_channels=16, lmax=2, mmax=2, otf_graph=True, max_neighbors=300, cutoff=6,
               edge_channels=10, distance_function="gaussian", num_distance_basis=12, regress_forces=True,
               regress_stress=True, direct_forces=False, num_layers=2, hidden_channels=12, norm_type="rms_norm_sh",
               act_type="gate", ff_type="spectral", chg_spin_emb_type="rand_emb", cs_emb_grad=True,
               dataset_list=TASKS, model_version=1.1)
WATER = {"pos": [[0.0, 0.1, 0.0], [0.9, 0.3, 0.1], [-0.4, 0.9, 0.2]], "atomic_numbers": [8, 1, 1]}
CRYSTAL = {**WATER, "cell": [[5.0, 0.0, 0.0], [0.4, 5.5, 0.0], [0.0, 0.3, 6.0]], "pbc": [True, True, True]}


def _graph_of(structures, charge, spin, task):
    graph = collate([structure_to_graph(s, 6.0) for s in structures])
    graph.total_charge, graph.spin_multiplicity = torch.tensor(charge), torch.tensor(spin)
    graph.head = torch.tensor(task)
    return graph


def _references():
    values = np.random.default_rng(5).uniform(-3000, 0, (len(TASKS), 100))
    return {task: row.tolist() for task, row in zip(TASKS, values, strict=True)}


def _records(references):
    modules = "fairchem.core.modules.normalization."
    records = []
    for task, values in references.items():
        for prop, level, dim in (("energy", "system", [1]), ("forces", "atom", [3]), ("stress", "system", [1, 9])):
            record = dict(_target_="fairchem.core.units.mlip_unit.mlip_unit.Task", name=f"{task}_{prop}", level=level,
                          property=prop, out_spec=dict(dim=dim, dtype="float32"), datasets=[task], metrics=["mae"],
                          normalizer=dict(_target_=modules + "normalizer.Normalizer", mean=0.0, rmsd=1.423))
            if prop == "energy":
                record["element_references"] = dict(
                    _target_=modules + "element_references.ElementReferences",
                    element_references=dict(_target_="torch.DoubleTensor", _args_=[values]))
            records.append(record)
    return records


def _model_config(**backbone):
    return dict(_target_="fairchem.core.models.base.HydraModel", pass_through_head_outputs=True,
                backbone={"model": "fairchem.core.models.uma.escn_moe.eSCNMDMoeBackbone", **OPTIONS, **backbone},
                heads={"energyandforcehead": dict(
                    module="fairchem.core.models.uma.escn_moe.DatasetSpecificSingleHeadWrapper",
                    head_cls="fairchem.core.models.uma.escn_md.MLP_EFS_Head", head_kwargs=dict(wrap_property=False),
                    dataset_names=TASKS)})


def _task_heads_config(mapping, **backbone):
    """A model whose energy head has weights of its own for every task."""
    config = {**_model_config(dataset_list=None, dataset_mapping={t: t for t in TASKS}, **backbone),
              "model_id": "UMA-S-1.2.1", "supports_single_atoms": True}
    config["heads"] = {"energyandforcehead": dict(
        module="fairchem.core.models.uma.escn_moe.DatasetSpecificMoEWrapper", dataset_mapping=mapping,
        head_cls="fairchem.core.models.uma.escn_md.MLP_EFS_Head", head_kwargs=dict(wrap_property=False))}
    return config


def _direct_config(**backbone):
    """A model that predicts the forces with a head of their own."""
    config = _model_config(direct_forces=True, regress_stress=False, **backbone)
    config["heads"] = {name: dict(
        module="fairchem.core.models.uma.escn_moe.DatasetSpecificSingleHeadWrapper", dataset_names=TASKS,
        head_cls=f"fairchem.core.models.uma.escn_md.{cls}", head_kwargs={}, wrap_property=True)
        for name, cls in (("energyhead", "MLP_Energy_Head"), ("forcehead", "Linear_Force_Head"))}
    return config


def _stored_weights(model):
    """The weights of an xnn model under the names of a checkpoint."""
    names = (("edges.source_embedding", "source_embedding"), ("edges.target_embedding", "target_embedding"),
             ("degree_embedding.", "edge_degree_embedding."), ("routing.mlp.", "routing_mlp."),
             ("routing.composition_embedding", "composition_embedding"), ("mix_system.", "mix_csd."),
             ("charge_embedding.weight", "charge_embedding.rand_emb.weight"),
             ("spin_embedding.weight", "spin_embedding.rand_emb.weight"))
    out = {"n_averaged": torch.tensor(1), "module.backbone.Jd_0": torch.ones(1, 1, dtype=torch.float64)}
    for name, value in model.named_parameters():
        value = value.detach().clone()
        if name == "atom_ref.weight":
            continue
        if name == "task_embedding.weight":
            for row, task in enumerate(model.tasks):
                out[f"module.backbone.dataset_embedding.dataset_emb_dict.{task}.weight"] = value[row:row + 1]
            continue
        if name.startswith("energy_block."):
            plural = "s" if value.dim() == 3 else ""
            out[f"module.output_heads.energyandforcehead.head.{name}{plural}"] = value
            continue
        if name.startswith("force_block."):
            out[f"module.output_heads.forcehead.head.{name.replace('force_block', 'linear')}"] = value
            continue
        for old, new in names:
            if name.startswith(old):
                name = name.replace(old, new, 1)
                break
        if re.search(r"so2_conv_\d\..*(fc|fc_m0)\.weight$", name):
            name += "s"
        out[f"module.backbone.{name}"] = value
    return out


@contextlib.contextmanager
def _checkpoint_module(monkeypatch):
    """The module and class of a checkpoint, for writing one without fairchem."""
    name, cls = uf.CHECKPOINT_CLASS.rsplit(".", 1)
    with monkeypatch.context() as patch:
        parts = name.split(".")
        for k in range(1, len(parts) + 1):
            patch.setitem(sys.modules, ".".join(parts[:k]), types.ModuleType(".".join(parts[:k])))
        stored = type(cls, (), {"__module__": name})
        setattr(sys.modules[name], cls, stored)
        yield stored


@pytest.fixture
def written(tmp_path, monkeypatch):
    """A checkpoint of a small model, the model, and a function that writes variants of it."""
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float32)
    options = dict(cutoff=6.0, tasks=TASKS)
    model = small_uma(options)
    references = _references()

    def write(name="uma-test.pt", config=None, records=None, weights=None):
        path = tmp_path / name
        with _checkpoint_module(monkeypatch) as cls:
            checkpoint = cls()
            checkpoint.model_config = config or _model_config()
            checkpoint.ema_state_dict = weights or _stored_weights(model)
            checkpoint.model_state_dict = {k: 2 * v for k, v in checkpoint.ema_state_dict.items()}
            checkpoint.tasks_config = _records(references) if records is None else records
            torch.save(checkpoint, path)
        return path

    yield write, model, references
    torch.set_default_dtype(old)


def test_conversion(written):
    """The converted model has the averaged weights, the energy scale and the references of every task."""
    write, model, references = written
    path = write()
    assert detect_format(path) == "fairchem"
    converted = from_pretrained(path, compute_stress=True)
    assert next(converted.parameters()).dtype == torch.float32
    model.double().energy_scale.fill_(1.423)
    for task, values in references.items():
        model.set_atomic_energies(range(100), values, task)
    model.float()
    for task in range(len(TASKS)):
        a, b = (ForceStressOutput(m, compute_stress=True).eval()(_graph_of([CRYSTAL], [1], [2], [task]))
                for m in (model, converted.model))
        for key in ("energy", "forces", "stress"):
            assert (a[key] - b[key]).abs().max() < 1e-5 * a[key].abs().max(), key
    assert from_pretrained(path, model_options={"task": "omat"}, wrap=False).task == "omat"
    double = from_pretrained(path, dtype="float64", wrap=False)
    assert double.atom_ref.weight[108, 0].item() == references["omol"][8] and double.energy_scale.item() == 1.423


@pytest.mark.parametrize("config,release", [
    (_model_config(model_version=None), "UMA-1.0"), (_model_config(model_version=1.0), "UMA-1.0"),
    ({**_model_config(), "model_id": "UMA-S-1.2"}, "UMA-S-1.2")])
def test_releases_that_depend_on_the_size(written, config, release):
    """UMA 1.0 and UMA-S-1.2 count an empty atom in the composition, and their card says what follows."""
    loaded = load_pretrained(written[0](config=config))
    assert release in loaded.card.description and "not exactly extensive" in loaded.card.notes
    model = loaded.model.model if hasattr(loaded.model, "model") else loaded.model
    assert model.routing.extra_atoms == 1
    assert "extensive" not in load_pretrained(written[0]("later.pt")).card.notes


def test_card_and_license(written, tmp_path, caplog):
    """The converted model states its license when it loads, and its saved copy keeps the card and the notice."""
    write = written[0]
    path = write("uma-s-test.pt", config={**_model_config(), "model_id": "UMA-S-1.2.1"})
    hub_card._noticed.discard("uma-s-test")
    with caplog.at_level(logging.WARNING):
        card = load_pretrained(path).card
        assert caplog.text.count("FAIR Chemistry License") == 1
    assert (card.name, card.architecture, card.license) == ("uma-s-test", "uma", "FAIR-Chemistry-License-v1")
    assert "UMA-S-1.2.1" in card.description and "2506.23971" in card.citation and uf.LICENSE_URL in card.notes
    out = save_pretrained(path, tmp_path / "copy")
    hub_card._noticed.discard("uma-s-test")
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        loaded = load_pretrained(out)
    assert "FAIR Chemistry License" in caplog.text
    assert (loaded.card.license, loaded.card.notes, loaded.card.cutoff) == (card.license, card.notes, 6.0)
    assert loaded.card.dtype == "float32" and loaded.card.source == "uma-s-test.pt"
    a, b = (from_pretrained(p)(_graph_of([WATER], [0], [1], [1]))["energy"] for p in (path, out))
    assert torch.equal(a, b)


def test_cached_copy_keeps_the_license(written, tmp_path, monkeypatch):
    """A checkpoint that a user registers is cached with the license of the weights, whatever the entry says."""
    monkeypatch.delenv("XNN_OFFLINE", raising=False)       # the file:// address needs no network
    url = written[0]().as_uri()
    register_pretrained(name="lab-uma", url=url, format="fairchem", license="MIT")
    try:
        card = load_pretrained("lab-uma", cache_dir=tmp_path / "cache", quiet=True).card
    finally:
        registry._REGISTRY.pop("lab-uma")
    assert (card.name, card.license, card.source) == ("lab-uma", uf.LICENSE, url)


def test_registry_lists_no_uma_weights():
    from xnn.common.models.hub.registry import registered_cards
    assert not [c.name for c in registered_cards() if c.architecture == "uma" or "uma" in c.name.split("-")]


@pytest.mark.parametrize("change,message", [
    (dict(model_version=1.3), "UMA-1.3 is unknown"),
    (dict(num_experts=0), "not a UMA model"),
    (dict(direct_forces=True), "1 output heads"),
    (dict(chg_spin_emb_type="lin_emb"), "chg_spin_emb_type"),
    (dict(moe_type="all"), "moe_type"),
    (dict(charge_balanced_channels=[1, 2]), "charge channels"),
    (dict(dataset_list=[]), "no tasks"),
    (dict(dataset_list=[*TASKS, "omc"]), "no energy record"),
    (dict(num_layers=3), "lacks the parameters"),
    (dict(num_layers=1), "the parameter"),
    (dict(edge_channels=8), "shape")])
def test_unsupported_checkpoints(written, change, message):
    """What xnn does not reproduce is refused by name."""
    config = _model_config(**{k: v for k, v in change.items() if k != "model_id"})
    config.update({k: v for k, v in change.items() if k == "model_id"})
    with pytest.raises(NotImplementedError, match=message):
        from_pretrained(written[0](config=config))


def test_unsupported_records(written):
    write, model, references = written
    records = _records(references)
    shifted, scaled = copy.deepcopy(records), copy.deepcopy(records)
    shifted[0]["normalizer"]["mean"] = 1.0
    scaled[1]["normalizer"]["rmsd"] = 2.0
    for changed, message in ((shifted, "mean"), (scaled, "different scales")):
        with pytest.raises(NotImplementedError, match=message):
            from_pretrained(write(records=changed))
    weights = _stored_weights(model)
    two_heads = {**weights, "module.output_heads.other.scale": torch.ones(1)}
    with pytest.raises(NotImplementedError, match="2 output heads"):
        from_pretrained(write(weights=two_heads))
    del weights["module.backbone.dataset_embedding.dataset_emb_dict.omat.weight"]
    with pytest.raises(NotImplementedError, match="embedding of the task omat"):
        from_pretrained(write(weights=weights))
    with pytest.raises(ValueError, match="tasks, not heads"):
        from_pretrained(write(), head="omol")


def test_direct_forces(written):
    """A checkpoint with a head for the forces gives the forces of that head."""
    write, _, references = written
    model = small_uma(dict(cutoff=6.0, tasks=TASKS, direct_forces=True))
    path = write(config=_direct_config(), weights=_stored_weights(model))
    converted = from_pretrained(path, wrap=False).eval()
    graph = _graph_of([WATER], [0], [1], [1])
    model.energy_scale.fill_(1.423)
    assert torch.allclose(converted(graph)["forces"], model.float().eval()(graph)["forces"], rtol=1e-5, atol=1e-7)


def test_fourier_embeddings(written):
    """The frequencies of the Fourier charge and spin embeddings are read too."""
    write, model, _ = written
    model = small_uma(dict(cutoff=6.0, tasks=TASKS, charge_spin_embedding="fourier"))
    weights = {k.replace("rand_emb.weight", "W"): v for k, v in _stored_weights(model).items()}
    out = from_pretrained(write(config=_model_config(chg_spin_emb_type="pos_emb"), weights=weights), wrap=False)
    assert torch.equal(out.charge_embedding.weight, model.charge_embedding.weight)


@pytest.mark.parametrize("mapping,rows", [
    ({t: t for t in TASKS}, [0, 2, 1]), ({"oc20": "oc20", "omol": "omol", "omat": "oc20"}, [0, 1, 0])])
def test_energy_weights_per_task(written, tmp_path, mapping, rows):
    """The weights of a task are found under the sorted names of the heads, and a saved copy keeps them."""
    model = small_uma(dict(cutoff=6.0, tasks=TASKS, task_heads=True)).float()
    path = written[0](config=_task_heads_config(mapping), weights=_stored_weights(model))
    converted = from_pretrained(path, wrap=False)
    assert converted.task_heads and converted.tasks == TASKS
    for layer, stored in zip(converted.energy_block[::2], model.energy_block[::2], strict=True):
        assert torch.equal(layer.weight, stored.weight[rows]) and torch.equal(layer.bias, stored.bias)
    copied = from_pretrained(save_pretrained(path, tmp_path / "copy"), wrap=False)
    graph = _graph_of([WATER, WATER], [0, 0], [1, 1], [1, 2])
    assert torch.equal(copied(graph)["energy"], converted(graph)["energy"])
    del mapping["omat"]
    with pytest.raises(NotImplementedError, match="name every task"):
        from_pretrained(written[0](config=_task_heads_config(mapping), weights=_stored_weights(model)))


def test_settings_stored_as_omegaconf(written):
    """A checkpoint whose settings are OmegaConf containers gives the same model, and none of them stays."""
    omegaconf = pytest.importorskip("omegaconf")
    write, _, references = written
    config, records = _model_config(), _records(references)
    config["backbone"] = dict(config["backbone"], dataset_list=omegaconf.OmegaConf.create(TASKS))
    stored = omegaconf.OmegaConf.create({"heads": config["heads"], "cutoff": 6.0, "none": None})
    config["heads"], config["backbone"]["cutoff"] = stored.heads, stored._get_node("cutoff")
    records = [omegaconf.OmegaConf.create(r, flags={"allow_objects": True}) for r in records]
    path = write("uma-omegaconf.pt", config=config, records=records)
    checkpoint = uf.read_checkpoint(path)
    assert checkpoint.model_config == _model_config() | {"backbone": {**_model_config()["backbone"],
                                                                      "dataset_list": TASKS, "cutoff": 6.0}}
    assert all(type(r) is dict for r in checkpoint.tasks_config)
    model, plain = from_pretrained(path, wrap=False), from_pretrained(write(), wrap=False)
    for (name, a), (_, b) in zip(model.state_dict().items(), plain.state_dict().items(), strict=True):
        assert torch.equal(a, b), name


def test_settings_become_plain_values():
    """Stored containers and values are read as plain ones, whether or not OmegaConf is installed."""
    kinds = {kind.__name__: kind for kind in uf._SETTINGS}
    types_ = {kind.__name__: kind for kind in uf._TYPES}

    def node(name, content):
        out = kinds[name]()
        out.__dict__.update({uf._SETTINGS[kinds[name]]: content, "_metadata": types_["Metadata"]()})
        return out

    inner = node("ListConfig", [node("AnyNode", "omol"), node("IntegerNode", 2), node("AnyNode", None)])
    stored = {"a": node("DictConfig", {"b": inner, "c": node("DictConfig", None)}), "d": (1.5, True)}
    assert uf._plain(stored) == {"a": {"b": ["omol", 2, None], "c": None}, "d": [1.5, True]}
    assert vars(types_["defaultdict"](dict)) == {}


def test_reading_runs_no_code(written, tmp_path):
    """Only the class of the checkpoint is accepted, and other files are not taken for one."""
    path = written[0](records=[torch.nn.Linear(1, 1)])
    with pytest.raises(Exception, match="(?i)weights.only|unsupported"):
        uf.read_checkpoint(path)
    plain = tmp_path / "plain.pt"
    torch.save({"a": torch.ones(1)}, plain)
    assert not holds_class(plain, uf.CHECKPOINT_CLASS) and not holds_class(tmp_path / "none.pt", uf.CHECKPOINT_CLASS)
    with pytest.raises(ValueError, match="not a fairchem"):
        uf.read_checkpoint(plain)


@pytest.mark.skipif(importlib.util.find_spec("fairchem") is None, reason="needs fairchem-core 2.x")
@pytest.mark.parametrize("mode,dtype,tol,release", [
    ("single_point_fp64", "float64", 1e-12, "UMA-S-1.2.1"), ("single_point", "float32", 2e-5, "UMA-S-1.2.1"),
    ("single_point_fp64", "float64", 1e-12, "UMA-S-1.2"), ("single_point_fp64", "float64", 1e-12, "heads"),
    ("single_point", "float32", 2e-5, "heads")])
def test_fidelity_vs_fairchem_calculator(tmp_path, mode, dtype, tol, release):
    """A checkpoint written by fairchem gives the results of fairchem's calculator."""
    pytest.importorskip("fairchem.core.calculate")
    from ase.build import bulk, molecule
    from fairchem.core import FAIRChemCalculator
    from fairchem.core.models.base import HydraModel
    from fairchem.core.units.mlip_unit import load_predict_unit
    from fairchem.core.units.mlip_unit.api.inference import MLIPInferenceCheckpoint

    from xnn.common.deploy import XNNCalculator

    torch.set_default_dtype(torch.float32)
    torch.manual_seed(3)
    config = ({**_model_config(), "model_id": release} if release != "heads" else
              _task_heads_config({t: t for t in TASKS}))
    model = HydraModel(**{k: copy.deepcopy(v) for k, v in config.items() if k != "_target_"})
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith("bias") or "norm" in name:
                p.add_(0.1 * torch.randn_like(p))
    average = torch.optim.swa_utils.AveragedModel(model)
    with torch.no_grad():
        for p in model.parameters():
            p.mul_(1.5)
    path = tmp_path / "uma-reference.pt"
    torch.save(MLIPInferenceCheckpoint(model_config=config, model_state_dict=model.state_dict(),
                                       ema_state_dict=average.state_dict(),
                                       tasks_config=_records(_references())), path)
    unit = load_predict_unit(str(path), device="cpu", inference_settings=mode)
    ion = molecule("CH3CH2OH")
    ion.info.update(charge=1, spin=2, spin_multiplicity=2)
    crystal = bulk("NaCl", "rocksalt", a=5.6, cubic=True)
    crystal.rattle(0.1, seed=1)
    crystal.info.update(charge=0, spin=0)
    for atoms, task in ((ion, "omol"), (crystal, "omat"), (crystal, "oc20")):
        a, b = atoms.copy(), atoms.copy()
        a.calc = FAIRChemCalculator(unit, task_name=task)
        b.calc = XNNCalculator.from_pretrained(path, dtype=dtype, model_options={"task": task})
        assert abs(a.get_potential_energy() - b.get_potential_energy()) <= tol * abs(a.get_potential_energy())
        pairs = [(a.get_forces(), b.get_forces())]
        if atoms.pbc.all():
            pairs.append((a.get_stress(), b.get_stress()))
        for x, y in pairs:
            assert np.abs(x - y).max() < tol * np.abs(x).max()
