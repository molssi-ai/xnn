"""The force and stress wrapper leaves the graph that it is given as it is, so a graph can be used again."""
import dataclasses

import pytest
import torch

from xnn.common.config import from_dict
from xnn.common.data import collate, structure_to_graph
from xnn.common.models import ForceStressOutput, build_model

WATER = [[0.0, 0.0, 0.0], [0.96, 0.08, 0.05], [-0.25, 0.93, 0.0]]
MODELS = {"schnet": dict(n_features=8, n_interactions=1), "painn": dict(n_features=8, n_interactions=1),
          "pm3": dict(trainable=["USS"], reuse_density=False)}


def _model(name, stress):
    model = build_model(from_dict({"model": {"name": name, "cutoff": 4.0, **MODELS[name]}}).model)
    return ForceStressOutput(model.double(), compute_stress=stress)


def _graph(structures=2):
    s = {"pos": torch.tensor(WATER, dtype=torch.float64), "atomic_numbers": [8, 1, 1],
         "cell": 6.0 * torch.eye(3, dtype=torch.float64), "pbc": [True, True, True]}
    return collate([structure_to_graph(s, 4.0) for _ in range(structures)])


@pytest.mark.parametrize("stress", [False, True])
@pytest.mark.parametrize("training", [False, True])
@pytest.mark.parametrize("name", sorted(MODELS))
def test_graph_is_left_as_it_is(name, training, stress):
    """Every field of the graph is the same object with the same values after an evaluation, and needs no gradient."""
    graph = _graph()
    before = {f.name: getattr(graph, f.name) for f in dataclasses.fields(graph)}
    pos, cell = graph.pos.clone(), graph.cell.clone()
    out = _model(name, stress).train(training)(graph)
    if training:
        out["forces"].pow(2).sum().backward()
    assert all(getattr(graph, k) is v for k, v in before.items())
    assert torch.equal(graph.pos, pos) and torch.equal(graph.cell, cell)
    assert not graph.pos.requires_grad and graph.pos.grad is None


@pytest.mark.parametrize("structures", [1, 2])
@pytest.mark.parametrize("name", sorted(MODELS))
def test_training_steps_on_one_graph_equal_those_on_new_graphs(name, structures):
    """Repeated force and stress losses on one graph object give the parameter gradients of a new graph each time."""
    model, graph = _model(name, True).train(), _graph(structures)
    grads = []
    for g in (graph, graph, _graph(structures)):
        model.zero_grad()
        out = model(g)
        (out["forces"].pow(2).sum() + out["stress"].pow(2).sum()).backward()
        grads.append([p.grad.clone() for p in model.parameters() if p.grad is not None])
    assert grads[0] and any(bool(v.abs().sum() > 0) for v in grads[0])
    for other in grads[1:]:
        for mine, theirs in zip(grads[0], other):
            torch.testing.assert_close(theirs, mine, rtol=1e-8, atol=1e-10)


def test_positions_that_need_gradients_stay_in_the_autograd_graph():
    """Positions that the caller differentiates receive the derivatives of the energy and of the forces."""
    graph = _graph()
    graph.pos.requires_grad_(True)
    for stress in (False, True):
        out = _model("schnet", stress).train()(graph)
        (grad,) = torch.autograd.grad(out["energy"].sum(), graph.pos, retain_graph=True)
        torch.testing.assert_close(grad, -out["forces"].detach())
        (second,) = torch.autograd.grad(out["forces"].pow(2).sum(), graph.pos)
        assert bool(second.abs().sum() > 0)
