"""The compiled CPU path of the NDDO methods: the pair integrals (with their first derivatives) and the two-electron
part of the Fock matrices, the same functions compiled by :func:`torch.compile` into fused C++/OpenMP kernels.

It serves evaluations (energies and forces) of large molecules on a CPU, where the integrals of many atom pairs and
the Fock builds of the SCF iterations are long chains of small operations (see :meth:`.NDDO.set_use_fast`).
While compiling, the integral functions take their fixed-shape forms (those of a GPU), so that each compiles into
one graph with its derivative. :func:`active` tells the integral build and the SCF to call the compiled forms; the
model turns it on for an evaluation (:func:`activate`). Where ``torch.compile`` produces no CPU code (no C++
compiler, an unsupported Python), the PyTorch functions run.
"""
import functools
import sys
import threading
from typing import Callable

import torch

#: Evaluations of a batch composition on the reference path before ``use_fast="auto"`` compiles (a compilation
#: takes about a minute, so compositions met once or twice never pay for one).
COMPILE_AFTER = 2
#: The smallest structure (atoms) whose evaluations ``use_fast="auto"`` compiles on a CPU with more than one thread
#: (on one the compiled kernels are slower): from here on an
#: evaluation takes seconds and the compiled one saves 12 to 23 percent of it, which repays the compilation within
#: a few dozen evaluations.
MIN_ATOMS = 1000

_STATE = threading.local()


def active() -> bool:
    """Whether the evaluation running in this thread calls the compiled forms."""
    return bool(getattr(_STATE, "on", False))


def activate(on: bool) -> bool:
    """Turn the compiled forms on or off for this thread; returns the previous setting."""
    previous = active()
    _STATE.on = bool(on)
    return previous


@functools.lru_cache(maxsize=None)
def available() -> bool:
    """``torch.compile`` produces CPU code here (inductor and a C++ compiler); checked once."""
    if sys.version_info >= (3, 13):
        return False
    try:
        f = torch.compile(lambda x: torch.exp(x) * 2.0 + 1.0, dynamic=False)
        x = torch.linspace(0.0, 1.0, 7, dtype=torch.float64)
        return bool(torch.allclose(f(x), torch.exp(x) * 2.0 + 1.0))
    except Exception:  # noqa: BLE001  (any compiler failure: the PyTorch functions run)
        return False


def _own_code(fn: Callable, name: str) -> Callable:
    # a code object of its own, whose compilations the compiler keeps apart: the integers it closes over stay
    # constants (the orbital counts name the tables) and the sizes compile static at first and dynamic from the
    # second size on
    fn.__code__ = fn.__code__.replace(co_name=name)
    return torch.compile(fn, fullgraph=True)


@functools.lru_cache(maxsize=None)
def _pair_kernel(ka: int, kb: int, general: bool, padded: bool, threads: int) -> Callable:
    # one compilation per thread count (inductor fixes the parallel loops' thread count when it compiles)
    from .twocenter import pair_kernel as kernel

    def pair(qt, tab, c, ea, eb, vec):
        return kernel(qt, tab, c, ea, eb, vec, ka, kb, general, padded, None)

    return _own_code(pair, f"pair_kernel_{ka}_{kb}_{int(general)}_{int(padded)}")


@functools.lru_cache(maxsize=None)
def _two_electron(key: tuple, threads: int) -> Callable:
    from .scf import two_electron_blocks

    def fock(one, groups, P_total, P_spin, atom_index, dense, n_struct, n_basis, exchange, closed, with_sink,
             has_pairs):
        return two_electron_blocks(one, groups, P_total, P_spin, atom_index, dense, n_struct, n_basis, exchange,
                                   closed, with_sink, has_pairs)

    pairs, flags = key
    return _own_code(fock, "two_electron_" + "_".join(f"{a}x{b}" for a, b in pairs) + "_" + "".join(
        str(int(f)) for f in flags))


def pair_kernel(ka: int, kb: int, general: bool, padded: bool) -> Callable:
    """The compiled :func:`~.twocenter.pair_kernel` of pairs of atoms with ``ka`` and ``kb`` orbitals, called with
    ``(qt, tab, c, ea, eb, vec)``."""
    return _pair_kernel(ka, kb, general, padded, torch.get_num_threads())


def two_electron(groups: list, closed: bool, with_sink: bool, has_pairs: bool) -> Callable:
    """The compiled :func:`~.scf.two_electron_blocks` of a batch whose pair groups are ``groups``, called with its
    arguments."""
    key = (tuple((g[0], g[1]) for g in groups), (closed, with_sink, has_pairs))
    return _two_electron(key, torch.get_num_threads())
