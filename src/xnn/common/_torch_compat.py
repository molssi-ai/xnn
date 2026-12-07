"""Compatibility shims for differences between supported PyTorch versions.

Imported for its side effects before any model family is loaded, so the
adjustments are in place by the time a dependency runs its own ``torch.load``
at import time.
"""

import torch


def allow_e3nn_constants() -> None:
    """Let e3nn load its Wigner constants under PyTorch's ``weights_only``.

    PyTorch 2.6 changed the default of ``torch.load`` from
    ``weights_only=False`` to ``True``. e3nn 0.4.4 loads ``o3/constants.pt``
    at import time without passing the argument, and that file contains a
    ``slice`` object, so on PyTorch >= 2.6 the import fails with::

        _pickle.UnpicklingError: Weights only load failed ...
        Unsupported global: GLOBAL slice was not an allowed global by default

    which takes down ``import xnn`` with it. e3nn 0.4.4 is not a free choice
    -- mace-torch 0.3.17 pins it -- so the fix belongs here.

    Allow-list just ``slice``, which is all that file needs. The blunter
    alternative, setting ``TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1``, would turn
    the safety default off for every ``torch.load`` in the process,
    including ones reading checkpoints from elsewhere.

    Safe to call more than once, and a no-op on PyTorch versions without
    ``add_safe_globals``.
    """
    add_safe_globals = getattr(torch.serialization, "add_safe_globals", None)
    if add_safe_globals is None:  # PyTorch < 2.3
        return
    try:
        add_safe_globals([slice])
    except Exception:  # pragma: no cover - never worth failing an import over
        pass


def e3nn_shape_scratch() -> None:
    """Give the shape scratch of e3nn's generated tensor products a fixed dtype.

    The forward functions e3nn generates (tensor products, ``o3.Linear``) make
    a 0-dim ``torch.empty((), device="cpu")`` and expand it to find broadcast
    shapes. Made without a dtype, it takes the default dtype, so under a
    float64 default a float32 model makes float64 tensors (no arithmetic, but
    a pure float32 model would not be pure). The shim gives that tensor the
    bool dtype in each graph before e3nn registers or scripts it; the shapes
    are the same. A no-op without e3nn, and safe to call more than once.
    """
    try:
        from e3nn.util.codegen import CodeGenMixin
    except ImportError:  # pragma: no cover - e3nn is an optional dependency
        return
    register = getattr(CodeGenMixin, "_codegen_register", None)
    if register is None or getattr(register, "_xnn_shape_scratch", False):
        return

    def _codegen_register(self, funcs):
        for graphmod in funcs.values():
            changed = False
            for node in graphmod.graph.nodes:
                if (node.op == "call_function" and node.target is torch.empty and node.args == ((),)
                        and "dtype" not in node.kwargs):
                    node.kwargs = {**node.kwargs, "dtype": torch.bool}
                    changed = True
            if changed:
                graphmod.recompile()
        return register(self, funcs)

    _codegen_register._xnn_shape_scratch = True
    CodeGenMixin._codegen_register = _codegen_register
