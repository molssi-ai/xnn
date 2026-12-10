"""Large CPU evaluations keep their freed memory in the process heap.

glibc maps each block above its mmap threshold (at most 32 MiB) afresh and gives it back to the kernel when it is
freed, so an evaluation of a large molecule pages in its working memory again for every large matrix it forms.
Inside :func:`keep_freed_memory`, glibc serves those blocks from the heap and keeps them when they are freed. On
leaving it, glibc's settings return to the values its own adjustment reaches, and later frees trim the heap. Other C
libraries are left alone. :func:`release_memory` gives the kept memory back once large evaluations are done.
"""
import contextlib
import ctypes
import threading
from typing import Iterator

#: The smallest batch (atoms) whose evaluation on a CPU keeps freed memory: from about here single blocks exceed
#: glibc's largest mmap threshold.
MIN_ATOMS = 400

_M_TRIM_THRESHOLD, _M_MMAP_THRESHOLD, _M_MMAP_MAX = -1, -3, -4
#: glibc's settings inside the scope (no mapped blocks, no trimming below 2 GiB) and after it (the largest mmap
#: threshold of its own adjustment, twice that for trimming, and its default count of mapped blocks).
_INSIDE = ((_M_MMAP_MAX, 0), (_M_TRIM_THRESHOLD, 2**31 - 1))
_AFTER = ((_M_MMAP_MAX, 65536), (_M_MMAP_THRESHOLD, 32 << 20), (_M_TRIM_THRESHOLD, 64 << 20))

_LOCK = threading.Lock()
_STATE = {"depth": 0, "libc": None}


def _glibc():
    """The C library when it is glibc (it has ``mallopt`` and ``gnu_get_libc_version``), else False."""
    if _STATE["libc"] is None:
        try:
            lib = ctypes.CDLL(None)
            _STATE["libc"] = lib if lib.gnu_get_libc_version and lib.mallopt else False
        except (OSError, AttributeError, TypeError):
            _STATE["libc"] = False
    return _STATE["libc"]


def _set(lib, settings) -> None:
    for option, value in settings:
        lib.mallopt(ctypes.c_int(option), ctypes.c_int(value))


@contextlib.contextmanager
def keep_freed_memory(on: bool = True) -> Iterator[None]:
    """Keep freed memory in the heap while the context is open (nested and concurrent uses share one setting).

    Parameters
    ----------
    on : bool
        False leaves the allocator as it is.
    """
    lib = _glibc() if on else False
    if not lib:
        yield
        return
    with _LOCK:
        if _STATE["depth"] == 0:
            _set(lib, _INSIDE)
        _STATE["depth"] += 1
    try:
        yield
    finally:
        with _LOCK:
            _STATE["depth"] -= 1
            if _STATE["depth"] == 0:
                _set(lib, _AFTER)


def release_memory() -> bool:
    """Give the free memory of the heap back to the system (glibc's ``malloc_trim``), for example after a run of
    large evaluations; a no-op with other C libraries or while an evaluation keeps its memory.

    Returns
    -------
    bool
        Whether memory was given back.
    """
    lib = _glibc()
    if not lib:
        return False
    with _LOCK:
        if _STATE["depth"] > 0:
            return False
        return bool(lib.malloc_trim(ctypes.c_size_t(0)))
