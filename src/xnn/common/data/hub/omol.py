"""Builder for the OMol25 molecular DFT data (Open Molecules 2025).

OMol25 (Levine *et al.*, arXiv:2505.08762; CC BY 4.0) holds more than
100 million molecular calculations at the wB97M-V/def2-TZVPD level, covering
biomolecules, metal complexes and electrolytes. Every structure carries a total
energy, forces, a total charge and a spin multiplicity.

The data is not shipped with xnn. It is downloaded from the public release on
first use, and a note naming the license is written beside the files; the first
download also warns that using the data means accepting that license.

Notes
-----
* ``subset`` chooses which archive to fetch. They range from 119 MB
  (``val_neutral``, the default) to 456 GB (``train``), so the default is the
  smallest one and ``max_structures`` caps how much of a larger archive is read.
* The archives hold ASE-db LMDB files, so reading them needs the ``lmdb``
  package of the ``hub`` extra. Each archive is converted once into a ``.npz``
  cache; later calls read only that cache and need neither the archive nor
  ``lmdb``.
* ``split`` splits the chosen subset into a seeded ``train`` and ``val`` part,
  as the archives carry no splits of their own. ``"all"`` returns every
  structure in file order.
* The MD5 of an archive is checked where it is known. The release publishes no
  checksums, so these are digests of the files the release served.
"""
from __future__ import annotations

import json
import zlib
from pathlib import Path
from typing import Any, Iterator, Optional, Union

import numpy as np

from ._download import download_file, extract_archive
from .base import DatasetBuilder, register_dataset
from .units import KCAL_MOL_TO_EV

_RELEASE = "250514"
_BASE = f"https://dl.fbaipublicfiles.com/opencatalystproject/data/omol/{_RELEASE}/"
_LICENSE = "CC BY 4.0"
_LICENSE_URLS = ("https://creativecommons.org/licenses/by/4.0/legalcode",)
_SOURCE = "https://huggingface.co/facebook/OMol25"

#: ``subset`` -> (archive, MD5 or ``None``, structures, download size).
_SUBSETS = {
    "val_neutral": ("neutral_val.tar.gz", "43c9b36a9b36251046072daf273ce398", 27697, "119 MB"),
    "test": ("test.tar.gz", "973b31c1a57edc77ca18f0b757c8d9ca", 2805046, "8 GB"),
    "val": ("val.tar.gz", None, 2762021, "20 GB"),
    "train_4M": ("train_4M.tar.gz", None, 3986754, "19 GB"),
    "train_neutral": ("neutral_train.tar.gz", None, 34335828, "101 GB"),
    "train": ("train.tar.gz", None, 101666280, "456 GB"),
}

#: Row fields ``info`` leaves out: the ones that become structure keys of their own, and
#: the ORCA messages, which are long, nearly the same for every structure and not a label.
_INFO_SKIP = ("charge", "spin", "num_atoms", "warnings")

#: Row fields holding one value per atom. The others are stored as a number, a string or
#: as JSON, so a field that happens to be as long as the molecule is never mistaken for one.
_ATOM_FIELDS = ("mulliken_charges", "lowdin_charges", "nbo_charges",
                "mulliken_spins", "lowdin_spins", "nbo_spins")


def decode_value(raw: bytes) -> Any:
    """Decode one ASE-db LMDB value: JSON, zlib-compressed where that pays off.

    Parameters
    ----------
    raw : bytes
        The stored value.

    Returns
    -------
    object
        The decoded document, with ASE's ``__ndarray__`` objects turned into
        arrays.
    """
    try:
        text = zlib.decompress(raw)
    except zlib.error:
        text = raw
    return json.loads(text, object_hook=_as_array)


def _as_array(obj: dict) -> Any:
    """Turn ASE's ``{"__ndarray__": [shape, dtype, data]}`` JSON objects into arrays."""
    spec = obj.get("__ndarray__")
    if spec is None:
        return obj
    shape, dtype, data = spec
    return np.array(data, dtype=np.dtype(dtype)).reshape(shape)


def iter_rows(folder: Path) -> Iterator[dict]:
    """Yield the rows of every ``data*.aselmdb`` file of ``folder``, in file and id order.

    Parameters
    ----------
    folder : pathlib.Path
        Directory holding the extracted ``.aselmdb`` files.

    Yields
    ------
    dict
        One decoded row.

    Raises
    ------
    ImportError
        If ``lmdb`` is not installed.
    FileNotFoundError
        If ``folder`` holds no ``.aselmdb`` file.
    """
    try:
        import lmdb
    except ImportError as exc:
        raise ImportError("reading the OMol25 archives needs lmdb: pip install 'xnns[hub]'") from exc

    files = sorted(p for p in Path(folder).glob("*.aselmdb") if p.is_file())
    if not files:
        raise FileNotFoundError(f"no .aselmdb files under {folder}")
    for path in files:
        env = lmdb.open(str(path), subdir=False, readonly=True, lock=False,
                        readahead=False, meminit=False, max_readers=1)
        try:
            with env.begin() as txn:
                ids = sorted(int(k) for k, _ in txn.cursor() if k.isdigit())
                for i in ids:
                    yield decode_value(txn.get(str(i).encode()))
        finally:
            env.close()


def _kind_of(name: str, value: Any) -> str:
    """How one metadata field is stored: per atom, as a number, a string or as JSON."""
    if name in _ATOM_FIELDS:
        return "atom"
    if isinstance(value, str):
        return "str"
    if isinstance(value, bool):
        return "json"
    if isinstance(value, (int, float)):
        return "num"
    return "json"


def _missing(kind: str, natoms: int) -> Any:
    """The placeholder of a field a row does not carry."""
    if kind == "atom":
        return np.full(natoms, np.nan)
    return {"num": np.nan, "str": "", "json": "null"}[kind]


def _coerce(kind: str, value: Any, natoms: int) -> Any:
    """Bring one metadata field into the form its cache array holds."""
    if value is None:
        return _missing(kind, natoms)
    if kind == "atom":
        out = np.asarray(value, dtype=np.float64).reshape(-1)
        if len(out) != natoms:
            raise ValueError(f"metadata field of length {len(out)} for {natoms} atoms")
        return out
    if kind == "num":
        return float(value)
    if kind == "str":
        return str(value)
    return json.dumps(value.tolist() if isinstance(value, np.ndarray) else value)


def _row_arrays(rows: Iterator[dict], limit: Optional[int]) -> dict[str, np.ndarray]:
    """Collect decoded rows into the flat arrays of the ``.npz`` cache."""
    counts, energies, charges, spins = [], [], [], []
    numbers, positions, forces = [], [], []
    kinds: dict[str, str] = {}
    store: dict[str, list] = {}
    for n, row in enumerate(rows):
        if limit is not None and n >= limit:
            break
        for key in ("numbers", "positions", "energy", "forces"):
            if key not in row:
                raise ValueError(f"OMol row {n} has no {key!r}; it holds {sorted(row)}")
        z = np.asarray(row["numbers"], dtype=np.int64).reshape(-1)
        na = len(z)
        counts.append(na)
        numbers.append(z)
        positions.append(np.asarray(row["positions"], dtype=np.float64).reshape(na, 3))
        forces.append(np.asarray(row["forces"], dtype=np.float64).reshape(na, 3))
        energies.append(float(row["energy"]))
        data = row.get("data") or {}
        charges.append(float(data.get("charge", 0.0)))
        spins.append(float(data.get("spin", 1.0)))
        fields = {k: v for k, v in data.items() if k not in _INFO_SKIP and v is not None}
        for name, value in fields.items():
            if name not in kinds:
                kinds[name] = _kind_of(name, value)
                store[name] = [_missing(kinds[name], counts[i]) for i in range(n)]
        for name, kind in kinds.items():
            store[name].append(_coerce(kind, fields.get(name), na))
    if not counts:
        raise ValueError("the OMol archive holds no structures")
    out = {"offsets": np.concatenate([[0], np.cumsum(counts)]),
           "energy": np.array(energies), "total_charge": np.array(charges),
           "spin_multiplicity": np.array(spins), "atomic_numbers": np.concatenate(numbers),
           "pos": np.concatenate(positions), "forces": np.concatenate(forces)}
    for name, kind in kinds.items():
        values = store[name]
        out[f"info_{kind}_{name}"] = np.concatenate(values) if kind == "atom" else np.array(values)
    return out


def _cache_path(root: Path, subset: str, limit: Optional[int]) -> Path:
    """The ``.npz`` cache of one subset, named so a capped read never poses as the full one."""
    return root / (f"{subset}.npz" if limit is None else f"{subset}_first{limit}.npz")


def _license_note(folder: Path) -> None:
    """Record the license of the downloaded data and warn about it on the first download."""
    from ...models.hub.provenance import write_license_note

    write_license_note(folder, "OMol25", _RELEASE, _SOURCE, _LICENSE, _LICENSE_URLS,
                       kind="data files")


class OMolBuilder(DatasetBuilder):
    """Builder for OMol25, molecular wB97M-V/def2-TZVPD energies, forces, charges and spins."""

    name = "omol"
    description = ("OMol25: molecular wB97M-V/def2-TZVPD energies and forces with total "
                   "charges and spin multiplicities; biomolecules, metal complexes, electrolytes.")

    def load(self, *, split: Optional[str] = None, cache_dir: Path, subset: str = "val_neutral",
             max_structures: Optional[int] = None, units: str = "eV", n_val: int = 1000,
             n_train: Optional[int] = None, seed: int = 0, return_info: bool = False,
             quiet: bool = False) -> Union[dict[str, list[dict]], list[dict]]:
        """Download, convert and split one OMol25 archive.

        Parameters
        ----------
        split : str or None
            ``None`` returns ``{"train": ..., "val": ...}``; ``"train"`` / ``"val"``
            returns that split; ``"all"`` returns every structure in file order.
        cache_dir : pathlib.Path
            Base cache directory; the files are stored under ``cache_dir/"omol"``.
        subset : str, optional
            Which archive to read: ``"val_neutral"`` (default, 119 MB), ``"test"``,
            ``"val"``, ``"train_4M"``, ``"train_neutral"`` or ``"train"``.
        max_structures : int, optional
            Read only the first this many structures of the archive. The cache is
            kept per cap, so a capped read never stands in for the full one.
        units : str, optional
            ``"eV"`` (default) or ``"kcal/mol"`` for the energies and forces.
        n_val : int, optional
            Size of the random validation split, by default 1000.
        n_train : int, optional
            Truncate the training split to its first ``n_train`` structures.
        seed : int, optional
            Seed of the random split, by default 0.
        return_info : bool, optional
            Add an ``info`` dict to every structure with the remaining fields of
            its row, such as the source identifier, the dataset domain, electron
            counts, the HOMO energy and gap and the partial charges. Counts come
            back as floats, and the ORCA messages are left out.
        quiet : bool, optional
            Suppress download progress output.

        Returns
        -------
        dict of {str: list of dict} or list of dict
            Structure dicts with ``pos`` (Angstrom), ``atomic_numbers``,
            ``energy``, ``forces``, ``total_charge`` and ``spin_multiplicity``.

        Raises
        ------
        ValueError
            For an unknown ``subset``, ``units`` or ``split``.
        """
        if subset not in _SUBSETS:
            raise ValueError(f"unknown subset {subset!r}; use one of {', '.join(_SUBSETS)}")
        if units not in ("eV", "kcal/mol"):
            raise ValueError(f"units must be 'eV' or 'kcal/mol', got {units!r}")
        archive_name, md5, _, _ = _SUBSETS[subset]
        root = cache_dir / self.name
        cache = _cache_path(root, subset, max_structures)
        if not cache.exists():
            archive = download_file(_BASE + archive_name, root / "raw" / archive_name, md5, quiet=quiet)
            _license_note(root)
            folder = extract_archive(archive, root / "raw" / subset, strip=1)
            # written under a temporary name and renamed, so a concurrent reader never sees half a file
            partial = cache.with_suffix(".partial.npz")
            partial.parent.mkdir(parents=True, exist_ok=True)
            np.savez(partial, **_row_arrays(iter_rows(folder), max_structures))
            partial.replace(cache)
        with np.load(cache, allow_pickle=False) as npz:
            data = {key: npz[key] for key in npz.files}
        offsets = data["offsets"]
        scale = 1.0 if units == "eV" else 1.0 / KCAL_MOL_TO_EV
        info = [(key, *key.split("_", 2)[1:]) for key in data if key.startswith("info_")]

        def build(rows):
            out = []
            for i in rows:
                a, b = offsets[i], offsets[i + 1]
                s = {"pos": data["pos"][a:b].copy(),
                     "atomic_numbers": data["atomic_numbers"][a:b].copy(),
                     "energy": float(data["energy"][i]) * scale,
                     "forces": data["forces"][a:b] * scale,
                     "total_charge": float(data["total_charge"][i]),
                     "spin_multiplicity": float(data["spin_multiplicity"][i])}
                if return_info:
                    s["info"] = {name: _read_info(data[key], kind, i, a, b)
                                 for key, kind, name in info}
                out.append(s)
            return out

        n = len(data["energy"])
        if split == "all":
            return build(range(n))
        perm = np.random.default_rng(seed).permutation(n)
        splits = {"train": build(np.sort(perm[n_val:])[:n_train]), "val": build(np.sort(perm[:n_val]))}
        if split is None:
            return splits
        if split not in splits:
            raise ValueError(f"unknown split {split!r}; use 'train', 'val', 'all', or None")
        return splits[split]


def _read_info(values: np.ndarray, kind: str, i: int, a: int, b: int) -> Any:
    """Read one metadata field of structure ``i`` back out of its cache array."""
    if kind == "atom":
        return values[a:b].copy()
    if kind == "num":
        return float(values[i])
    if kind == "str":
        return str(values[i])
    return json.loads(str(values[i]))


register_dataset(OMolBuilder())
