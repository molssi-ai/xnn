"""Active Thermochemical Tables (ATcT) builder.

ATcT (`Ruscic et al., J. Phys. Chem. A 108, 9979 (2004)
<https://doi.org/10.1021/jp047912y>`_) gives enthalpies of formation at 0 K and
298.15 K, with uncertainties, for gas-phase, condensed-phase and aqueous
species. The values come from a thermochemical network of experimental and
high-level theoretical data, and every release of the network has a version
number (for example ``1.228``).

ATcT publishes no geometries, so each entry is a record of labels, not a
structure: name, formula, phase, SMILES, CAS number, charge, element
composition, molar mass and the enthalpies of formation.

Notes
-----
* The ATcT website refuses scripted downloads. Open :data:`API_URL` in a
  browser, save the species list as JSON and pass it once as ``path``; the
  builder copies it into the cache as ``atct_<version>.json``, and later
  calls select it by ``version`` alone.
* The API serves only the current version. Each entry states its version,
  so an older version loads only from a file saved while it was current.
* Enthalpies are in kJ/mol upstream; ``units`` converts them to kcal/mol or
  eV. Values given as exact (elements in their reference states) have zero
  uncertainty and ``exact`` set.
* ``total_charge`` is read from the formula (``[O]-2`` gives -2), which
  carries the sign of every ion.
"""
from __future__ import annotations

import json
import re
import shutil
from pathlib import Path
from typing import Iterable, Optional, Union

from ..elements import atomic_number
from ._download import default_cache_dir
from .base import DatasetBuilder, register_dataset
from .units import KJ_MOL_TO_EV

#: The version loaded when none is given.
DEFAULT_VERSION = "1.228"
#: The ATcT API call that returns the species list of the current version.
API_URL = "https://atct.anl.gov/api/v1/all/"
#: Conversion factors from kJ/mol.
UNITS = {"kJ/mol": 1.0, "kcal/mol": 1.0 / 4.184, "eV": KJ_MOL_TO_EV}
# hydrogen isotopes keep their own symbol in the composition
_ISOTOPES = {"D": 1, "T": 1}
_ELEMENT = re.compile(r"([A-Z][a-z]?)(\d*)")
_COUNT = re.compile(r"\d+")
_CHARGE = re.compile(r"([+-])(\d*)$")


def parse_formula(formula: str) -> tuple[dict[str, int], int]:
    """Element counts and charge of an ATcT formula.

    Parameters
    ----------
    formula : str
        A formula as ATcT writes it, without the phase, for example
        ``B(OH)3``, ``(CH2C(O)OH)2(NH3)`` or ``[O]+5``.

    Returns
    -------
    tuple of (dict of str to int, int)
        The count of every element symbol (``D`` and ``T`` for deuterium and
        tritium) and the charge written in the formula.

    Raises
    ------
    ValueError
        For an unknown element symbol or unbalanced brackets.
    """
    body = formula.strip()
    charge = 0
    m = _CHARGE.search(body)
    if m:
        charge = (1 if m.group(1) == "+" else -1) * int(m.group(2) or 1)
        body = body[:m.start()]
    stack: list[dict[str, int]] = [{}]
    i = 0
    while i < len(body):
        c = body[i]
        if c in "([":
            stack.append({})
            i += 1
        elif c in ")]":
            if len(stack) == 1:
                raise ValueError(f"unbalanced brackets in formula {formula!r}")
            group = stack.pop()
            i += 1
            n = _COUNT.match(body, i)
            mult = 1
            if n:
                mult = int(n.group())
                i = n.end()
            for sym, k in group.items():
                stack[-1][sym] = stack[-1].get(sym, 0) + k * mult
        else:
            e = _ELEMENT.match(body, i)
            if e is None:
                raise ValueError(f"cannot read formula {formula!r} at {body[i:]!r}")
            sym = e.group(1)
            if sym not in _ISOTOPES:
                try:
                    atomic_number(sym)
                except KeyError:
                    raise ValueError(f"unknown element {sym!r} in formula {formula!r}") from None
            stack[-1][sym] = stack[-1].get(sym, 0) + int(e.group(2) or 1)
            i = e.end()
    if len(stack) != 1:
        raise ValueError(f"unbalanced brackets in formula {formula!r}")
    return stack[0], charge


def available_versions(cache_dir: Optional[Union[str, Path]] = None) -> list[str]:
    """The ATcT versions stored in the cache.

    Parameters
    ----------
    cache_dir : str or pathlib.Path, optional
        Base cache directory, by default
        :func:`~xnn.common.data.hub._download.default_cache_dir`.

    Returns
    -------
    list of str
        Version numbers, oldest first.
    """
    root = (Path(cache_dir).expanduser() if cache_dir is not None else default_cache_dir()) / "atct"
    found = [p.stem[len("atct_"):] for p in root.glob("atct_*.json")]
    return sorted(found, key=_version_key)


def _version_key(version: str) -> tuple:
    """Sort key of a version such as ``1.228`` or ``1.122x``."""
    return tuple((int(n), s) for n, s in re.findall(r"(\d+)(\D*)", version))


def _read(path: Path) -> tuple[list[dict], str]:
    """The records of an API file and the one version they belong to."""
    try:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path} is not the JSON species list of the ATcT API ({exc})") from None
    if not isinstance(raw, list) or not raw or not all(
            isinstance(r, dict) and "ATcT_TN_Version" in r for r in raw):
        raise ValueError(f"{path} is not the JSON species list of the ATcT API")
    versions = sorted({str(r["ATcT_TN_Version"]) for r in raw}, key=_version_key)
    if len(versions) != 1:
        raise ValueError(f"{path} mixes ATcT versions {', '.join(versions)}")
    return raw, versions[0]


def _number(value) -> float:
    """A value of the API as a float: ``exact`` is 0, missing is NaN."""
    if value is None or value == "":
        return float("nan")
    if value == "exact":
        return 0.0
    return float(value)


def _record(raw: dict, scale: float) -> dict:
    """One species in the builder's format, enthalpies scaled to the chosen units."""
    formula, _, phase = str(raw["Formula"]).partition("  (")
    formula = formula.strip()
    phase = phase[:-1] if phase.endswith(")") else phase
    # the formula's charge is used: the API's charge field drops the sign of multiply charged anions
    try:
        composition, charge = parse_formula(formula)
    except ValueError:
        composition, charge = None, raw.get("charge") or 0
    return {
        "id": raw["ATcT_ID"],
        "name": raw.get("Name"),
        "formula": formula,
        "phase": phase.strip(),
        "smiles": raw.get("SMILES"),
        "cas": raw.get("CASRN"),
        "total_charge": float(charge),
        "composition": composition,
        "mass": _number(raw.get("mass")),
        "mass_uncertainty": _number(raw.get("mass_uncertainty")),
        "hf_0k": _number(raw.get("Delta_Hf_0K")) * scale,
        "hf_298k": _number(raw.get("Delta_Hf_298K")) * scale,
        "hf_298k_uncertainty": _number(raw.get("Delta_Hf298K_uncertainty")) * scale,
        "exact": raw.get("Delta_Hf298K_uncertainty") == "exact",
        "version": str(raw["ATcT_TN_Version"]),
    }


def _element_set(elements: Iterable[Union[int, str]]) -> set[int]:
    return {int(e) if not isinstance(e, str) else atomic_number(e) for e in elements}


def _in_elements(composition: Optional[dict[str, int]], allowed: set[int]) -> bool:
    if composition is None:
        return False
    return all((_ISOTOPES.get(s) or atomic_number(s)) in allowed for s in composition)


def _in_phase(phase: str, wanted: tuple[str, ...]) -> bool:
    return any(phase == w or phase.startswith(w + ",") for w in wanted)


class ATcTBuilder(DatasetBuilder):
    """Builder for the Active Thermochemical Tables, one version at a time."""

    name = "atct"
    description = (f"ATcT: enthalpies of formation (0 K and 298.15 K) of about 3,400 species; "
                   f"version {DEFAULT_VERSION} unless another is selected.")

    def load(self, *, split: Optional[str] = None, cache_dir: Path,
             version: Optional[str] = None, path: Optional[Union[str, Path]] = None,
             units: str = "kJ/mol", phase: Optional[Union[str, Iterable[str]]] = None,
             max_abs_charge: Optional[float] = None,
             elements: Optional[Iterable[Union[int, str]]] = None
             ) -> Union[dict[str, list[dict]], list[dict]]:
        """The species of one ATcT version.

        Parameters
        ----------
        split : str, optional
            ``None`` returns ``{"all": records}``, ``"all"`` the list.
        cache_dir : pathlib.Path
            Base cache directory; versions are stored under
            ``cache_dir/"atct"``.
        version : str, optional
            The ATcT version, by default :data:`DEFAULT_VERSION` (or the
            version of ``path`` when that is given).
            :func:`available_versions` lists the cached ones.
        path : str or pathlib.Path, optional
            The species list of the ATcT API saved as JSON. It is checked
            against ``version`` and copied into the cache.
        units : str, optional
            ``"kJ/mol"`` (default, as published), ``"kcal/mol"`` or ``"eV"``.
        phase : str or sequence of str, optional
            Keep species in these phases. ``"g"`` keeps every gas-phase
            entry, including tagged states such as ``"g, triplet"``.
        max_abs_charge : float, optional
            Keep species with ``|total_charge|`` at most this.
        elements : sequence of int or str, optional
            Keep species made only of these elements (deuterium and tritium
            count as hydrogen).

        Returns
        -------
        dict of {str: list of dict} or list of dict
            One record per species with ``id``, ``name``, ``formula``,
            ``phase``, ``smiles``, ``cas``, ``total_charge``, ``composition``,
            ``mass`` and ``mass_uncertainty`` (g/mol), ``hf_0k``, ``hf_298k``,
            ``hf_298k_uncertainty`` (in ``units``; NaN where ATcT gives no
            value), ``exact`` and ``version``.

        Raises
        ------
        FileNotFoundError
            When the version is not cached and no ``path`` is given.
        ValueError
            For an unknown ``units`` or ``split``, a file that is not an ATcT
            species list, or a file of another version.
        """
        if units not in UNITS:
            raise ValueError(f"units must be one of {sorted(UNITS)}, got {units!r}")
        if split not in (None, "all"):
            raise ValueError("atct has one split, 'all'")
        root = Path(cache_dir) / self.name
        if path is not None:
            raw, found = _read(Path(path))
            if version is not None and str(version) != found:
                raise ValueError(f"{path} holds ATcT version {found}, not {version}")
            version = found
            target = root / f"atct_{version}.json"
            if not target.exists() or Path(path).resolve() != target.resolve():
                root.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, target)
        else:
            version = DEFAULT_VERSION if version is None else str(version)
            target = root / f"atct_{version}.json"
            if not target.exists():
                cached = available_versions(cache_dir)
                raise FileNotFoundError(
                    f"ATcT version {version} is not in the cache ({target}); cached versions: "
                    f"{', '.join(cached) or 'none'}. The ATcT website refuses scripted downloads: "
                    f"open {API_URL} in a browser, save the species list as JSON and pass the file "
                    f"once with path=... (the API serves the current ATcT version only)")
            raw, found = _read(target)
            if found != version:
                raise ValueError(f"{target} holds ATcT version {found}, not {version}")

        records = [_record(r, UNITS[units]) for r in raw]
        if phase is not None:
            wanted = (phase,) if isinstance(phase, str) else tuple(phase)
            records = [r for r in records if _in_phase(r["phase"], wanted)]
        if max_abs_charge is not None:
            records = [r for r in records if abs(r["total_charge"]) <= max_abs_charge]
        if elements is not None:
            allowed = _element_set(elements)
            records = [r for r in records if _in_elements(r["composition"], allowed)]
        return records if split == "all" else {"all": records}


register_dataset(ATcTBuilder())
