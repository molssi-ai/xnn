"""Tests of the ATcT dataset builder."""
import json
import math

import pytest

from xnn.common.data import list_datasets, load_dataset
from xnn.common.data.hub import atct
from xnn.common.data.hub.atct import API_URL, DEFAULT_VERSION, UNITS, available_versions, parse_formula


def _entry(atct_id, name, formula, hf0, hf298, unc, charge=0, smiles="X", version=DEFAULT_VERSION):
    return {"ATcT_TN_Version": version, "ATcT_ID": atct_id, "Name": name, "Formula": formula,
            "Delta_Hf_0K": hf0, "Delta_Hf_298K": hf298, "Delta_Hf298K_uncertainty": unc,
            "unit": None if unc == "exact" else "kJ/mol", "mass": "18.01528",
            "mass_uncertainty": "0.00033", "SMILES": smiles, "CASRN": atct_id.split("*")[0],
            "charge": charge}


ENTRIES = [
    _entry("1333-74-0*0", "Dihydrogen", "H2  (g)", "0", "0", "exact", smiles="[H][H]"),
    _entry("7732-18-5*0", "Water", "H2O  (g)", "-238.928", "-241.822", "0.026", smiles="O"),
    _entry("7732-18-5*590", "Water", "H2O  (l)", None, "-285.826", "0.026", smiles="O"),
    _entry("13981-56-9*0", "Hydroxyl cation", "OH+  (g, triplet)", "1296.0", "1299.5", "0.10", charge=1),
    _entry("14280-30-9*800", "Hydroxide", "OH-  (aq)", None, "-230.0", "0.04", charge=-1),
    _entry("13983-20-5*0", "Deuterium hydride", "HD  (g)", "0.33", "0.32", "0.001", smiles=None),
    _entry("10043-35-3*500", "Boric acid", "B(OH)3  (cr,l)", None, "-1094.8", "0.8"),
    _entry("2025-01-0*0", "Ethoxy", "CH3CH2O  (g, X 2A\")", "-1.6", "-13.0", "0.4"),
    _entry("2025-02-0*0", "Pentaoxygen cation", "[O]+5  (g)", "1.0", "1.0", "1.0", charge=5),
    _entry("2025-03-0*0", "Unknown", "Zz2  (g)", "1.0", "1.0", "1.0", charge=3),
    _entry("2025-04-0*0", "Oxide", "[O]-2  (g)", "900.0", "905.0", "2.0", charge=2),
]


def _write(path, entries=ENTRIES):
    path.write_text(json.dumps(entries), encoding="utf-8")
    return path


@pytest.fixture
def saved(tmp_path):
    """An API species list saved where a browser would put it."""
    return _write(tmp_path / "download.json")


def _by_id(records):
    return {r["id"]: r for r in records}


def _same(a, b):
    """Record lists are equal, NaN included."""
    return json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


@pytest.mark.parametrize("formula,composition,charge", [
    ("H2", {"H": 2}, 0),
    ("B(OH)3", {"B": 1, "O": 3, "H": 3}, 0),
    ("[O]+5", {"O": 1}, 5),
    ("Ar+", {"Ar": 1}, 1),
    ("Cl-", {"Cl": 1}, -1),
    ("[C]-2", {"C": 1}, -2),
    ("[(HOO)(NO)]+", {"H": 1, "O": 3, "N": 1}, 1),
    ("(CH2C(O)OH)2(NH3)", {"C": 4, "H": 9, "O": 4, "N": 1}, 0),
    ("C((CHCH))2", {"C": 5, "H": 4}, 0),
    ("BH2(HH)BH2", {"B": 2, "H": 6}, 0),
    ("HD", {"H": 1, "D": 1}, 0),
])
def test_parse_formula(formula, composition, charge):
    """Formulas with groups, brackets, charges and isotopes give their composition and charge."""
    assert parse_formula(formula) == (composition, charge)


@pytest.mark.parametrize("formula,match", [
    ("Zz2", "unknown element"),
    ("B(OH", "unbalanced"),
    ("OH)", "unbalanced"),
    ("3H", "cannot read"),
])
def test_parse_formula_errors(formula, match):
    """Unknown symbols, unbalanced brackets and stray characters raise."""
    with pytest.raises(ValueError, match=match):
        parse_formula(formula)


def test_registered():
    """The builder is listed and its description names the default version."""
    assert "atct" in list_datasets()
    assert DEFAULT_VERSION in atct.ATcTBuilder.description


def test_load_from_path_caches_the_version(saved, tmp_path):
    """A saved file is read, copied into the cache, and later found by version alone."""
    cache = tmp_path / "cache"
    data = load_dataset("atct", path=saved, cache_dir=cache)
    assert list(data) == ["all"] and len(data["all"]) == len(ENTRIES)
    assert (cache / "atct" / f"atct_{DEFAULT_VERSION}.json").exists()
    assert available_versions(cache) == [DEFAULT_VERSION]
    again = load_dataset("atct", split="all", cache_dir=cache)
    assert _same(again, data["all"])
    assert _same(load_dataset("atct", version=DEFAULT_VERSION, split="all", cache_dir=cache), again)


def test_record_fields(saved, tmp_path):
    """Formula, phase and charge are read, exact and missing values handled, every record has its version."""
    recs = _by_id(load_dataset("atct", path=saved, split="all", cache_dir=tmp_path))
    h2 = recs["1333-74-0*0"]
    assert (h2["formula"], h2["phase"], h2["smiles"], h2["cas"]) == ("H2", "g", "[H][H]", "1333-74-0")
    assert h2["exact"] and h2["hf_298k_uncertainty"] == 0.0 and h2["composition"] == {"H": 2}
    water = recs["7732-18-5*0"]
    assert water["hf_0k"] == -238.928 and water["hf_298k"] == -241.822
    assert water["hf_298k_uncertainty"] == 0.026 and not water["exact"]
    assert water["mass"] == 18.01528 and water["mass_uncertainty"] == 0.00033
    assert math.isnan(recs["7732-18-5*590"]["hf_0k"])
    assert recs["13981-56-9*0"]["phase"] == "g, triplet" and recs["13981-56-9*0"]["total_charge"] == 1.0
    assert recs["2025-01-0*0"]["phase"] == 'g, X 2A"'
    assert recs["13983-20-5*0"]["smiles"] is None
    assert recs["2025-03-0*0"]["composition"] is None and recs["2025-03-0*0"]["total_charge"] == 3.0
    assert recs["2025-04-0*0"]["total_charge"] == -2.0
    assert {r["version"] for r in recs.values()} == {DEFAULT_VERSION}


@pytest.mark.parametrize("units", ["kcal/mol", "eV"])
def test_units(saved, tmp_path, units):
    """Enthalpies and uncertainties are converted from kJ/mol."""
    recs = _by_id(load_dataset("atct", path=saved, split="all", units=units, cache_dir=tmp_path))
    water = recs["7732-18-5*0"]
    assert water["hf_298k"] == pytest.approx(-241.822 * UNITS[units], rel=1e-15)
    assert water["hf_298k_uncertainty"] == pytest.approx(0.026 * UNITS[units], rel=1e-15)
    assert water["mass"] == 18.01528
    if units == "kcal/mol":
        assert water["hf_298k"] == pytest.approx(-57.7969, abs=1e-4)


def test_filters(saved, tmp_path):
    """Phase, charge and element filters select species."""
    def ids(**kw):
        return set(_by_id(load_dataset("atct", path=saved, split="all", cache_dir=tmp_path, **kw)))

    gas = ids(phase="g")
    assert "13981-56-9*0" in gas and "2025-01-0*0" in gas
    assert not {"7732-18-5*590", "14280-30-9*800", "10043-35-3*500"} & gas
    assert ids(phase=["l", "cr,l"]) == {"7732-18-5*590", "10043-35-3*500"}
    assert ids(phase="cr") == {"10043-35-3*500"}
    assert ids(max_abs_charge=0) == {e["ATcT_ID"] for e in ENTRIES if e["charge"] == 0}
    assert ids(elements=["H", "O"]) == {"1333-74-0*0", "7732-18-5*0", "7732-18-5*590", "13981-56-9*0",
                                        "14280-30-9*800", "13983-20-5*0", "2025-02-0*0", "2025-04-0*0"}
    assert ids(elements=[1]) == {"1333-74-0*0", "13983-20-5*0"}
    assert ids(phase="g", max_abs_charge=0, elements=["H", "O"]) == {"1333-74-0*0", "7732-18-5*0",
                                                                      "13983-20-5*0"}


def test_cutoff_leaves_records(saved, tmp_path):
    """Records carry no geometry, so a cutoff returns them unchanged."""
    plain = load_dataset("atct", path=saved, split="all", cache_dir=tmp_path)
    assert _same(load_dataset("atct", split="all", cutoff=5.0, cache_dir=tmp_path), plain)


def test_path_matching_version_and_cached_path(saved, tmp_path):
    """A path with its own version loads, and passing the cached file itself works."""
    load_dataset("atct", path=saved, version=DEFAULT_VERSION, cache_dir=tmp_path)
    cached = tmp_path / "atct" / f"atct_{DEFAULT_VERSION}.json"
    assert len(load_dataset("atct", path=cached, split="all", cache_dir=tmp_path)) == len(ENTRIES)


def test_other_version_selected(tmp_path):
    """A second cached version is selected by its number and listed in order."""
    other = [_entry("7732-18-5*0", "Water", "H2O  (g)", "-238.9", "-241.8", "0.03", version="1.130")]
    load_dataset("atct", path=_write(tmp_path / "old.json", other), cache_dir=tmp_path)
    load_dataset("atct", path=_write(tmp_path / "new.json"), cache_dir=tmp_path)
    _write(tmp_path / "atct" / "atct_1.122x.json", [dict(other[0], ATcT_TN_Version="1.122x")])
    assert available_versions(tmp_path) == ["1.122x", "1.130", DEFAULT_VERSION]
    recs = load_dataset("atct", version="1.130", split="all", cache_dir=tmp_path)
    assert [r["version"] for r in recs] == ["1.130"] and recs[0]["hf_298k"] == -241.8


def test_available_versions_default_cache(tmp_path, monkeypatch):
    """Without a cache_dir the default cache is searched."""
    monkeypatch.setenv("XNN_DATASETS", str(tmp_path))
    assert available_versions() == []
    load_dataset("atct", path=_write(tmp_path / "download.json"))
    assert available_versions() == [DEFAULT_VERSION]


def test_missing_version_explains_download(tmp_path):
    """An uncached version names the cache, the cached versions and the API."""
    with pytest.raises(FileNotFoundError, match="not in the cache") as err:
        load_dataset("atct", version="1.130", cache_dir=tmp_path)
    assert API_URL in str(err.value) and "none" in str(err.value)


def test_version_mismatch(saved, tmp_path):
    """A file of another version is refused, given as a path or found in the cache."""
    with pytest.raises(ValueError, match="not 1.130"):
        load_dataset("atct", path=saved, version="1.130", cache_dir=tmp_path)
    (tmp_path / "atct").mkdir()
    _write(tmp_path / "atct" / "atct_1.130.json")
    with pytest.raises(ValueError, match="not 1.130"):
        load_dataset("atct", version="1.130", cache_dir=tmp_path)


@pytest.mark.parametrize("content,match", [
    ("<html>Just a moment...</html>", "not the JSON species list"),
    (json.dumps({"ATcT_TN_Version": DEFAULT_VERSION}), "not the JSON species list"),
    (json.dumps([]), "not the JSON species list"),
    (json.dumps([{"Name": "Water"}]), "not the JSON species list"),
    (json.dumps([ENTRIES[0], dict(ENTRIES[1], ATcT_TN_Version="1.130")]), "mixes ATcT versions"),
])
def test_bad_files(tmp_path, content, match):
    """Pages that are not one version's species list are refused."""
    bad = tmp_path / "bad.json"
    bad.write_text(content, encoding="utf-8")
    with pytest.raises(ValueError, match=match):
        load_dataset("atct", path=bad, cache_dir=tmp_path)


@pytest.mark.parametrize("kwargs,match", [
    ({"units": "hartree"}, "units must be"),
    ({"split": "train"}, "one split"),
])
def test_invalid_args(saved, tmp_path, kwargs, match):
    """Unknown units and splits raise."""
    with pytest.raises(ValueError, match=match):
        load_dataset("atct", path=saved, cache_dir=tmp_path, **kwargs)
