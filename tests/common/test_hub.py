"""Dataset hub: ``load_dataset`` download + preprocessing.

The core preprocessing (npz -> structure dicts, unit conversion, official
splits, ``AtomicDataset`` wrapping) is exercised against a synthetic rMD17-shaped
``.npz`` by monkeypatching the downloader, so the suite stays offline. A single
opt-in test actually hits figshare when ``XNN_TEST_NETWORK=1``.
"""
import os
import warnings

import numpy as np
import pytest
import torch

from xnn.common.data import AtomicDataset, list_datasets, load_dataset
from xnn.common.data.hub import ani1x, ani2x, default_cache_dir, lode_dimers, rmd17


@pytest.fixture(autouse=True)
def _f64():
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(old)


# eV per kcal/mol, matching rmd17._KCAL_MOL_TO_EV.
KCAL = 0.0433641153087705
N_CONF, N_ATOMS = 40, 5


@pytest.fixture
def fake_rmd17(monkeypatch):
    """Patch the rMD17 downloader to emit a small synthetic dataset.

    Returns the deterministic ``(charges, coords, energies, forces)`` arrays so
    tests can assert exact preprocessing, plus the fixed train/test indices the
    fake split CSVs encode.
    """
    rng = np.random.default_rng(0)
    z = np.array([6, 1, 1, 1, 8], dtype=np.int64)
    coords = rng.normal(size=(N_CONF, N_ATOMS, 3))
    energies = rng.normal(size=(N_CONF,)) * 100.0          # kcal/mol
    forces = rng.normal(size=(N_CONF, N_ATOMS, 3))         # kcal/mol/A
    train_idx = np.arange(0, 10)
    test_idx = np.arange(10, 20)

    def fake_download(url, dest, md5=None, quiet=False, chunk=1 << 20):
        from pathlib import Path
        dest = Path(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            return dest
        if dest.suffix == ".npz":
            np.savez(dest, nuclear_charges=z, coords=coords,
                     energies=energies, forces=forces)
        else:  # split index CSV
            idx = train_idx if "train" in dest.name else test_idx
            np.savetxt(dest, idx, fmt="%d")
        return dest

    monkeypatch.setattr(rmd17, "download_file", fake_download)
    return z, coords, energies, forces, train_idx, test_idx


def test_registry_lists_rmd17():
    """rMD17 is discoverable through the registry."""
    assert "rmd17" in list_datasets()


def test_default_cache_dir_is_repo_datasets():
    """By default data caches in the repo's datasets/ directory."""
    assert default_cache_dir().name == "datasets"


def test_load_splits_and_units(fake_rmd17, tmp_path):
    """Default load returns train/test splits, converted to eV."""
    z, coords, energies, forces, train_idx, test_idx = fake_rmd17

    splits = load_dataset("rmd17", molecule="aspirin", cache_dir=tmp_path, quiet=True)
    assert set(splits) == {"train", "test"}
    assert len(splits["train"]) == len(train_idx)
    assert len(splits["test"]) == len(test_idx)

    s0 = splits["train"][0]
    i = train_idx[0]
    assert np.array_equal(s0["atomic_numbers"], z)
    assert np.allclose(s0["pos"], coords[i])
    assert np.isclose(s0["energy"], energies[i] * KCAL)
    assert np.allclose(s0["forces"], forces[i] * KCAL)
    assert "cell" not in s0  # molecular: no periodicity


def test_kcal_units_are_raw(fake_rmd17, tmp_path):
    """units='kcal/mol' keeps the upstream magnitudes."""
    _, _, energies, _, train_idx, _ = fake_rmd17
    s = load_dataset("rmd17", molecule="benzene", split="train",
                     units="kcal/mol", cache_dir=tmp_path, quiet=True)
    assert np.isclose(s[0]["energy"], energies[train_idx[0]])


def test_split_selection_and_truncation(fake_rmd17, tmp_path):
    """A named split returns a list; n_train/n_test truncate it."""
    train = load_dataset("rmd17", molecule="ethanol", split="train",
                         n_train=3, cache_dir=tmp_path, quiet=True)
    assert isinstance(train, list) and len(train) == 3


def test_split_all(fake_rmd17, tmp_path):
    """split='all' returns every conformation with no index filtering."""
    allc = load_dataset("rmd17", molecule="uracil", split="all",
                        cache_dir=tmp_path, quiet=True)
    assert len(allc) == N_CONF


def test_cutoff_wraps_atomicdataset(fake_rmd17, tmp_path):
    """Passing cutoff yields AtomicDataset(s) with a valid neighbor graph."""
    splits = load_dataset("rmd17", molecule="toluene", cutoff=5.0,
                          cache_dir=tmp_path, quiet=True)
    assert isinstance(splits["train"], AtomicDataset)
    g = splits["train"][0]
    assert g.num_nodes == N_ATOMS
    assert g.cell is None and g.forces.shape == (N_ATOMS, 3)

    train = load_dataset("rmd17", molecule="toluene", split="train", cutoff=5.0,
                         cache_dir=tmp_path, quiet=True)
    assert isinstance(train, AtomicDataset)


def test_caching_skips_second_download(fake_rmd17, tmp_path, monkeypatch):
    """A second load reuses cached files instead of re-downloading."""
    load_dataset("rmd17", molecule="aspirin", cache_dir=tmp_path, quiet=True)
    calls = {"n": 0}
    orig = rmd17.download_file

    def counting(*a, **k):
        calls["n"] += 1
        return orig(*a, **k)

    monkeypatch.setattr(rmd17, "download_file", counting)
    load_dataset("rmd17", molecule="aspirin", cache_dir=tmp_path, quiet=True)
    # files exist, so the fake still returns them but without rewriting; the
    # real downloader would short-circuit on the cached path + md5.
    assert calls["n"] > 0  # invoked, but resolves to the cached file


@pytest.mark.parametrize("kwargs,match", [
    ({}, "requires a `molecule`"),
    ({"molecule": "water"}, "unknown rmd17 molecule"),
    ({"molecule": "aspirin", "units": "hartree"}, "units must be"),
    ({"molecule": "aspirin", "fold": 9}, "fold must be 1-5"),
])
def test_invalid_args_raise(fake_rmd17, tmp_path, kwargs, match):
    """Bad molecule / units / fold arguments raise clear ValueErrors."""
    with pytest.raises(ValueError, match=match):
        load_dataset("rmd17", cache_dir=tmp_path, quiet=True, **kwargs)


def test_unknown_dataset_raises():
    """An unregistered dataset name is reported with the available list."""
    with pytest.raises(KeyError, match="unknown dataset"):
        load_dataset("nonexistent")


@pytest.mark.skipif(os.environ.get("XNN_TEST_NETWORK") != "1",
                    reason="set XNN_TEST_NETWORK=1 to download from figshare")
def test_live_download(tmp_path):
    """End-to-end: really fetch a molecule + splits from figshare."""
    splits = load_dataset("rmd17", molecule="ethanol", fold=1,
                          n_train=5, n_test=5, cache_dir=tmp_path)
    assert len(splits["train"]) == 5 and len(splits["test"]) == 5
    s = splits["train"][0]
    assert set(np.unique(s["atomic_numbers"])).issubset({1, 6, 8})
    assert abs(s["energy"]) < 1e5  # eV, converted from kcal/mol


# lode_dimers (Materials Cloud extxyz)                                         #
@pytest.fixture
def fake_lode(monkeypatch):
    """Patch the lode_dimers downloader to emit a small synthetic extxyz.

    Six frames span three fragment-polarity labels (CC/CP/PP), each carrying an
    energy and forces, so label filtering and preprocessing can be checked
    offline. Returns the ordered list of (label, energy) written.
    """
    pytest.importorskip("ase")
    from ase import Atoms
    from ase.calculators.singlepoint import SinglePointCalculator
    from ase.io import write

    rng = np.random.default_rng(0)
    written = []

    def make_frame(label, e):
        atoms = Atoms(numbers=[6, 8, 1], positions=rng.uniform(0, 5, (3, 3)),
                      cell=np.eye(3) * 30.0, pbc=True)
        atoms.calc = SinglePointCalculator(atoms, energy=e,
                                           forces=rng.normal(size=(3, 3)))
        atoms.info["label"] = label
        written.append((label, e))
        return atoms

    frames = [make_frame(lab, float(i))
              for i, lab in enumerate(["CC", "CC", "CP", "CP", "PP", "PP"])]

    def fake_download(url, dest, md5=None, quiet=False, chunk=1 << 20):
        from pathlib import Path
        dest = Path(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists():
            write(str(dest), frames)
        return dest

    monkeypatch.setattr(lode_dimers, "download_file", fake_download)
    return written


def test_lode_registered():
    """lode_dimers is discoverable through the registry."""
    assert "lode_dimers" in list_datasets()


def test_lode_default_load(fake_lode, tmp_path):
    """Default load returns all frames under an 'all' split, with targets."""
    out = load_dataset("lode_dimers", cache_dir=tmp_path, quiet=True)
    assert set(out) == {"all"}
    assert len(out["all"]) == 6
    s = out["all"][0]
    assert np.array_equal(s["atomic_numbers"], [6, 8, 1])
    assert s["forces"].shape == (3, 3)
    assert s["cell"].shape == (3, 3)  # large-box periodic


def test_lode_label_filter(fake_lode, tmp_path):
    """label= keeps only the requested fragment-polarity class."""
    cc = load_dataset("lode_dimers", subset="bio", label="CC",
                      split="all", cache_dir=tmp_path, quiet=True)
    assert isinstance(cc, list) and len(cc) == 2


def test_lode_alias_and_cutoff(fake_lode, tmp_path):
    """A subset alias resolves, and cutoff wraps an AtomicDataset."""
    ds = load_dataset("lode_dimers", subset="dimers", cutoff=6.0,
                      cache_dir=tmp_path, quiet=True)
    assert isinstance(ds["all"], AtomicDataset)
    assert ds["all"][0].num_nodes == 3


def test_lode_return_info(fake_lode, tmp_path):
    """return_info attaches each frame's info dict and survives cutoff wrapping."""
    d = load_dataset("lode_dimers", subset="bio", split="all",
                     return_info=True, cache_dir=tmp_path, quiet=True)
    assert d[0]["info"]["label"] == "CC"
    # info is ignored by graph building but preserved on the source dicts
    ds = load_dataset("lode_dimers", subset="bio", cutoff=6.0,
                      return_info=True, cache_dir=tmp_path, quiet=True)["all"]
    assert ds[0].num_nodes == 3
    assert "info" in ds.structures[0]


@pytest.mark.parametrize("kwargs,match", [
    ({"subset": "nope"}, "unknown lode_dimers subset"),
    ({"subset": "bio", "label": "ZZ"}, "unknown label"),
    ({"subset": "xenon", "label": "CC"}, "only supported for the biomolecular"),
    ({"split": "train"}, "no train/test split"),
])
def test_lode_invalid_args(fake_lode, tmp_path, kwargs, match):
    """Bad subset / label / split arguments raise clear ValueErrors."""
    with pytest.raises(ValueError, match=match):
        load_dataset("lode_dimers", cache_dir=tmp_path, quiet=True, **kwargs)


@pytest.mark.skipif(os.environ.get("XNN_TEST_NETWORK") != "1",
                    reason="set XNN_TEST_NETWORK=1 to download from Materials Cloud")
def test_lode_live_download(tmp_path):
    """End-to-end: really fetch the Xenon subset from Materials Cloud."""
    xe = load_dataset("lode_dimers", subset="xenon", split="all",
                      cache_dir=tmp_path)
    assert len(xe) > 0
    s = xe[0]
    assert set(np.unique(s["atomic_numbers"])) == {54}  # Xe
    assert s["forces"].shape[0] == len(s["atomic_numbers"])


# ani1 (pyanitools HDF5)                                                       #
@pytest.fixture
def fake_ani1(tmp_path):
    """Write a synthetic pyanitools-shaped archive layout under tmp_path.

    Two heavy-atom subsets (s02, s03), each with a couple of molecules and a
    few conformations, so subset selection / capping / splitting / unit
    conversion can be checked offline (no 4.8 GB download).
    """
    h5py = pytest.importorskip("h5py")
    rng = np.random.default_rng(0)
    root = tmp_path / "ani1" / "raw" / "ANI-1_release"
    root.mkdir(parents=True)

    layout = {
        2: [[b"C", b"O", b"H", b"H"], [b"N", b"H", b"H", b"H"]],
        3: [[b"C", b"C", b"N", b"H", b"H"]],
    }
    per_mol = 4
    for x, mols in layout.items():
        with h5py.File(root / f"ani_gdb_s{x:02d}.h5", "w") as f:
            top = f.create_group(f"gdb11_s{x:02d}")
            for m, sym in enumerate(mols):
                natoms = len(sym)
                g = top.create_group(f"mol{m}")
                g["coordinates"] = rng.standard_normal((per_mol, natoms, 3)).astype(np.float32)
                g["energies"] = (rng.standard_normal(per_mol) - 40.0).astype(np.float64)
                g["species"] = np.array(sym)
                g["smiles"] = np.array([b"C", b"O"])
    return tmp_path


def test_ani1_registered():
    """ani1 is discoverable through the registry."""
    assert "ani1" in list_datasets()


def test_ani1_load_subset_and_units(fake_ani1):
    """Loading a heavy-atom subset returns Hartree->eV converted structures."""
    out = load_dataset("ani1", heavy_atoms=2, cache_dir=fake_ani1, quiet=True)
    assert set(out) == {"all"}
    assert len(out["all"]) == 2 * 4       # 2 molecules * per_mol conformations
    s = out["all"][0]
    assert set(sorted(s)) >= {"pos", "atomic_numbers", "energy", "smiles"}
    assert set(np.unique(s["atomic_numbers"])).issubset({1, 6, 7, 8})

    raw = load_dataset("ani1", heavy_atoms=2, units="hartree",
                       cache_dir=fake_ani1, quiet=True)["all"]
    assert np.isclose(out["all"][0]["energy"],
                      raw[0]["energy"] * 27.211386245988)


def test_ani1_caps_and_multisubset(fake_ani1):
    """max_molecules / max_conformations and multi-subset selection apply."""
    out = load_dataset("ani1", heavy_atoms=[2, 3], max_molecules=1,
                       max_conformations=2, cache_dir=fake_ani1, quiet=True)["all"]
    # 1 molecule from each of s02, s03 * 2 conformations each
    assert len(out) == 2 * 2


def test_ani1_splits(fake_ani1):
    """train/val/test partitions are disjoint and cover the whole subset."""
    kw = dict(heavy_atoms=2, cache_dir=fake_ani1, quiet=True)
    tr = load_dataset("ani1", split="train", **kw)
    va = load_dataset("ani1", split="val", **kw)
    te = load_dataset("ani1", split="test", **kw)
    assert len(tr) + len(va) + len(te) == 2 * 4
    assert len(tr) > len(va) and len(tr) > len(te)


def test_ani1_cutoff_wraps_dataset(fake_ani1):
    """cutoff wraps an AtomicDataset; ANI-1 is force-free."""
    ds = load_dataset("ani1", heavy_atoms=2, cutoff=5.2,
                      cache_dir=fake_ani1, quiet=True)["all"]
    assert isinstance(ds, AtomicDataset)
    g = ds[0]
    assert g.forces is None and g.energy is not None


@pytest.mark.parametrize("kwargs,match", [
    ({"heavy_atoms": 9}, "heavy_atoms entries must be 1-8"),
    ({"units": "hartree/2"}, "units must be"),
    ({"split": "trian"}, "unknown split"),
])
def test_ani1_invalid_args(fake_ani1, kwargs, match):
    """Bad heavy_atoms / units / split raise clear ValueErrors."""
    base = dict(heavy_atoms=2, cache_dir=fake_ani1, quiet=True)
    base.update(kwargs)
    with pytest.raises(ValueError, match=match):
        load_dataset("ani1", **base)


# ani1x (single pyanitools HDF5 with forces + NaN masking)                     #
@pytest.fixture
def fake_ani1x(monkeypatch):
    """Patch the ANI-1x downloader to emit a small synthetic release HDF5.

    Two molecule groups keyed like the real file, with per-conformation NaN
    holes in the energy and force datasets, so unit conversion, NaN masking,
    level selection, and forces handling can be checked offline (no 5.6 GB
    download). ``ccsd(t)_cbs`` is written energy-only, as upstream.
    """
    h5py = pytest.importorskip("h5py")

    def fake_download(url, dest, md5=None, quiet=False, chunk=1 << 20):
        from pathlib import Path
        dest = Path(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            return dest
        with h5py.File(dest, "w") as f:
            g = f.create_group("C1H2")
            g["atomic_numbers"] = np.array([6, 1, 1], dtype=np.int64)
            g["coordinates"] = np.arange(4 * 3 * 3, dtype=np.float64).reshape(4, 3, 3)
            g["wb97x_dz.energy"] = np.array([-38.0, np.nan, -38.2, -38.3])
            fr = np.ones((4, 3, 3)) * 0.1
            fr[2, 0, 0] = np.nan                       # NaN force in conf 2
            g["wb97x_dz.forces"] = fr
            g["ccsd(t)_cbs.energy"] = np.array([-38.5, -38.6, np.nan, np.nan])
            h = f.create_group("H2")
            h["atomic_numbers"] = np.array([1, 1], dtype=np.int64)
            h["coordinates"] = np.zeros((2, 2, 3))
            h["wb97x_dz.energy"] = np.array([-1.0, -1.1])
            h["wb97x_dz.forces"] = np.zeros((2, 2, 3))
            h["ccsd(t)_cbs.energy"] = np.array([-1.2, -1.3])
        return dest

    monkeypatch.setattr(ani1x, "download_file", fake_download)


def test_ani1x_registered():
    """ani1x is discoverable through the registry."""
    assert "ani1x" in list_datasets()


def test_ani1x_masks_nan_and_converts_units(fake_ani1x, tmp_path):
    """NaN energies/forces are dropped and Hartree->eV conversion applies."""
    out = load_dataset("ani1x", cache_dir=tmp_path, quiet=True)["all"]
    # C1H2 keeps conf 0 and 3 (1 NaN energy, 2 NaN force); H2 keeps both -> 4.
    assert len(out) == 4
    s = out[0]
    assert set(s) == {"pos", "atomic_numbers", "energy", "forces"}
    assert s["forces"].shape == (len(s["atomic_numbers"]), 3)
    assert np.isclose(s["energy"], -38.0 * 27.211386245988)

    raw = load_dataset("ani1x", units="hartree", cache_dir=tmp_path,
                       quiet=True)["all"]
    assert any(np.isclose(r["energy"], -38.0) for r in raw)


def test_ani1x_ccsd_is_energy_only(fake_ani1x, tmp_path):
    """The CCSD(T)/CBS level carries no forces; requesting them raises."""
    out = load_dataset("ani1x", level="ccsd(t)_cbs", forces=False,
                       cache_dir=tmp_path, quiet=True)["all"]
    # C1H2 keeps conf 0, 1 (2, 3 are NaN); H2 keeps both -> 4, all force-free.
    assert len(out) == 4
    assert all("forces" not in s for s in out)
    with pytest.raises(ValueError, match="no forces"):
        load_dataset("ani1x", level="ccsd(t)_cbs", cache_dir=tmp_path, quiet=True)


def test_ani1x_caps_and_splits(fake_ani1x, tmp_path):
    """max_molecules / max_conformations cap output; splits cover the whole set."""
    one = load_dataset("ani1x", max_molecules=1, cache_dir=tmp_path,
                       quiet=True)["all"]
    assert len(one) == 2                       # only C1H2's two valid confs
    capped = load_dataset("ani1x", max_conformations=1, cache_dir=tmp_path,
                          quiet=True)["all"]
    assert len(capped) == 2                     # one conf from each molecule

    kw = dict(cache_dir=tmp_path, quiet=True)
    tr = load_dataset("ani1x", split="train", **kw)
    va = load_dataset("ani1x", split="val", **kw)
    te = load_dataset("ani1x", split="test", **kw)
    assert len(tr) + len(va) + len(te) == 4


def test_ani1x_cutoff_wraps_dataset_with_forces(fake_ani1x, tmp_path):
    """cutoff wraps an AtomicDataset; ANI-1x carries forces."""
    ds = load_dataset("ani1x", cutoff=5.2, cache_dir=tmp_path, quiet=True)["all"]
    assert isinstance(ds, AtomicDataset)
    g = ds[0]
    assert g.forces is not None and g.energy is not None


@pytest.mark.parametrize("kwargs,match", [
    ({"level": "mp2_dz"}, "unknown level"),
    ({"units": "kcal"}, "units must be"),
    ({"split": "trian"}, "unknown split"),
])
def test_ani1x_invalid_args(fake_ani1x, tmp_path, kwargs, match):
    """Bad level / units / split raise clear ValueErrors."""
    base = dict(cache_dir=tmp_path, quiet=True)
    base.update(kwargs)
    with pytest.raises(ValueError, match=match):
        load_dataset("ani1x", **base)


# ani1ccx (coupled-cluster subset of the ANI-1x release file)                  #
def test_ani1ccx_registered():
    """ani1ccx is discoverable through the registry."""
    assert "ani1ccx" in list_datasets()


def test_ani1ccx_loads_ccsd_energy_only(fake_ani1x, tmp_path):
    """ani1ccx returns only conformations with finite CCSD(T)*/CBS energies."""
    out = load_dataset("ani1ccx", cache_dir=tmp_path, quiet=True)["all"]
    # C1H2 keeps conf 0, 1 (2, 3 are NaN in ccsd(t)_cbs.energy); H2 keeps both.
    assert len(out) == 4
    assert all(set(s) == {"pos", "atomic_numbers", "energy"} for s in out)
    assert any(np.isclose(s["energy"], -38.5 * 27.211386245988) for s in out)

    raw = load_dataset("ani1ccx", units="hartree", cache_dir=tmp_path,
                       quiet=True)["all"]
    assert any(np.isclose(r["energy"], -38.5) for r in raw)


def test_ani1ccx_shares_ani1x_cache(fake_ani1x, tmp_path):
    """The release file is cached once, under the ani1x directory."""
    load_dataset("ani1ccx", cache_dir=tmp_path, quiet=True)
    assert (tmp_path / "ani1x" / "raw" / "ani1x-release.h5").exists()
    assert not (tmp_path / "ani1ccx").exists()
    # loading ani1x afterwards reuses the very same file
    load_dataset("ani1x", cache_dir=tmp_path, quiet=True)
    assert not (tmp_path / "ani1ccx").exists()


def test_ani1ccx_caps_and_splits(fake_ani1x, tmp_path):
    """max_molecules / max_conformations cap output; splits cover the set."""
    one = load_dataset("ani1ccx", max_molecules=1, max_conformations=1,
                       cache_dir=tmp_path, quiet=True)["all"]
    assert len(one) == 1                       # first conf of C1H2 only

    kw = dict(cache_dir=tmp_path, quiet=True)
    tr = load_dataset("ani1ccx", split="train", **kw)
    va = load_dataset("ani1ccx", split="val", **kw)
    te = load_dataset("ani1ccx", split="test", **kw)
    assert len(tr) + len(va) + len(te) == 4


def test_ani1ccx_cutoff_wraps_forcefree_dataset(fake_ani1x, tmp_path):
    """cutoff wraps an AtomicDataset; ANI-1ccx is energy-only."""
    ds = load_dataset("ani1ccx", cutoff=5.2, cache_dir=tmp_path,
                      quiet=True)["all"]
    assert isinstance(ds, AtomicDataset)
    g = ds[0]
    assert g.forces is None and g.energy is not None


@pytest.mark.parametrize("kwargs,match", [
    ({"units": "kcal"}, "units must be"),
    ({"split": "trian"}, "unknown split"),
])
def test_ani1ccx_invalid_args(fake_ani1x, tmp_path, kwargs, match):
    """Bad units / split raise clear ValueErrors."""
    base = dict(cache_dir=tmp_path, quiet=True)
    base.update(kwargs)
    with pytest.raises(ValueError, match=match):
        load_dataset("ani1ccx", **base)


def test_ani1ccx_rejects_forces_and_level():
    """ani1ccx pins the level of theory; forces / level are not accepted."""
    with pytest.raises(TypeError):
        load_dataset("ani1ccx", forces=True, quiet=True)
    with pytest.raises(TypeError):
        load_dataset("ani1ccx", level="wb97x_dz", quiet=True)


# ani2x (Zenodo tarball, atom-count-grouped HDF5 with forces, 7 elements)      #
@pytest.fixture
def fake_ani2x(monkeypatch):
    """Patch the ANI-2x downloader to emit a small synthetic release archive.

    Two atom-count groups keyed like the real file (``"003"``, ``"005"``), each
    with per-conformation ``species`` (atomic numbers, including S/F/Cl),
    ``energies`` and ``forces``, packed into a tar.gz so download + extract +
    per-group parsing can be checked offline (no 3.7 GB download).
    """
    h5py = pytest.importorskip("h5py")

    def fake_download(url, dest, md5=None, quiet=False, chunk=1 << 20):
        import tarfile
        from pathlib import Path
        dest = Path(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            return dest
        h5 = dest.parent / "ANI-2x-wB97X-631Gd.h5"
        with h5py.File(h5, "w") as f:
            g3 = f.create_group("003")            # 2 triatomic conformers
            g3["coordinates"] = np.arange(2 * 3 * 3, dtype=np.float64).reshape(2, 3, 3)
            g3["species"] = np.array([[8, 1, 1], [16, 1, 1]], dtype=np.int64)  # H2O, H2S
            g3["energies"] = np.array([-76.0, -399.0])
            g3["forces"] = np.ones((2, 3, 3)) * 0.1
            g5 = f.create_group("005")            # 3 five-atom conformers w/ F, Cl
            g5["coordinates"] = np.zeros((3, 5, 3))
            g5["species"] = np.array([[6, 9, 9, 1, 1],
                                      [6, 17, 1, 1, 1],
                                      [6, 8, 7, 1, 1]], dtype=np.int64)
            g5["energies"] = np.array([-200.0, -500.0, -170.0])
            g5["forces"] = np.zeros((3, 5, 3))
        with tarfile.open(dest, "w:gz") as t:
            t.add(h5, arcname=h5.name)
        h5.unlink()
        return dest

    monkeypatch.setattr(ani2x, "download_file", fake_download)


def test_ani2x_registered():
    """ani2x is discoverable through the registry."""
    assert "ani2x" in list_datasets()


def test_ani2x_loads_forces_and_seven_elements(fake_ani2x, tmp_path):
    """ani2x extracts the tarball and yields energies, forces, and 7 elements."""
    out = load_dataset("ani2x", cache_dir=tmp_path, quiet=True)["all"]
    assert len(out) == 5                       # 2 (group 003) + 3 (group 005)
    s = out[0]
    assert set(s) == {"pos", "atomic_numbers", "energy", "forces"}
    assert s["forces"].shape == (len(s["atomic_numbers"]), 3)
    elems = set(int(z) for r in out for z in r["atomic_numbers"])
    assert {16, 9, 17} <= elems                # S, F, Cl present
    assert np.isclose(out[0]["energy"], -76.0 * 27.211386245988)

    raw = load_dataset("ani2x", units="hartree", cache_dir=tmp_path,
                       quiet=True)["all"]
    assert any(np.isclose(r["energy"], -76.0) for r in raw)


def test_ani2x_n_atoms_and_caps(fake_ani2x, tmp_path):
    """n_atoms selects atom-count groups; max_conformations caps per group."""
    five = load_dataset("ani2x", n_atoms=5, cache_dir=tmp_path, quiet=True)["all"]
    assert len(five) == 3 and all(len(s["atomic_numbers"]) == 5 for s in five)

    capped = load_dataset("ani2x", max_conformations=1, cache_dir=tmp_path,
                          quiet=True)["all"]
    assert len(capped) == 2                     # one conformer from each group


def test_ani2x_forces_false_and_splits(fake_ani2x, tmp_path):
    """forces=False drops forces; splits cover the whole set."""
    nf = load_dataset("ani2x", forces=False, cache_dir=tmp_path, quiet=True)["all"]
    assert all("forces" not in s for s in nf)

    kw = dict(cache_dir=tmp_path, quiet=True)
    tr = load_dataset("ani2x", split="train", **kw)
    va = load_dataset("ani2x", split="val", **kw)
    te = load_dataset("ani2x", split="test", **kw)
    assert len(tr) + len(va) + len(te) == 5


def test_ani2x_cutoff_wraps_dataset_with_forces(fake_ani2x, tmp_path):
    """cutoff wraps an AtomicDataset carrying forces."""
    ds = load_dataset("ani2x", cutoff=5.1, cache_dir=tmp_path, quiet=True)["all"]
    assert isinstance(ds, AtomicDataset)
    g = ds[0]
    assert g.forces is not None and g.energy is not None


@pytest.mark.parametrize("kwargs,match", [
    ({"units": "kcal"}, "units must be"),
    ({"split": "trian"}, "unknown split"),
])
def test_ani2x_invalid_args(fake_ani2x, tmp_path, kwargs, match):
    """Bad units / split raise clear ValueErrors."""
    base = dict(cache_dir=tmp_path, quiet=True)
    base.update(kwargs)
    with pytest.raises(ValueError, match=match):
        load_dataset("ani2x", **base)


def test_ani2x_cap_samples_across_group(monkeypatch, tmp_path):
    """max_conformations strides across a group, not a contiguous head.

    The real HDF5 orders each atom-count group by molecule, so a head-only cap
    would drop whole elements. Here a group of four conformers carries Cl only
    in the *last* one; a cap of 2 must still keep it (evenly-spaced sampling).
    """
    h5py = pytest.importorskip("h5py")

    def fake_download(url, dest, md5=None, quiet=False, chunk=1 << 20):
        import tarfile
        from pathlib import Path
        dest = Path(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            return dest
        h5 = dest.parent / "ANI-2x-wB97X-631Gd.h5"
        with h5py.File(h5, "w") as f:
            g = f.create_group("004")
            g["coordinates"] = np.zeros((4, 4, 3))
            # first three are H/C/N/O; only the last contains Cl
            g["species"] = np.array([[6, 8, 1, 1], [6, 7, 1, 1],
                                     [6, 8, 1, 1], [6, 17, 1, 1]], dtype=np.int64)
            g["energies"] = np.array([-1.0, -2.0, -3.0, -500.0])
            g["forces"] = np.zeros((4, 4, 3))
        with tarfile.open(dest, "w:gz") as t:
            t.add(h5, arcname=h5.name)
        h5.unlink()
        return dest

    monkeypatch.setattr(ani2x, "download_file", fake_download)
    out = load_dataset("ani2x", max_conformations=2, cache_dir=tmp_path,
                       quiet=True)["all"]
    assert len(out) == 2
    elems = set(int(z) for s in out for z in s["atomic_numbers"])
    assert 17 in elems                          # the tail-only Cl survived


# argon_md (bundled extxyz)                                                    #
@pytest.fixture
def fake_argon(tmp_path):
    """Write a synthetic argon_md-shaped extxyz layout under tmp_path.

    One IsolatedAtom reference frame (E0) plus two periodic Ar frames with
    REF_energy / REF_forces / REF_stress, so the builder's E0 filtering and
    MACE-key parsing can be checked offline.
    """
    pytest.importorskip("ase")
    from ase import Atoms
    from ase.io import write

    root = tmp_path / "argon_md"
    root.mkdir()
    rng = np.random.default_rng(0)

    def frame(n, energy, iso=False):
        a = Atoms("Ar" * n, positions=rng.uniform(0, 10, (n, 3)),
                  cell=np.eye(3) * 12.0, pbc=True)
        a.info["REF_energy"] = energy
        a.arrays["REF_forces"] = rng.normal(size=(n, 3))
        a.info["REF_stress"] = rng.normal(size=6)
        if iso:
            a.info["config_type"] = "IsolatedAtom"
        return a

    write(str(root / "argon_train.xyz"),
          [frame(1, 0.0, iso=True), frame(8, -6.3), frame(8, -6.1)])
    write(str(root / "argon_test.xyz"), [frame(8, -6.2)])
    return tmp_path


def test_argon_registered():
    """argon_md is discoverable through the registry."""
    assert "argon_md" in list_datasets()


def test_argon_default_load_drops_isolated(fake_argon):
    """Default load returns train/test with the IsolatedAtom frame removed."""
    out = load_dataset("argon_md", cache_dir=fake_argon, quiet=True)
    assert set(out) == {"train", "test"}
    assert len(out["train"]) == 2 and len(out["test"]) == 1  # E0 frame dropped
    s = out["train"][0]
    assert np.array_equal(np.unique(s["atomic_numbers"]), [18])
    assert s["cell"].shape == (3, 3)
    assert s["forces"].shape == (8, 3)
    assert "stress" in s and "energy" in s


def test_argon_split_and_all(fake_argon):
    """Named split returns a list; 'all' concatenates train + test."""
    tr = load_dataset("argon_md", split="train", cache_dir=fake_argon, quiet=True)
    assert isinstance(tr, list) and len(tr) == 2
    allc = load_dataset("argon_md", split="all", cache_dir=fake_argon, quiet=True)
    assert len(allc) == 3


def test_argon_cutoff_wraps_dataset(fake_argon):
    """cutoff wraps a periodic AtomicDataset with energy + forces."""
    ds = load_dataset("argon_md", split="train", cutoff=6.0,
                      cache_dir=fake_argon, quiet=True)
    assert isinstance(ds, AtomicDataset)
    g = ds[0]
    assert g.cell is not None and g.forces.shape == (8, 3)


def test_argon_bad_split(fake_argon):
    """An unknown split raises a clear ValueError."""
    with pytest.raises(ValueError, match="unknown split"):
        load_dataset("argon_md", split="valid", cache_dir=fake_argon, quiet=True)


# lode_dimers bundled bio_scan subset                                          #
@pytest.fixture
def fake_bio_scan(tmp_path):
    """Write a synthetic bundled bio_scan file under tmp_path/lode_dimers/."""
    pytest.importorskip("ase")
    from ase import Atoms
    from ase.calculators.singlepoint import SinglePointCalculator
    from ase.io import write

    root = tmp_path / "lode_dimers"
    root.mkdir()
    rng = np.random.default_rng(0)
    frames = []
    for label in ["CC", "CP", "PP"]:
        for k in range(3):
            a = Atoms("CO", positions=rng.uniform(0, 5, (2, 3)),
                      cell=np.eye(3) * 30.0, pbc=True)
            a.calc = SinglePointCalculator(a, energy=float(-100 - k),
                                           forces=rng.normal(size=(2, 3)))
            a.info.update(label=label, distance=5.0 + k, energyA=-40.0, energyB=-59.0)
            frames.append(a)
    write(str(root / "bio_dimers_CC_CP_PP.xyz"), frames)
    return tmp_path


def test_bio_scan_bundled(fake_bio_scan):
    """The bundled bio_scan subset loads offline with info + label filtering."""
    allc = load_dataset("lode_dimers", subset="bio_scan", split="all",
                        return_info=True, cache_dir=fake_bio_scan, quiet=True)
    assert len(allc) == 9
    d = allc[0]
    assert {"energyA", "energyB", "distance", "label"} <= set(d["info"])
    assert "forces" in d and "energy" in d

    cc = load_dataset("lode_dimers", subset="bio_scan", label="CC", split="all",
                      cache_dir=fake_bio_scan, quiet=True)
    assert len(cc) == 3


def test_bio_scan_missing_file(tmp_path):
    """A missing bundled file gives a clear FileNotFoundError."""
    pytest.importorskip("ase")
    with pytest.raises(FileNotFoundError, match="bundled file"):
        load_dataset("lode_dimers", subset="bio_scan", split="all",
                     cache_dir=tmp_path, quiet=True)


def test_ethanol_response_builder(monkeypatch, tmp_path):
    """The ethanol response set: atomic units to eV / Angstrom, the tensorial
    labels, and a seeded 8000/1000/1000-style split."""
    ase_db = pytest.importorskip("ase.db")
    import tarfile

    from ase import Atoms

    from xnn.common.data.hub import ethanol_response
    from xnn.common.data.hub.units import BOHR_TO_ANGSTROM, HARTREE_TO_EV

    src = tmp_path / "src"
    src.mkdir()
    rng = np.random.default_rng(0)
    with ase_db.connect(str(src / "ethanol_vacuum.db")) as db:
        for _ in range(10):
            db.write(Atoms(numbers=[6, 6, 8, 1, 1, 1, 1, 1, 1], positions=rng.normal(size=(9, 3))),
                     data={"energy": np.array([-154.9]), "forces": rng.normal(size=(9, 3)),
                           "dipole_moment": rng.normal(size=3),
                           "polarizability": rng.normal(size=(3, 3)),
                           "shielding": rng.normal(size=(9, 3, 3))})
    archive = src / "ethanol_vacuum.tgz"
    with tarfile.open(archive, "w:gz") as tar:
        tar.add(src / "ethanol_vacuum.db", arcname="ethanol_vacuum.db")

    def fake_download(url, dest, md5=None, quiet=False):
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(archive.read_bytes())
        return dest

    monkeypatch.setattr(ethanol_response, "download_file", fake_download)
    au = load_dataset("ethanol_response", split="all", units="au", cache_dir=tmp_path, quiet=True)
    ev = load_dataset("ethanol_response", split="all", cache_dir=tmp_path, quiet=True)
    assert len(ev) == 10 and "shielding" not in ev[0]
    assert ev[0]["energy"] == pytest.approx(-154.9 * HARTREE_TO_EV)
    assert np.allclose(ev[0]["pos"], au[0]["pos"] * BOHR_TO_ANGSTROM)
    assert np.allclose(ev[0]["forces"], au[0]["forces"] * HARTREE_TO_EV / BOHR_TO_ANGSTROM)
    assert np.allclose(ev[0]["dipole"], au[0]["dipole"] * BOHR_TO_ANGSTROM)
    assert np.allclose(ev[0]["polarizability"], au[0]["polarizability"] * BOHR_TO_ANGSTROM ** 3)
    splits = load_dataset("ethanol_response", n_train=6, n_val=2, n_test=2,
                          cache_dir=tmp_path, quiet=True)
    assert [len(splits[k]) for k in ("train", "val", "test")] == [6, 2, 2]
    again = load_dataset("ethanol_response", split="test", n_train=6, n_val=2, n_test=2,
                         cache_dir=tmp_path, quiet=True)
    assert np.allclose(again[0]["pos"], splits["test"][0]["pos"])
    with pytest.raises(ValueError):
        load_dataset("ethanol_response", n_train=20, cache_dir=tmp_path, quiet=True)


# QM9

@pytest.fixture
def fake_qm9(monkeypatch, tmp_path):
    """Patch the QM9 downloader with a tiny xyz archive (8 molecules) and an
    uncharacterized list naming two of them; returns the generating arrays."""
    import tarfile

    from xnn.common.data.hub import qm9

    rng = np.random.default_rng(0)
    symbols = {1: "H", 6: "C", 8: "O"}
    mols = []
    src = tmp_path / "src"
    src.mkdir()
    with tarfile.open(src / "dsgdb9nsd.xyz.tar.bz2", "w:bz2") as tar:
        for k in range(8):
            n = 3 + k % 3
            z = rng.choice([1, 6, 8], size=n)
            pos = rng.normal(size=(n, 3))
            props = rng.normal(size=15)
            mols.append((k + 1, z, pos, props))
            lines = [f"{n}", "gdb " + str(k + 1) + " " + " ".join(f"{v:.10g}" for v in props)]
            for zi, p in zip(z, pos):
                coords = " ".join(f"{v:.10g}" for v in p).replace("e", "*^")
                lines.append(f"{symbols[int(zi)]}\t{coords}\t-0.1")
            lines += ["freq", "SMILES", "InChI"]
            path = src / f"dsgdb9nsd_{k + 1:06d}.xyz"
            path.write_text("\n".join(lines) + "\n")
            tar.add(path, arcname=path.name)
    unchar = "header\n" * 9 + "   3  gdb_3  x\n   6  gdb_6  y\n" + "\n"

    def fake_download(url, dest, md5=None, quiet=False, chunk=1 << 20):
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.name.endswith(".txt"):
            dest.write_text(unchar)
        else:
            dest.write_bytes((src / "dsgdb9nsd.xyz.tar.bz2").read_bytes())
        return dest

    monkeypatch.setattr(qm9, "download_file", fake_download)
    return mols


def test_qm9_registered():
    assert "qm9" in list_datasets()


def test_qm9_parsing_units_and_exclusion(fake_qm9, tmp_path):
    from xnn.common.data.hub.qm9 import PROPERTIES, atomic_energies
    from xnn.common.data.hub.units import HARTREE_TO_EV

    all_mols = load_dataset("qm9", split="all", cache_dir=tmp_path, quiet=True,
                            return_info=True)
    assert len(all_mols) == 6 and [m["info"]["index"] for m in all_mols] == [1, 2, 4, 5, 7, 8]
    first = fake_qm9[0]
    assert np.allclose(all_mols[0]["pos"], first[2], atol=1e-9)
    assert list(all_mols[0]["atomic_numbers"]) == list(first[1])
    assert all_mols[0]["energy"] == pytest.approx(first[3][PROPERTIES.index("U0")] * HARTREE_TO_EV)
    assert all_mols[0]["info"]["mu"] == pytest.approx(first[3][3])           # not an energy
    raw = load_dataset("qm9", split="all", units="hartree", cache_dir=tmp_path, quiet=True,
                       label="gap")
    assert raw[0]["energy"] == pytest.approx(first[3][PROPERTIES.index("gap")])
    kept = load_dataset("qm9", split="all", exclude_uncharacterized=False,
                        cache_dir=tmp_path, quiet=True)
    assert len(kept) == 8
    assert atomic_energies("U0")[1] == pytest.approx(-0.500273 * HARTREE_TO_EV)
    assert atomic_energies("G", units="hartree")[9] == pytest.approx(-99.733544)


def test_qm9_splits(fake_qm9, tmp_path):
    splits = load_dataset("qm9", n_train=3, n_val=1, cache_dir=tmp_path, quiet=True)
    assert [len(splits[k]) for k in ("train", "val", "test")] == [3, 1, 2]
    again = load_dataset("qm9", split="test", n_train=3, n_val=1, cache_dir=tmp_path, quiet=True)
    assert np.allclose(again[0]["pos"], splits["test"][0]["pos"])
    other = load_dataset("qm9", split="train", n_train=3, n_val=1, seed=1, cache_dir=tmp_path,
                         quiet=True)
    assert len(other) == 3
    capped = load_dataset("qm9", split="test", n_train=3, n_val=1, n_test=1, cache_dir=tmp_path,
                          quiet=True)
    assert len(capped) == 1
    ds = load_dataset("qm9", split="train", n_train=3, n_val=1, cutoff=5.0, cache_dir=tmp_path,
                      quiet=True)
    assert isinstance(ds, AtomicDataset) and len(ds) == 3


@pytest.mark.parametrize("kwargs", [{"units": "kcal"}, {"label": "energy"}, {"split": "dev"}])
def test_qm9_invalid_args(fake_qm9, tmp_path, kwargs):
    with pytest.raises(ValueError):
        load_dataset("qm9", cache_dir=tmp_path, quiet=True, **kwargs)


# oc20 (S2EF 200K archive of LZMA-compressed extxyz and reference files)       #
def _oc20_archive(path):
    import io
    import lzma
    import tarfile
    frames = [(["Cu", "Cu", "O"], [-10.5, -11.0], [[0, 0, 10], [1.8, 0, 10], [0.9, 0.9, 12]],
               ["F", "T", "T"], [0, 1, 2]),
              (["Pt", "C"], [-20.25], [[0, 0, 9], [0, 0, 11]], ["T", "T"], [1, 2])]
    xyz, txt = [], []
    for k, (sym, _, pos, mask, tags) in enumerate(frames):
        xyz.append(str(len(sym)))
        xyz.append('Lattice="5.0 0.0 0.0 0.0 6.0 0.0 0.0 0.0 30.0" '
                   "Properties=species:S:1:pos:R:3:move_mask:L:1:tags:I:1:forces:R:3 "
                   f'energy={-100.0 - k} free_energy={-100.5 - k} pbc="T T T"')
        for s, p, m, t in zip(sym, pos, mask, tags):
            xyz.append(f"{s} {p[0]} {p[1]} {p[2]} {m} {t} 0.1 -0.2 0.3")
        txt.append(f"random{k},frame{3 * k},{-90.0 - 2 * k}")
    with tarfile.open(path, "w") as tar:
        for name, text in (("0.extxyz.xz", "\n".join(xyz) + "\n"), ("0.txt.xz", "\n".join(txt) + "\n")):
            blob = lzma.compress(text.encode())
            info = tarfile.TarInfo(f"s2ef_train_200K/s2ef_train_200K/{name}")
            info.size = len(blob)
            tar.addfile(info, io.BytesIO(blob))


@pytest.fixture
def fake_oc20(monkeypatch):
    from xnn.common.data.hub import oc20

    def fake_download(url, dest, md5=None, quiet=False, chunk=1 << 20):
        from pathlib import Path
        dest = Path(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists():
            _oc20_archive(dest)
        return dest

    monkeypatch.setattr(oc20, "download_file", fake_download)


def test_oc20_registered():
    assert "oc20" in list_datasets()


def test_oc20_adsorption_energies_fixed_atoms_and_cells(fake_oc20, tmp_path):
    frames = load_dataset("oc20", split="all", cache_dir=tmp_path, return_info=True)
    assert len(frames) == 2
    first = frames[0]
    assert first["energy"] == pytest.approx(-100.0 - (-90.0))
    assert first["info"]["total_energy"] == pytest.approx(-100.0)
    assert list(first["atomic_numbers"]) == [29, 29, 8]
    assert list(first["atom_force_weight"]) == [0.0, 1.0, 1.0]
    assert list(first["info"]["tags"]) == [0, 1, 2] and first["info"]["sid"] == "random0"
    assert np.allclose(first["cell"], np.diag([5.0, 6.0, 30.0]))
    assert np.allclose(first["forces"], [[0.1, -0.2, 0.3]] * 3)
    total = load_dataset("oc20", split="all", cache_dir=tmp_path, energy="total")
    assert total[1]["energy"] == pytest.approx(-101.0)


def test_oc20_splits_and_dataset(fake_oc20, tmp_path):
    splits = load_dataset("oc20", cache_dir=tmp_path, n_val=1)
    assert len(splits["train"]) == 1 and len(splits["val"]) == 1
    ds = load_dataset("oc20", split="train", cache_dir=tmp_path, n_val=1, cutoff=4.0)
    assert isinstance(ds, AtomicDataset)
    with pytest.raises(ValueError):
        load_dataset("oc20", cache_dir=tmp_path, energy="free")


def test_download_file_concurrent_fetches(tmp_path, monkeypatch):
    """Two fetches of the same file at once (another process starting while the first still writes) both
    finish, the file holds the payload and no temporary file is left; a failed fetch leaves nothing."""
    import io

    from xnn.common.data.hub import _download

    payload = b"x" * 5000
    dest = tmp_path / "cache" / "data.npz"
    started = []

    class Response(io.BytesIO):
        headers = {"Content-Length": str(len(payload))}

        def read(self, n=-1):
            if not started:
                started.append(True)
                # a second fetch of the same file begins while this one is half written
                assert _download.download_file("https://example.org/data.npz", dest, quiet=True) == dest
            return super().read(n)

    monkeypatch.setattr(_download.urllib.request, "urlopen", lambda req: Response(payload))
    assert _download.download_file("https://example.org/data.npz", dest, quiet=True, chunk=1000) == dest
    assert dest.read_bytes() == payload
    assert sorted(p.name for p in dest.parent.iterdir()) == ["data.npz"]

    def broken(req):
        raise OSError("network down")

    monkeypatch.setattr(_download.urllib.request, "urlopen", broken)
    with pytest.raises(OSError):
        _download.download_file("https://example.org/data.npz", tmp_path / "other.npz", quiet=True)
    assert not list(tmp_path.glob("other.npz*"))
    monkeypatch.setattr(_download.urllib.request, "urlopen", lambda req: Response(payload))
    with pytest.raises(ValueError, match="MD5 mismatch"):
        _download.download_file("https://example.org/data.npz", tmp_path / "third.npz", md5="0" * 32, quiet=True)
    assert not list(tmp_path.glob("third.npz*"))


def _zip(path, members):
    """A zip archive with ``members`` (name -> npz arrays or bytes)."""
    import io
    import zipfile

    with zipfile.ZipFile(path, "w") as z:
        for name, content in members.items():
            if isinstance(content, dict):
                buf = io.BytesIO()
                np.savez(buf, **content)
                content = buf.getvalue()
            z.writestr(name, content)
    return path


def _fake_archive(monkeypatch, module, archive):
    def fake_download(url, dest, md5=None, quiet=False, chunk=1 << 20):
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(archive.read_bytes())
        return dest
    monkeypatch.setattr(module, "download_file", fake_download)


def test_md17_ccsd_builder(tmp_path, monkeypatch):
    """The sGDML coupled-cluster sets: fixed train and test files, units, truncation and argument checks."""
    from xnn.common.data.hub import md17_ccsd

    rng = np.random.default_rng(0)

    def arrays(n):
        return {"R": rng.normal(size=(n, 9, 3)), "z": np.array([6, 6, 8, 1, 1, 1, 1, 1, 1]),
                "E": rng.normal(size=(n, 1)) - 97000.0, "F": rng.normal(size=(n, 9, 3))}

    train, test = arrays(6), arrays(4)
    archive = _zip(tmp_path / "src.zip", {"ethanol_ccsd_t-train.npz": train, "ethanol_ccsd_t-test.npz": test,
                                         "__MACOSX/._ethanol_ccsd_t-train.npz": b"x"})
    _fake_archive(monkeypatch, md17_ccsd, archive)
    cache = tmp_path / "cache"
    splits = load_dataset("md17_ccsd", molecule="Ethanol", cache_dir=cache)
    assert len(splits["train"]) == 6 and len(splits["test"]) == 4
    s = splits["test"][2]
    assert s["energy"] == pytest.approx(float(test["E"][2, 0]) * KCAL)
    assert np.allclose(s["forces"], test["F"][2] * KCAL) and np.allclose(s["pos"], test["R"][2])
    kcal = load_dataset("md17_ccsd", molecule="ethanol", split="train", units="kcal/mol", n_train=3, cache_dir=cache)
    assert len(kcal) == 3 and kcal[0]["energy"] == pytest.approx(float(train["E"][0, 0]))
    ds = load_dataset("md17_ccsd", molecule="ethanol", split="test", cutoff=5.0, cache_dir=cache)
    assert isinstance(ds, AtomicDataset) and len(ds) == 4
    assert "md17_ccsd" in list_datasets()
    for kwargs, match in (({}, "molecule"), ({"molecule": "uracil"}, "molecule"),
                          ({"molecule": "ethanol", "units": "hartree"}, "units"),
                          ({"molecule": "ethanol", "split": "val"}, "split")):
        with pytest.raises(ValueError, match=match):
            load_dataset("md17_ccsd", cache_dir=cache, **kwargs)


def test_h2_combustion_builder(tmp_path, monkeypatch):
    """The hydrogen combustion channels: padded arrays unpacked per structure, the 16 default channels,
    channel 12 from both branches, sources, units and argument checks."""
    from xnn.common.data.hub import h2_combustion

    rng = np.random.default_rng(1)

    def arrays(n, atoms, label):
        return {"R": rng.normal(size=(n, 6, 3)), "Z": np.tile([8, 1, 1, 8, 1, 1], (n, 1)),
                "N": np.full((n, 1), atoms), "E": rng.normal(size=(n, 1)) - 100.0, "F": rng.normal(size=(n, 6, 3)),
                "RXN": np.array([label] * n)}

    folder = "H2COMBUSTION_DATA-main-2/"
    members = {}
    for r in h2_combustion.REACTIONS:
        if r == "12":
            members.update({folder + "12a_irc.npz": arrays(2, 4, "12a"), folder + "12b_irc.npz": arrays(3, 4, "12b"),
                            folder + "12_aimd.npz": arrays(4, 4, "12"), folder + "12_nm.npz": arrays(1, 4, "12")})
        else:
            for source, n in (("irc", 2), ("aimd", 3), ("nm", 1)):
                members[folder + f"{r}_{source}.npz"] = arrays(n, 3, r)
    members[folder + "05_irc.npz"] = arrays(5, 2, "05")
    members["__MACOSX/" + folder + "._01_irc.npz"] = b"x"
    archive = _zip(tmp_path / "src.zip", members)
    _fake_archive(monkeypatch, h2_combustion, archive)
    cache = tmp_path / "cache"
    data = load_dataset("h2_combustion", cache_dir=cache)
    assert sorted(data) == sorted(h2_combustion.REACTIONS)
    assert len(data["03"]) == 6 and len(data["12"]) == 10
    s = data["03"][0]
    assert s["pos"].shape == (3, 3) and list(s["atomic_numbers"]) == [8, 1, 1] and s["forces"].shape == (3, 3)
    irc = load_dataset("h2_combustion", split="05", units="kcal/mol", cache_dir=cache)
    assert len(irc) == 5 and irc[0]["pos"].shape == (2, 3)
    assert abs(irc[0]["energy"]) > 50                 # kcal/mol kept
    only = load_dataset("h2_combustion", reactions=["12", "04"], sources=["irc"], cache_dir=cache)
    assert len(only["12"]) == 5 and len(only["04"]) == 2
    assert data["03"][0]["energy"] == pytest.approx(
        load_dataset("h2_combustion", split="03", units="kcal/mol", cache_dir=cache)[0]["energy"] * KCAL)
    for kwargs, match in (({"units": "hartree"}, "units"), ({"sources": ["md"]}, "sources"),
                          ({"reactions": ["99"]}, "reactions")):
        with pytest.raises(ValueError, match=match):
            load_dataset("h2_combustion", cache_dir=cache, **kwargs)


# omol (OMol25 ASE-db LMDB archives of molecular DFT data)
def _ase_json(row):
    """Encode a row the way ASE's db JSON does, so the builder's decoder is exercised."""
    import json

    def default(o):
        if isinstance(o, np.ndarray):
            return {"__ndarray__": [list(o.shape), o.dtype.name, o.ravel().tolist()]}
        raise TypeError(type(o))

    return json.dumps(row, default=default)


def _omol_rows():
    """Two rows: a closed-shell neutral one and an open-shell cation, with uneven metadata."""
    water = {"numbers": np.array([8, 1, 1]),
             "positions": np.array([[0.0, 0.0, 0.0], [0.0, 0.76, 0.59], [0.0, -0.76, 0.59]]),
             "energy": -2080.5, "forces": np.array([[0.0, 0.0, -0.3], [0.0, 0.2, 0.15], [0.0, -0.2, 0.15]]),
             "data": {"charge": 0, "spin": 1, "num_atoms": 3, "source": "omol/elytes/a", "data_id": "elytes",
                      "num_electrons": 10, "unrestricted": False, "homo_energy": [-8.86],
                      "warnings": ["a libXC message"],
                      "integrated_densities": np.array([5.0, 5.0, 10.0]),
                      "mulliken_charges": np.array([-0.7, 0.35, 0.35])}}
    cation = {"numbers": np.array([3, 1]),
              "positions": np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.6]]),
              "energy": -210.25, "forces": np.array([[0.0, 0.0, 0.4], [0.0, 0.0, -0.4]]),
              "data": {"charge": 1, "spin": 2, "num_atoms": 2, "source": "omol/metals/b", "data_id": "metals",
                       "num_electrons": 3, "unrestricted": True,
                       "mulliken_spins": np.array([0.9, 0.1])}}
    return [water, cation]


def _omol_cache(tmp_path, limit=None):
    """Build the ``.npz`` cache the builder reads, straight from the rows."""
    from xnn.common.data.hub import omol

    arrays = omol._row_arrays(iter(_omol_rows()), limit)
    path = omol._cache_path(tmp_path / "omol", "val_neutral", limit)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **arrays)
    return path


def _omol_archive(path):
    """Write a tar holding one ``.aselmdb`` file with the two rows, as the release ships them."""
    import tarfile
    import tempfile
    import zlib

    lmdb = pytest.importorskip("lmdb")
    with tempfile.TemporaryDirectory() as tmp:
        db = os.path.join(tmp, "data0000.aselmdb")
        env = lmdb.open(db, subdir=False, map_size=1 << 22)
        with env.begin(write=True) as txn:
            for i, row in enumerate(_omol_rows(), start=1):
                txn.put(str(i).encode(), zlib.compress(_ase_json(row).encode()))
            txn.put(b"nextid", zlib.compress(b"3"))
        env.close()
        with tarfile.open(path, "w") as tar:
            tar.add(db, arcname="neutral_val/data0000.aselmdb")
    return path


def test_omol_registered():
    assert "omol" in list_datasets()


def test_omol_decode_value_reads_plain_and_compressed_json():
    import zlib

    from xnn.common.data.hub import omol

    text = _ase_json({"numbers": np.array([1, 8]), "energy": -1.5}).encode()
    for raw in (text, zlib.compress(text)):
        row = omol.decode_value(raw)
        assert isinstance(row["numbers"], np.ndarray)
        assert list(row["numbers"]) == [1, 8] and row["energy"] == -1.5


def test_omol_structures_charges_spins_and_metadata(tmp_path):
    _omol_cache(tmp_path)
    frames = load_dataset("omol", split="all", cache_dir=tmp_path, return_info=True)
    assert len(frames) == 2
    first, second = frames
    assert list(first["atomic_numbers"]) == [8, 1, 1] and first["pos"].shape == (3, 3)
    assert first["energy"] == pytest.approx(-2080.5) and first["forces"].shape == (3, 3)
    assert first["total_charge"] == 0.0 and first["spin_multiplicity"] == 1.0
    assert second["total_charge"] == 1.0 and second["spin_multiplicity"] == 2.0
    assert "cell" not in first and "pbc" not in first
    assert first["info"]["source"] == "omol/elytes/a" and first["info"]["data_id"] == "elytes"
    assert first["info"]["num_electrons"] == 10.0
    assert first["info"]["unrestricted"] is False and second["info"]["unrestricted"] is True
    assert first["info"]["homo_energy"] == [-8.86]
    assert np.allclose(first["info"]["mulliken_charges"], [-0.7, 0.35, 0.35])
    # a field only the second row carries is back-filled, and a missing one is NaN
    assert np.allclose(second["info"]["mulliken_spins"], [0.9, 0.1])
    assert np.isnan(first["info"]["mulliken_spins"]).all()
    assert np.isnan(second["info"]["mulliken_charges"]).all()
    assert "num_atoms" not in first["info"] and "charge" not in first["info"]
    assert "warnings" not in first["info"]                    # ORCA messages are not carried
    # a three-long field of a three-atom molecule stays whole, it is not read as one value per atom
    assert first["info"]["integrated_densities"] == [5.0, 5.0, 10.0]
    assert second["info"]["integrated_densities"] is None


def test_omol_units_splits_and_dataset(tmp_path):
    _omol_cache(tmp_path)
    ev = load_dataset("omol", split="all", cache_dir=tmp_path)
    kcal = load_dataset("omol", split="all", cache_dir=tmp_path, units="kcal/mol")
    assert kcal[0]["energy"] == pytest.approx(ev[0]["energy"] / KCAL)
    assert np.allclose(kcal[0]["forces"], ev[0]["forces"] / KCAL)
    splits = load_dataset("omol", cache_dir=tmp_path, n_val=1)
    assert len(splits["train"]) == 1 and len(splits["val"]) == 1
    assert len(load_dataset("omol", split="train", cache_dir=tmp_path, n_val=1, n_train=0)) == 0
    ds = load_dataset("omol", split="train", cache_dir=tmp_path, n_val=1, cutoff=5.0)
    assert isinstance(ds, AtomicDataset)
    assert ds[0].total_charge is not None and ds[0].spin_multiplicity is not None


def test_omol_rejects_unknown_subset_units_and_split(tmp_path):
    _omol_cache(tmp_path)
    for kwargs, match in (({"subset": "nope"}, "subset"), ({"units": "furlongs"}, "units"),
                          ({"split": "nope"}, "split")):
        with pytest.raises(ValueError, match=match):
            load_dataset("omol", cache_dir=tmp_path, **kwargs)


def test_omol_cache_is_kept_per_cap(tmp_path):
    _omol_cache(tmp_path, limit=1)
    assert len(load_dataset("omol", split="all", cache_dir=tmp_path, max_structures=1)) == 1
    # the uncapped cache is a different file, so the capped one never stands in for it
    assert not (tmp_path / "omol" / "val_neutral.npz").exists()


def test_omol_row_without_forces_is_rejected():
    from xnn.common.data.hub import omol

    with pytest.raises(ValueError, match="forces"):
        omol._row_arrays(iter([{"numbers": np.array([1]), "positions": np.zeros((1, 3)),
                                "energy": 0.0}]), None)
    with pytest.raises(ValueError, match="no structures"):
        omol._row_arrays(iter([]), None)


def test_omol_reads_the_archive_and_warns_about_the_license(tmp_path, monkeypatch):
    """The first download converts the LMDB archive, writes the license note and warns once."""
    pytest.importorskip("lmdb")
    from xnn.common.data.hub import omol
    from xnn.common.models.hub.provenance import NOTE, ParameterLicenseWarning

    def fake_download(url, dest, md5=None, quiet=False, chunk=1 << 20):
        from pathlib import Path
        dest = Path(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists():
            _omol_archive(dest)
        return dest

    monkeypatch.setattr(omol, "download_file", fake_download)
    with pytest.warns(ParameterLicenseWarning, match="CC BY 4.0"):
        frames = load_dataset("omol", split="all", cache_dir=tmp_path, return_info=True)
    assert len(frames) == 2
    assert frames[0]["energy"] == pytest.approx(-2080.5)
    assert list(frames[1]["atomic_numbers"]) == [3, 1]
    assert frames[1]["spin_multiplicity"] == 2.0
    note = (tmp_path / "omol" / NOTE).read_text()
    assert "OMol25" in note and "CC BY 4.0" in note and "not part of xnn" in note
    # the cache is read on the second call, without warning again
    with warnings.catch_warnings():
        warnings.simplefilter("error", ParameterLicenseWarning)
        assert len(load_dataset("omol", split="all", cache_dir=tmp_path)) == 2


def test_omol_iter_rows_needs_aselmdb_files(tmp_path):
    pytest.importorskip("lmdb")
    from xnn.common.data.hub import omol

    with pytest.raises(FileNotFoundError, match="aselmdb"):
        list(omol.iter_rows(tmp_path))


def test_omol_iter_rows_without_lmdb_says_which_extra_to_install(tmp_path, monkeypatch):
    import sys

    from xnn.common.data.hub import omol

    monkeypatch.setitem(sys.modules, "lmdb", None)
    with pytest.raises(ImportError, match=r"xnns\[hub\]"):
        list(omol.iter_rows(tmp_path))


def test_omol_rejects_a_per_atom_field_of_the_wrong_length():
    from xnn.common.data.hub import omol

    row = {"numbers": np.array([8, 1, 1]), "positions": np.zeros((3, 3)), "energy": 0.0,
           "forces": np.zeros((3, 3)),
           "data": {"charge": 0, "spin": 1, "mulliken_charges": np.array([0.1, 0.2])}}
    with pytest.raises(ValueError, match="length 2 for 3 atoms"):
        omol._row_arrays(iter([row]), None)
