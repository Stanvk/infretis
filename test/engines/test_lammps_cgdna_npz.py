"""Test the .npz copy of the trajectories of the LAMMPS CG-DNA engine."""

import os
import shutil
from pathlib import Path

import numpy as np
import pytest

from infretis.classes.engines.lammps_cgdna import (
    DUMP_COLUMNS,
    MANDATORY,
    NPZ_FORMAT,
    NPZ_FORMAT_NO_VEL,
    CGDNAFrameReader,
    CGDNANpzWriter,
    LAMMPSCGDNAEngine,
    load_path_npz,
    npz_frame,
    read_cgdna_frame,
    read_npz_archive,
    write_cgdna_frame,
)
from infretis.classes.path import Path as InfPath
from infretis.classes.system import System

HERE = Path(__file__).resolve().parent
N_ATOMS = 4
BOUNDS = np.array([[-10.0, 10.0], [-11.0, 11.0], [-12.5, 12.5]])
KEEP_NPZ = [".lammpstrj", ".npz"]


def make_frame(rng):
    """Random dump rows (N, 18): id type x y z ix iy iz v q L."""
    data = np.zeros((N_ATOMS, 18))
    data[:, 0] = np.arange(1, N_ATOMS + 1)
    data[:, 1] = np.arange(1, N_ATOMS + 1)
    data[:, 2:5] = rng.uniform(-10.0, 10.0, (N_ATOMS, 3))
    data[:, 5:8] = rng.integers(-2, 3, (N_ATOMS, 3))
    data[:, 8:11] = rng.normal(size=(N_ATOMS, 3))
    quat = rng.normal(size=(N_ATOMS, 4))
    data[:, 11:15] = quat / np.linalg.norm(quat, axis=1)[:, None]
    data[:, 15:18] = rng.normal(size=(N_ATOMS, 3))
    return data


def write_dump(filename, n_frames, seed):
    """Write a text dump as LAMMPS would and read it back as the engine.

    Returns the frames [(bounds, data)] and their TIMESTEP values."""
    rng = np.random.default_rng(seed)
    for k in range(n_frames):
        write_cgdna_frame(filename, BOUNDS, make_frame(rng), step=100 * k,
                          append=k > 0)
    reader = CGDNAFrameReader(str(filename), N_ATOMS)
    return reader.read_new(), reader.timesteps


def write_archive(dump, npz, n_frames, seed, write_velocities=True):
    """A dump and its archive, as the engine writes them."""
    frames, steps = write_dump(dump, n_frames, seed)
    writer = CGDNANpzWriter(write_velocities=write_velocities)
    for step, (bounds, data) in zip(steps, frames):
        writer.add(step, bounds, data)
    assert writer.write(npz)
    return frames


VEL_COLS = [8, 9, 10, 15, 16, 17]  # vx vy vz angmomx angmomy angmomz


def assert_same_frame(bounds_a, data_a, bounds_b, data_b, velocities=True):
    """Same frame: exact ids, types, images and box; floats to float32.
    velocities=False: frame a is from an archive without velocities, whose
    velocity and angular momentum columns must be NaN."""
    np.testing.assert_array_equal(bounds_a, bounds_b)
    np.testing.assert_array_equal(data_a[:, [0, 1, 5, 6, 7]],
                                  data_b[:, [0, 1, 5, 6, 7]])
    float_cols = [2, 3, 4, 11, 12, 13, 14]
    if velocities:
        float_cols += VEL_COLS
    else:
        assert np.isnan(data_a[:, VEL_COLS]).all()
    np.testing.assert_allclose(data_a[:, float_cols], data_b[:, float_cols],
                               rtol=1e-6, atol=1e-6)


def test_npz_same_data_as_dump(tmp_path):
    """Every frame of the archive equals the same frame of the dump."""
    dump, npz = tmp_path / "seg.lammpstrj", tmp_path / "seg.npz"
    write_archive(dump, npz, 6, seed=1)
    arc = read_npz_archive(npz)
    assert str(arc["format"]) == NPZ_FORMAT
    assert str(arc["columns"]) == DUMP_COLUMNS
    assert arc["timestep"].tolist() == [100 * k for k in range(6)]
    assert arc["x"].shape == (6, N_ATOMS, 3)
    assert arc["x"].dtype == np.float32 and arc["v"].dtype == np.float32
    assert arc["image"].dtype.kind == "i"
    for k in range(6):
        assert_same_frame(*npz_frame(arc, k),
                          *read_cgdna_frame(dump, k, N_ATOMS))
    assert not (tmp_path / "seg.npz.part").exists()


def test_npz_without_velocities(tmp_path):
    """write_velocities=False: no v and angmom, its own format and columns;
    every other array is identical to that of the full archive, and the
    other columns of every frame equal the dump."""
    dump, npz = tmp_path / "seg.lammpstrj", tmp_path / "seg.npz"
    write_archive(dump, npz, 6, seed=1, write_velocities=False)
    write_archive(tmp_path / "full.lammpstrj", tmp_path / "full.npz", 6,
                  seed=1)
    arc, full = read_npz_archive(npz), read_npz_archive(tmp_path / "full.npz")
    assert str(arc["format"]) == NPZ_FORMAT_NO_VEL
    assert str(arc["columns"]) == (
        "id type x y z ix iy iz c_q[1] c_q[2] c_q[3] c_q[4]")
    assert "v" not in arc and "angmom" not in arc
    assert set(full) - set(arc) == {"v", "angmom"}
    for key in arc:
        if key not in ("format", "columns"):
            assert arc[key].dtype == full[key].dtype, key
            np.testing.assert_array_equal(arc[key], full[key])
    for k in range(6):
        assert_same_frame(*npz_frame(arc, k),
                          *read_cgdna_frame(dump, k, N_ATOMS),
                          velocities=False)
    assert npz.stat().st_size < (tmp_path / "full.npz").stat().st_size


def test_npz_spool_without_velocities(tmp_path):
    """Spooled to disk without velocities: no velocity spool files, the
    same archive as in memory, and no spool file left."""
    frames, steps = write_dump(tmp_path / "seg.lammpstrj", 5, seed=8)
    spool = tmp_path / "seg.npzspool"
    in_memory = CGDNANpzWriter(write_velocities=False)
    spooled = CGDNANpzWriter(spool, write_velocities=False)
    for step, (bounds, data) in zip(steps, frames):
        in_memory.add(step, bounds, data)
        spooled.add(step, bounds, data)
    names = sorted(p.name for p in tmp_path.glob("seg.npzspool.*"))
    assert names == ["seg.npzspool." + k for k in
                     sorted(["timestep", "box_bounds", "x", "image", "quat"])]
    assert in_memory.write(tmp_path / "mem.npz")
    assert spooled.write(tmp_path / "spool.npz")
    assert not list(tmp_path.glob("seg.npzspool*"))
    mem, spl = tmp_path / "mem.npz", tmp_path / "spool.npz"
    with np.load(mem) as a, np.load(spl) as b:
        assert a.files == b.files
        for key in a.files:
            np.testing.assert_array_equal(a[key], b[key])


def test_npz_writer_empty_and_bad_input(tmp_path):
    """No frames: nothing written. Changing ids or a foreign file: error."""
    writer = CGDNANpzWriter()
    assert not writer.write(tmp_path / "x.npz")
    assert not (tmp_path / "x.npz").exists()
    rng = np.random.default_rng(2)
    data = make_frame(rng)
    writer.add(0, BOUNDS, data)
    other = data.copy()
    other[0, 1] = 3  # another type
    with pytest.raises(ValueError, match="differ"):
        writer.add(100, BOUNDS, other)
    with open(tmp_path / "bad.npz", "wb") as fout:
        np.savez(fout, format=np.array("something else"))
    with pytest.raises(ValueError, match="not a"):
        read_npz_archive(tmp_path / "bad.npz")


def test_npz_spool_same_archive(tmp_path):
    """Frames spooled to disk give the same archive as frames held in
    memory (same arrays, dtypes and shapes), and no spool file is left."""
    frames, steps = write_dump(tmp_path / "seg.lammpstrj", 7, seed=3)
    spool = tmp_path / "seg.npzspool"
    in_memory, spooled = CGDNANpzWriter(), CGDNANpzWriter(spool)
    for step, (bounds, data) in zip(steps, frames):
        in_memory.add(step, bounds, data)
        spooled.add(step, bounds, data)
    assert len(spooled) == 7
    assert list(tmp_path.glob("seg.npzspool.*"))  # on disk while running
    assert in_memory.write(tmp_path / "mem.npz")
    assert spooled.write(tmp_path / "spool.npz")
    assert not list(tmp_path.glob("seg.npzspool*"))
    assert len(spooled) == 0
    with np.load(tmp_path / "mem.npz") as a, np.load(tmp_path / "spool.npz") as b:
        assert a.files == b.files
        for key in a.files:
            assert a[key].dtype == b[key].dtype, key
            assert a[key].shape == b[key].shape, key
            np.testing.assert_array_equal(a[key], b[key])


def test_npz_spool_discard(tmp_path):
    """discard() drops the frames and removes the spool files; a later
    write() writes nothing."""
    spool = tmp_path / "seg.npzspool"
    writer = CGDNANpzWriter(spool)
    rng = np.random.default_rng(4)
    for k in range(3):
        writer.add(100 * k, BOUNDS, make_frame(rng))
    assert list(tmp_path.glob("seg.npzspool.*"))
    writer.discard()
    assert len(writer) == 0
    assert not list(tmp_path.glob("seg.npzspool*"))
    assert not writer.write(tmp_path / "x.npz")
    assert not (tmp_path / "x.npz").exists()


def test_system_slots_copy_and_pickle():
    """System has fixed attributes (__slots__, no __dict__); copy() and
    pickling keep all of them, and copies share the arrays."""
    import pickle

    system = System()
    system.config = ("a.lammpstrj", 3)
    system.order = [1.5, 2.0]
    system.vel_rev = True
    system.ekin = 0.25
    assert not hasattr(system, "__dict__")
    with pytest.raises(AttributeError):
        system.something_else = 1
    for other in (system.copy(), pickle.loads(pickle.dumps(system))):
        for name in System.__slots__:
            a, b = getattr(system, name), getattr(other, name)
            if isinstance(a, np.ndarray):
                np.testing.assert_array_equal(a, b)
            else:
                assert a == b or (a != a and b != b), name
    assert system.copy().box is system.box


def test_load_path_npz(tmp_path):
    """Each traj.txt row of a path maps onto its frame in the archives:
    a backward segment (reversed, vel -1) and a forward segment."""
    accepted = tmp_path / "123" / "accepted"
    accepted.mkdir(parents=True)
    write_archive(accepted / "w_1_trajB.lammpstrj", accepted / "w_1_trajB.npz",
                  5, seed=4)
    write_archive(accepted / "w_2_trajF.lammpstrj", accepted / "w_2_trajF.npz",
                  7, seed=5)
    # as infretis writes traj.txt: backward frames last to first (vel -1),
    # then the forward frames after the shooting point; frame 6 of the
    # forward dump lies after the path end and is not in traj.txt
    rows = [(s, "w_1_trajB.lammpstrj", 4 - s, -1) for s in range(5)]
    rows += [(4 + k, "w_2_trajF.lammpstrj", k, 1) for k in range(1, 6)]
    with open(tmp_path / "123" / "traj.txt", "w", encoding="utf-8") as fout:
        fout.write("# Cycle: 1, status: ACC\n#  Step  Filename  index  vel\n")
        for step, fname, idx, vel in rows:
            fout.write(f"{step} {fname} {idx} {vel}\n")
    out = load_path_npz(tmp_path / "123")
    assert out["step"].tolist() == [r[0] for r in rows]
    assert out["vel"].tolist() == [r[3] for r in rows]
    for i, (_, fname, idx, _) in enumerate(rows):
        bounds, data = read_cgdna_frame(accepted / fname, idx, N_ATOMS)
        assert out["timestep"][i] == 100 * idx
        np.testing.assert_array_equal(out["box_bounds"][i], bounds)
        np.testing.assert_array_equal(out["image"][i], data[:, 5:8])
        for key, cols in (("x", slice(2, 5)), ("v", slice(8, 11)),
                          ("quat", slice(11, 15)), ("angmom", slice(15, 18))):
            # stored as in the dump: velocities are not flipped
            np.testing.assert_allclose(out[key][i], data[:, cols],
                                       rtol=1e-6, atol=1e-6)

    # a missing archive: error, or leave its rows out with allow_missing
    os.remove(accepted / "w_2_trajF.npz")
    with pytest.raises(FileNotFoundError):
        load_path_npz(tmp_path / "123")
    out = load_path_npz(tmp_path / "123", allow_missing=True)
    assert out["step"].tolist() == [0, 1, 2, 3, 4]


@pytest.mark.parametrize("both", [True, False])
def test_load_path_npz_without_velocities(tmp_path, both):
    """Archives without velocities: load_path_npz leaves out v and angmom
    (also if only one archive of the path lacks them, as for a path that
    mixes old and new archives); all other entries as with velocities."""
    accepted = tmp_path / "9" / "accepted"
    accepted.mkdir(parents=True)
    write_archive(accepted / "w_1_trajB.lammpstrj", accepted / "w_1_trajB.npz",
                  4, seed=9, write_velocities=False)
    write_archive(accepted / "w_2_trajF.lammpstrj", accepted / "w_2_trajF.npz",
                  4, seed=10, write_velocities=not both)
    rows = [(s, "w_1_trajB.lammpstrj", 3 - s, -1) for s in range(4)]
    rows += [(3 + k, "w_2_trajF.lammpstrj", k, 1) for k in range(1, 4)]
    with open(tmp_path / "9" / "traj.txt", "w", encoding="utf-8") as fout:
        for step, fname, idx, vel in rows:
            fout.write(f"{step} {fname} {idx} {vel}\n")
    out = load_path_npz(tmp_path / "9")
    assert "v" not in out and "angmom" not in out
    assert out["step"].tolist() == [r[0] for r in rows]
    for i, (_, fname, idx, _) in enumerate(rows):
        bounds, data = read_cgdna_frame(accepted / fname, idx, N_ATOMS)
        np.testing.assert_array_equal(out["box_bounds"][i], bounds)
        np.testing.assert_array_equal(out["image"][i], data[:, 5:8])
        for key, cols in (("x", slice(2, 5)), ("quat", slice(11, 15))):
            np.testing.assert_allclose(out[key][i], data[:, cols],
                                       rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("keep", [KEEP_NPZ, [".lammpstrj"]])
def test_archive_moves_with_stored_path(tmp_path, keep):
    """infretis moves <segment>.npz along with the trajectory of a stored
    path only if ".npz" is in keep_traj_fnames."""
    from infretis.classes.formatter import PathStorage

    worker = tmp_path / "worker"
    worker.mkdir()
    traj = worker / "w_3_trajF.lammpstrj"
    write_archive(traj, worker / "w_3_trajF.npz", 3, seed=6)
    path = InfPath(maxlen=10)
    for k in range(3):
        point = System()
        point.config = (str(traj), k)
        point.order = [0.0]
        path.append(point)
    target = tmp_path / "load" / "7" / "accepted"
    target.mkdir(parents=True)
    moved = PathStorage._move_path(path, str(target), keep)
    assert (target / "w_3_trajF.lammpstrj").is_file()
    assert moved.phasepoints[2].config == (str(target / traj.name), 2)
    if ".npz" in keep:
        assert (target / "w_3_trajF.npz").is_file()
        assert not (worker / "w_3_trajF.npz").exists()
    else:
        # stays in the worker directory, which clean_up empties
        assert not (target / "w_3_trajF.npz").exists()
        assert (worker / "w_3_trajF.npz").is_file()


def write_minimal_input(folder):
    """A two-site template that the engine accepts (no LAMMPS run)."""
    folder.mkdir()
    lines = MANDATORY + [
        "thermo_modify norm no flush yes",
        "fix 1 all nve/dotc/langevin ${temperature} ${temperature} 24.0 "
        "${seed} angmom 10",
    ]
    (folder / "lammps.input").write_text("\n".join(lines) + "\n")
    (folder / "lammps.data").write_text(
        "test\n\n2 atoms\n1 bonds\n2 ellipsoids\n\n"
        "-10.0 10.0 xlo xhi\n-10.0 10.0 ylo yhi\n-10.0 10.0 zlo zhi\n\n"
        "Atoms # hybrid bond ellipsoid oxdna\n\n"
        "1 1 0.0 0.0 0.0 1 1 1.0\n2 4 0.5 0.0 0.0 1 1 1.0\n\n"
        "Bonds\n\n1 1 1 2\n\n"
        "Ellipsoids\n\n1 1.0 1.0 1.0 1 0 0 0\n2 1.0 1.0 1.0 1 0 0 0\n"
    )


def test_engine_npz_switch(tmp_path):
    """The archive is written only with ".npz" in keep_traj_fnames."""
    write_minimal_input(tmp_path / "inp")
    args = {"lmp": "lmp", "input_path": str(tmp_path / "inp"),
            "timestep": 0.003, "subcycles": 10, "temperature": 0.1}
    assert LAMMPSCGDNAEngine(**args).new_npz_writer() is None
    engine = LAMMPSCGDNAEngine(**args, keep_traj_fnames=[".lammpstrj"])
    assert engine.new_npz_writer() is None
    engine = LAMMPSCGDNAEngine(**args, keep_traj_fnames=KEEP_NPZ)
    assert isinstance(engine.new_npz_writer(), CGDNANpzWriter)
    assert engine.new_npz_writer().write_velocities is True  # default
    engine = LAMMPSCGDNAEngine(**args, keep_traj_fnames=KEEP_NPZ,
                               write_npz_velocities=False)
    assert engine.new_npz_writer().write_velocities is False
    with pytest.raises(TypeError, match="true or false"):
        LAMMPSCGDNAEngine(**args, keep_traj_fnames=KEEP_NPZ,
                          write_npz_velocities="false")


@pytest.mark.parametrize("keep, expected", [
    (KEEP_NPZ, True), ([".lammpstrj"], False), (None, False)])
def test_factory_passes_keep_traj_fnames(tmp_path, keep, expected):
    """The engine factory hands [output] keep_traj_fnames to the engine,
    so ".npz" there switches the archive on (no separate engine setting)."""
    pytest.importorskip("ase")  # the factory imports all engines
    from infretis.classes.engines.factory import create_engine

    write_minimal_input(tmp_path / "inp")
    config = {"engine": {"class": "lammps_cgdna", "lmp": "lmp",
                         "input_path": str(tmp_path / "inp"),
                         "timestep": 0.003, "subcycles": 10,
                         "temperature": 0.1}}
    if keep is not None:
        config["output"] = {"keep_traj_fnames": keep}
    engine = create_engine(config)
    assert engine.npz_archive is expected
    assert "keep_traj_fnames" not in config["engine"]  # input not modified


@pytest.mark.parametrize("setting, expected", [
    (None, True), (True, True), (False, False)])
def test_factory_passes_write_npz_velocities(tmp_path, setting, expected):
    """write_npz_velocities of [engine] in infretis.toml reaches the engine
    and its archive writer (default: with velocities)."""
    pytest.importorskip("ase")  # the factory imports all engines
    from infretis.classes.engines.factory import create_engine

    write_minimal_input(tmp_path / "inp")
    config = {"engine": {"class": "lammps_cgdna", "lmp": "lmp",
                         "input_path": str(tmp_path / "inp"),
                         "timestep": 0.003, "subcycles": 10,
                         "temperature": 0.1},
              "output": {"keep_traj_fnames": KEEP_NPZ}}
    if setting is not None:
        config["engine"]["write_npz_velocities"] = setting
    engine = create_engine(config)
    assert engine.write_npz_velocities is expected
    assert engine.new_npz_writer().write_velocities is expected


class FirstX:
    """Order parameter for the test run: x and y of the first site."""

    def calculate(self, system):
        """Return [x, y] of the first site."""
        return [float(system.pos[0, 0]), float(system.pos[0, 1])]


class Messages:
    """Stand-in for the message file of a propagation."""

    def write(self, text):
        """Ignore the message."""


LMP = os.environ.get("INFRETIS_TEST_LMP", "")


@pytest.mark.skipif(
    not (LMP and shutil.which(LMP.split()[0])),
    reason="set INFRETIS_TEST_LMP to a LAMMPS binary with CG-DNA (oxDNA2)",
)
@pytest.mark.parametrize("velocities", [True, False])
@pytest.mark.parametrize("case", ["max_length", "crossing"])
def test_propagate_writes_npz(tmp_path, case, velocities):
    """A real LAMMPS propagation: the archive holds every complete frame of
    the dump, and the path frames (and their order parameter) map onto the
    archive frames with the same index.

    max_length: interfaces far away, the segment runs to the maximum path
    length. crossing: interfaces just around the start, the path ends after
    a few frames while LAMMPS has already written more frames, which are
    archived as well."""
    inp = tmp_path / "inp"
    shutil.copytree(HERE / "data" / "lammps_cgdna", inp)
    exe = tmp_path / "worker"
    exe.mkdir()
    engine = LAMMPSCGDNAEngine(
        lmp=LMP, input_path=str(inp), timestep=0.003, subcycles=100,
        temperature=0.0993833, sleep=0.2, keep_traj_fnames=KEEP_NPZ,
        write_npz_velocities=velocities)
    engine.order_function = FirstX()
    engine.rgen = np.random.default_rng(7)
    engine.set_mdrun({"exe_dir": str(exe)})
    system = System()
    system.config = (str(inp / "init.lammpstrj"), 0)
    if case == "max_length":
        path = InfPath(maxlen=10)
        ensemble = {"interfaces": (-1e9, 0.0, 1e9)}
    else:
        start = engine._frame_state(*read_cgdna_frame(
            inp / "init.lammpstrj", 0, engine.n_atoms))[0][0, 0]
        path = InfPath(maxlen=5000)
        ensemble = {"interfaces": (start - 0.05, start, start + 0.05)}
    success, status = engine._propagate_from(
        "000_1_1_trajF", path, system, ensemble, Messages())
    if case == "max_length":
        assert not success and "length" in status and path.length == 10
    else:
        assert success and "Crossed" in status
    dump = exe / "000_1_1_trajF.lammpstrj"
    arc = read_npz_archive(exe / "000_1_1_trajF.npz")
    assert str(arc["format"]) == (NPZ_FORMAT if velocities
                                  else NPZ_FORMAT_NO_VEL)
    assert ("v" in arc) is velocities and ("angmom" in arc) is velocities
    all_frames = CGDNAFrameReader(str(dump), engine.n_atoms)
    n_dump = len(all_frames.read_new())
    assert len(arc["timestep"]) == n_dump >= path.length
    assert arc["timestep"].tolist() == all_frames.timesteps
    for k in range(n_dump):
        assert_same_frame(*npz_frame(arc, k),
                          *read_cgdna_frame(dump, k, engine.n_atoms),
                          velocities=velocities)
    # the dump keeps the velocities either way
    assert not np.isnan(read_cgdna_frame(dump, 0, engine.n_atoms)[1]).any()
    # the engine spools the frames to disk; the spool files are gone
    assert not list(exe.glob("*.npzspool*"))
    for k, point in enumerate(path.phasepoints):
        assert point.config == (str(dump), k)
        pos, vel, box = engine._frame_state(*npz_frame(arc, k))
        check = System()
        check.pos = pos
        np.testing.assert_allclose(FirstX().calculate(check), point.order,
                                   rtol=1e-6, atol=1e-5)
