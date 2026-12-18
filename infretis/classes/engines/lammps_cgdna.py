"""A LAMMPS engine for the oxDNA/oxRNA models of the CG-DNA package.

Each nucleotide is a rigid ellipsoid with an orientation (quaternion) and an
angular momentum, which ``read_dump`` cannot load. This engine therefore
writes a complete data file (from the ``lammps.data`` template) for every
path segment and runs ``lammps.input`` with ``read_data ${initconf}``.

Frames are stored as .lammpstrj with the columns
    id type x y z ix iy iz vx vy vz c_q[1] c_q[2] c_q[3] c_q[4]
    angmomx angmomy angmomz
(wrapped positions + image flags, quaternion w,i,j,k, space-frame angular
momentum). LAMMPS writes the dump at step 0, so frame k is step k*subcycles.

State passed to the order parameter (same layout as the oxDNA engine):
    pos: (N, 9) = [unwrapped x, a1, a3], a1/a3 = body x/z axes
    vel: (N, 6) = [v, angular momentum (space frame)]
    box: (3,)   = box lengths

Supported integrators (checked in the input):
    fix nve/dot            NVE, exactly time reversible
    fix nve/dotc/langevin  Langevin (symmetric BAOAB splitting)
Velocity reversal negates v and the angular momentum. Thermostats and
barostats that cannot be reversed from the stored state (fix langevin,
Nose-Hoover nvt/npt/nph, temp/*, press/*, ...) are rejected.
Only ``units lj`` is supported; ``temperature`` is in LAMMPS lj units.
The input must flush the thermo output (``thermo_modify ... flush yes``),
because LAMMPS is stopped as soon as a path ends.

Compact .npz archive (on when ".npz" is in ``keep_traj_fnames`` of [output]):
    Shooting needs the full .lammpstrj, but analysis does not. The engine
    then also writes ``<segment>.npz`` next to every
    ``<segment>.lammpstrj``, with the same data: the same frames in the same
    order (also those written after the path end; a partly written last
    frame is left out) and the same columns, as compressed numpy arrays.
    Per-atom floats are float32; ids, types, image flags, box bounds and
    time steps are exact. Frame k of the archive is frame k of the dump, so
    the traj.txt rows (and with them the order.txt rows) of a path map
    directly onto it (``load_path_npz``, ``npz_frame``).
    The same ``keep_traj_fnames`` setting makes infretis move the archive
    together with the trajectory of an accepted path, and ``delete_old``
    removes only the .lammpstrj files of replaced paths, so the archive of
    every accepted path is kept. Archives of rejected trial paths
    are removed with the other files of the worker directory (clean_up).
    Not compatible with ``delete_old_all`` (the accepted/ folder would not be
    empty).
    While a segment runs, its frames are appended to spool files
    ``<segment>.npzspool.<array>`` in the worker directory, not kept in
    memory; writing the archive removes them (CGDNANpzWriter).
    With ``write_npz_velocities = false`` in [engine] the archive leaves out
    the translational velocities (``v``) and angular momenta (``angmom``),
    about half of its size; it then has format NPZ_FORMAT_NO_VEL. The
    .lammpstrj keeps them, as shooting and zero swaps continue from its
    frames. The readers below accept both kinds of archive.
"""

from __future__ import annotations

import io
import logging
import os
import re
import shlex
import signal
import subprocess
from pathlib import Path
from time import sleep
from typing import TYPE_CHECKING, Any, Dict, List, Tuple, Union

import numpy as np

from infretis.classes.engines.enginebase import EngineBase
from infretis.classes.engines.lammps import read_energies, write_for_run

if TYPE_CHECKING:  # pragma: no cover
    from infretis.classes.formatter import FileIO
    from infretis.classes.path import Path as InfPath
    from infretis.classes.system import System

logger = logging.getLogger(__name__)  # pylint: disable=invalid-name
logger.addHandler(logging.NullHandler())

DUMP_COLUMNS = (
    "id type x y z ix iy iz vx vy vz c_q[1] c_q[2] c_q[3] c_q[4] "
    "angmomx angmomy angmomz"
)
MANDATORY = [
    "units lj",
    "variable subcycles index infretis_subcycles",
    "variable timestep index infretis_timestep",
    "variable nsteps index infretis_nsteps",
    "variable initconf index infretis_initconf",
    "variable name index infretis_name",
    "variable temperature index infretis_temperature",
    "variable seed index infretis_seed",
    "read_data ${initconf}",
    "compute q all property/atom quatw quati quatj quatk",
    "dump 1 all custom ${subcycles} ${name}.lammpstrj " + DUMP_COLUMNS,
    "dump_modify 1 sort id format float %.15g",
    "thermo ${subcycles}",
    "thermo_style custom step ke pe etotal temp",
    "thermo_modify norm no",
    "timestep ${timestep}",
    "run ${nsteps}",
]
INTEGRATORS = ("nve/dot", "nve/dotc/langevin")
FORBIDDEN_PREFIXES = (
    "nve", "nvt", "npt", "nph", "langevin", "temp/", "press/",
    "brownian", "gld", "gle", "rigid",
)


def check_cgdna_input(lmp_inp: Union[str, Path]) -> str:
    """Check the input template; return the integrator fix style."""
    with open(lmp_inp, encoding="utf-8") as fin:
        lines = [" ".join(line.split("#")[0].split()) for line in fin]
    missing = [cmd for cmd in MANDATORY if not any(cmd in ln for ln in lines)]
    if missing:
        raise ValueError(f"Missing commands in {lmp_inp}:\n{missing}")
    # LAMMPS is stopped as soon as a path ends. Without flushing, the last
    # thermo lines (the potential energies) are still in LAMMPS' buffer
    # and are lost.
    if not any(ln.startswith("thermo_modify") and "flush yes" in ln
               for ln in lines):
        raise ValueError(
            f"{lmp_inp}: add 'flush yes' to thermo_modify, e.g. "
            "'thermo_modify norm no flush yes'. LAMMPS is stopped when a "
            "path ends, and without flushing the last potential energies "
            "are lost from the log."
        )
    integrators = []
    for line in lines:
        tok = line.split()
        if len(tok) >= 4 and tok[0] == "fix":
            style = tok[3]
            if style in INTEGRATORS:
                integrators.append(style)
                if style == "nve/dotc/langevin" and not (
                    "${temperature}" in line and "${seed}" in line
                ):
                    raise ValueError(
                        "fix nve/dotc/langevin must use ${temperature} "
                        "and ${seed}"
                    )
            elif style.startswith(FORBIDDEN_PREFIXES):
                raise ValueError(
                    f"fix {style} is not supported (not time reversible "
                    f"from the stored state); use one of {INTEGRATORS}"
                )
        if (
            len(tok) >= 4
            and tok[0] == "pair_coeff"
            and re.search(r"ox[dr]na\d?/(stk|dh)", line)
            and "${temperature}" not in line
        ):
            raise ValueError(
                "oxDNA stacking and Debye-Huckel pair_coeff lines must use "
                f"${{temperature}}: '{line}'"
            )
        if re.search(r"ox[dr]na\d?/dh", line) and tok[0] == "pair_coeff":
            if "half_charged_ends yes" not in line:
                logger.warning(
                    "oxdna dh without 'half_charged_ends yes' differs "
                    "from the oxDNA package default."
                )
    if len(integrators) != 1:
        raise ValueError(
            f"Need exactly one integrator fix out of {INTEGRATORS}, "
            f"found {integrators}"
        )
    return integrators[0]


def read_data_template(filename: Union[str, Path]) -> Dict[str, Any]:
    """Split a LAMMPS data file into header lines and sections."""
    with open(filename, encoding="utf-8") as fin:
        lines = fin.read().splitlines()
    names = ("Masses", "Atoms", "Velocities", "Bonds", "Ellipsoids")
    header, sections, order, current = [], {}, [], None
    for line in lines:
        key = line.split("#")[0].strip()
        if key in names or key.split()[:1] == ["Atoms"]:
            current = key.split()[0]
            sections[current] = []
            order.append((current, line))
            continue
        if current is None:
            header.append(line)
        elif line.strip():
            sections[current].append(line.split())
    for name in ("Atoms", "Bonds", "Ellipsoids"):
        if name not in sections:
            raise ValueError(f"Section {name} missing in {filename}")
    for name in ("Atoms", "Ellipsoids"):
        sections[name].sort(key=lambda row: int(row[0]))
    return {"header": header, "sections": sections, "order": order}


def quat_to_axes(q: np.ndarray) -> np.ndarray:
    """Quaternions (N, 4: w, i, j, k) -> rotation matrices (N, 3, 3)."""
    q = q / np.linalg.norm(q, axis=1)[:, None]
    w, x, y, z = q.T
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w),
                  2 * (x * z + y * w)], axis=1),
        np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z),
                  2 * (y * z - x * w)], axis=1),
        np.stack([2 * (x * z - y * w), 2 * (y * z + x * w),
                  1 - 2 * (x * x + y * y)], axis=1),
    ], axis=1)


def read_cgdna_frame(
    filename: Union[str, Path], idx: int, n_atoms: int
) -> Tuple[np.ndarray, np.ndarray]:
    """Read frame ``idx``: box bounds (3, 2) and atom data (N, 18)."""
    block = n_atoms + 9
    with open(filename, encoding="utf-8") as fin:
        for _ in range(idx * block):
            if not fin.readline():
                raise ValueError(f"Frame {idx} not in {filename}")
        lines = [fin.readline() for _ in range(block)]
    if not lines[-1]:
        raise ValueError(f"Frame {idx} not in {filename}")
    return parse_frame(lines, n_atoms)


def parse_frame(lines: List[str], n_atoms: int):
    """Parse one dump block (9 header lines + N atom lines)."""
    if lines[8].split()[2:] != DUMP_COLUMNS.split():
        raise ValueError(f"Unexpected dump columns: {lines[8].strip()}")
    bounds = np.array(
        [[float(v) for v in ln.split()[:2]] for ln in lines[5:8]]
    )
    data = np.array([[float(v) for v in ln.split()] for ln in lines[9:]])
    if data.shape != (n_atoms, 18):
        raise ValueError(f"Frame has shape {data.shape}")
    return bounds, data[np.argsort(data[:, 0])]


def write_cgdna_frame(
    filename: Union[str, Path], bounds: np.ndarray, data: np.ndarray,
    step: int = 0, append: bool = False,
) -> None:
    """Write one frame in the dump format used by this engine."""
    with open(filename, "a" if append else "w", encoding="utf-8") as fout:
        fout.write(f"ITEM: TIMESTEP\n{step}\nITEM: NUMBER OF ATOMS\n")
        fout.write(f"{len(data)}\nITEM: BOX BOUNDS pp pp pp\n")
        for lo, hi in bounds:
            fout.write(f"{lo:.15g} {hi:.15g}\n")
        fout.write(f"ITEM: ATOMS {DUMP_COLUMNS}\n")
        for row in data:
            ints = " ".join(str(int(v)) for v in row[:2])
            xyz = " ".join(f"{v:.15g}" for v in row[2:5])
            img = " ".join(str(int(v)) for v in row[5:8])
            rest = " ".join(f"{v:.15g}" for v in row[8:])
            fout.write(f"{ints} {xyz} {img} {rest}\n")


class CGDNAFrameReader:
    """Read complete frames from a dump that LAMMPS is still writing."""

    def __init__(self, filename: str, n_atoms: int):
        """Start reading at the beginning of the file."""
        self.filename = filename
        self.n_atoms = n_atoms
        self.offset = 0
        self.timesteps: List[int] = []  # TIMESTEP of every frame read

    def read_new(self) -> List[Tuple[np.ndarray, np.ndarray]]:
        """Return frames completed since the last call."""
        frames = []
        if not os.path.isfile(self.filename):
            return frames
        with open(self.filename, encoding="utf-8") as fin:
            fin.seek(self.offset)
            while True:
                lines = [fin.readline() for _ in range(self.n_atoms + 9)]
                # every line must be complete (readline returns '' at EOF,
                # and later lines may appear between two calls)
                if not all(line.endswith("\n") for line in lines):
                    break
                frames.append(parse_frame(lines, self.n_atoms))
                self.timesteps.append(int(lines[1]))
                self.offset = fin.tell()
        return frames


NPZ_FORMAT = "infretis-lammps_cgdna-npz-2"
# the same archive without the velocity arrays (write_npz_velocities = false)
NPZ_FORMAT_NO_VEL = "infretis-lammps_cgdna-npz-3"
NPZ_FORMATS = (NPZ_FORMAT, NPZ_FORMAT_NO_VEL)


# per-atom arrays of the archive: name, dtype, columns of the dump rows
NPZ_ATOM_ARRAYS = (
    ("x", np.float32, slice(2, 5)),
    ("image", np.int32, slice(5, 8)),
    ("v", np.float32, slice(8, 11)),
    ("quat", np.float32, slice(11, 15)),
    ("angmom", np.float32, slice(15, 18)),
)
# translational velocities and angular momenta: left out of the archive with
# write_npz_velocities = false (the .lammpstrj keeps them)
NPZ_VELOCITY_ARRAYS = ("v", "angmom")
NPZ_VELOCITY_COLUMNS = ("vx", "vy", "vz", "angmomx", "angmomy", "angmomz")


class CGDNANpzWriter:
    """Collect the frames of one trajectory segment and write them as .npz.

    The archive holds the same data as the .lammpstrj: the same frames in
    the same order (frame k of the archive is frame k of the dump, as used
    in traj.txt) and the same columns. Only the format differs: compressed
    numpy arrays, per-atom floats in float32, while ids, types, image
    flags, box bounds and time steps are stored exactly.

    Memory: the frames are not kept as numpy objects. Each array of the
    archive grows as raw bytes, in a memory buffer or, with ``spool`` (a
    file name prefix; the engine uses one in the worker directory), in the
    files ``<spool>.<array>`` on disk. ``write`` streams these into the
    archive, from the spool files through memory maps, so a segment of any
    length needs only a few MB of memory. ``write`` and ``discard`` remove
    the spool files.

    With ``write_velocities=False`` the translational velocities (``v``)
    and angular momenta (``angmom``) are left out; the archive then has
    format ``NPZ_FORMAT_NO_VEL`` and its ``columns`` lack those columns.
    """

    def __init__(
        self,
        spool: Union[str, Path, None] = None,
        write_velocities: bool = True,
    ):
        """Start without frames."""
        self.write_velocities = bool(write_velocities)
        self._atom_arrays = tuple(
            item for item in NPZ_ATOM_ARRAYS
            if self.write_velocities or item[0] not in NPZ_VELOCITY_ARRAYS
        )
        self._spool = None if spool is None else str(spool)
        self._n = 0
        self._ids = None
        self._bounds_shape = None
        self._sinks: Dict[str, Any] = {}

    def __len__(self) -> int:
        """Number of frames added."""
        return self._n

    def _open(self, key: str):
        """The byte sink of one array of the archive."""
        if self._spool is None:
            return io.BytesIO()
        return open(f"{self._spool}.{key}", "wb", buffering=1 << 20)

    def add(self, timestep: int, bounds: np.ndarray, data: np.ndarray) -> None:
        """Add the next frame (``data``: (N, 18) dump rows sorted by id)."""
        ids = data[:, :2].astype(np.int64)
        bounds = np.array(bounds, dtype=np.float64)
        if self._ids is None:
            self._ids = ids
            self._bounds_shape = bounds.shape
            for key in ("timestep", "box_bounds",
                        *(k for k, _, _ in self._atom_arrays)):
                self._sinks[key] = self._open(key)
        elif not np.array_equal(ids, self._ids):
            raise ValueError("Atom ids or types differ between frames")
        elif bounds.shape != self._bounds_shape:
            raise ValueError("Box bounds differ in shape between frames")
        sinks = self._sinks
        sinks["timestep"].write(np.int64(timestep).tobytes())
        sinks["box_bounds"].write(bounds.tobytes())
        for key, dtype, cols in self._atom_arrays:
            sinks[key].write(data[:, cols].astype(dtype).tobytes())
        self._n += 1

    def _array(self, key: str, dtype, shape: Tuple[int, ...]) -> np.ndarray:
        """The full array ``key``, without copying it into memory."""
        sink = self._sinks[key]
        if self._spool is None:
            return np.frombuffer(sink.getbuffer(), dtype=dtype).reshape(shape)
        sink.close()
        return np.memmap(f"{self._spool}.{key}", dtype=dtype, mode="r",
                         shape=shape)

    def write(self, filename: Union[str, Path]) -> bool:
        """Write the archive; return False if no frame was added."""
        if not self._n:
            self.discard()
            return False
        n, n_atoms = self._n, len(self._ids)
        if self.write_velocities:
            fmt, columns = NPZ_FORMAT, DUMP_COLUMNS
        else:
            fmt = NPZ_FORMAT_NO_VEL
            columns = " ".join(c for c in DUMP_COLUMNS.split()
                               if c not in NPZ_VELOCITY_COLUMNS)
        try:
            arrays = {
                "format": np.array(fmt),
                "columns": np.array(columns),
                "timestep": self._array("timestep", np.int64, (n,)),
                "box_bounds": self._array("box_bounds", np.float64,
                                          (n, *self._bounds_shape)),
                "id": self._ids[:, 0],
                "type": self._ids[:, 1],
            }
            for key, dtype, cols in self._atom_arrays:
                width = cols.stop - cols.start
                arrays[key] = self._array(key, dtype, (n, n_atoms, width))
            # write under another name first: an interrupted write must not
            # leave a broken archive that looks complete
            part = f"{filename}.part"
            with open(part, "wb") as fout:
                np.savez_compressed(fout, **arrays)
            os.replace(part, filename)
            del arrays  # release the buffers and memory maps
        finally:
            self.discard()
        return True

    def discard(self) -> None:
        """Drop the collected frames and remove the spool files."""
        for key, sink in self._sinks.items():
            sink.close()
            if self._spool is not None:
                try:
                    os.remove(f"{self._spool}.{key}")
                except FileNotFoundError:
                    pass
        self._sinks = {}
        self._n = 0
        self._ids = None
        self._bounds_shape = None


def read_npz_archive(filename: Union[str, Path]) -> Dict[str, np.ndarray]:
    """Read a segment archive written by ``CGDNANpzWriter`` (with or
    without the velocity arrays ``v`` and ``angmom``)."""
    with np.load(filename, allow_pickle=False) as npz:
        out = {key: npz[key] for key in npz.files}
    if str(out.get("format")) not in NPZ_FORMATS:
        raise ValueError(
            f"{filename} is not a {' or '.join(NPZ_FORMATS)} archive")
    return out


def npz_frame(
    archive: Dict[str, np.ndarray], idx: int
) -> Tuple[np.ndarray, np.ndarray]:
    """Frame ``idx`` as (box bounds (3, 2), rows (N, 18)), like
    ``read_cgdna_frame`` on the .lammpstrj (float32 precision).

    For an archive without velocities (written with
    ``write_npz_velocities = false``) the velocity and angular momentum
    columns are NaN."""
    n_atoms = len(archive["id"])

    def vel(key):
        if key in archive:
            return archive[key][idx]
        return np.full((n_atoms, 3), np.nan)

    data = np.hstack([
        archive["id"][:, None], archive["type"][:, None],
        archive["x"][idx], archive["image"][idx], vel("v"),
        archive["quat"][idx], vel("angmom"),
    ]).astype(np.float64)
    return archive["box_bounds"][idx].copy(), data


def load_path_npz(
    path_dir: Union[str, Path], allow_missing: bool = False
) -> Dict[str, np.ndarray]:
    """Collect the archived frames of a stored path in traj.txt order.

    Args:
        path_dir: The path folder in the load directory (with traj.txt and
            accepted/).
        allow_missing: If False, a missing archive file raises an error;
            if True, the rows of such segments are left out.

    Returns:
        One entry per traj.txt row (row i is path step ``step[i]`` and the
        same row of order.txt): ``step``, ``vel`` (the traj.txt velocity
        flag, -1 = reversed), ``timestep``, ``box_bounds``, ``x``,
        ``image``, ``v``, ``quat`` and ``angmom``, exactly as stored for that
        frame of the segment (velocities are not flipped). ``v`` and
        ``angmom`` are left out unless every archive of the path has them
        (archives written with ``write_npz_velocities = false`` do not).
    """
    path_dir = Path(path_dir)
    archives: Dict[str, Any] = {}
    keys = ("timestep", "box_bounds", "x", "image", "v", "quat", "angmom")
    out: Dict[str, List[Any]] = {key: [] for key in ("step", "vel") + keys}
    with_velocities = True
    with open(path_dir / "traj.txt", encoding="utf-8") as fin:
        for line in fin:
            if line.startswith("#") or not line.strip():
                continue
            step, fname, idx, vel = line.split()[:4]
            fname = os.path.basename(fname)
            if fname not in archives:
                npz_file = path_dir / "accepted" / (
                    os.path.splitext(fname)[0] + ".npz")
                if npz_file.is_file():
                    archives[fname] = read_npz_archive(npz_file)
                elif allow_missing:
                    archives[fname] = None
                else:
                    raise FileNotFoundError(f"No archive {npz_file}")
            arc = archives[fname]
            if arc is None:
                continue
            out["step"].append(int(step))
            out["vel"].append(int(vel))
            with_velocities = with_velocities and all(
                key in arc for key in NPZ_VELOCITY_ARRAYS)
            for key in keys:
                if key in arc:
                    out[key].append(arc[key][int(idx)])
    if not with_velocities:
        for key in NPZ_VELOCITY_ARRAYS:
            del out[key]
    return {key: np.array(val) for key, val in out.items()}


class LAMMPSCGDNAEngine(EngineBase):
    """Run oxDNA-model simulations with LAMMPS (CG-DNA package)."""

    def __init__(
        self,
        lmp: str,
        input_path: Union[str, Path],
        timestep: float,
        subcycles: int,
        temperature: float,
        exe_path: Union[str, Path, None] = None,
        sleep: float = 0.1,
        keep_traj_fnames: Union[List[str], Tuple[str, ...]] = (),
        write_npz_velocities: bool = True,
    ):
        """Set up the engine.

        Args:
            lmp: Command to run LAMMPS (built with CG-DNA).
            input_path: Directory with ``lammps.input`` and ``lammps.data``.
            timestep: Time step (lj units).
            subcycles: Steps between stored frames.
            temperature: Temperature in LAMMPS lj units (kT).
            exe_path: Directory relative paths refer to (default: cwd).
            sleep: Seconds between reads of the running dump.
            keep_traj_fnames: ``keep_traj_fnames`` of [output], passed on by
                the engine factory. If it contains ".npz", a compact
                ``<segment>.npz`` copy is written next to every trajectory
                (see the module docstring).
            write_npz_velocities: ``write_npz_velocities`` of [engine]. If
                False, the .npz archive leaves out the translational
                velocities and angular momenta (about half of its size);
                the .lammpstrj keeps them. Default True.
        """
        super().__init__("LAMMPS CG-DNA engine", timestep, subcycles)
        self.name = "lammps_cgdna"
        self.ext = "lammpstrj"
        self.lmp = shlex.split(lmp)
        self.sleep = sleep
        exe_path = Path.cwd() if exe_path is None else Path(exe_path)
        self.input_path = (exe_path / input_path).resolve()
        self.input_files = {
            "input": self.input_path / "lammps.input",
            "data": self.input_path / "lammps.data",
        }
        self.integrator = check_cgdna_input(self.input_files["input"])
        self.template = read_data_template(self.input_files["data"])
        atoms = self.template["sections"]["Atoms"]
        ellip = self.template["sections"]["Ellipsoids"]
        self.n_atoms = len(atoms)
        # mass = density * ellipsoid volume; body inertia as in LAMMPS
        shape = np.array([[float(v) for v in row[1:4]] for row in ellip])
        density = np.array([float(row[7]) for row in atoms])
        self.mass = density * np.pi / 6.0 * np.prod(shape, axis=1)
        semi2 = (shape / 2.0) ** 2
        self.inertia = 0.2 * self.mass[:, None] * np.stack(
            [semi2[:, 1] + semi2[:, 2], semi2[:, 0] + semi2[:, 2],
             semi2[:, 0] + semi2[:, 1]], axis=1)
        self._check_mass_override()
        self.temperature = temperature
        self.kt = temperature
        self._beta = 1.0 / temperature
        # write archives only if infretis keeps them with the stored paths;
        # otherwise clean_up would delete them again
        self.npz_archive = ".npz" in keep_traj_fnames
        if not isinstance(write_npz_velocities, bool):
            raise TypeError(
                "write_npz_velocities must be true or false, not "
                f"{write_npz_velocities!r}")
        self.write_npz_velocities = write_npz_velocities
        if self.npz_archive:
            logger.info(
                "Writing a .npz copy of every trajectory (%s)",
                "with velocities" if write_npz_velocities
                else "without velocities and angular momenta")

    def new_npz_writer(
        self, spool: Union[str, Path, None] = None
    ) -> Union[CGDNANpzWriter, None]:
        """Return an empty archive writer if archiving is on, else None.

        ``spool``: file name prefix for the frames while the segment runs
        (see CGDNANpzWriter); None keeps them in memory."""
        if not self.npz_archive:
            return None
        return CGDNANpzWriter(
            spool, write_velocities=self.write_npz_velocities)

    def _check_mass_override(self) -> None:
        """Masses must come from the data file (density), not `set`."""
        with open(self.input_files["input"], encoding="utf-8") as fin:
            for line in fin:
                match = re.match(r"^\s*set\s+\S+\s+\S+\s+mass\s+(\S+)", line)
                if match and not np.allclose(
                    self.mass, float(match.group(1)), rtol=1e-6
                ):
                    raise ValueError(
                        f"'{line.strip()}' differs from the data-file "
                        f"masses ({self.mass.min():.6g}..."
                        f"{self.mass.max():.6g}); set masses via density."
                    )

    # ---------------------------------------------------------------- I/O
    def _frame_state(self, bounds, data):
        """(pos (N, 9), vel (N, 6), box (3,)) from a frame."""
        box = bounds[:, 1] - bounds[:, 0]
        xyz = data[:, 2:5] + data[:, 5:8] * box
        rot = quat_to_axes(data[:, 11:15])
        pos = np.hstack([xyz, rot[:, :, 0], rot[:, :, 2]])
        vel = np.hstack([data[:, 8:11], data[:, 15:18]])
        return pos, vel, box

    def _read_configuration(
        self, filename: str
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, None]:
        """Read a single-frame configuration file."""
        pos, vel, box = self._frame_state(
            *read_cgdna_frame(filename, 0, self.n_atoms)
        )
        return pos, vel, box, None

    def _extract_frame(self, traj_file: str, idx: int, out_file: str) -> None:
        """Copy frame ``idx`` of a trajectory to a new file."""
        bounds, data = read_cgdna_frame(traj_file, idx, self.n_atoms)
        write_cgdna_frame(out_file, bounds, data)

    def _reverse_velocities(self, filename: str, outfile: str) -> None:
        """Negate v and the angular momentum."""
        bounds, data = read_cgdna_frame(filename, 0, self.n_atoms)
        data[:, 8:11] *= -1.0
        data[:, 15:18] *= -1.0
        write_cgdna_frame(outfile, bounds, data)

    def _write_data(self, outfile: str, bounds, data) -> None:
        """Write a data file: template topology + this frame's state."""
        tmpl = self.template
        sec = tmpl["sections"]
        with open(outfile, "w", encoding="utf-8") as fout:
            for line in tmpl["header"]:
                tok = line.split()
                for k, ax in enumerate("xyz"):
                    if tok[2:4] == [f"{ax}lo", f"{ax}hi"]:
                        line = (f"{bounds[k, 0]:.15g} {bounds[k, 1]:.15g} "
                                f"{ax}lo {ax}hi")
                fout.write(line + "\n")
            for name, title in tmpl["order"]:
                fout.write(f"{title}\n\n")
                if name == "Atoms":
                    for row, d in zip(sec["Atoms"], data):
                        x = " ".join(f"{v:.15g}" for v in d[2:5])
                        img = " ".join(str(int(v)) for v in d[5:8])
                        fout.write(f"{row[0]} {row[1]} {x} "
                                   f"{' '.join(row[5:8])} {img}\n")
                elif name == "Velocities":
                    for d in data:
                        vals = " ".join(
                            f"{v:.15g}" for v in (*d[8:11], *d[15:18]))
                        fout.write(f"{int(d[0])} {vals}\n")
                elif name == "Ellipsoids":
                    for row, d in zip(sec["Ellipsoids"], data):
                        q = " ".join(f"{v:.15g}" for v in d[11:15])
                        fout.write(f"{row[0]} {' '.join(row[1:4])} {q}\n")
                else:
                    for row in sec[name]:
                        fout.write(" ".join(row) + "\n")
                fout.write("\n")
            if "Velocities" not in sec:
                fout.write("Velocities\n\n")
                for d in data:
                    vals = " ".join(f"{v:.15g}" for v in (*d[8:11], *d[15:18]))
                    fout.write(f"{int(d[0])} {vals}\n")

    # --------------------------------------------------------- dynamics
    def modify_velocities(
        self, system: System, vel_settings: Dict[str, Any]
    ) -> Tuple[float, float]:
        """Draw v and angular momenta from Maxwell-Boltzmann."""
        bounds, data = read_cgdna_frame(
            self.dump_frame(system), 0, self.n_atoms)
        ekin_old = self._ekin(data)
        sig_v = np.sqrt(self.kt / self.mass)[:, None]
        data[:, 8:11] = self.rgen.normal(size=(self.n_atoms, 3)) * sig_v
        if vel_settings.get("zero_momentum", False):
            momentum = (self.mass[:, None] * data[:, 8:11]).sum(0)
            vcom = momentum / self.mass.sum()
            data[:, 8:11] -= vcom
        # body-frame angular momentum per principal axis, then to space frame
        l_body = self.rgen.normal(size=(self.n_atoms, 3)) * np.sqrt(
            self.kt * self.inertia)
        rot = quat_to_axes(data[:, 11:15])
        data[:, 15:18] = np.einsum("nij,nj->ni", rot, l_body)
        ekin_new = self._ekin(data)
        conf_out = os.path.join(self.exe_dir, f"genvel.{self.ext}")
        write_cgdna_frame(conf_out, bounds, data)
        system.config = (conf_out, 0)
        system.ekin = ekin_new
        dek = float("inf") if ekin_old == 0.0 else ekin_new - ekin_old
        return dek, ekin_new

    def _ekin(self, data: np.ndarray) -> float:
        """Translational + rotational kinetic energy."""
        rot = quat_to_axes(data[:, 11:15])
        l_body = np.einsum("nji,nj->ni", rot, data[:, 15:18])
        return float(0.5 * np.sum(self.mass[:, None] * data[:, 8:11] ** 2)
                     + 0.5 * np.sum(l_body ** 2 / self.inertia))

    def set_mdrun(self, md_items: Dict[str, Any]) -> None:
        """Set the execution directory for the worker."""
        self.exe_dir = md_items["exe_dir"]

    def _propagate_from(
        self,
        name: str,
        path: InfPath,
        system: System,
        ensemble: Dict[str, Any],
        msg_file: FileIO,
        reverse: bool = False,
    ) -> Tuple[bool, str]:
        """Run LAMMPS from ``system.config`` and fill ``path``."""
        left, _, right = ensemble["interfaces"]
        traj_file = os.path.join(self.exe_dir, f"{name}.{self.ext}")
        data_file = os.path.join(self.exe_dir, f"{name}.data")
        run_input = os.path.join(self.exe_dir, f"{name}.input")
        log_file = os.path.join(self.exe_dir, f"{name}.log")
        out_name = os.path.join(self.exe_dir, f"{name}.stdout")
        msg_file.write(f"# Trajectory file is: {traj_file}")

        bounds, data = read_cgdna_frame(system.config[0], 0, self.n_atoms)
        self._write_data(data_file, bounds, data)
        write_for_run(
            self.input_files["input"],
            run_input,
            {
                "infretis_subcycles": self.subcycles,
                "infretis_timestep": self.timestep,
                "infretis_nsteps": (path.maxlen - 1) * self.subcycles,
                "infretis_initconf": data_file,
                "infretis_name": name,
                "infretis_temperature": self.temperature,
                # LAMMPS' Marsaglia generator accepts seeds up to 9e8
                "infretis_seed": int(self.rgen.integers(1, 900_000_000)),
            },
        )
        cmd = [*self.lmp, "-in", run_input, "-log", log_file,
               "-screen", "none"]
        status, success, stop, killed = "Running", False, False, False
        with open(out_name, "wb") as fout:
            exe = subprocess.Popen(
                cmd, stdout=fout, stderr=subprocess.STDOUT,
                cwd=self.exe_dir, preexec_fn=os.setsid,
            )
            try:
                reader = CGDNAFrameReader(traj_file, self.n_atoms)
                # frames go to spool files in the worker directory, not
                # into memory (removed by archive.write/discard)
                archive = self.new_npz_writer(
                    spool=os.path.join(self.exe_dir, f"{name}.npzspool"))
                step_nr = 0
                ekin = []
                while not stop:
                    finished = exe.poll() is not None
                    for frame_bounds, frame in reader.read_new():
                        if archive is not None:
                            # every frame of the dump, also after the path end
                            archive.add(reader.timesteps[len(archive)],
                                        frame_bounds, frame)
                        if stop:
                            continue  # path ended: frame only archived
                        pos, vel, box = self._frame_state(frame_bounds, frame)
                        ekin.append(self._ekin(frame))
                        order = self.calculate_order(
                            system, xyz=pos, vel=vel, box=box)
                        msg_file.write(
                            f'{step_nr} {" ".join(str(j) for j in order)}')
                        snapshot = {"order": order,
                                    "config": (traj_file, step_nr),
                                    "vel_rev": reverse}
                        status, success, stop = self.add_to_path(
                            path, self.snapshot_to_system(system, snapshot),
                            left, right)
                        step_nr += 1
                    if finished or stop:
                        break
                    sleep(self.sleep)
                if stop and exe.poll() is None:
                    os.killpg(os.getpgid(exe.pid), signal.SIGTERM)
                    killed = True
                return_code = exe.wait(timeout=360)
            finally:
                if exe.poll() is None:
                    os.killpg(os.getpgid(exe.pid), signal.SIGKILL)
                    exe.wait()
        if return_code != 0 and not killed:
            if archive is not None:
                archive.discard()
            msg = (f"LAMMPS failed with return code {return_code}.\n"
                   f"Command: {' '.join(cmd)}\nSee {out_name}")
            logger.error(msg)
            raise RuntimeError(msg)
        if not stop:
            status, success = "LAMMPS ended before path end", False
        if archive is not None:
            # the frames LAMMPS wrote before it was stopped (a partly
            # written last frame is skipped, as by the reader above)
            for frame_bounds, frame in reader.read_new():
                archive.add(reader.timesteps[len(archive)], frame_bounds,
                            frame)
            # same base name as the trajectory, so infretis moves it along
            # (keep_traj_fnames) and the frame numbers match traj.txt
            archive.write(os.path.join(self.exe_dir, f"{name}.npz"))

        # potential energy from the log; kinetic energy (translational +
        # rotational, which LAMMPS' ke/etotal leave out) from the frames
        energy = read_energies(log_file) if os.path.isfile(log_file) else {}
        end = path.length
        vpot = list(energy.get("PotEng", [])[:end])
        vpot += [None] * (end - len(vpot))
        ekin = ekin[:end]
        etot = [None if u is None else u + k for u, k in zip(vpot, ekin)]
        temp = [k / (3.0 * self.n_atoms) for k in ekin]  # 6 dof per site
        path.update_energies(ekin, vpot, etot, temp)
        for fname in (data_file, run_input, log_file, out_name):
            self._removefile(fname)
        msg_file.write("# Propagation done.")
        return success, status
