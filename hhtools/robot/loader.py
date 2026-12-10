"""URDF loader + URDF→MJCF transpile for hhtools robot presets.

Pipeline (single function :func:`load_robot`):

1. Resolve the ``RobotPreset`` (from the registry or a direct path).
2. Parse the URDF with :mod:`yourdfpy` — we rely on its trimesh-based scene
   output for UI rendering and its link/joint graph for topology.
3. Compile the URDF into a MuJoCo :class:`mujoco.MjModel` — this both serves
   as a parse validator (mujoco is stricter than yourdfpy and catches things
   like non-unit inertia matrices early) and produces the derived ``.xml``
   artefact Newton's MJCF backend can consume.
4. Pack everything into a concrete :class:`URDFRobotModel`.

Design notes:

* URDF→MJCF is done via ``mujoco.MjModel.from_xml_path(...).save_xml(...)``;
  we don't shell out or depend on ``urdf2mjcf``.  This keeps the conversion
  in the same process and reports errors through the standard mujoco C++
  exception pipeline.
* yourdfpy can produce an empty trimesh scene when the URDF references mesh
  files we can't locate.  :func:`_resolve_mesh_search_paths` tries the preset's
  declared search paths first, then the URDF file's directory, then any
  ``meshes/`` sibling — enough for the RP1 layout (``urdf/rp1.urdf`` with
  ``../meshes/``) and the "flat" layout (``robot.urdf`` with sibling ``meshes/``).
* We never mutate the URDF file; the MJCF output is written to a temp file
  if callers need the path (e.g. for ``newton.ModelBuilder().add_mjcf(...)``),
  otherwise the XML string is kept in-memory on :class:`URDFRobotModel`.
"""

from __future__ import annotations

import logging
import tempfile
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from hhtools.robot.base import JointInfo, LinkInfo, RobotModel, RobotPreset

if TYPE_CHECKING:  # pragma: no cover — import only for type checkers
    import mujoco
    import trimesh
    import yourdfpy


def _import_mujoco() -> Any:
    try:
        import mujoco
    except ImportError as err:
        raise ImportError(
            "mujoco is required to compile URDF models into MuJoCo MJCF. "
            "Install the full retargeting extras on a supported Python (< 3.14)."
        ) from err
    return mujoco


def _import_yourdfpy() -> Any:
    try:
        import yourdfpy
    except ImportError as err:
        raise ImportError(
            "yourdfpy is required to load URDF robot models. "
            "Install the robot/retargeting extras on a supported Python (< 3.14)."
        ) from err
    return yourdfpy


_log = logging.getLogger(__name__)
# Serialises MuJoCo URDF→MJCF compilation because legacy ``mj_saveLastXML``
# reads MuJoCo's process-global "last compiled model" slot and because
# on-demand compilation may persist repaired URDFs next to the source file.
_MJCF_COMPILE_LOCK = threading.RLock()
MJCF_COMPILE_LOCK = _MJCF_COMPILE_LOCK


def _urdf_stat_key(path: Path) -> tuple[int, int, int] | None:
    try:
        st = path.stat()
    except OSError:
        return None
    return (st.st_mtime_ns, st.st_size, st.st_ino)


# --------------------------------------------------------------------------- concrete model


@dataclass
class URDFRobotModel(RobotModel):
    """Concrete :class:`RobotModel` backed by yourdfpy + mujoco.

    Fields are populated by :func:`load_robot`; the dataclass itself is a
    dumb container so we can pickle it, cache it, etc.
    """

    _preset: RobotPreset
    _links: tuple[LinkInfo, ...]
    _joints: tuple[JointInfo, ...]
    _base_link: str
    _actuated: tuple[JointInfo, ...]

    # yourdfpy.URDF is mutable (it holds scenegraph state for rendering) so we
    # keep it behind an underscore and expose an immutable view via methods.
    urdf: yourdfpy.URDF = field(repr=False)
    # Derived MJCF XML string (not a path — we only write to disk on request).
    # Newton's MJCF loader wants a path, so :meth:`write_mjcf` is the public
    # way to materialise it.
    mjcf_xml: str = field(default="", repr=False)
    mujoco_model: mujoco.MjModel | None = field(default=None, repr=False)
    _mjcf_compile_failed_stat: tuple[int, int, int] | None = field(
        default=None, repr=False, compare=False
    )

    # ---- ABC implementation ----------------------------------------------------

    @property
    def preset(self) -> RobotPreset:
        return self._preset

    @property
    def links(self) -> tuple[LinkInfo, ...]:
        return self._links

    @property
    def joints(self) -> tuple[JointInfo, ...]:
        return self._joints

    @property
    def base_link(self) -> str:
        return self._base_link

    @property
    def actuated_joints(self) -> tuple[JointInfo, ...]:
        return self._actuated

    # ---- rendering helpers -----------------------------------------------------

    def trimesh_scene(self, *, collision: bool = False) -> "trimesh.Scene":
        """Return the URDF's trimesh scene at the current joint configuration.

        ``collision=False`` (default) uses visual meshes; ``True`` uses the
        URDF ``<collision>`` geometries — usually a cheap decomposition meant
        for the physics solver, handy if the viewer wants to show bounds
        without hitting a multi-million-tri visual mesh.
        """
        return self.urdf.scene if not collision else self.urdf.collision_scene

    def zero_configuration(self) -> dict[str, float]:
        """All actuated joints at 0 — the canonical T-pose for most humanoids.

        Returned as ``{joint_name: q}`` so callers can pass it verbatim to
        ``urdf.update_cfg(...)`` without worrying about DOF ordering.
        """
        return {j.name: 0.0 for j in self._actuated}

    def apply_configuration(self, q: dict[str, float] | np.ndarray) -> None:
        """Set actuated joint angles.

        ``q`` can be:
        * a ``dict`` keyed by joint name (missing joints default to 0), or
        * a 1-D array / sequence in the order returned by :meth:`dof_names`.

        Mutates ``self.urdf`` in place — the trimesh scene returned from
        :meth:`trimesh_scene` reflects the change immediately (yourdfpy
        invalidates transforms on update).
        """
        if isinstance(q, dict):
            cfg = {j.name: float(q.get(j.name, 0.0)) for j in self._actuated}
            self.urdf.update_cfg(cfg)
            return
        arr = np.asarray(q, dtype=float).reshape(-1)
        if arr.size != len(self._actuated):
            raise ValueError(
                f"configuration array has {arr.size} elements but robot "
                f"has {len(self._actuated)} actuated joints"
            )
        cfg = {j.name: float(v) for j, v in zip(self._actuated, arr, strict=True)}
        self.urdf.update_cfg(cfg)

    def write_mjcf(self, path: str | Path | None = None) -> Path:
        """Persist the MJCF XML to ``path`` (or a temp file) and return the path.

        Newton's MJCF backend (``ModelBuilder.add_mjcf``) requires a file
        path, not a string — this method is the bridge.  Temp-file outputs
        are tagged with the robot name so they're obvious in ``/tmp``.
        """
        if not self.mjcf_xml:
            raise RuntimeError(
                "mjcf_xml is empty; this URDFRobotModel was loaded without "
                "compile_mjcf=True and no MJCF is available"
            )
        if path is None:
            fd, tmp = tempfile.mkstemp(prefix=f"hhtools_{self._preset.name}_", suffix=".mjcf.xml")
            import os

            with os.fdopen(fd, "w", encoding="utf-8") as fp:
                fp.write(self.mjcf_xml)
            return Path(tmp)
        out = Path(path)
        out.write_text(self.mjcf_xml, encoding="utf-8")
        return out


# --------------------------------------------------------------------------- public API


def load_robot(
    preset: RobotPreset,
    *,
    compile_mjcf: bool = True,
    build_collision_scene: bool = False,
) -> URDFRobotModel:
    """Materialise a :class:`RobotPreset` into a live :class:`URDFRobotModel`.

    Args:
        preset: A :class:`RobotPreset` — typically obtained from
            :func:`hhtools.robot.registry.get`.
        compile_mjcf: Whether to also compile the URDF into an MJCF string.
            ``True`` is the default because (a) MuJoCo's parser is a better
            validator than yourdfpy's (catches zero-mass links, malformed
            inertias, non-unit axes), and (b) Newton's IK / simulation path
            needs MJCF anyway.  Set ``False`` for UI-only code paths on
            underpowered machines.
        build_collision_scene: Pass-through to :class:`yourdfpy.URDF.load` —
            disabled by default because collision scenes are ~5× slower to
            load and we don't need them for the viewer.

    Raises:
        FileNotFoundError: when ``preset.urdf_path`` is missing or None.
            Registry-level presets with ``has_urdf=False`` short-circuit here
            so the viewer can render the preset as "awaiting URDF" without
            needing to guard every call site.
        RuntimeError: when yourdfpy fails to parse the URDF or mujoco fails
            to compile the MJCF.  The original exception is chained for
            diagnosis.
    """
    if preset.urdf_path is None or not preset.urdf_path.is_file():
        raise FileNotFoundError(
            f"robot preset {preset.name!r} has no URDF on disk "
            f"(expected at {preset.urdf_path}).  Populate the directory "
            f"or remove the preset.  See configs/robots/_template/README.md."
        )

    if preset.ik_map:
        try:
            from hhtools.robot.kinematics import validate_ik_map

            for issue in validate_ik_map(preset.urdf_path, preset.ik_map):
                _log.warning("robot %r ik_map: %s", preset.name, issue.format())
        except Exception:
            pass

    search_paths = _resolve_mesh_search_paths(preset)

    yourdfpy = _import_yourdfpy()

    try:
        urdf = yourdfpy.URDF.load(
            str(preset.urdf_path),
            mesh_dir=search_paths[0] if search_paths else None,
            # Extra lookup directories beyond ``mesh_dir`` — yourdfpy walks them
            # in order.  Pushing all declared paths in makes the loader tolerant
            # of URDFs authored with either ``package://`` or bare relative paths.
            filename_handler=_build_filename_handler(preset.urdf_path, search_paths),
            build_collision_scene_graph=build_collision_scene,
            load_meshes=True,
            build_scene_graph=True,
        )
    except Exception as err:
        raise RuntimeError(
            f"yourdfpy failed to parse {preset.urdf_path}: {err}"
        ) from err

    links = _collect_links(urdf)
    joints = _collect_joints(urdf)
    base = _find_base_link(urdf, links)
    actuated = _order_actuated(joints, preset.dof_order)

    mjcf_xml = ""
    mujoco_model: mujoco.MjModel | None = None
    mjcf_compile_failed_stat: tuple[int, int, int] | None = None
    if compile_mjcf:
        try:
            mujoco_model, mjcf_xml = _compile_mjcf(preset.urdf_path, search_paths)
        except Exception as err:
            # URDF→MJCF can legitimately fail on URDFs with features mujoco
            # doesn't support (e.g. transmission tags, SDF-only fields) —
            # report but don't block UI-only paths.
            _log.warning(
                "URDF→MJCF compilation failed for %s: %s.  UI rendering will "
                "still work but Newton simulation/IK will be unavailable.",
                preset.name, err,
            )
            mujoco_model = None
            mjcf_xml = ""
            if not isinstance(err, OSError):
                mjcf_compile_failed_stat = _urdf_stat_key(preset.urdf_path)

    return URDFRobotModel(
        _preset=preset,
        _links=links,
        _joints=joints,
        _base_link=base,
        _actuated=actuated,
        urdf=urdf,
        mjcf_xml=mjcf_xml,
        mujoco_model=mujoco_model,
        _mjcf_compile_failed_stat=mjcf_compile_failed_stat,
    )


def ensure_mujoco_model(robot: Any) -> mujoco.MjModel | None:
    """Compile and attach ``robot.mujoco_model`` on demand when deferred.

    Callers that only need URDF kinematics/UI metadata may load a preset with
    ``compile_mjcf=False`` and cache the resulting :class:`URDFRobotModel`.
    Downstream retargeters (FRAX collision sphere fitting, Newton MJCF export,
    Web R2R/H2R jobs) call this helper so a deferred cache entry is transparently
    upgraded instead of running with ``mujoco_model=None``.

    Transient I/O failures (``OSError``) are never latched, and deterministic
    MuJoCo XML failures are keyed on the URDF file's stat tuple so replacing or
    fixing the URDF on disk automatically retries compilation.
    """
    mj = getattr(robot, "mujoco_model", None)
    if mj is not None:
        return mj
    if not isinstance(robot, URDFRobotModel):
        return None
    urdf_path = robot.preset.urdf_path
    if urdf_path is None or not urdf_path.is_file():
        return None
    stat_key = _urdf_stat_key(urdf_path)
    if stat_key is not None and robot._mjcf_compile_failed_stat == stat_key:
        return None
    with _MJCF_COMPILE_LOCK:
        stat_key = _urdf_stat_key(urdf_path)
        if robot.mujoco_model is None and (
            stat_key is None or robot._mjcf_compile_failed_stat != stat_key
        ):
            try:
                search_paths = _resolve_mesh_search_paths(robot.preset)
                robot.mujoco_model, robot.mjcf_xml = _compile_mjcf(urdf_path, search_paths)
                robot._mjcf_compile_failed_stat = None
            except Exception as err:
                if not isinstance(err, OSError):
                    robot._mjcf_compile_failed_stat = _urdf_stat_key(urdf_path)
                _log.warning(
                    "On-demand URDF→MJCF compilation failed for %s: %s",
                    robot.preset.name,
                    err,
                )
        return robot.mujoco_model


# --------------------------------------------------------------------------- internals


def _resolve_mesh_search_paths(preset: RobotPreset) -> list[Path]:
    """Best-effort list of directories to look for URDF mesh files in.

    Order of precedence:
    1. ``robot.yaml:mesh_search_paths`` (user intent wins).
    2. The URDF's own parent directory (plain flat layout).
    3. ``<urdf_parent>/../meshes`` (RP1-style ``urdf/rp1.urdf`` + ``../meshes``).
    4. ``<robot_root>/meshes`` (hhtools preset convention).

    Duplicates and non-existent entries are filtered out so the caller can
    pass the result to yourdfpy without worrying about ``FileNotFoundError``.
    """
    if preset.urdf_path is None:
        return []
    roots: list[Path] = []
    seen: set[Path] = set()

    def _add(p: Path) -> None:
        try:
            resolved = p.resolve()
        except OSError:
            return
        if resolved in seen:
            return
        if resolved.is_dir():
            roots.append(resolved)
            seen.add(resolved)

    for p in preset.mesh_search_paths:
        _add(p)
    urdf_parent = preset.urdf_path.parent
    _add(urdf_parent)
    _add(urdf_parent.parent)
    _add(urdf_parent.parent / "meshes")
    _add(urdf_parent.parent / "mesh")
    _add(urdf_parent.parent / "convex")
    _add(urdf_parent / "assets")
    _add(urdf_parent.parent / "assets")
    _add(preset.root_dir / "meshes")
    return roots


def _build_filename_handler(urdf_path: Path, search_paths: list[Path]):
    """Yourdfpy filename handler that walks our full search-path list.

    Yourdfpy's default handler only looks at the single ``mesh_dir`` it's
    passed — that's not enough for URDFs that mix ``package://`` and bare
    relative paths (rp1 does exactly that).  Our handler:

    1. strips any ``package://<pkg>/`` prefix (URDF convention — we treat
       the package name as a no-op since our meshes are shipped alongside);
    2. tries each search path in order;
    3. falls back to the raw path (so absolute paths still work).
    """

    def _handler(fname: str) -> str:
        if fname.startswith("package://"):
            # ``package://unitree_g1/meshes/foo.stl`` → ``meshes/foo.stl``.
            rest = fname[len("package://"):]
            _pkg, _, tail = rest.partition("/")
            fname = tail or rest
        # Absolute path or already resolvable — let yourdfpy have it.
        candidate = Path(fname)
        if candidate.is_absolute() and candidate.is_file():
            return str(candidate)
        # Relative: try each declared root, then URDF parent.
        for root in [*search_paths, urdf_path.parent]:
            trial = root / fname
            if trial.is_file():
                return str(trial)
            # Sometimes URDFs nest ``meshes/foo.stl`` from the urdf parent;
            # other times they write ``foo.stl`` and expect a sibling
            # ``meshes/`` directory.  Try both.
            trial_meshes = root / "meshes" / Path(fname).name
            if trial_meshes.is_file():
                return str(trial_meshes)
        return fname  # fall through — yourdfpy will log a missing-mesh warning

    return _handler


def _collect_links(urdf: yourdfpy.URDF) -> tuple[LinkInfo, ...]:
    """Extract ordered :class:`LinkInfo` records from a yourdfpy URDF.

    Order matches URDF parse order (``urdf.robot.links``), which is what
    mujoco / Newton also use — keeping them aligned means "link index 3"
    means the same thing across tools.
    """
    out: list[LinkInfo] = []
    # Build parent and child-joint lookups up front.
    parent_of: dict[str, str | None] = {}
    children: dict[str, list[str]] = {}
    for joint in urdf.robot.joints:
        parent_of[joint.child] = joint.parent
        children.setdefault(joint.parent, []).append(joint.name)
    for link in urdf.robot.links:
        out.append(
            LinkInfo(
                name=link.name,
                parent=parent_of.get(link.name),
                child_joint_names=tuple(children.get(link.name, ())),
            )
        )
    return tuple(out)


def _collect_joints(urdf: yourdfpy.URDF) -> tuple[JointInfo, ...]:
    """Extract ordered :class:`JointInfo` records from a yourdfpy URDF."""
    out: list[JointInfo] = []
    for joint in urdf.robot.joints:
        axis = tuple(float(x) for x in (joint.axis if joint.axis is not None else (0.0, 0.0, 1.0)))
        lim = joint.limit
        mimic = getattr(joint, "mimic", None)
        mimic_joint: str | None = None
        mimic_multiplier = 1.0
        mimic_offset = 0.0
        if mimic is not None:
            raw_driver = getattr(mimic, "joint", None)
            if raw_driver:
                mimic_joint = str(raw_driver)
                raw_mult = getattr(mimic, "multiplier", None)
                raw_off = getattr(mimic, "offset", None)
                mimic_multiplier = 1.0 if raw_mult is None else float(raw_mult)
                mimic_offset = 0.0 if raw_off is None else float(raw_off)
        out.append(
            JointInfo(
                name=joint.name,
                joint_type=joint.type,  # type: ignore[arg-type]
                parent_link=joint.parent,
                child_link=joint.child,
                axis=axis,  # type: ignore[arg-type]
                limit_lower=getattr(lim, "lower", None) if lim is not None else None,
                limit_upper=getattr(lim, "upper", None) if lim is not None else None,
                velocity_limit=getattr(lim, "velocity", None) if lim is not None else None,
                effort_limit=getattr(lim, "effort", None) if lim is not None else None,
                mimic_joint=mimic_joint,
                mimic_multiplier=mimic_multiplier,
                mimic_offset=mimic_offset,
            )
        )
    return tuple(out)


def _find_base_link(
    urdf: yourdfpy.URDF, links: tuple[LinkInfo, ...],
) -> str:
    """Root of the URDF kinematic tree — the one link with no parent.

    URDF requires exactly one; yourdfpy already rejects URDFs with multiple
    roots at parse time, so this is just bookkeeping.
    """
    try:
        return urdf.base_link  # yourdfpy provides this directly
    except AttributeError:
        pass
    roots = [link for link in links if link.parent is None]
    if len(roots) != 1:
        raise RuntimeError(
            f"URDF has {len(roots)} root link(s); expected exactly 1.  "
            f"Roots: {[r.name for r in roots]}"
        )
    return roots[0].name


def _order_actuated(
    joints: tuple[JointInfo, ...], dof_order: tuple[str, ...],
) -> tuple[JointInfo, ...]:
    """Return actuated joints in the order declared by ``robot.yaml.dof_order``.

    Behaviour:
    * ``dof_order`` empty → fall back to URDF parse order (filter out fixed).
      Good enough for quick experiments, but flagged in the CSV header comment
      so users know their export order isn't pinned.
    * ``dof_order`` non-empty → each name must match an actuated joint; any
      unknown name raises, any missing actuated joint raises.  This is
      intentional: a partial ``dof_order`` silently skipping DOFs would
      produce CSVs that look fine but fail later in IK, and those bugs are
      horrible to debug.
    """
    actuated_all = [j for j in joints if j.is_actuated]
    if not dof_order:
        return tuple(actuated_all)
    by_name = {j.name: j for j in actuated_all}
    all_by_name = {j.name: j for j in joints}
    ordered: list[JointInfo] = []
    for name in dof_order:
        if name in by_name:
            ordered.append(by_name[name])
            continue
        joint = all_by_name.get(name)
        if joint is not None and not joint.is_actuated:
            _log.warning(
                "robot.yaml dof_order skips non-scalar joint %r (type=%s); "
                "floating/planar roots belong in qpos[0:7], not dof_order",
                name,
                joint.joint_type,
            )
            continue
        raise ValueError(
            f"robot.yaml dof_order references joint {name!r} which is "
            f"not an actuated joint in the URDF.  Available: "
            f"{sorted(by_name)}"
        )
    # Any extra actuated joints that *weren't* listed are silently dropped —
    # users occasionally want to retarget a subset (e.g. no face joints).
    # We warn so they notice on import.
    missing = set(by_name) - set(dof_order)
    if missing:
        _log.info(
            "robot %s: %d actuated joint(s) present in URDF but not in "
            "dof_order (will be omitted from CSV export): %s",
            # We don't have preset.name here — log the joint names so the
            # user can cross-reference.
            "<unknown>", len(missing), sorted(missing),
        )
    return tuple(ordered)


def _mesh_filename_prefix(filename: str) -> str | None:
    fname = filename.replace("\\", "/").strip()
    if fname.startswith("./"):
        fname = fname[2:]
    if "/" not in fname:
        return None
    return fname.rsplit("/", 1)[0]


def _detect_mesh_subdir(tree_root, urdf_dir: Path) -> str | None:
    """Return the common subdirectory prefix shared by all mesh filenames.

    If every ``<mesh filename="..."/>`` in the URDF uses the same directory
    prefix (e.g. ``meshes/foo.STL`` or ``./meshes/foo.STL``) and that
    directory exists under *urdf_dir*, return the normalised prefix string
    (``"meshes"``).  Otherwise ``None``.
    """
    prefixes: set[str] = set()
    for mesh in tree_root.iter("mesh"):
        fname = mesh.get("filename", "")
        prefix = _mesh_filename_prefix(fname)
        if prefix is None:
            continue
        candidate = urdf_dir / prefix
        if candidate.is_dir():
            prefixes.add(prefix)
    if len(prefixes) == 1:
        return prefixes.pop()
    return None


def _absolutize_temp_urdf_meshdir(tmp_path: Path, source_dir: Path) -> None:
    """Resolve relative ``<compiler meshdir>`` when compiling from a tempdir copy."""
    import xml.etree.ElementTree as ET

    tree = ET.parse(tmp_path)
    root = tree.getroot()
    mujoco_el = next((child for child in root if child.tag == "mujoco"), None)
    if mujoco_el is None:
        mujoco_el = ET.Element("mujoco")
        root.insert(0, mujoco_el)
    compiler = mujoco_el.find("compiler")
    if compiler is None:
        compiler = ET.SubElement(mujoco_el, "compiler")
    meshdir = compiler.get("meshdir") or "."
    meshdir_path = Path(meshdir)
    if not meshdir_path.is_absolute():
        compiler.set("meshdir", str((source_dir / meshdir_path).resolve()))
        tree.write(str(tmp_path), encoding="utf-8", xml_declaration=True)


def _compile_urdf_file(compile_path: Path) -> tuple[mujoco.MjModel, str]:
    """Compile ``compile_path`` and serialize its own MJCF XML without global-state races."""
    mujoco = _import_mujoco()
    if hasattr(mujoco, "MjSpec"):
        spec = mujoco.MjSpec.from_file(str(compile_path))
        # In MuJoCo 3.7+, calling ``spec.compile()`` mutates the MjSpec in place
        # so a subsequent ``spec.to_xml()`` on the same instance loses
        # non-identity fixed-joint mount transforms (e.g. rp1_hand.urdf
        # ``lh_hand_mount`` / ``rh_hand_mount``) for downstream movable bodies.
        # Copy the uncompiled spec before compiling so ``to_xml()`` serializes
        # an exact round-trip MJCF while keeping MuJoCo's default static fusion.
        xml_spec = (
            spec.copy()
            if hasattr(spec, "copy")
            else mujoco.MjSpec.from_file(str(compile_path))
        )
        model = spec.compile()
        return model, xml_spec.to_xml()
    model = mujoco.MjModel.from_xml_path(str(compile_path))
    return model, _dump_mjcf(model)


def _compile_mjcf(
    urdf_path: Path, search_paths: list[Path],
) -> tuple[mujoco.MjModel, str]:
    """Compile a URDF to MJCF with portable mesh resolution.

    Mesh paths are repaired via :func:`hhtools.robot.urdf_normalize.ensure_urdf_meshes_resolvable`
    (bare ``link.STL`` → ``meshes/link.STL``, ``meshdir`` doubling, etc.) before
    MuJoCo loads the file.  When the preset directory is writable the fixed URDF
    is persisted so the next load does not repeat the repair; when read-only,
    the repaired copy is staged in the system tempdir with an absolute
    ``meshdir`` pointing back to ``urdf_path.parent``.
    """
    import os
    import tempfile

    from hhtools.robot.urdf_normalize import (
        default_mesh_search_dirs,
        ensure_urdf_meshes_resolvable,
        urdf_needs_persisted_fixes,
    )

    dirs = list(search_paths) if search_paths else default_mesh_search_dirs(urdf_path)
    urdf_dir = urdf_path.parent

    with _MJCF_COMPILE_LOCK:
        needs_persist = urdf_needs_persisted_fixes(urdf_path)

        # URDFs already normalised on disk (e.g. after web ingest) must compile in
        # place — a temp copy under /tmp breaks relative mesh paths like meshes/Foo.STL.
        if not needs_persist:
            ensure_urdf_meshes_resolvable(urdf_path, search_dirs=dirs)
            return _compile_urdf_file(urdf_path)

        from hhtools.utils.paths import (
            HHTOOLS_BUNDLED_ROBOT_PATH_ENV,
            is_bundled_asset_path,
        )

        persist_target: Path | None = (
            None
            if is_bundled_asset_path(urdf_path, env_var=HHTOOLS_BUNDLED_ROBOT_PATH_ENV)
            else urdf_path
        )
        if persist_target is not None:
            try:
                probe = urdf_dir / ".hhtools_write_test"
                probe.write_text("", encoding="utf-8")
                probe.unlink()
            except OSError:
                persist_target = None

        fd, tmp = tempfile.mkstemp(
            prefix=f"hhtools_urdf_{urdf_path.stem}_",
            suffix=".urdf",
            dir=str(urdf_dir) if persist_target is not None else None,
        )
        os.close(fd)
        tmp_path = Path(tmp)
        try:
            ensure_urdf_meshes_resolvable(
                urdf_path,
                search_dirs=dirs,
                output_path=tmp_path,
            )
            if persist_target is not None and persist_target != tmp_path:
                try:
                    tmp_path.replace(persist_target)
                except OSError:
                    compile_path = tmp_path
                else:
                    compile_path = persist_target
            else:
                if tmp_path.parent.resolve() != urdf_dir.resolve():
                    _absolutize_temp_urdf_meshdir(tmp_path, urdf_dir)
                compile_path = tmp_path
            return _compile_urdf_file(compile_path)
        finally:
            if tmp_path.is_file() and tmp_path != urdf_path:
                try:
                    tmp_path.unlink()
                except OSError:
                    pass


def _dump_mjcf(model: mujoco.MjModel) -> str:
    """Serialise a compiled :class:`mujoco.MjModel` to its MJCF XML string.

    mujoco exposes this via ``mj_saveLastXML`` (which requires a temp file)
    — we capture to a temp file and return the string so callers don't need
    to manage the intermediate.  The XML round-trips: the same ``from_xml``
    call on the output produces an equivalent model.
    """
    import os

    fd, tmp = tempfile.mkstemp(suffix=".mjcf.xml", prefix="hhtools_mjcf_")
    os.close(fd)
    try:
        mujoco = _import_mujoco()
        mujoco.mj_saveLastXML(tmp, model)
        return Path(tmp).read_text(encoding="utf-8")
    finally:
        try:
            os.remove(tmp)
        except OSError:
            pass
