"""``hhtools retarget`` — retarget NPZ human motion to a humanoid robot."""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

import numpy as np
import typer

app = typer.Typer(no_args_is_help=True, help="Retarget an NPZ motion to a humanoid robot.")

_log = logging.getLogger(__name__)


def _path_aliases_any(cand: Path, refs: list[Path], ref_keys: set[str]) -> bool:
    """Return True if ``cand`` matches any path in ``refs`` by canonical key or ``samefile``."""
    from hhtools.io.export_bundle import _export_path_key

    if _export_path_key(cand) in ref_keys:
        return True
    if cand.exists():
        for ref in refs:
            try:
                if ref.exists() and os.path.samefile(cand, ref):
                    return True
            except OSError:
                continue
    return False


def _collect_protected_input_files(files: list[Path]) -> tuple[list[Path], set[str]]:
    """Collect every file consumed by ``files``, expanding capture directories."""
    import json

    from hhtools.io.export_bundle import _export_path_key
    from hhtools.io.mimic_detect import is_omnicontact_capture

    protected: list[Path] = []
    keys: set[str] = set()

    def _add(p: Path) -> None:
        rp = p.resolve()
        for cand in (p, rp):
            k = _export_path_key(cand)
            if k not in keys:
                keys.add(k)
        protected.append(p)
        if rp != p:
            protected.append(rp)

    visited_caps: set[tuple[int, int] | str] = set()
    visited_sidecar_dirs: set[tuple[tuple[int, int] | str, str, str]] = set()

    def _dir_identity(d: Path) -> tuple[int, int] | str:
        try:
            st = d.stat()
            if st.st_ino:
                return (int(st.st_dev), int(st.st_ino))
        except OSError:
            pass
        return str(d.resolve())

    def _add_if_file(p: Path) -> None:
        try:
            if p.is_file():
                _add(p)
        except OSError:
            pass

    def _add_adapter_sidecars(file_path: Path) -> None:
        """Protect terrain/object/manifest sidecars consumed by dataset adapters for ``file_path``."""
        parent = file_path.parent
        if not parent.is_dir():
            return
        suf = file_path.suffix.lower()
        stem = file_path.stem
        visit_key = (_dir_identity(parent), stem, suf)
        if visit_key in visited_sidecar_dirs:
            return
        visited_sidecar_dirs.add(visit_key)

        if is_omnicontact_capture(parent):
            _add_omnicontact_dir(parent)

        if suf == ".npy":
            # Holosoma / MeshMimic: <clip_dir.name>.pkl, <stem>.pkl, source.yaml, terrain_file.
            _add_if_file(parent / f"{parent.name}.pkl")
            _add_if_file(parent / f"{stem}.pkl")
            terrain_name = "terrain.obj"
            cur = parent
            for _ in range(4):
                manifest_p = cur / "source.yaml"
                if manifest_p.is_file():
                    _add(manifest_p)
                    try:
                        import yaml

                        mdata = yaml.safe_load(manifest_p.read_text(encoding="utf-8"))
                        if isinstance(mdata, dict):
                            cl = mdata.get("clip_layout") or {}
                            if isinstance(cl, dict) and str(cl.get("terrain_file") or "").strip():
                                terrain_name = str(cl["terrain_file"]).strip()
                    except Exception:  # noqa: BLE001
                        pass
                    break
                if cur.parent == cur:
                    break
                cur = cur.parent
            _add_if_file(parent / terrain_name)
            _add_if_file(parent / "terrain.obj")
            _add_if_file(parent / f"{stem}_terrain.obj")
        elif suf == ".pkl":
            # PARC MS & OMOMO: legacy <stem>.npz, terrain OBJ, and *_cleaned_simplified.obj.
            _add_if_file(parent / f"{stem}.npz")
            _add_if_file(parent / f"{stem}_terrain.obj")
            _add_if_file(parent / "terrain.obj")
            for obj_p in sorted(parent.glob("*_cleaned_simplified.obj")):
                _add_if_file(obj_p)
        elif suf == ".npz":
            # Unified NPZ: <stem>.pkl, <npz_name>.pkl, terrain OBJ, and referenced object meshes.
            _add_if_file(parent / f"{stem}.pkl")
            _add_if_file(parent / f"{parent.name}.pkl")
            _add_if_file(parent / f"{stem}_terrain.obj")
            _add_if_file(parent / "terrain.obj")
            _add_if_file(parent / "terrain.pkl")
            try:
                import numpy as np

                from hhtools.io.npz import resolve_npz_mesh_paths

                with np.load(file_path, allow_pickle=False) as arc:
                    arc_keys = set(arc.files)
                    if "name" in arc_keys:
                        npz_name = str(arc["name"].item()).strip()
                        if npz_name:
                            _add_if_file(parent / f"{npz_name}.pkl")
                    if "objects_mesh_paths" in arc_keys:
                        raw_mp = [str(x) for x in arc["objects_mesh_paths"].tolist()]
                        for mp in resolve_npz_mesh_paths(raw_mp, parent):
                            if mp:
                                _add_if_file(Path(mp))
                        for raw in raw_mp:
                            if raw and not Path(raw).is_absolute():
                                _add_if_file(parent / raw)
            except Exception:  # noqa: BLE001
                pass

    def _add_omnicontact_dir(cap_dir: Path) -> None:
        if not cap_dir.is_dir():
            return
        cap_id = _dir_identity(cap_dir)
        if cap_id in visited_caps:
            return
        visited_caps.add(cap_id)
        for child in cap_dir.rglob("*"):
            if child.is_file():
                _add(child)
        meta_path = cap_dir / "capture_meta.json"
        if meta_path.is_file():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                meta = None
            if isinstance(meta, dict):
                # Protect external timestamps/timestamp_file/object_files read by the adapter.
                raw_refs: list[str] = []
                for k in ("timestamps", "timestamp_file"):
                    v = meta.get(k)
                    if isinstance(v, str) and v.strip():
                        raw_refs.append(v.strip())
                obj_files = meta.get("object_files")
                if isinstance(obj_files, str) and obj_files.strip():
                    raw_refs.append(obj_files.strip())
                elif isinstance(obj_files, (list, tuple)):
                    raw_refs.extend(str(x).strip() for x in obj_files if str(x).strip())
                for ref in raw_refs:
                    cand = cap_dir / ref
                    if cand.is_file():
                        _add(cand)
        # OmniContactAdapter resolves motion_actor.bvh symlinks and reads capture_meta.json
        # and timestamps beside the resolved BVH target, so protect that directory too!
        actor_bvh = cap_dir / "motion_actor.bvh"
        if actor_bvh.is_file():
            resolved_parent = actor_bvh.resolve().parent
            if _dir_identity(resolved_parent) not in visited_caps:
                _add_omnicontact_dir(resolved_parent)

    for src in files:
        _add(src)
        if src.is_dir():
            if is_omnicontact_capture(src):
                _add_omnicontact_dir(src)
            else:
                for child in src.rglob("*"):
                    if child.is_file():
                        _add(child)
        elif src.is_file():
            _add_adapter_sidecars(src)
            resolved_src = src.resolve()
            if resolved_src.is_file():
                _add_adapter_sidecars(resolved_src)
    return protected, keys


def _validate_cli_output_against_inputs(
    files: list[Path],
    output: Path,
    fmt: str,
    *,
    output_is_file: bool,
) -> tuple[list[Path], set[str]]:
    """Pre-validate CLI destinations against ALL input paths before touching disk."""
    from hhtools.io.export_bundle import sanitize_export_stem

    input_paths, input_keys = _collect_protected_input_files(files)
    if output_is_file:
        if _path_aliases_any(output, input_paths, input_keys):
            raise typer.BadParameter(
                f"output path {output} aliases an input motion file; choose a different destination"
            )
    else:
        for src in files:
            cand = output / f"{sanitize_export_stem(src.stem)}.{fmt}"
            if _path_aliases_any(cand, input_paths, input_keys):
                raise typer.BadParameter(
                    f"output destination {cand} would overwrite input file {src}; "
                    "choose a different --output directory"
                )
    return input_paths, input_keys


def _resolve_cli_output_path(
    output: Path,
    src: Path,
    motion_name: str | None,
    fmt: str,
    *,
    output_is_file: bool,
    input_paths: list[Path],
    input_keys: set[str],
    used_destinations: set[str],
    used_paths: list[Path],
    check_sidecar_dir: bool = False,
) -> Path:
    """Resolve a collision-free CLI output path, rejecting any alias of an input file."""
    from hhtools.io.export_bundle import _export_path_key, sanitize_export_stem

    if output_is_file:
        if _path_aliases_any(output, input_paths, input_keys):
            raise typer.BadParameter(
                f"output path {output} aliases an input motion file; choose a different destination"
            )
        if output.exists() and output.is_dir():
            raise IsADirectoryError(f"robot output destination {output} exists and is a directory")
        used_destinations.add(_export_path_key(output))
        used_paths.append(output)
        return output

    base_stem = sanitize_export_stem(motion_name or src.stem)
    base_primary = output / f"{base_stem}.{fmt}"
    if _path_aliases_any(base_primary, input_paths, input_keys):
        raise typer.BadParameter(
            f"output destination {base_primary} would overwrite an input motion file; "
            "choose a different --output directory"
        )
    if check_sidecar_dir:
        base_dir = output / f"{base_stem}_objects"
        if _path_aliases_any(base_dir, input_paths, input_keys):
            raise typer.BadParameter(
                f"object sidecar destination {base_dir} aliases an input motion file"
            )

    def _dest_taken(s: str) -> bool:
        cands = [output / f"{s}.{fmt}"]
        if check_sidecar_dir:
            cands.append(output / f"{s}_objects")
        for cand in cands:
            if _path_aliases_any(cand, input_paths, input_keys):
                return True
            if _path_aliases_any(cand, used_paths, used_destinations):
                return True
        return False

    cand_stem = base_stem
    if _dest_taken(cand_stem):
        parent_tag = sanitize_export_stem(src.parent.name) if src.parent.name else ""
        if parent_tag and not _dest_taken(f"{base_stem}_{parent_tag}"):
            cand_stem = f"{base_stem}_{parent_tag}"
        else:
            n_dup = 2
            while _dest_taken(f"{base_stem}_{n_dup}"):
                n_dup += 1
            cand_stem = f"{base_stem}_{n_dup}"
    out_path = output / f"{cand_stem}.{fmt}"
    if out_path.exists() and out_path.is_dir():
        raise IsADirectoryError(f"robot output destination {out_path} exists and is a directory")
    used_destinations.add(_export_path_key(out_path))
    used_paths.append(out_path)
    return out_path


def _load_input_motion(path: Path):
    """Load a :class:`~hhtools.core.motion.Motion` from ``path``.

    Tries the internal hhtools NPZ format first (``load_motion`` dispatch),
    then falls back to :class:`~hhtools.io.datasets.amass.AmassAdapter` for
    AMASS-style ``*_poses.npz`` / ``*_stageii.npz`` files.  Other external
    formats can be added here as we grow adapter coverage.
    """
    from hhtools.io import load_motion

    try:
        return load_motion(path)
    except Exception as internal_err:  # noqa: BLE001 — fall through to adapters
        _log.debug("load_motion failed for %s: %s; trying AMASS adapter", path, internal_err)

    if path.suffix.lower() == ".npz":
        from hhtools.io.datasets.amass import AmassAdapter

        try:
            adapter = AmassAdapter(root=path.parent)
            return adapter.load_motion(path.name)
        except Exception as amass_err:  # noqa: BLE001 — surface both paths
            raise typer.BadParameter(
                f"failed to load {path}: not an hhtools NPZ, and AMASS adapter raised: {amass_err}"
            ) from amass_err

    raise typer.BadParameter(
        f"unsupported input format for {path}; expected hhtools NPZ or "
        f"AMASS *_poses.npz / *_stageii.npz"
    )


def _load_motion_any(path: Path):  # noqa: PLR0911 - format routing is branch-heavy
    """Load :class:`~hhtools.core.motion.Motion` from NPZ/BVH/OMOMO ``.pkl`` / meshmimic ``.npy``.

    OmniContact capture directories (containing ``motion_actor.bvh``) are
    accepted in addition to the actor BVH path itself.
    """
    from hhtools.io import load_motion
    from hhtools.io.mimic_detect import is_omnicontact_capture

    path = Path(path)
    if path.is_dir() and is_omnicontact_capture(path):
        from hhtools.io.datasets.omnicontact import OmniContactAdapter

        return OmniContactAdapter(root=path).load_motion("motion_actor.bvh")

    suf = path.suffix.lower()
    if suf == ".bvh":
        if is_omnicontact_capture(path):
            from hhtools.io.datasets.omnicontact import OmniContactAdapter

            return OmniContactAdapter(root=path.parent).load_motion(path.name)
        return load_motion(path)
    if suf in (".npz", ".csv"):
        return load_motion(path)
    if suf == ".pkl":
        from hhtools.io.mimic_detect import is_omomo_pkl, is_parc_ms_pkl

        root = path.parent
        sequence = path.name
        if root.name == path.stem:
            sequence = f"{root.name}/{path.name}"
            root = root.parent
        if is_omomo_pkl(path):
            from hhtools.io.datasets.omomo import OmomoAdapter

            return OmomoAdapter(root=root).load_motion(sequence)
        if is_parc_ms_pkl(path):
            from hhtools.io.datasets.parc_ms import ParcMsAdapter

            return ParcMsAdapter(root=root).load_motion(sequence)
        raise typer.BadParameter(
            "interaction-mesh .pkl input must include an OMOMO object mesh "
            "or a PARC terrain sidecar"
        )
    if suf == ".npy":
        from hhtools.io.datasets.meshmimic_holosoma import MeshmimicHolosomaAdapter

        parent = path.parent
        if parent.name != path.stem:
            raise typer.BadParameter(f"meshmimic holosoma clip must be clip/<clip>.npy; got {path}")
        holosoma_root = parent.parent
        seq = f"{parent.name}/{path.name}"
        return MeshmimicHolosomaAdapter(root=holosoma_root).load_motion(seq)
    raise typer.BadParameter(f"unsupported extension for interaction-mesh loader: {path.suffix}")


def _scene_progress_echo(label: str):
    """Progress callback printing scene-solver stage boundaries to stderr."""
    last: list[tuple[str, int]] = []

    def _cb(stage: str, done: int, total: int) -> None:
        key = (stage, 1 if done >= total else 0)
        if last and last[-1] == key:
            return
        last.append(key)
        state = "done" if done >= total else "start"
        typer.echo(f"[{label}] {stage} {state} ({done}/{total})", file=sys.stderr)

    return _cb


def _bvh_dialect_reference(motion) -> str:
    """Map a Mixamo/SOMA/… BVH dialect to a calibration reference name."""
    from hhtools.io.bvh_detect import infer_bvh_dataset_from_joints

    detected = infer_bvh_dataset_from_joints(motion.hierarchy.bone_names)
    return {
        "soma": "soma_bvh",
        "lafan": "lafan_bvh",
        "mocap": "mocap_bvh",
        "xsens_mocap": "xsens_mocap",
    }.get(detected or "", "lafan_bvh")


def _calibration_reference_for_motion(motion, requested: str) -> str:
    """Keep explicit refs; remap the CLI default ``smpl`` for OmniContact BVH.

    ``hhtools retarget interaction-mesh`` historically defaulted to ``smpl``
    (correct for OMOMO / AMASS).  OmniContact is Mixamo-named optical mocap,
    so the implicit default would pair an A-pose SMPL calibration with a
    T-pose BVH.  Explicit ``--calibration-reference`` values are unchanged.
    """
    dataset = str((getattr(motion, "meta", {}) or {}).get("dataset") or "")
    if dataset == "omnicontact" and requested == "smpl":
        return _bvh_dialect_reference(motion)
    return requested


def _expand_interaction_inputs(inputs: list[Path]) -> list[Path]:
    """Pass files through; expand OmniContact dataset trees to actor BVHs."""
    from hhtools.io.mimic_detect import is_omnicontact_capture

    out: list[Path] = []
    for raw in inputs:
        path = Path(raw).resolve()
        if path.is_file():
            out.append(path)
            continue
        if path.is_dir() and is_omnicontact_capture(path):
            out.append(path)
            continue
        if path.is_dir():
            clips = [
                p
                for p in sorted(path.rglob("motion_actor.bvh"))
                if p.is_file() and is_omnicontact_capture(p)
            ]
            if clips:
                out.extend(clips)
                continue
        out.append(path)
    return out


_RUN_DIR_MOTION_EXTS: tuple[str, ...] = (".npz", ".bvh", ".glb", ".gltf")


def _expand_inputs(inputs: list[Path]) -> list[Path]:
    """Expand directories into supported motion children (.npz, .bvh, .glb, .gltf; non-recursive)."""
    out: list[Path] = []
    for raw in inputs:
        if raw.is_dir():
            found = sorted(
                p for p in raw.iterdir() if p.is_file() and p.suffix.lower() in _RUN_DIR_MOTION_EXTS
            )
            if not found:
                _log.warning(
                    "no supported motion files (*.npz, *.bvh, *.glb, *.gltf) in directory %s",
                    raw,
                )
            out.extend(found)
        else:
            out.append(raw)
    return out


@app.command("run")
def retarget(
    inputs: list[Path] = typer.Argument(
        ..., help="Motion files (.npz, .bvh, .glb, .gltf) or directories to retarget."
    ),
    robot: str = typer.Option(
        ...,
        "--robot",
        help="Registered robot name (e.g. unitree_g1__g1_29dof).",
    ),
    output: Path = typer.Option(
        ...,
        "--output",
        "-o",
        help="Output directory or single .csv/.npz path (when a single input is given).",
    ),
    ik_iterations: int = typer.Option(
        24,
        "--ik-iterations",
        help="Newton IK LM iterations per frame (ignored by --backend frax).",
    ),
    human_height: float = typer.Option(
        1.7,
        "--human-height",
        help="Subject height in metres (drives the scaler's ratio correction).",
    ),
    joint_limit_weight: float = typer.Option(
        10.0,
        "--joint-limit-weight",
        help="Hard IKObjectiveJointLimit weight; 0 disables.",
    ),
    smooth_joint_filter_weight: float = typer.Option(
        0.0,
        "--smooth-joint-filter-weight",
        help="Soft pull-to-midpoint joint-limit weight; 0 disables (upstream default).",
    ),
    max_joint_velocity: float = typer.Option(
        0.0,
        "--max-joint-velocity",
        help="Rate-limit non-root DOFs (rad/s); 0 disables.",
    ),
    apply_feet_stabilizer: bool = typer.Option(
        False,
        "--feet-stabilizer/--no-feet-stabilizer",
        help="Enable the foot-plant/ground-contact constraints before IK.",
    ),
    limit_frames: int | None = typer.Option(
        None,
        "--limit-frames",
        help="Optional per-clip frame cap — useful for smoke-testing.",
    ),
    calibration_reference: str = typer.Option(
        "smpl",
        "--calibration-reference",
        help=(
            "Which saved calibration to load (matches the viewer's Reference "
            "pose): smpl, smplx, soma_bvh, lafan_bvh, mocap_bvh, xsens_mocap, glb. "
            "Looks for retarget_calibration_<ref>.yaml beside the URDF, then "
            "legacy retarget_calibration.yaml if its embedded reference matches."
        ),
    ),
    backend: str | None = typer.Option(
        None,
        "--backend",
        help=(
            "IK solver: frax (default when installed; JAX on the CPU, joint limits "
            "and floor as constraints; terrain/object clips use its scene solver) "
            "or newton (Warp, CUDA when available; the default when the "
            "retarget-frax extra is missing; ignores terrain and objects)."
        ),
        show_default=False,
    ),
    frax_floor: bool | None = typer.Option(
        None,
        "--frax-floor/--no-frax-floor",
        help="FRAX only: keep collision spheres above the floor (default: robot.yaml, on).",
    ),
    frax_self_collision: bool | None = typer.Option(
        None,
        "--frax-self-collision/--no-frax-self-collision",
        help="FRAX only: avoid self-collision between limb spheres (default: robot.yaml).",
    ),
    frax_profile: str | None = typer.Option(
        None,
        "--frax-profile",
        help=(
            "Flat FRAX only: solver profile ('legacy' or 'emr'; default: robot.yaml / emr). "
            "Scene clips use FraxScenePipeline."
        ),
    ),
    window_repair: bool | None = typer.Option(
        None,
        "--window-repair/--no-window-repair",
        help=(
            "Flat FRAX only: run 21-frame local B-spline SQP repair on detected single-frame "
            "constraint pops before post-solve grounding (default: on for EMR support)."
        ),
    ),
    hand_retarget_mode: str | None = typer.Option(
        None,
        "--hand-retarget-mode",
        help=(
            "FRAX only: dexterous hand retargeting mode "
            "('off', 'auto', 'kp', 'hm', or 'two_stage'; default: robot.yaml / off)."
        ),
    ),
    output_format: str | None = typer.Option(
        None,
        "--format",
        help="Output format: 'csv' or 'npz' (inferred from --output suffix when omitted).",
    ),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Retarget one or more NPZ motion clips to ``robot`` and save CSVs or NPZs."""
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    backend_explicit = backend is not None
    if backend is None:
        # Without FRAX this resolves to flat Newton; a scene clip is refused
        # when it is about to be solved (below), not by a pre-scan load.
        from hhtools.retarget.frax_backend import default_ik_backend

        backend = default_ik_backend()
    backend = backend.strip().lower()
    if backend not in ("newton", "frax"):
        raise typer.BadParameter("--backend must be 'newton' or 'frax'")
    if frax_profile is not None:
        from hhtools.retarget.frax_backend.policies import PROFILE_EXPANSIONS

        norm_prof = frax_profile.strip().lower()
        if norm_prof not in PROFILE_EXPANSIONS:
            raise typer.BadParameter(
                f"--frax-profile must be one of {sorted(PROFILE_EXPANSIONS)}, got {frax_profile!r}"
            )
        frax_profile = norm_prof
    if window_repair is not None and backend != "frax":
        raise typer.BadParameter("--window-repair is only supported with --backend frax")
    if hand_retarget_mode is not None:
        from hhtools.contracts.execution import normalize_hand_retarget_mode

        try:
            hand_retarget_mode = normalize_hand_retarget_mode(
                hand_retarget_mode, allow_empty_as_none=False
            )
        except ValueError as err:
            raise typer.BadParameter(str(err)) from err
        if backend != "frax":
            raise typer.BadParameter("--hand-retarget-mode requires --backend frax")
    if output_format is not None:
        fmt = output_format.strip().lower()
        if fmt not in ("csv", "npz"):
            raise typer.BadParameter(f"--format must be 'csv' or 'npz', got {output_format!r}")
    elif output.suffix.lower() == ".npz":
        fmt = "npz"
    else:
        fmt = "csv"
    if backend == "frax":
        from hhtools.retarget.frax_backend import missing_frax_dependencies

        missing = missing_frax_dependencies()
        if missing:
            raise typer.BadParameter(
                f"--backend frax needs {', '.join(missing)}; install the "
                "retarget-frax extra (uv sync --extra retarget-frax)."
            )
    else:
        # Configure Warp's kernel cache *before* anything that imports warp, so
        # the pipeline's first kernel compile lands in a writable directory.
        from hhtools.retarget.newton_basic._warp_config import (
            configure as configure_warp_cache,
        )

        configure_warp_cache()

    from hhtools.core.motion import Motion
    from hhtools.io.robot_csv import save_robot_csv
    from hhtools.retarget.calibration import (
        load_calibration,
        resolve_preset_calibration_file,
    )
    from hhtools.retarget.frax_backend import motion_has_scene
    from hhtools.robot.loader import load_robot
    from hhtools.robot.registry import get as get_preset
    from hhtools.robot.retarget_profile import (
        build_feet_stabilizer_config,
        build_pipeline_config_for_preset,
        build_scaler_config_for_robot,
    )

    files = _expand_inputs(inputs)
    if not files:
        typer.echo("No motion inputs to process.", err=True)
        raise typer.Exit(code=2)

    # Robot loading.
    try:
        preset = get_preset(robot)
    except KeyError as err:
        raise typer.BadParameter(str(err)) from err
    robot_model = load_robot(preset)

    # Resolve either a writable per-user override or the calibration bundled
    # with the robot preset.  Installed applications keep bundled assets
    # immutable, so calibrations saved from the GUI normally live in the
    # user's hhtools robot configuration directory.
    if preset.urdf_path is None:
        raise typer.BadParameter(
            f"robot preset {robot!r} has no URDF on disk; calibration cannot be resolved."
        )
    cal_path = resolve_preset_calibration_file(preset, calibration_reference)
    if cal_path is None:
        raise typer.BadParameter(
            f"no retarget calibration for robot {robot!r} with reference "
            f"{calibration_reference!r}.\n"
            "Expected e.g. "
            f"`retarget_calibration_{calibration_reference}.yaml`, or a "
            "legacy `retarget_calibration.yaml` whose `reference` field "
            "matches after normalisation.  Calibrate in the viewer (Robot "
            "tab) or pass a different --calibration-reference."
        )
    calibration = load_calibration(cal_path)

    output_is_file = output.suffix.lower() in (".csv", ".npz") or (
        len(files) == 1 and not output.is_dir()
    )
    if output_is_file and len(files) != 1:
        raise typer.BadParameter(
            "--output is a file path but multiple inputs were given; pass a directory instead."
        )
    input_paths, input_keys = _validate_cli_output_against_inputs(
        files, output, fmt, output_is_file=output_is_file
    )
    if not output_is_file:
        output.mkdir(parents=True, exist_ok=True)

    from dataclasses import replace

    pipeline_cfg = build_pipeline_config_for_preset(
        preset,
        calibration_reference,
        ik_iterations=ik_iterations,
    )
    pipeline_cfg = replace(
        pipeline_cfg,
        joint_limit_weight=joint_limit_weight,
        smooth_joint_filter_weight=smooth_joint_filter_weight,
        max_joint_velocity=(
            max_joint_velocity if max_joint_velocity > 0.0 else pipeline_cfg.max_joint_velocity
        ),
        apply_feet_stabilizer=(apply_feet_stabilizer or pipeline_cfg.apply_feet_stabilizer),
    )
    feet_stabilizer_config = None
    if pipeline_cfg.apply_feet_stabilizer:
        feet_stabilizer_config = build_feet_stabilizer_config(
            preset,
            calibration_reference,
            model=robot_model,
        )

    overrides = {}
    if backend == "frax":
        from hhtools.retarget.frax_backend import frax_config_for_preset

        if frax_profile is not None:
            overrides["profile"] = frax_profile
        if frax_floor is not None:
            overrides["floor"] = frax_floor
        if frax_self_collision is not None:
            overrides["self_collision"] = frax_self_collision
        if window_repair is not None:
            overrides["window_repair"] = window_repair
        if hand_retarget_mode is not None:
            overrides["hand_retarget_mode"] = hand_retarget_mode

    pipeline = None
    errors: list[tuple[Path, str]] = []
    written: list[Path] = []
    used_destinations: set[str] = set()
    used_paths: list[Path] = []

    warned_bvh_cal_ref = False
    for src in files:
        typer.echo(f"[retarget] {src}")
        try:
            motion: Motion = _load_input_motion(src)
        except Exception as err:  # noqa: BLE001
            errors.append((src, f"load: {err}"))
            continue
        if (
            not warned_bvh_cal_ref
            and calibration_reference == "smpl"
            and src.suffix.lower() == ".bvh"
        ):
            suggested_ref = _bvh_dialect_reference(motion)
            typer.echo(
                f"warning: {src.name} is a BVH motion but --calibration-reference='smpl' is "
                f"active; pass --calibration-reference {suggested_ref} if the robot has a "
                "matching BVH calibration.",
                err=True,
            )
            warned_bvh_cal_ref = True
        if limit_frames is not None and motion.num_frames > limit_frames:
            orig_n = motion.num_frames
            motion.positions = motion.positions[:limit_frames]
            motion.quaternions = motion.quaternions[:limit_frames]
            if motion.objects:
                for o in motion.objects:
                    o.positions = o.positions[:limit_frames]
                    o.quaternions = o.quaternions[:limit_frames]
            from hhtools.core.hand_meta import slice_motion_hand_meta

            motion.meta = slice_motion_hand_meta(
                getattr(motion, "meta", None),
                slice(None, limit_frames),
                expected_frames=orig_n,
            )

        retargeted = None
        if backend == "newton" and motion_has_scene(motion) and not backend_explicit:
            # FRAX is not installed and no backend was named.  Flat Newton
            # would silently drop the scene, so stop at this clip.
            kept = (
                f"  Outputs already written for earlier inputs are kept ({len(written)}).\n"
                if written
                else ""
            )
            typer.echo(
                f"Terrain/object clip {src.name} needs a scene solver, but FRAX is not "
                "installed.  Run it with `hhtools retarget interaction-mesh run`, or "
                "install FRAX (uv sync --extra retarget-frax), or pass "
                "`--backend newton` to ignore the scene.\n" + kept,
                err=True,
            )
            raise typer.Exit(code=2)
        if backend == "newton" and motion_has_scene(motion):
            typer.echo(
                f"warning: {src.name} has terrain/objects, which --backend newton "
                "ignores; use the FRAX scene solver or `retarget interaction-mesh run`.",
                err=True,
            )
        if backend == "frax" and motion_has_scene(motion):
            # Terrain / object clips go to the FRAX scene solver (it grounds the
            # robot on the scene itself), one pipeline per clip.
            from hhtools.retarget.frax_backend import FraxScenePipeline

            try:
                retargeted = FraxScenePipeline.from_calibration(
                    robot_model,
                    motion,
                    str(cal_path),
                    human_height=human_height,
                    frax_config=frax_config_for_preset(preset, scene=True, **overrides),
                ).run(motion, progress_callback=_scene_progress_echo("frax-scene"))
            except Exception as err:  # noqa: BLE001
                errors.append((src, f"solve: {err}"))
                continue
        if retargeted is None:
            # Build the scaler config from the robot's saved calibration +
            # this motion's frame-0 pose (the latter drives the yaw-
            # preserving root offset).  All per-limb scales are derived
            # from the URDF's FK at the calibrated joint configuration;
            # see :mod:`hhtools.retarget.calibration`.
            try:
                scaler_cfg = build_scaler_config_for_robot(
                    calibration,
                    robot_model,
                    motion,
                    human_height=human_height,
                )
            except Exception as err:  # noqa: BLE001
                errors.append((src, f"calibration: {err}"))
                continue

            # One pipeline per run; we don't reset between clips because the
            # Newton model / IK solver only cares about the robot, not the
            # source hierarchy.  The scaler is re-created per motion internally.
            if pipeline is None:
                if backend == "frax":
                    from hhtools.retarget.frax_backend import FraxPipeline

                    # Resolve support only for flat clips. A scene-only run
                    # must not validate flat-only foot geometry.
                    try:
                        frax_config = frax_config_for_preset(preset, **overrides)
                    except ValueError as err:
                        raise typer.BadParameter(str(err)) from err
                    pipeline = FraxPipeline(
                        robot_model,
                        scaler_config=scaler_cfg,
                        feet_stabilizer_config=feet_stabilizer_config,
                        pipeline_config=pipeline_cfg,
                        human_height=human_height,
                        frax_config=frax_config,
                    )
                else:
                    from hhtools.retarget.newton_basic import NewtonBasicPipeline

                    pipeline = NewtonBasicPipeline(
                        robot_model,
                        scaler_config=scaler_cfg,
                        feet_stabilizer_config=feet_stabilizer_config,
                        pipeline_config=pipeline_cfg,
                        human_height=human_height,
                        configure_warp=False,
                    )
            else:
                pipeline.scaler_config = scaler_cfg

            try:
                retargeted = pipeline.run(motion)
            except Exception as err:  # noqa: BLE001
                errors.append((src, f"solve: {err}"))
                continue

        out_path = _resolve_cli_output_path(
            output,
            src,
            motion.name,
            fmt,
            output_is_file=output_is_file,
            input_paths=input_paths,
            input_keys=input_keys,
            used_destinations=used_destinations,
            used_paths=used_paths,
            check_sidecar_dir=False,
        )

        from hhtools.io.export_bundle import (
            _object_track_blobs,
            _resolve_export_scene_params,
            _scaled_terrain,
            _select_csv_scalar_meta,
            bake_export_root_z,
            save_robot_npz,
        )

        joint_q, lift = bake_export_root_z(robot_model, retargeted, source_motion=motion)
        raw_ret_meta = dict(retargeted.meta or {})
        if abs(lift) > 1e-12:
            raw_ret_meta["playback_mesh_z_lift"] = f"{lift:.6f}"
        if fmt == "npz":
            smpl_scale, z_off, z_terr = _resolve_export_scene_params(raw_ret_meta, motion)
            obj_blobs = (
                _object_track_blobs(
                    retargeted,
                    motion,
                    smpl_scale=smpl_scale,
                    z_offset=z_off,
                    source_rate=float(retargeted.sample_rate),
                )
                if getattr(motion, "objects", None)
                else []
            )
            terr_robot = _scaled_terrain(motion, smpl_scale, z_terr)
            npz_meta = {
                "source": str(src.resolve()),
                "source_format": motion.meta.get("source_format", ""),
                **({"ik_iterations": int(ik_iterations)} if backend == "newton" else {}),
                **raw_ret_meta,
            }
            save_robot_npz(
                out_path,
                retargeted,
                joint_q,
                retargeted.sample_rate,
                npz_meta,
                backend=backend,
                robot_name=robot_model.preset.name,
                object_blobs=obj_blobs,
                terrain_robot=terr_robot,
            )
        else:
            meta_out = _select_csv_scalar_meta(
                raw_ret_meta,
                backend=backend,
                extra_scalars={
                    "source": str(src.resolve()),
                    "source_format": motion.meta.get("source_format", ""),
                    **({"ik_iterations": int(ik_iterations)} if backend == "newton" else {}),
                },
            )
            save_robot_csv(
                out_path,
                robot=robot_model,
                joint_q=joint_q,
                sample_rate=retargeted.sample_rate,
                meta=meta_out,
            )
        typer.echo(f"  → {out_path}  ({retargeted.num_frames} frames)")
        written.append(out_path)

    if errors:
        typer.echo("", err=True)
        typer.echo(f"{len(errors)} file(s) failed:", err=True)
        for path, reason in errors:
            typer.echo(f"  {path}: {reason}", err=True)

    if not written:
        raise typer.Exit(code=1)

    typer.echo(
        f"Done. {len(written)} {fmt.upper()} file(s) written to {output}.",
        file=sys.stderr,
    )


_im = typer.Typer(
    no_args_is_help=True,
    help="Interaction-mesh (Laplacian) backend — same calibration/scaler as ``run``.",
)


@_im.command("precompute-laplacian")
def interaction_mesh_precompute_laplacian(
    input_path: Path = typer.Argument(
        ...,
        help="NPZ, OMOMO .pkl, meshmimic .npy, or OmniContact capture / motion_actor.bvh",
    ),
    robot: str = typer.Option(..., "--robot", help="Registered robot preset name."),
    output: Path = typer.Option(
        ...,
        "--output",
        "-o",
        help="Output .npz with stacked target Laplacians.",
    ),
    human_height: float = typer.Option(1.7, "--human-height"),
    calibration_reference: str = typer.Option(
        "smpl",
        "--calibration-reference",
        help=(
            "Saved calibration to load. Default smpl is remapped to the "
            "detected BVH dialect for OmniContact (usually lafan_bvh)."
        ),
    ),
    limit_frames: int | None = typer.Option(
        None,
        "--limit-frames",
        help="Optional frame cap for smoke tests.",
    ),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Scale scene (mimic-style) and precompute per-frame Laplacian targets."""
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    from hhtools.retarget.calibration import resolve_preset_calibration_file
    from hhtools.retarget.interaction_mesh.pipeline import InteractionMeshPipeline
    from hhtools.robot.loader import load_robot
    from hhtools.robot.registry import get as get_preset

    src = input_path.resolve()
    try:
        preset = get_preset(robot)
    except KeyError as err:
        raise typer.BadParameter(str(err)) from err
    robot_model = load_robot(preset)
    if preset.urdf_path is None:
        raise typer.BadParameter(f"preset {robot!r} has no URDF")

    motion = _load_motion_any(src)
    ref = _calibration_reference_for_motion(motion, calibration_reference)
    cal_path = resolve_preset_calibration_file(preset, ref)
    if cal_path is None:
        raise typer.BadParameter(f"no calibration for {robot!r} ref={ref!r}")
    if limit_frames is not None and motion.num_frames > limit_frames:
        motion.positions = motion.positions[:limit_frames]
        motion.quaternions = motion.quaternions[:limit_frames]
        if motion.objects:
            for o in motion.objects:
                o.positions = o.positions[:limit_frames]
                o.quaternions = o.quaternions[:limit_frames]

    pipe = InteractionMeshPipeline.from_calibration(
        robot_model,
        motion,
        str(cal_path),
        human_height=human_height,
    )
    targets, _robot_links, _z_min, _smpl_scale, _robot_points = pipe.precompute_laplacian_targets(
        motion
    )
    stacked = np.stack([t.target_laplacian for t in targets], axis=0)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        target_laplacian=stacked.astype(np.float32),
        meta_source=np.array(str(src)),
        meta_robot=np.array(robot),
        meta_frames=np.array(len(targets), dtype=np.int32),
        meta_backend=np.array("interaction_mesh_precompute"),
    )
    typer.echo(f"Wrote {output} shape={stacked.shape}", file=sys.stderr)


@_im.command("run")
def interaction_mesh_run(
    inputs: list[Path] = typer.Argument(
        ...,
        help=("NPZ, OMOMO .pkl, meshmimic .npy, OmniContact capture dir, or dataset root."),
    ),
    robot: str = typer.Option(..., "--robot", help="Registered robot preset name."),
    output: Path = typer.Option(
        ...,
        "--output",
        "-o",
        help="Output directory or single .csv/.npz path.",
    ),
    human_height: float = typer.Option(1.7, "--human-height"),
    calibration_reference: str = typer.Option(
        "smpl",
        "--calibration-reference",
        help=(
            "Saved calibration to load. Default smpl is remapped to the "
            "detected BVH dialect for OmniContact (usually lafan_bvh)."
        ),
    ),
    limit_frames: int | None = typer.Option(None, "--limit-frames"),
    solver: str = typer.Option(
        "auto",
        "--solver",
        help=(
            "Scene solver: 'auto' (default: 'frax' when the retarget-frax extra is "
            "installed, otherwise 'osqp'), 'frax' (FRAX scene solver: differential "
            "IK with terrain and object non-penetration) or 'osqp' (MuJoCo "
            "interaction-mesh SQP)."
        ),
    ),
    frax_profile: str | None = typer.Option(
        None,
        "--frax-profile",
        help="Optional FRAX scene profile ('legacy' or 'emr') when --solver frax is active.",
    ),
    hand_retarget_mode: str | None = typer.Option(
        None,
        "--hand-retarget-mode",
        help=(
            "Optional dexterous hand retargeting mode "
            "('off', 'auto', 'kp', 'hm', or 'two_stage'; requires --solver frax)."
        ),
    ),
    use_refined_object_poses: bool = typer.Option(
        False,
        "--use-refined-object-poses",
        help=(
            "Write refined object pose sidecar tracks from EMR object_feedback instead of "
            "raw scaled object tracks (requires --solver frax)."
        ),
    ),
    output_format: str | None = typer.Option(
        None,
        "--format",
        help="Output format: 'csv' or 'npz' (inferred from --output suffix when omitted).",
    ),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Retarget with interaction-mesh (Laplacian SQP / RTI MPC) and write robot CSV."""
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    # Before the imports below, which already need some of FRAX's dependencies.
    solver = (solver or "auto").strip().lower()
    if solver not in ("auto", "osqp", "frax"):
        raise typer.BadParameter(f"--solver must be 'auto', 'osqp' or 'frax', got {solver!r}")
    if solver == "auto":
        from hhtools.retarget.frax_backend import frax_available

        solver = "frax" if frax_available() else "osqp"
    if solver == "frax":
        from hhtools.retarget.frax_backend import missing_frax_dependencies

        missing = missing_frax_dependencies()
        if missing:
            raise typer.BadParameter(
                f"--solver frax needs {', '.join(missing)}; install the retarget-frax extra"
            )
    if frax_profile is not None:
        if solver != "frax":
            raise typer.BadParameter("--frax-profile requires --solver frax")
        if frax_profile.strip().lower() not in ("legacy", "emr"):
            raise typer.BadParameter(
                f"--frax-profile must be 'legacy' or 'emr', got {frax_profile!r}"
            )
    if use_refined_object_poses and solver != "frax":
        raise typer.BadParameter("--use-refined-object-poses requires --solver frax")
    if hand_retarget_mode is not None:
        from hhtools.contracts.execution import normalize_hand_retarget_mode

        try:
            hand_retarget_mode = normalize_hand_retarget_mode(
                hand_retarget_mode, allow_empty_as_none=False
            )
        except ValueError as err:
            raise typer.BadParameter(str(err)) from err
        if solver != "frax":
            raise typer.BadParameter("--hand-retarget-mode requires --solver frax")
    if output_format is not None:
        fmt = output_format.strip().lower()
        if fmt not in ("csv", "npz"):
            raise typer.BadParameter(f"--format must be 'csv' or 'npz', got {output_format!r}")
    elif output.suffix.lower() == ".npz":
        fmt = "npz"
    else:
        fmt = "csv"

    from hhtools.io.robot_csv import save_robot_csv
    from hhtools.retarget.calibration import resolve_preset_calibration_file
    from hhtools.retarget.interaction_mesh.pipeline import InteractionMeshPipeline
    from hhtools.robot.loader import load_robot
    from hhtools.robot.registry import get as get_preset

    files = _expand_interaction_inputs(inputs)
    if not files:
        raise typer.Exit(code=2)
    preset = get_preset(robot)
    robot_model = load_robot(preset)
    if preset.urdf_path is None:
        raise typer.BadParameter(f"preset {robot!r} has no URDF")

    output_is_file = output.suffix.lower() in (".csv", ".npz") or (
        len(files) == 1 and not output.is_dir()
    )
    if output_is_file and len(files) != 1:
        raise typer.BadParameter("single output file path requires exactly one input")
    input_paths, input_keys = _validate_cli_output_against_inputs(
        files, output, fmt, output_is_file=output_is_file
    )
    if not output_is_file:
        output.mkdir(parents=True, exist_ok=True)

    used_destinations: set[str] = set()
    used_paths: list[Path] = []
    for src in files:
        motion = _load_motion_any(src)
        ref = _calibration_reference_for_motion(motion, calibration_reference)
        cal_path = resolve_preset_calibration_file(preset, ref)
        if cal_path is None:
            raise typer.BadParameter(f"no calibration for {robot!r} ref={ref!r}")
        if limit_frames is not None and motion.num_frames > limit_frames:
            orig_n = motion.num_frames
            motion.positions = motion.positions[:limit_frames]
            motion.quaternions = motion.quaternions[:limit_frames]
            if motion.objects:
                for o in motion.objects:
                    o.positions = o.positions[:limit_frames]
                    o.quaternions = o.quaternions[:limit_frames]
            from hhtools.core.hand_meta import slice_motion_hand_meta

            motion.meta = slice_motion_hand_meta(
                getattr(motion, "meta", None),
                slice(None, limit_frames),
                expected_frames=orig_n,
            )
        if solver == "frax":
            from hhtools.retarget.frax_backend import (
                FraxSceneConfig,
                FraxScenePipeline,
            )
            from hhtools.retarget.frax_backend.config import frax_config_for_preset

            frax_cfg = None
            scene_cfg = None
            frax_overrides: dict[str, object] = {}
            if frax_profile is not None:
                prof = frax_profile.strip().lower()
                frax_overrides["profile"] = prof
                scene_cfg = FraxSceneConfig.from_profile(prof)  # type: ignore[arg-type]
            if hand_retarget_mode is not None:
                frax_overrides["hand_retarget_mode"] = hand_retarget_mode
            if frax_overrides:
                frax_cfg = frax_config_for_preset(robot_model.preset, scene=True, **frax_overrides)
            pipe = FraxScenePipeline.from_calibration(
                robot_model,
                motion,
                str(cal_path),
                human_height=human_height,
                frax_config=frax_cfg,
                scene_config=scene_cfg,
            )
        else:
            pipe = InteractionMeshPipeline.from_calibration(
                robot_model,
                motion,
                str(cal_path),
                human_height=human_height,
            )
        ret = pipe.run(motion, progress_callback=_scene_progress_echo(f"interaction-mesh/{solver}"))
        from hhtools.io.export_bundle import (
            _export_path_key,
            _object_track_blobs,
            _plan_object_tracks,
            _resolve_export_scene_params,
            _scaled_terrain,
            _select_csv_scalar_meta,
            _write_planned_object_tracks,
            bake_export_root_z,
            save_robot_npz,
        )

        for ob in getattr(motion, "objects", None) or ():
            raw_mp = str(getattr(ob, "mesh_path", "") or "").strip()
            if raw_mp:
                mp = Path(raw_mp).resolve()
                if mp.is_file():
                    input_paths.append(mp)
                    input_keys.add(_export_path_key(mp))

        out_path = _resolve_cli_output_path(
            output,
            src,
            motion.name,
            fmt,
            output_is_file=output_is_file,
            input_paths=input_paths,
            input_keys=input_keys,
            used_destinations=used_destinations,
            used_paths=used_paths,
            check_sidecar_dir=True,
        )

        joint_q, lift = bake_export_root_z(robot_model, ret, source_motion=motion)
        # Keep only scalar feedback summaries in the robot CSV header; pose arrays
        # are written through the object-track exporter so `#` comment lines stay valid.
        raw_ret_meta = dict(ret.meta or {})
        fb_meta = raw_ret_meta.get("object_feedback")
        sidecar_dir: Path | None = None
        extra_csv_scalars: dict[str, object] = {"source": str(src)}
        if abs(lift) > 1e-12:
            extra_csv_scalars["playback_mesh_z_lift"] = f"{lift:.6f}"
        object_poses_src_label: str | None = None
        if getattr(motion, "objects", None) and use_refined_object_poses:
            has_ref = isinstance(fb_meta, dict) and isinstance(
                fb_meta.get("refined_object_poses"), dict
            )
            object_poses_src_label = "refined" if has_ref else "raw"
            extra_csv_scalars["object_poses_source"] = object_poses_src_label
            sidecar_dir = out_path.parent / f"{out_path.stem}_objects"
            if sidecar_dir.exists() and not sidecar_dir.is_dir():
                raise typer.BadParameter(
                    f"object sidecar destination {sidecar_dir} exists and is not a directory"
                )
            if _path_aliases_any(sidecar_dir, input_paths, input_keys):
                raise typer.BadParameter(
                    f"object sidecar directory {sidecar_dir} aliases an input path; "
                    "choose a different destination"
                )
            used_destinations.add(_export_path_key(sidecar_dir))
            used_paths.append(sidecar_dir)
            extra_csv_scalars["object_tracks_dir"] = sidecar_dir.name
        backend_label = "frax" if solver == "frax" else "interaction_mesh"
        meta_out = _select_csv_scalar_meta(
            raw_ret_meta,
            backend=backend_label,
            extra_scalars=extra_csv_scalars,
        )
        planned_tracks: list[tuple[Path, dict]] = []
        smpl_scale, z_off, z_terr = _resolve_export_scene_params(dict(ret.meta or {}), motion)
        protected_all = tuple(used_paths) + tuple(input_paths)
        if sidecar_dir is not None:
            planned_tracks = _plan_object_tracks(
                sidecar_dir,
                ret,
                motion,
                smpl_scale=smpl_scale,
                z_offset=z_off,
                fmt=fmt,
                source_rate=float(ret.sample_rate),
                use_refined_object_poses=True,
                protected_paths=protected_all,
            )
        if fmt == "npz":
            obj_blobs = (
                _object_track_blobs(
                    ret,
                    motion,
                    smpl_scale=smpl_scale,
                    z_offset=z_off,
                    source_rate=float(ret.sample_rate),
                    use_refined_object_poses=use_refined_object_poses,
                )
                if getattr(motion, "objects", None)
                else []
            )
            terr_robot = _scaled_terrain(motion, smpl_scale, z_terr)
            npz_meta = dict(ret.meta or {})
            npz_meta["source"] = str(src)
            if abs(lift) > 1e-12:
                npz_meta["playback_mesh_z_lift"] = f"{lift:.6f}"
            save_robot_npz(
                out_path,
                ret,
                joint_q,
                ret.sample_rate,
                npz_meta,
                backend=backend_label,
                robot_name=robot_model.preset.name,
                object_blobs=obj_blobs,
                terrain_robot=terr_robot,
                object_poses_source=(
                    object_poses_src_label or "raw" if getattr(motion, "objects", None) else None
                ),
            )
        else:
            save_robot_csv(
                out_path,
                robot=robot_model,
                joint_q=joint_q,
                sample_rate=ret.sample_rate,
                meta=meta_out,
            )
        if sidecar_dir is not None:
            written_tracks = _write_planned_object_tracks(
                sidecar_dir,
                planned_tracks,
                fmt=fmt,
                csv_header=True,
                protected_paths=protected_all,
            )
            used_paths.extend(sidecar_dir / name for name in written_tracks)
        typer.echo(f"[interaction-mesh] → {out_path} ({ret.num_frames} frames)", file=sys.stderr)


app.add_typer(_im, name="interaction-mesh")


__all__ = ["app"]
