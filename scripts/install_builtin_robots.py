#!/usr/bin/env python3
"""Install HHTools' seven curated robots from pinned official archives.

Models are installed into the user Robot Library, never the Git repository.
Each archive is pinned to a commit; only the primary URDF, meshes referenced by
that URDF, and upstream license files are retained.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import posixpath
import shutil
import sys
import tarfile
import tempfile
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT))

MANIFEST_NAME, MAX_ARCHIVE_BYTES, MAX_MEMBER_BYTES = "SOURCE.json", 2 * 1024**3, 256 * 1024**2
REQUIRED_CALIBRATION_REFERENCES: tuple[str, ...] = (
    "smplx",
    "smpl",
    "gvhmr",
    "soma_bvh",
    "lafan_bvh",
    "mocap_bvh",
    "xsens_mocap",
)
REQUIRED_CALIBRATION_FILES: tuple[str, ...] = tuple(
    f"retarget_calibration_{ref}.yaml" for ref in REQUIRED_CALIBRATION_REFERENCES
)


@dataclass(frozen=True, slots=True)
class RobotSource:
    name: str
    display_name: str
    repository: str
    commit: str
    main_urdf: str
    license_paths: tuple[str, ...]


SOURCES: tuple[RobotSource, ...] = (
    RobotSource(
        "rp1", "ROBOTO 01",
        "https://github.com/Roboparty/rp1_description.git",
        "93cf6cd84316be6446e8f04e9013b4c0f6c40e45",
        "urdf/rp1_hand.urdf", (),
    ),
    RobotSource(
        "g1_29dof", "Unitree G1",
        "https://github.com/unitreerobotics/unitree_ros.git",
        "7d6075f7f58588b189b940130e3edab3c839b2df",
        "robots/g1_description/g1_29dof.urdf", ("LICENSE",),
    ),
    RobotSource(
        "roboto_origin", "ROBOTO_ORIGIN (RPO)",
        "https://github.com/Roboparty/rpo_description.git",
        "37aac9ca665e92731444a1618320078e7ba21569",
        "urdf/rpo.urdf", ("LICENSE",),
    ),
    RobotSource(
        "agibot_x2_ultra", "AgiBot X2",
        "https://github.com/AgibotTech/agibot_x2_urdf.git",
        "77f43eb0904dae4c48ccd9154fee824f8ffd4d38",
        "X2_URDF-v1.4.0/X2-Ultra.urdf", ("LICENSE",),
    ),
    RobotSource(
        "asimov_1", "Asimov 1",
        "https://github.com/menloresearch/asimov-1.git",
        "b8420ffe99159065152aa1321a03147c0962f251",
        "sim-model/urdf/asimov_1.urdf", ("HARDWARE-LICENSE.txt",),
    ),
    RobotSource(
        "fourier_gr2", "Fourier GR-2",
        "https://github.com/FFTAI/Wiki-GRx-Models.git",
        "7d96c758f048fe1bf92b3258864d94771ae0c093",
        "GRX/GR2/gr2v3_8_7/basic_urdf/gr2v3_8_7.urdf", ("LICENSE",),
    ),
    RobotSource(
        "berkeley_humanoid_lite", "Berkeley Humanoid Lite",
        "https://github.com/HybridRobotics/Berkeley-Humanoid-Lite-Assets.git",
        "fc90fedd008b1e56a22e3c5221548d6b24f49707",
        (
            "data/robots/berkeley_humanoid/berkeley_humanoid_lite/"
            "urdf/berkeley_humanoid_lite.urdf"
        ), ("LICENCE",),
    ),
)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _repository_slug(repository: str) -> str:
    parsed = urllib.parse.urlparse(repository)
    slug = parsed.path.strip("/").removesuffix(".git")
    if parsed.scheme != "https" or parsed.hostname != "github.com" or slug.count("/") != 1:
        raise ValueError(f"unsupported source repository: {repository}")
    return slug


def _safe_relative(path: str) -> str:
    if "\\" in path:
        raise ValueError(f"unsafe archive path: {path!r}")
    candidate = PurePosixPath(path)
    if candidate.is_absolute() or not candidate.parts or ".." in candidate.parts:
        raise ValueError(f"unsafe archive path: {path!r}")
    return candidate.as_posix()


def _download_archive(source: RobotSource, output: Path) -> int:
    slug = _repository_slug(source.repository)
    url = f"https://codeload.github.com/{slug}/tar.gz/{source.commit}"
    headers = {"User-Agent": "hhtools-builtin-robot-installer/1"}

    partial = output.with_suffix(".part")
    total = 0
    try:
        request = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(request, timeout=60.0) as response, partial.open(
            "wb"
        ) as stream:
            for chunk in iter(lambda: response.read(1024 * 1024), b""):
                total += len(chunk)
                if total > MAX_ARCHIVE_BYTES:
                    raise RuntimeError(f"{source.name}: archive exceeds 2 GiB")
                stream.write(chunk)
            stream.flush()
            os.fsync(stream.fileno())
        partial.replace(output)
        return total
    finally:
        partial.unlink(missing_ok=True)


def _archive_index(
    archive: tarfile.TarFile,
    source: RobotSource,
) -> dict[str, tarfile.TarInfo]:
    members: dict[str, tarfile.TarInfo] = {}
    roots: set[str] = set()
    for member in archive.getmembers():
        path = PurePosixPath(member.name)
        if path.is_absolute() or ".." in path.parts:
            raise ValueError(f"{source.name}: archive contains unsafe path {member.name!r}")
        if not path.parts:
            continue
        roots.add(path.parts[0])
        if not member.isfile() or len(path.parts) < 2:
            continue
        relative = _safe_relative(PurePosixPath(*path.parts[1:]).as_posix())
        if relative in members:
            raise ValueError(f"{source.name}: duplicate archive member {relative!r}")
        members[relative] = member
    if len(roots) != 1 or not next(iter(roots)).endswith(source.commit):
        raise ValueError(f"{source.name}: archive root does not match pinned commit")
    return members


def _member_bytes(
    archive: tarfile.TarFile,
    members: dict[str, tarfile.TarInfo],
    relative: str,
) -> bytes:
    relative = _safe_relative(relative)
    member = members.get(relative)
    if member is None:
        raise FileNotFoundError(f"archive is missing {relative}")
    if member.size > MAX_MEMBER_BYTES:
        raise ValueError(f"archive member is too large: {relative}")
    stream = archive.extractfile(member)
    if stream is None:
        raise FileNotFoundError(f"archive cannot read {relative}")
    data = stream.read(MAX_MEMBER_BYTES + 1)
    if len(data) != member.size:
        raise ValueError(f"archive member size mismatch: {relative}")
    return data


def _mesh_source_path(
    raw_uri: str,
    source: RobotSource,
    members: dict[str, tarfile.TarInfo],
) -> str:
    uri = raw_uri.strip().replace("\\", "/")
    package_uri = uri.startswith("package://")
    payload = uri.removeprefix("package://").lstrip("/")
    urdf_directory = posixpath.dirname(source.main_urdf)
    candidates = [
        posixpath.normpath(posixpath.join(urdf_directory, payload)),
        posixpath.normpath(payload),
    ]
    if package_uri and "/" in payload and not payload.startswith("../"):
        candidates.append(
            posixpath.normpath(posixpath.join(urdf_directory, payload.split("/", 1)[1]))
        )
    for candidate in candidates:
        try:
            safe = _safe_relative(candidate)
        except ValueError:
            continue
        if safe in members:
            return safe

    suffix = "/".join(part for part in payload.split("/") if part not in ("", ".", ".."))
    matches = [path for path in members if path == suffix or path.endswith(f"/{suffix}")]
    if len(matches) != 1:
        raise FileNotFoundError(
            f"{source.name}: cannot uniquely resolve mesh reference {raw_uri!r}"
        )
    return matches[0]


def _source_record(source_path: str, installed_path: str, data: bytes) -> dict[str, object]:
    return {
        "source_path": source_path,
        "installed_path": installed_path,
        "source_sha256": _sha256_bytes(data),
    }


def _materialize_model(
    source: RobotSource,
    archive: tarfile.TarFile,
    members: dict[str, tarfile.TarInfo],
    staged: Path,
) -> list[dict[str, object]]:
    urdf_data = _member_bytes(archive, members, source.main_urdf)
    root = ET.fromstring(urdf_data)
    meshes = staged / "meshes"
    meshes.mkdir(parents=True)
    copied: dict[str, str] = {}
    claimed: dict[str, str] = {}
    records: list[dict[str, object]] = []

    for element in root.iter("mesh"):
        uri = element.get("filename")
        if not uri:
            continue
        source_path = _mesh_source_path(uri, source, members)
        installed_name = copied.get(source_path)
        if installed_name is None:
            data = _member_bytes(archive, members, source_path)
            if data.startswith(b"version https://git-lfs.github.com/spec/v1"):
                raise ValueError(f"{source.name}: unresolved Git LFS mesh {source_path}")
            digest = _sha256_bytes(data)
            installed_name = PurePosixPath(source_path).name
            if claimed.get(installed_name.lower(), digest) != digest:
                installed_name = f"{digest[:12]}-{installed_name}"
            claimed[installed_name.lower()] = digest
            (meshes / installed_name).write_bytes(data)
            copied[source_path] = installed_name
            records.append(_source_record(source_path, f"meshes/{installed_name}", data))
        element.set("filename", f"meshes/{installed_name}")

    installed_urdf = staged / PurePosixPath(source.main_urdf).name
    ET.ElementTree(root).write(installed_urdf, encoding="utf-8", xml_declaration=True)
    records.insert(0, _source_record(source.main_urdf, installed_urdf.name, urdf_data))
    return records


def _materialize_licenses(
    source: RobotSource,
    archive: tarfile.TarFile,
    members: dict[str, tarfile.TarInfo],
    staged: Path,
) -> list[dict[str, object]]:
    destination = staged / "licenses"
    destination.mkdir()
    records: list[dict[str, object]] = []
    for source_path in source.license_paths:
        data = _member_bytes(archive, members, source_path)
        output = destination / PurePosixPath(source_path).name
        output.write_bytes(data)
        records.append(_source_record(source_path, output.relative_to(staged).as_posix(), data))
    return records


def _set_display_name(yaml_path: Path, display_name: str) -> None:
    from ruamel.yaml import YAML

    yaml = YAML()
    yaml.preserve_quotes = True
    with yaml_path.open("r", encoding="utf-8") as stream:
        payload = yaml.load(stream)
    if not isinstance(payload, dict):
        raise ValueError(f"invalid generated robot yaml: {yaml_path}")
    payload["display_name"] = display_name
    with yaml_path.open("w", encoding="utf-8") as stream:
        yaml.dump(payload, stream)


def _installed_files(staged: Path) -> list[dict[str, object]]:
    return [
        {
            "path": path.relative_to(staged).as_posix(),
            "bytes": path.stat().st_size,
            "sha256": _sha256_file(path),
        }
        for path in sorted(staged.rglob("*"))
        if path.is_file() and path.name != MANIFEST_NAME
    ]


def _write_manifest(
    source: RobotSource,
    staged: Path,
    source_files: list[dict[str, object]],
) -> None:
    payload = {
        "schema_version": 1,
        "preset": source.name,
        "display_name": source.display_name,
        "source": {
            "repository": source.repository,
            "commit": source.commit,
            "main_urdf": source.main_urdf,
            "license_paths": list(source.license_paths),
            "materialized_with": "github-codeload-selective",
        },
        "source_files": source_files,
        "installed_files": _installed_files(staged),
    }
    (staged / MANIFEST_NAME).write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _installed_file_matches(record: object, target: Path, seen: set[str]) -> bool:
    if not isinstance(record, dict):
        return False
    try:
        relative = _safe_relative(str(record["path"]))
        size = int(record["bytes"])
        digest = str(record["sha256"])
    except (KeyError, TypeError, ValueError):
        return False
    path = target / relative
    if relative in seen or path.is_symlink() or not path.is_file():
        return False
    seen.add(relative)
    return path.stat().st_size == size and _sha256_file(path) == digest


def _has_humanoid_ik_slots(ik_map: object) -> bool:
    """True when a preset exposes core humanoid limb slots for geometric calibration."""
    if not isinstance(ik_map, dict):
        return False
    required = {
        "hips",
        "left_shoulder",
        "left_wrist",
        "right_shoulder",
        "right_wrist",
        "left_hip",
        "left_ankle",
        "right_hip",
        "right_ankle",
    }
    return required <= set(ik_map)


def _source_files_valid(source_files: object, seen: set[str]) -> bool:
    if not isinstance(source_files, list) or not source_files:
        return False
    for entry in source_files:
        if not isinstance(entry, dict):
            return False
        try:
            rel = _safe_relative(str(entry["installed_path"]))
        except (KeyError, TypeError, ValueError):
            return False
        if rel not in seen:
            return False
    return True


def _verified_pinned_manifest(source: RobotSource, target: Path) -> dict[str, object] | None:
    """Return parsed SOURCE.json when ``target`` holds intact pinned upstream files."""
    try:
        manifest = json.loads((target / MANIFEST_NAME).read_text(encoding="utf-8"))
    except (FileNotFoundError, OSError, json.JSONDecodeError):
        return None
    upstream = manifest.get("source")
    source_matches = (
        manifest.get("preset") == source.name
        and manifest.get("display_name") == source.display_name
        and isinstance(upstream, dict)
        and upstream.get("repository") == source.repository
        and upstream.get("commit") == source.commit
        and upstream.get("main_urdf") == source.main_urdf
        and upstream.get("license_paths") == list(source.license_paths)
    )
    installed = manifest.get("installed_files")
    if not source_matches or not isinstance(installed, list) or not installed:
        return None
    seen: set[str] = set()
    urdf_name = PurePosixPath(source.main_urdf).name
    valid_files = (
        all(_installed_file_matches(record, target, seen) for record in installed)
        and "robot.yaml" in seen
        and urdf_name in seen
        and _source_files_valid(manifest.get("source_files"), seen)
    )
    return manifest if valid_files else None


def _is_up_to_date(
    source: RobotSource,
    target: Path,
    *,
    require_calibrations: bool = True,
) -> bool:
    manifest = _verified_pinned_manifest(source, target)
    if manifest is None:
        return False
    if not _installed_ik_map_is_valid(target):
        return False
    installed = manifest["installed_files"]
    assert isinstance(installed, list)
    seen = {str(record["path"]) for record in installed if isinstance(record, dict)}
    return not (
        require_calibrations
        and _installed_has_humanoid_ik_slots(target)
        and not all(name in seen for name in REQUIRED_CALIBRATION_FILES)
    )


def _installed_has_humanoid_ik_slots(target: Path) -> bool:
    try:
        from hhtools.robot.registry import preset_from_yaml

        preset = preset_from_yaml(target / "robot.yaml")
        return _has_humanoid_ik_slots(dict(preset.ik_map))
    except Exception:  # noqa: BLE001
        return False


def _installed_ik_map_is_valid(target: Path) -> bool:
    """Treat presets scaffolded before current IK-map validation as stale.

    Older installers wrote ``robot.yaml`` slots that today's scaffold no longer
    emits (e.g. G1 ``head: head_link`` at the pelvis origin). Such a preset still
    matches its own manifest, so the hash check alone would keep it forever.
    """
    try:
        from hhtools.robot.kinematics import validate_ik_map
        from hhtools.robot.registry import preset_from_yaml

        preset = preset_from_yaml(target / "robot.yaml")
        if preset.urdf_path is None or not preset.ik_map:
            return False
        return not validate_ik_map(Path(preset.urdf_path), dict(preset.ik_map))
    except Exception:  # noqa: BLE001 - any unreadable preset is simply not up to date
        return False


def _publish(staged: Path, target: Path, *, replace: bool) -> None:
    if target.is_symlink():
        raise ValueError(f"refusing to replace symlinked preset: {target}")
    backup = target.parent / f".{target.name}.previous"
    if backup.exists():
        raise FileExistsError(f"refusing to overwrite stale backup: {backup}")
    if target.exists():
        if not replace:
            raise FileExistsError(f"preset already exists: {target}; pass --replace to replace it")
        target.rename(backup)
    try:
        staged.rename(target)
    except Exception:
        if backup.exists() and not target.exists():
            backup.rename(target)
        raise
    if backup.exists():
        try:
            shutil.rmtree(backup)
        except OSError as error:
            print(
                f"warning: installed model but could not remove {backup}: {error}",
                file=sys.stderr,
            )


def _generate_builtin_calibrations(staged: Path) -> int:
    """Generate validated default calibration files inside a staged robot preset.

    Raises loudly if HHTools runtime dependencies are unavailable (for example,
    running with system ``python3`` instead of ``uv run python``) or if a
    humanoid robot fails to produce all 7 validated default calibrations.
    Synthetic non-humanoid URDF fixtures without core humanoid IK slots are
    skipped cleanly.
    """
    try:
        from hhtools.retarget.calibration.assistant import generate_default_calibrations
        from hhtools.robot.loader import load_robot
        from hhtools.robot.registry import preset_from_dir
    except ModuleNotFoundError as error:
        raise RuntimeError(
            "Default calibration generation requires HHTools dependencies "
            f"(missing {error.name!r}). Run with "
            "`uv run python scripts/install_builtin_robots.py ...` "
            "(or pass --skip-calibrations explicitly)."
        ) from error

    preset = preset_from_dir(staged)
    if not _has_humanoid_ik_slots(dict(preset.ik_map)):
        return 0
    model = load_robot(preset, compile_mjcf=False)
    results = generate_default_calibrations(
        model,
        references=REQUIRED_CALIBRATION_REFERENCES,
        target_dir=staged,
        existing_policy="missing",
        archive_existing=False,
        notes="auto-generated validated default calibration (builtin robot)",
    )
    saved = [item for item in results if item.action in {"saved", "repaired"}]
    failed = [item for item in results if not item.valid]
    if failed or len(saved) < len(REQUIRED_CALIBRATION_REFERENCES):
        details = ", ".join(
            f"{item.reference} ({'; '.join(item.alignment_errors) or item.action})"
            for item in failed
        ) or f"only {len(saved)}/{len(REQUIRED_CALIBRATION_REFERENCES)} saved"
        raise RuntimeError(
            f"{staged.name}: failed to generate all {len(REQUIRED_CALIBRATION_REFERENCES)} "
            f"default calibrations: {details}"
        )
    return len(saved)


def _finalize_staged_preset(
    source: RobotSource,
    staged: Path,
    source_files: list[dict[str, object]],
    *,
    with_calibrations: bool,
) -> tuple[int, int]:
    from hhtools.robot.scaffold import scaffold_yaml_file
    from hhtools.robot.urdf_normalize import (
        detect_mesh_path_issues,
        ensure_urdf_meshes_resolvable,
    )

    urdf = staged / PurePosixPath(source.main_urdf).name
    ensure_urdf_meshes_resolvable(urdf, output_path=urdf)
    issues = detect_mesh_path_issues(urdf)
    if issues:
        raise ValueError(f"{source.name}: unresolved mesh: {'; '.join(issues[:5])}")
    scaffold = scaffold_yaml_file(urdf, root_dir=staged, overwrite=True)
    if scaffold.preset.name != source.name:
        raise ValueError(f"{source.name}: scaffold generated {scaffold.preset.name!r}")
    _set_display_name(scaffold.yaml_path, source.display_name)
    cal_count = _generate_builtin_calibrations(staged) if with_calibrations else 0
    _write_manifest(source, staged, source_files)
    mesh_count = len(list((staged / "meshes").iterdir())) if (staged / "meshes").is_dir() else 0
    return mesh_count, cal_count


def _refresh_verified_local(
    source: RobotSource,
    target: Path,
    library: Path,
    manifest: dict[str, object],
    *,
    with_calibrations: bool,
) -> str:
    """Re-scaffold and calibrate from verified pinned upstream files without re-downloading."""
    source_files = manifest["source_files"]
    assert isinstance(source_files, list)
    print(
        f"refreshing {source.display_name} @ {source.commit[:12]} from verified local assets...",
        flush=True,
    )
    with tempfile.TemporaryDirectory(
        prefix=f".{source.name}-refresh-", dir=library
    ) as install_temp:
        staged = Path(install_temp) / source.name
        staged.mkdir()
        (staged / "meshes").mkdir()
        (staged / "licenses").mkdir()
        for entry in source_files:
            assert isinstance(entry, dict)
            rel = _safe_relative(str(entry["installed_path"]))
            src_file = target / rel
            dst_file = staged / rel
            dst_file.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_file, dst_file)
        mesh_count, cal_count = _finalize_staged_preset(
            source,
            staged,
            source_files,
            with_calibrations=with_calibrations,
        )
        _publish(staged, target, replace=True)
    suffix = f", {cal_count} default calibrations" if cal_count else ""
    return f"refreshed: {source.name} ({mesh_count} referenced meshes{suffix})"


def _install(
    source: RobotSource,
    library: Path,
    *,
    replace: bool,
    with_calibrations: bool = True,
) -> str:
    target = library / source.name
    if target.is_symlink():
        raise ValueError(f"refusing to use symlinked preset: {target}")
    if target.exists() and not replace and _is_up_to_date(
        source,
        target,
        require_calibrations=with_calibrations,
    ):
        return f"up to date: {source.name}"
    if target.exists() and replace:
        verified = _verified_pinned_manifest(source, target)
        if verified is not None:
            try:
                return _refresh_verified_local(
                    source,
                    target,
                    library,
                    verified,
                    with_calibrations=with_calibrations,
                )
            except Exception as error:  # noqa: BLE001 - fall back to fresh download
                print(
                    f"  warning: local refresh failed for {source.name} ({error}); "
                    "falling back to fresh archive download",
                    file=sys.stderr,
                )

    print(f"fetching {source.display_name} @ {source.commit[:12]}...", flush=True)
    with tempfile.TemporaryDirectory(prefix=f"hhtools-{source.name}-") as temp:
        archive_path = Path(temp) / "source.tar.gz"
        size = _download_archive(source, archive_path)
        print(f"  archive: {size / (1024 * 1024):.1f} MiB", flush=True)
        with tarfile.open(archive_path, "r:gz") as archive, tempfile.TemporaryDirectory(
            prefix=f".{source.name}-install-",
            dir=library,
        ) as install_temp:
            members = _archive_index(archive, source)
            staged = Path(install_temp) / source.name
            staged.mkdir()
            source_files = _materialize_model(source, archive, members, staged)
            source_files.extend(_materialize_licenses(source, archive, members, staged))
            mesh_count, cal_count = _finalize_staged_preset(
                source,
                staged,
                source_files,
                with_calibrations=with_calibrations,
            )
            _publish(staged, target, replace=replace)
    suffix = f", {cal_count} default calibrations" if cal_count else ""
    return f"installed: {source.name} ({mesh_count} referenced meshes{suffix})"


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--destination",
        type=Path,
        help="Robot Library root (default: the platform HHTools user library)",
    )
    parser.add_argument(
        "--only",
        action="append",
        choices=tuple(source.name for source in SOURCES),
        help="Install only this preset; repeat to select several",
    )
    parser.add_argument(
        "--replace",
        action="store_true",
        help="Atomically replace an existing preset from a different source",
    )
    parser.add_argument(
        "--skip-calibrations",
        action="store_true",
        help="Skip generating default validated retarget_calibration_<ref>.yaml files",
    )
    return parser.parse_args()


def main() -> int:
    args = _arguments()
    if args.destination is None:
        from hhtools.utils.paths import user_robot_dir

        library = user_robot_dir().resolve()
    else:
        library = args.destination.expanduser().resolve()
    if library == Path(library.anchor):
        raise ValueError("the filesystem root cannot be a Robot Library")
    library.mkdir(parents=True, exist_ok=True)

    selected = set(args.only or (source.name for source in SOURCES))
    for source in SOURCES:
        if source.name in selected:
            print(
                _install(
                    source,
                    library,
                    replace=args.replace,
                    with_calibrations=not args.skip_calibrations,
                ),
                flush=True,
            )
    print(f"Robot Library: {library}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
