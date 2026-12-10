from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.verify_builtin_assets import (
    DEFAULT_MANIFEST,
    EXPECTED_MOTION_ENTRIES,
    EXPECTED_MOTION_FILES,
    EXPECTED_ROBOTS,
    BuiltinAssetManifestError,
    motion_packaging_paths,
    validate_manifest,
)


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]


def _audited_baseline(payload: dict) -> set[str]:
    """Packaged paths as the audited baseline commit holds them (before baseline_changes)."""

    paths = set(motion_packaging_paths(payload))
    for change in payload.get("baseline_changes", []):
        if change["change"] == "added":
            paths.discard(change["path"])
        else:
            paths.add(change["path"])
    return paths


def _validate_with_baseline(
    tmp_path: Path, monkeypatch, payload: dict, baseline: set[str]
) -> dict[str, int]:
    monkeypatch.setattr("scripts.verify_builtin_assets._git_paths", lambda *_: baseline)
    changed = tmp_path / "builtin-assets.json"
    changed.write_text(json.dumps(payload), encoding="utf-8")
    return validate_manifest(changed)


def test_builtin_asset_manifest_is_complete_and_matches_baseline() -> None:
    summary = validate_manifest()

    assert summary == {
        "motion_entries": EXPECTED_MOTION_ENTRIES,
        "motion_files": EXPECTED_MOTION_FILES,
        "robots": EXPECTED_ROBOTS,
    }


def test_builtin_motion_allowlist_excludes_generated_and_user_assets() -> None:
    payload = json.loads(DEFAULT_MANIFEST.read_text(encoding="utf-8"))
    paths = set(motion_packaging_paths(payload))

    assert "assets/motions/mimic/GVHMR/hmr4d_results.pt" not in paths
    assert not any(".hhtools_analysis" in path for path in paths)
    assert not any("Robot-Unitree-G1" in path or "Robot-AgiBot-X2" in path for path in paths)
    assert payload["baseline_exclusions"] == [
        {
            "path": "assets/motions/mimic/GVHMR/hmr4d_results.pt",
            "reason": (
                "Generated GVHMR output with a known motion-loading problem; "
                "not a stable built-in sample."
            ),
        }
    ]


def test_builtin_asset_manifest_rejects_unreviewed_baseline_paths(tmp_path: Path, monkeypatch) -> None:
    payload = json.loads(DEFAULT_MANIFEST.read_text(encoding="utf-8"))
    # Source archives and shallow clones may have no historical Git object.
    # Exercise the comparison itself with an explicit baseline in every runner.
    baseline = _audited_baseline(payload) | {
        "assets/motions/mimic/GVHMR/hmr4d_results.pt",
    }
    monkeypatch.setattr("scripts.verify_builtin_assets._git_paths", lambda *_: baseline)
    payload["baseline_exclusions"] = []
    changed = tmp_path / "builtin-assets.json"
    changed.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(BuiltinAssetManifestError, match="reviewed motion paths differ"):
        validate_manifest(changed)


@pytest.mark.parametrize("field", ["repository", "commit", "main_urdf", "license_paths"])
def test_builtin_manifest_rejects_unreviewed_rp1_source(tmp_path: Path, field: str) -> None:
    payload = json.loads(DEFAULT_MANIFEST.read_text(encoding="utf-8"))
    robot = next(entry for entry in payload["robots"] if entry["preset"] == "rp1")
    robot[field] = ["LICENSE"] if field == "license_paths" else "unreviewed-source"
    changed = tmp_path / "builtin-assets.json"
    changed.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(BuiltinAssetManifestError, match=rf"rp1\.{field} differs"):
        validate_manifest(changed)


def test_builtin_holosoma_clips_are_self_contained_agent_bundles() -> None:
    from hhtools.services.asset_inspection import AssetFileRole, discover_motion_sidecars

    payload = json.loads(DEFAULT_MANIFEST.read_text(encoding="utf-8"))
    holosoma = [m for m in payload["motions"] if m["dataset"] == "meshmimic_holosoma"]
    assert len(holosoma) == 5
    manifests = set()
    for motion in holosoma:
        primary = REPOSITORY_ROOT / motion["primary"]
        sidecars = discover_motion_sidecars(primary, dataset="meshmimic_holosoma")
        # The Agent registers one clip folder; every file it binds must live there.
        assert sidecars[AssetFileRole.METADATA] == ((primary.parent / "source.yaml").resolve(),)
        for paths in sidecars.values():
            for path in paths:
                assert path.parent == primary.parent.resolve()
                assert path.relative_to(REPOSITORY_ROOT).as_posix() in motion["files"]
        manifests.add((primary.parent / "source.yaml").read_bytes())
    # One capture rig: the per-clip copies must not drift apart.
    assert len(manifests) == 1


@pytest.mark.parametrize("clip", [f"parkour_{index}" for index in range(1, 6)])
def test_builtin_holosoma_clips_register_as_agent_assets(tmp_path: Path, clip: str) -> None:
    from hhtools.contracts import AssetRegistrationRequest
    from hhtools.services import AgentAssetService, AssetRegistry

    root = REPOSITORY_ROOT / "assets" / "motions"
    assets = AgentAssetService(AssetRegistry(tmp_path, {"source": root}))
    bundle = assets.register(
        AssetRegistrationRequest(root_id="source", relative_path=f"meshmimic/holosoma/{clip}")
    )

    assert bundle.primary_file == f"{clip}.npy"
    assert {item.relative_path for item in bundle.files} == {
        f"{clip}.npy",
        f"{clip}.pkl",
        "source.yaml",
        "terrain.obj",
    }
    assert bundle.detected is not None and bundle.detected.dataset == "meshmimic_holosoma"


def _holosoma_change(payload: dict, path: str) -> dict:
    return next(change for change in payload["baseline_changes"] if change["path"] == path)


def test_baseline_changes_are_required_for_moved_motion_files(
    tmp_path: Path, monkeypatch
) -> None:
    payload = json.loads(DEFAULT_MANIFEST.read_text(encoding="utf-8"))
    baseline = _audited_baseline(payload) | {"assets/motions/mimic/GVHMR/hmr4d_results.pt"}
    payload["baseline_changes"] = [
        change for change in payload["baseline_changes"] if change["change"] == "added"
    ]

    with pytest.raises(BuiltinAssetManifestError, match=r"differ from baseline; missing=\['ass"):
        # The added copies are present, but the removed shared manifest is
        # no longer listed as removed: the baseline still expects it.
        _validate_with_baseline(tmp_path, monkeypatch, payload, baseline)


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda change: change.update(change="renamed"), "must be added or removed"),
        (lambda change: change.update(reason=" "), "needs a path, kind and reason"),
        (lambda change: change.update(path="../outside.yaml"), "unsafe manifest path"),
    ],
)
def test_baseline_changes_reject_malformed_entries(
    tmp_path: Path, monkeypatch, mutate, message: str
) -> None:
    payload = json.loads(DEFAULT_MANIFEST.read_text(encoding="utf-8"))
    baseline = _audited_baseline(payload) | {"assets/motions/mimic/GVHMR/hmr4d_results.pt"}
    mutate(_holosoma_change(payload, "assets/motions/meshmimic/holosoma/parkour_3/source.yaml"))

    with pytest.raises(BuiltinAssetManifestError, match=message):
        _validate_with_baseline(tmp_path, monkeypatch, payload, baseline)


def test_baseline_changes_must_match_the_audited_baseline(tmp_path: Path, monkeypatch) -> None:
    payload = json.loads(DEFAULT_MANIFEST.read_text(encoding="utf-8"))
    baseline = _audited_baseline(payload) | {"assets/motions/mimic/GVHMR/hmr4d_results.pt"}
    added = "assets/motions/meshmimic/holosoma/parkour_2/source.yaml"

    with pytest.raises(BuiltinAssetManifestError, match="already exists in the baseline"):
        _validate_with_baseline(tmp_path, monkeypatch, payload, baseline | {added})

    shared = "assets/motions/meshmimic/holosoma/source.yaml"
    with pytest.raises(BuiltinAssetManifestError, match="is not in the baseline"):
        _validate_with_baseline(tmp_path, monkeypatch, payload, baseline - {shared})


def test_baseline_changes_accept_the_audited_baseline(tmp_path: Path, monkeypatch) -> None:
    payload = json.loads(DEFAULT_MANIFEST.read_text(encoding="utf-8"))
    baseline = _audited_baseline(payload) | {"assets/motions/mimic/GVHMR/hmr4d_results.pt"}

    assert _validate_with_baseline(tmp_path, monkeypatch, payload, baseline)["motion_files"] == 62


def test_validate_robot_bundles_requires_all_seven_default_calibrations(tmp_path: Path) -> None:
    import hashlib

    from scripts.verify_builtin_assets import REQUIRED_ROBOT_CALIBRATIONS, validate_robot_bundles

    payload = json.loads(DEFAULT_MANIFEST.read_text(encoding="utf-8"))
    robot_root = tmp_path / "release-robots"
    for robot in payload["robots"]:
        preset_dir = robot_root / robot["preset"]
        preset_dir.mkdir(parents=True)
        files = {"robot.yaml": f"name: {robot['preset']}\n"}
        for cal in REQUIRED_ROBOT_CALIBRATIONS:
            files[cal] = f"robot: {robot['preset']}\n"
        records = []
        for name, text in files.items():
            data = text.encode("utf-8")
            (preset_dir / name).write_bytes(data)
            records.append(
                {
                    "path": name,
                    "bytes": len(data),
                    "sha256": hashlib.sha256(data).hexdigest(),
                }
            )
        (preset_dir / "SOURCE.json").write_text(
            json.dumps(
                {
                    "preset": robot["preset"],
                    "display_name": robot["display_name"],
                    "source": {
                        "repository": robot["repository"],
                        "commit": robot["commit"],
                        "main_urdf": robot["main_urdf"],
                        "license_paths": robot["license_paths"],
                    },
                    "installed_files": records,
                }
            ),
            encoding="utf-8",
        )

    summary = validate_robot_bundles(payload, robot_root)
    assert summary["files"] == 7 * (1 + len(REQUIRED_ROBOT_CALIBRATIONS))

    # Removing one declared calibration from rp1 SOURCE.json must fail validation.
    rp1_manifest_path = robot_root / "rp1" / "SOURCE.json"
    rp1_manifest = json.loads(rp1_manifest_path.read_text(encoding="utf-8"))
    rp1_manifest["installed_files"] = [
        rec
        for rec in rp1_manifest["installed_files"]
        if rec["path"] != "retarget_calibration_lafan_bvh.yaml"
    ]
    rp1_manifest_path.write_text(json.dumps(rp1_manifest), encoding="utf-8")

    with pytest.raises(BuiltinAssetManifestError, match="missing default calibrations.*lafan_bvh"):
        validate_robot_bundles(payload, robot_root)
