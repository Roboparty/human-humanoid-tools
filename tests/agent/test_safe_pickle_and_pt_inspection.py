from __future__ import annotations

import os
import pickle
from pathlib import Path

import numpy as np
import pytest

from hhtools.contracts import (
    AssetCategory,
    AssetInspectionRequest,
    AssetKind,
    AssetRegistrationRequest,
    CalibrationValidationReport,
    InspectionStatus,
    PreflightStatus,
    RetargetPreflightRequest,
)
from hhtools.io.safe_pickle import UnsafePickleError, safe_pickle_load, safe_pickle_loads
from hhtools.robot.registry import preset_from_dir
from hhtools.services.asset_service import AgentAssetService
from hhtools.services.assets import AssetRegistry
from hhtools.services.calibration_validation import calibration_validation_identity
from hhtools.services.capabilities import CapabilitiesService
from hhtools.services.plans import PlanStore
from hhtools.services.preflight import PreflightService


class _SystemExploit:
    def __init__(self, marker: str) -> None:
        self.marker = marker

    def __reduce__(self):
        return (os.system, (f"touch {self.marker}",))


class _EvalExploit:
    def __reduce__(self):
        return (eval, ("__import__('os').getcwd()",))


def test_safe_pickle_rejects_code_execution_without_running_payload(tmp_path: Path) -> None:
    marker = tmp_path / "pwned.txt"
    payload = pickle.dumps(_SystemExploit(str(marker)))

    with pytest.raises(UnsafePickleError, match="disallowed pickle global"):
        safe_pickle_loads(payload)
    assert not marker.exists()

    with pytest.raises(UnsafePickleError, match="disallowed pickle global"):
        safe_pickle_loads(pickle.dumps(_EvalExploit()))


def test_safe_pickle_rejects_object_dtype_inst_oom_and_trailing_bytes(tmp_path: Path) -> None:
    # Object dtype array
    obj_arr = np.array([{"a": 1}], dtype=object)
    with pytest.raises(UnsafePickleError, match="object dtypes"):
        safe_pickle_loads(pickle.dumps(obj_arr))

    # Legacy protocol-0 INST opcode: (i builtins\nint\n.
    inst_stream = b"(ibuiltins\nint\n."
    with pytest.raises(UnsafePickleError, match="disallowed pickle opcode INST"):
        safe_pickle_loads(inst_stream)

    # Trailing bytes after STOP
    valid = pickle.dumps({"ok": 1})
    with pytest.raises(ValueError, match="trailing bytes"):
        safe_pickle_loads(valid + b"extra")

    # Byte-budget limit
    big_file = tmp_path / "big.pkl"
    big_file.write_bytes(pickle.dumps(np.zeros((16, 16), dtype=np.float64)))
    with pytest.raises(UnsafePickleError, match="byte budget"):
        safe_pickle_load(big_file, max_bytes=32)

    # OOM ndarray allocation bomb via direct numpy.ndarray((10**12,), 'f8')
    # Protocol 4: STACK_GLOBAL numpy ndarray, (10**12,), 'f8', TUPLE2, REDUCE, STOP
    bomb = (
        b"\x80\x04"
        b"\x8c\x05numpy\x8c\x07ndarray\x93"
        b"\x8a\x06" + (10**12).to_bytes(6, "little", signed=True) + b"\x85"
        b"\x8c\x02f8\x86R."
    )
    with pytest.raises(UnsafePickleError, match="byte budget"):
        safe_pickle_loads(bomb, max_array_bytes=1024)

    # OOM bytes(10**12) allocation bomb via builtins.bytes
    bytes_bomb = (
        b"\x80\x04"
        b"\x8c\x08builtins\x8c\x05bytes\x93"
        b"\x8a\x06" + (10**12).to_bytes(6, "little", signed=True) + b"\x85R."
    )
    with pytest.raises(UnsafePickleError, match="byte budget"):
        safe_pickle_loads(bytes_bomb, max_array_bytes=1024)


def test_safe_pickle_loads_real_numpy_and_nested_blobs(tmp_path: Path) -> None:
    inner = pickle.dumps(
        {
            "arr": np.arange(12, dtype=np.float32).reshape(3, 4),
            "scalar": np.float32(30.0),
        }
    )
    outer_path = tmp_path / "nested.pkl"
    outer_path.write_bytes(pickle.dumps({"motion_data": inner, "flag": True}))

    outer = safe_pickle_load(outer_path)
    assert outer["flag"] is True
    decoded = safe_pickle_loads(outer["motion_data"])
    assert decoded["arr"].shape == (3, 4)
    assert float(decoded["scalar"]) == 30.0


def test_gvhmr_pt_validates_with_weights_only_and_rejects_unsafe_checkpoint(
    tmp_path: Path,
) -> None:
    torch = pytest.importorskip("torch")
    root = tmp_path / "motions"
    gvhmr_dir = root / "gvhmr_demo"
    gvhmr_dir.mkdir(parents=True)

    valid_pt = gvhmr_dir / "hmr4d_results.pt"
    torch.save(
        {
            "smpl_params_global": {
                "body_pose": torch.zeros((10, 63), dtype=torch.float32),
                "global_orient": torch.zeros((10, 3), dtype=torch.float32),
                "transl": torch.zeros((10, 3), dtype=torch.float32),
                "betas": torch.zeros((10, 10), dtype=torch.float32),
            }
        },
        valid_pt,
    )

    registry = AssetRegistry(tmp_path / "state", {"motions": root})
    assets = AgentAssetService(registry)
    bundle = assets.register(
        AssetRegistrationRequest(
            root_id="motions",
            relative_path="gvhmr_demo/hmr4d_results.pt",
            kind=AssetKind.MOTION_BUNDLE,
        )
    )
    inspection = assets.inspect(
        AssetInspectionRequest(asset_id=bundle.asset_id, verify_hashes=True, parse_content=True)
    )
    assert inspection.status is InspectionStatus.VALID
    assert inspection.dataset == "gvhmr"
    assert inspection.reference_model == "gvhmr"
    assert inspection.frame_count == 10
    assert inspection.frame_rate_hz == 30.0
    assert inspection.joint_count == 22
    assert inspection.metadata["content_parsed"] is True
    assert inspection.metadata["checkpoint_weights_only"] is True

    # Unsafe checkpoint containing a non-weights_only callable must not execute.
    marker = tmp_path / "pt_pwned.txt"
    unsafe_pt = gvhmr_dir / "unsafe.pt"
    torch.save({"payload": _SystemExploit(str(marker))}, unsafe_pt)
    unsafe_bundle = assets.register(
        AssetRegistrationRequest(
            root_id="motions",
            relative_path="gvhmr_demo/unsafe.pt",
            kind=AssetKind.MOTION_BUNDLE,
        )
    )
    unsafe_insp = assets.inspect(
        AssetInspectionRequest(
            asset_id=unsafe_bundle.asset_id, verify_hashes=True, parse_content=True
        )
    )
    assert not marker.exists()
    assert unsafe_insp.status is InspectionStatus.VALID_WITH_WARNINGS
    assert unsafe_insp.metadata["content_parsed"] is False
    assert unsafe_insp.metadata["content_validation_code"] == "CONTENT_REQUIRES_ISOLATED_VALIDATION"


def test_unsafe_pickle_preflight_returns_actionable_next_action(tmp_path: Path) -> None:
    root = tmp_path / "motions"
    clip_dir = root / "OMOMO" / "sub10_largebox_000"
    clip_dir.mkdir(parents=True)
    marker = tmp_path / "preflight_pwned.txt"
    (clip_dir / "sub10_largebox_000.pkl").write_bytes(pickle.dumps(_SystemExploit(str(marker))))
    (clip_dir / "largebox_cleaned_simplified.obj").write_text(
        "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n",
        encoding="utf-8",
    )

    registry = AssetRegistry(tmp_path / "state", {"motions": root})
    assets = AgentAssetService(registry)
    bundle = assets.register(
        AssetRegistrationRequest(
            root_id="motions",
            relative_path="OMOMO/sub10_largebox_000/sub10_largebox_000.pkl",
            kind=AssetKind.MOTION_BUNDLE,
            category=AssetCategory.OBJECT_INTERACTION,
        )
    )
    caps = CapabilitiesService(robot_provider=lambda: ())
    preflight = PreflightService(
        assets,
        PlanStore(tmp_path / "plans"),
        capabilities_provider=caps.get_capabilities,
        robot_provider=lambda: (),
    )
    response = preflight.preflight_retarget(
        RetargetPreflightRequest(
            motion_asset_id=bundle.asset_id,
            robot_id="g1_29dof",
            backend="frax",
        )
    )
    assert not marker.exists()
    assert response.status is PreflightStatus.REJECTED
    assert response.error is not None
    assert response.error.code == "CONTENT_REQUIRES_ISOLATED_VALIDATION"
    assert response.error.next_action is not None
    assert response.error.next_action.action == "convert_motion_asset"


def test_valid_omomo_and_parc_pickles_preflight_ready_with_frax(tmp_path: Path) -> None:
    import hashlib

    motion_root = tmp_path / "motions"
    omomo_dir = motion_root / "OMOMO" / "sub10_largebox_000"
    omomo_dir.mkdir(parents=True)
    (omomo_dir / "sub10_largebox_000.pkl").write_bytes(
        pickle.dumps(
            {
                "motion": np.zeros((6, 276), dtype=np.float32),
                "obj_trans": np.zeros((6, 3), dtype=np.float32),
                "obj_rot_mat": np.broadcast_to(np.eye(3, dtype=np.float32), (6, 3, 3)).copy(),
            }
        )
    )
    (omomo_dir / "largebox_cleaned_simplified.obj").write_text(
        "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n",
        encoding="utf-8",
    )

    parc_dir = motion_root / "parc_ms" / "BOXES_0"
    parc_dir.mkdir(parents=True)
    (parc_dir / "BOXES_0.pkl").write_bytes(
        pickle.dumps(
            {
                "motion_data": pickle.dumps(
                    {
                        "root_pos": np.zeros((8, 3), dtype=np.float32),
                        "root_rot": np.tile([0.0, 0.0, 0.0, 1.0], (8, 1)).astype(np.float32),
                        "joint_rot": np.zeros((8, 14, 4), dtype=np.float32),
                        "fps": 30,
                    }
                ),
                "terrain_data": pickle.dumps({"hf": np.zeros((4, 4), dtype=np.float32)}),
            }
        )
    )
    (parc_dir / "BOXES_0_terrain.obj").write_text(
        "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n",
        encoding="utf-8",
    )

    robot_root = tmp_path / "robots"
    robot_dir = robot_root / "test_robot"
    (robot_dir / "urdf").mkdir(parents=True)
    (robot_dir / "urdf" / "robot.urdf").write_text(
        """<?xml version="1.0"?>
<robot name="test_robot">
  <link name="base"/>
  <link name="torso"/>
  <joint name="hip" type="revolute">
    <parent link="base"/><child link="torso"/>
    <axis xyz="0 0 1"/>
    <limit lower="-1.0" upper="1.0" effort="10" velocity="2"/>
  </joint>
</robot>""",
        encoding="utf-8",
    )
    (robot_dir / "robot.yaml").write_text(
        "name: test_robot\ndisplay_name: Test Robot\nurdf: urdf/robot.urdf\n"
        "dof_order: [hip]\nik_map:\n  hips: base\n",
        encoding="utf-8",
    )

    digests: dict[str, str] = {}
    for ref in ("smplx", "smpl"):
        cal = robot_dir / "urdf" / f"retarget_calibration_{ref}.yaml"
        cal.write_text(
            f"robot: test_robot\nreference: {ref}\ncalibrated_joint_q:\n  hip: 0.0\n",
            encoding="utf-8",
        )
        digests[ref] = hashlib.sha256(cal.read_bytes()).hexdigest()

    preset = preset_from_dir(robot_dir)
    registry = AssetRegistry(tmp_path / "state", {"motions": motion_root, "robots": robot_root})
    assets = AgentAssetService(registry)
    robot_bundle = assets.register(
        AssetRegistrationRequest(
            root_id="robots",
            relative_path="test_robot",
            kind=AssetKind.ROBOT_BUNDLE,
        )
    )
    caps = CapabilitiesService(robot_provider=lambda: [preset])
    preflight = PreflightService(
        assets,
        PlanStore(tmp_path / "plans"),
        capabilities_provider=caps.get_capabilities,
        robot_provider=lambda: [preset],
    )
    for ref, digest in digests.items():
        preflight._calibration_validations.put(
            calibration_validation_identity(
                robot_id="test_robot",
                robot_asset_id=robot_bundle.asset_id,
                reference=ref,
                calibration_digest=digest,
            ),
            CalibrationValidationReport(
                valid=True,
                score=0.95,
                changed_joint_count=1,
                mapped_slots=1,
                checks=[
                    {
                        "code": "CALIBRATION_POSE_ALIGNED",
                        "level": "pass",
                        "message": "Fixture geometry assessment.",
                    }
                ],
            ),
        )

    for rel, category in (
        ("OMOMO/sub10_largebox_000/sub10_largebox_000.pkl", AssetCategory.OBJECT_INTERACTION),
        ("parc_ms/BOXES_0/BOXES_0.pkl", AssetCategory.TERRAIN_SCENE),
    ):
        bundle = assets.register(
            AssetRegistrationRequest(
                root_id="motions",
                relative_path=rel,
                kind=AssetKind.MOTION_BUNDLE,
                category=category,
            )
        )
        resp = preflight.preflight_retarget(
            RetargetPreflightRequest(
                motion_asset_id=bundle.asset_id,
                robot_id="test_robot",
                robot_asset_id=robot_bundle.asset_id,
                backend="frax",
            )
        )
        assert resp.status is PreflightStatus.READY, f"{rel} failed preflight: {resp.error}"
        assert resp.plan is not None


def test_gvhmr_pt_preflight_ready_with_frax(tmp_path: Path) -> None:
    import hashlib

    torch = pytest.importorskip("torch")
    motion_root = tmp_path / "motions"
    gvhmr_dir = motion_root / "gvhmr_clip"
    gvhmr_dir.mkdir(parents=True)
    torch.save(
        {
            "smpl_params_global": {
                "body_pose": torch.zeros((10, 63), dtype=torch.float32),
                "global_orient": torch.zeros((10, 3), dtype=torch.float32),
                "transl": torch.zeros((10, 3), dtype=torch.float32),
                "betas": torch.zeros((10, 10), dtype=torch.float32),
            }
        },
        gvhmr_dir / "hmr4d_results.pt",
    )

    robot_root = tmp_path / "robots"
    robot_dir = robot_root / "test_robot"
    (robot_dir / "urdf").mkdir(parents=True)
    (robot_dir / "urdf" / "robot.urdf").write_text(
        """<?xml version="1.0"?>
<robot name="test_robot">
  <link name="base"/>
  <link name="torso"/>
  <joint name="hip" type="revolute">
    <parent link="base"/><child link="torso"/>
    <axis xyz="0 0 1"/>
    <limit lower="-1.0" upper="1.0" effort="10" velocity="2"/>
  </joint>
</robot>""",
        encoding="utf-8",
    )
    (robot_dir / "robot.yaml").write_text(
        "name: test_robot\ndisplay_name: Test Robot\nurdf: urdf/robot.urdf\n"
        "dof_order: [hip]\nik_map:\n  hips: base\n",
        encoding="utf-8",
    )
    cal = robot_dir / "urdf" / "retarget_calibration_gvhmr.yaml"
    cal.write_text(
        "robot: test_robot\nreference: gvhmr\ncalibrated_joint_q:\n  hip: 0.0\n",
        encoding="utf-8",
    )
    digest = hashlib.sha256(cal.read_bytes()).hexdigest()

    preset = preset_from_dir(robot_dir)
    registry = AssetRegistry(tmp_path / "state", {"motions": motion_root, "robots": robot_root})
    assets = AgentAssetService(registry)
    robot_bundle = assets.register(
        AssetRegistrationRequest(
            root_id="robots",
            relative_path="test_robot",
            kind=AssetKind.ROBOT_BUNDLE,
        )
    )
    motion_bundle = assets.register(
        AssetRegistrationRequest(
            root_id="motions",
            relative_path="gvhmr_clip/hmr4d_results.pt",
            kind=AssetKind.MOTION_BUNDLE,
        )
    )
    caps = CapabilitiesService(robot_provider=lambda: [preset])
    preflight = PreflightService(
        assets,
        PlanStore(tmp_path / "plans"),
        capabilities_provider=caps.get_capabilities,
        robot_provider=lambda: [preset],
    )
    preflight._calibration_validations.put(
        calibration_validation_identity(
            robot_id="test_robot",
            robot_asset_id=robot_bundle.asset_id,
            reference="gvhmr",
            calibration_digest=digest,
        ),
        CalibrationValidationReport(
            valid=True,
            score=0.95,
            changed_joint_count=1,
            mapped_slots=1,
            checks=[
                {
                    "code": "CALIBRATION_POSE_ALIGNED",
                    "level": "pass",
                    "message": "Fixture geometry assessment.",
                }
            ],
        ),
    )
    resp = preflight.preflight_retarget(
        RetargetPreflightRequest(
            motion_asset_id=motion_bundle.asset_id,
            robot_id="test_robot",
            robot_asset_id=robot_bundle.asset_id,
            backend="frax",
        )
    )
    assert resp.status is PreflightStatus.READY, f"GVHMR .pt failed preflight: {resp.error}"
    assert resp.plan is not None


def test_parc_terrain_loader_blocks_malicious_pickle(tmp_path: Path) -> None:
    from hhtools.io.parc_export import load_parc_pkl_terrain

    marker = tmp_path / "terrain_pwned.txt"
    evil = tmp_path / "evil.pkl"
    evil.write_bytes(pickle.dumps(_SystemExploit(str(marker))))
    assert load_parc_pkl_terrain(evil) is None
    assert not marker.exists()
