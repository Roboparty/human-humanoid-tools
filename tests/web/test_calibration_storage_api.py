from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from fastapi.testclient import TestClient

from hhtools.retarget import calibration as calibration_api
from hhtools.retarget.calibration import calibration as calibration_impl
from hhtools.robot import registry, retarget_profile
from hhtools.web import server


def test_calibration_save_uses_user_overlay_for_packaged_robot(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """The Web endpoint must never require write access to packaged assets."""

    bundled = tmp_path / "opt" / "Human-Humanoid Tools" / "robots" / "g1_29dof"
    bundled.mkdir(parents=True)
    urdf = bundled / "g1.urdf"
    urdf.write_text('<robot name="g1"/>', encoding="utf-8")
    user_robot_root = tmp_path / "user-config" / "robots"
    preset = SimpleNamespace(
        name="g1_29dof",
        root_dir=bundled,
        urdf_path=urdf,
    )

    monkeypatch.setenv("HHTOOLS_ROBOT_DIR", str(user_robot_root))
    monkeypatch.setattr(registry, "get", lambda name: preset)
    monkeypatch.setattr(
        calibration_api,
        "derive_calibration_params",
        lambda *_args, **_kwargs: None,
    )
    monkeypatch.setattr(retarget_profile, "bundled_scaler_path", lambda *_args: None)
    # chmod is not a reliable read-only simulation on Windows or when tests run
    # as root.  Force the same branch an installed /opt directory takes.
    monkeypatch.setattr(calibration_impl, "_path_appears_writable", lambda _path: False)

    app = server.create_app(
        source_root=tmp_path / "motions",
        save_dir=tmp_path / "save",
        cache_dir=tmp_path / "cache",
    )
    app.state.session_state.robots[preset.name] = object()

    response = TestClient(app).post(
        "/api/calibration/save",
        json={
            "robot": preset.name,
            "reference": "lafan_bvh",
            "joint_q": {"left_knee_joint": 0.25},
        },
    )

    assert response.status_code == 200, response.text
    expected = (
        user_robot_root
        / preset.name
        / "retarget_calibration_lafan_bvh.yaml"
    ).resolve()
    assert Path(response.json()["path"]).resolve() == expected
    assert expected.is_file()
    assert not (bundled / expected.name).exists()
    saved = calibration_api.load_calibration(expected)
    assert saved.robot == preset.name
    assert saved.reference == "lafan_bvh"
    assert saved.calibrated_joint_q == {"left_knee_joint": 0.25}

    status = TestClient(app).get(
        "/api/calibration/status",
        params={"robot": preset.name, "reference": "lafan_bvh"},
    )
    assert status.status_code == 200, status.text
    assert status.json() == {
        "calibrated": True,
        "bundled": False,
        "path": str(expected),
        "joint_q": {"left_knee_joint": 0.25},
    }


def test_web_calibration_enforces_geometric_alignment_and_allows_explicit_override(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """Web calibration session, preview, status, and save share MCP geometric checks."""
    from hhtools.robot.loader import load_robot
    from hhtools.robot.scaffold import scaffold_yaml_file

    robot_dir = tmp_path / "robots" / "hanging_arms"
    robot_dir.mkdir(parents=True)
    urdf = robot_dir / "hanging_arms.urdf"
    urdf.write_text(
        """<robot name="hanging_arms">
  <link name="pelvis"/>
  <link name="torso_link"/>
  <joint name="waist_j" type="fixed">
    <parent link="pelvis"/><child link="torso_link"/><origin xyz="0 0 0.25"/>
  </joint>
  <link name="left_shoulder_roll_link"/>
  <joint name="left_shoulder_roll_joint" type="revolute">
    <parent link="torso_link"/><child link="left_shoulder_roll_link"/>
    <origin xyz="0 0.2 0.2"/><axis xyz="1 0 0"/>
    <limit lower="-0.5" upper="2.0" effort="10" velocity="2"/>
  </joint>
  <link name="left_elbow_link"/>
  <joint name="left_elbow_joint" type="revolute">
    <parent link="left_shoulder_roll_link"/><child link="left_elbow_link"/>
    <origin xyz="0 0 -0.28"/><axis xyz="0 1 0"/>
    <limit lower="-2.0" upper="2.0" effort="10" velocity="2"/>
  </joint>
  <link name="left_wrist_link"/>
  <joint name="left_wrist_joint" type="fixed">
    <parent link="left_elbow_link"/><child link="left_wrist_link"/><origin xyz="0 0 -0.25"/>
  </joint>
  <link name="right_shoulder_roll_link"/>
  <joint name="right_shoulder_roll_joint" type="revolute">
    <parent link="torso_link"/><child link="right_shoulder_roll_link"/>
    <origin xyz="0 -0.2 0.2"/><axis xyz="1 0 0"/>
    <limit lower="-2.0" upper="0.5" effort="10" velocity="2"/>
  </joint>
  <link name="right_elbow_link"/>
  <joint name="right_elbow_joint" type="revolute">
    <parent link="right_shoulder_roll_link"/><child link="right_elbow_link"/>
    <origin xyz="0 0 -0.28"/><axis xyz="0 1 0"/>
    <limit lower="-2.0" upper="2.0" effort="10" velocity="2"/>
  </joint>
  <link name="right_wrist_link"/>
  <joint name="right_wrist_joint" type="fixed">
    <parent link="right_elbow_link"/><child link="right_wrist_link"/><origin xyz="0 0 -0.25"/>
  </joint>
  <link name="left_hip_link"/>
  <joint name="left_hip_joint" type="revolute">
    <parent link="pelvis"/><child link="left_hip_link"/>
    <origin xyz="0 0.1 -0.05"/><axis xyz="0 1 0"/>
    <limit lower="-1.5" upper="1.5" effort="10" velocity="2"/>
  </joint>
  <link name="left_knee_link"/>
  <joint name="left_knee_joint" type="revolute">
    <parent link="left_hip_link"/><child link="left_knee_link"/>
    <origin xyz="0 0 -0.35"/><axis xyz="0 1 0"/>
    <limit lower="-0.2" upper="2.0" effort="10" velocity="2"/>
  </joint>
  <link name="left_ankle_link"/>
  <joint name="left_ankle_joint" type="fixed">
    <parent link="left_knee_link"/><child link="left_ankle_link"/><origin xyz="0 0 -0.35"/>
  </joint>
  <link name="right_hip_link"/>
  <joint name="right_hip_joint" type="revolute">
    <parent link="pelvis"/><child link="right_hip_link"/>
    <origin xyz="0 -0.1 -0.05"/><axis xyz="0 1 0"/>
    <limit lower="-1.5" upper="1.5" effort="10" velocity="2"/>
  </joint>
  <link name="right_knee_link"/>
  <joint name="right_knee_joint" type="revolute">
    <parent link="right_hip_link"/><child link="right_knee_link"/>
    <origin xyz="0 0 -0.35"/><axis xyz="0 1 0"/>
    <limit lower="-0.2" upper="2.0" effort="10" velocity="2"/>
  </joint>
  <link name="right_ankle_link"/>
  <joint name="right_ankle_joint" type="fixed">
    <parent link="right_knee_link"/><child link="right_ankle_link"/><origin xyz="0 0 -0.35"/>
  </joint>
</robot>""",
        encoding="utf-8",
    )
    scaffold = scaffold_yaml_file(urdf, root_dir=robot_dir, overwrite=True)
    preset = scaffold.preset
    model = load_robot(preset, compile_mjcf=False)
    zero_q = {j.name: 0.0 for j in model.actuated_joints}

    monkeypatch.setenv("HHTOOLS_ROBOT_DIR", str(tmp_path / "robots"))
    monkeypatch.setattr(registry, "get", lambda _name: preset)

    app = server.create_app(
        source_root=tmp_path / "motions",
        save_dir=tmp_path / "save",
        cache_dir=tmp_path / "cache",
    )
    app.state.session_state.robots[preset.name] = model
    client = TestClient(app)

    # 1. Opening a session surfaces initial alignment failure on hanging arms.
    sess = client.post(
        "/api/calibration/session",
        json={"robot": preset.name, "reference": "smpl"},
    )
    assert sess.status_code == 200, sess.text
    assert sess.json()["validation"]["valid"] is False
    assert sess.json()["validation"]["alignment_errors"]

    # 2. Live FK preview returns geometric validation when reference is passed.
    preview = client.post(
        "/api/robot/fk_preview",
        json={"robot": preset.name, "joint_q": zero_q, "reference": "smpl"},
    )
    assert preview.status_code == 200, preview.text
    assert preview.json()["validation"]["valid"] is False

    # 3. Saving unaligned pose without allow_invalid is rejected with 422.
    rejected = client.post(
        "/api/calibration/save",
        json={"robot": preset.name, "reference": "smpl", "joint_q": zero_q},
    )
    assert rejected.status_code == 422, rejected.text
    detail = rejected.json()["detail"]
    assert detail["code"] == "CALIBRATION_VALIDATION_FAILED"
    assert detail["validation"]["valid"] is False
    assert not (robot_dir / "retarget_calibration_smpl.yaml").exists()

    # 4. Explicit allow_invalid=True persists and status reports validation.valid=False.
    forced = client.post(
        "/api/calibration/save",
        json={
            "robot": preset.name,
            "reference": "smpl",
            "joint_q": zero_q,
            "allow_invalid": True,
        },
    )
    assert forced.status_code == 200, forced.text
    assert forced.json()["validation"]["valid"] is False
    bad_status = client.get(
        "/api/calibration/status",
        params={"robot": preset.name, "reference": "smpl"},
    )
    assert bad_status.status_code == 200
    assert bad_status.json()["calibrated"] is True
    assert bad_status.json()["validation"]["valid"] is False

    # 5. Proposed pose saves cleanly without allow_invalid and status reports valid=True.
    proposal = client.post(
        "/api/calibration/propose",
        json={"robot": preset.name, "reference": "smpl", "joint_q": zero_q},
    )
    assert proposal.status_code == 200, proposal.text
    assert proposal.json()["validation"]["valid"] is True

    saved = client.post(
        "/api/calibration/save",
        json={
            "robot": preset.name,
            "reference": "smpl",
            "joint_q": proposal.json()["joint_q"],
        },
    )
    assert saved.status_code == 200, saved.text
    assert saved.json()["validation"]["valid"] is True

    good_status = client.get(
        "/api/calibration/status",
        params={"robot": preset.name, "reference": "smpl"},
    )
    assert good_status.status_code == 200
    assert good_status.json()["validation"]["valid"] is True


def test_writable_signed_app_bundle_stays_untouched_by_calibration_and_dataset_lookup(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """Writable copies of a macOS .app must stay byte-identical on save/lookup."""
    resources = tmp_path / "Human-Humanoid Tools.app" / "Contents" / "Resources"
    bundled_robots = resources / "builtin" / "robots"
    bundled_robot = bundled_robots / "rp1"
    bundled_robot.mkdir(parents=True)
    urdf = bundled_robot / "rp1.urdf"
    urdf.write_text('<robot name="rp1"/>', encoding="utf-8")
    bundled_motions = resources / "builtin" / "motions"
    bundled_motions.mkdir(parents=True)
    (bundled_motions / "demo.bvh").write_text("HIERARCHY\n", encoding="utf-8")
    user_robot_root = tmp_path / "user-config" / "robots"
    preset = SimpleNamespace(
        name="rp1",
        root_dir=bundled_robot,
        urdf_path=urdf,
    )

    monkeypatch.setenv("HHTOOLS_ROBOT_DIR", str(user_robot_root))
    monkeypatch.setenv("HHTOOLS_BUNDLED_ROBOT_PATH", str(bundled_robots))
    monkeypatch.setenv("HHTOOLS_BUNDLED_MOTION_PATH", str(bundled_motions))
    monkeypatch.setattr(registry, "get", lambda _name: preset)
    monkeypatch.setattr(
        calibration_api,
        "derive_calibration_params",
        lambda *_args, **_kwargs: None,
    )
    monkeypatch.setattr(retarget_profile, "bundled_scaler_path", lambda *_args: None)

    app = server.create_app(
        source_root=bundled_motions,
        save_dir=tmp_path / "save",
        cache_dir=tmp_path / "cache",
    )
    fake_model = SimpleNamespace(preset=preset)
    app.state.session_state.robots[preset.name] = fake_model
    client = TestClient(app)

    before = sorted(p.relative_to(resources).as_posix() for p in resources.rglob("*"))

    h2r_res = client.post(
        "/api/calibration/save",
        json={
            "robot": preset.name,
            "reference": "lafan_bvh",
            "joint_q": {"left_knee_joint": 0.25},
        },
    )
    assert h2r_res.status_code == 200, h2r_res.text
    assert Path(h2r_res.json()["path"]).resolve().is_relative_to(user_robot_root.resolve())

    r2r_res = client.post(
        "/api/r2r/calibration/save",
        json={
            "target": preset.name,
            "source": "g1_29dof",
            "joint_q": {"left_knee_joint": 0.15},
        },
    )
    assert r2r_res.status_code == 200, r2r_res.text
    assert Path(r2r_res.json()["path"]).resolve().is_relative_to(user_robot_root.resolve())

    ds_res = client.get("/api/dataset/result")
    assert ds_res.status_code == 200, ds_res.text
    assert ds_res.json()["available"] is False

    after = sorted(p.relative_to(resources).as_posix() for p in resources.rglob("*"))
    assert after == before
