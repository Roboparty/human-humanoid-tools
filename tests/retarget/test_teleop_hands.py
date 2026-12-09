# SPDX-FileCopyrightText: Copyright (c) 2026 hhtools contributors
# SPDX-License-Identifier: Apache-2.0
"""Unit and user-scenario tests for causal streaming dexterous hand retargeting."""

from __future__ import annotations

import math
import subprocess
import sys

import numpy as np
import pytest

from hhtools.retarget.frax_backend import missing_frax_dependencies
from hhtools.retarget.teleop.hands import (
    HandTeleopConfig,
    StreamingHandRetargeter,
    align_human_keypoints_to_robot_palm,
)


def _frax_available() -> bool:
    return not missing_frax_dependencies()


def test_teleop_hands_zero_heavy_top_level_imports() -> None:
    """Importing teleop.hands must keep jax/frax/mujoco/torch/trimesh unloaded."""
    code = (
        "import sys, hhtools.retarget.teleop.hands; "
        "heavy = [m for m in ('jax','frax','mujoco','torch','coacd','trimesh','elastiqp') "
        "if m in sys.modules]; assert not heavy, heavy"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stderr


def test_align_human_keypoints_invariant_to_world_rigid_transform() -> None:
    """World rotation + translation + uniform scaling of human hand yields identical palm kps."""
    rng = np.random.default_rng(11)
    rest = np.zeros((21, 3), dtype=np.float64)
    rest[9] = [0.09, 0.0, 0.0]
    rest[5] = [0.08, 0.03, 0.0]
    rest[17] = [0.08, -0.03, 0.0]
    for k in range(1, 21):
        if np.allclose(rest[k], 0.0):
            rest[k] = [0.03 * (k % 4 + 1), 0.01 * (k // 4 - 2), 0.005 * (k % 3)]

    # Apply random SE(3) + 1.35x scale to human hand in world frame.
    u, _, vt = np.linalg.svd(rng.normal(size=(3, 3)))
    R = u @ vt
    if np.linalg.det(R) < 0:
        R[:, -1] *= -1
    t = np.array([1.2, -0.5, 1.4])
    h_world = (rest * 1.35) @ R.T + t[None, :]

    aligned, scale = align_human_keypoints_to_robot_palm(h_world, rest)
    assert scale == pytest.approx(1.0 / 1.35, rel=1e-4)
    assert np.allclose(aligned, rest, atol=1e-6)


@pytest.mark.skipif(not _frax_available(), reason="JAX/FRAX not installed")
def test_streaming_coupled_hands_curl_mimic_causality_and_splice(tmp_path) -> None:
    """User scenario: bilateral coupled dexterous hands track open->curl->open at 30..120 Hz."""
    from tests.retarget.dexterous_fixtures import write_humanoid_with_hands_urdf

    robot = write_humanoid_with_hands_urdf(tmp_path, name="teleop_hands_bot", coupled=True)
    retargeter = StreamingHandRetargeter(
        robot,
        HandTeleopConfig(mode="auto", nominal_fps=60.0),
    )
    assert set(retargeter.available_sides) == {"left", "right"}
    assert len(retargeter.locked_joint_names) > 0

    warm = retargeter.warmup(warmup_steps=2)
    assert set(warm["sides"]) == {"left", "right"}
    compiles0 = retargeter.compile_count
    assert compiles0 == 2

    # Build a synthetic curl target in robot palm frame by driving actual coupled FK to 0.7 rad!
    import jax.numpy as jnp

    side_r = retargeter._sides["right"]
    spec_r = side_r.dhm.spec
    n_act = spec_r.n_actuated
    q_curl = np.clip(np.full(n_act, 0.7, dtype=np.float64), spec_r.joint_lower, spec_r.joint_upper)
    x_curl = jnp.concatenate([jnp.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]), jnp.asarray(q_curl)])
    P_curl = np.asarray(side_r.dhm.coupled.link_poses(x_curl), dtype=np.float64)
    T_curl = P_curl[side_r.dhm.kp_link_index]
    kp_curl_r = np.einsum("kij,kj->ki", T_curl[:, :3, :3], side_r.dhm.kp_offsets_local) + T_curl[:, :3, 3]
    kp_open_r = side_r.rest_kp.copy()

    dts = [1.0 / 30.0, 1.0 / 60.0, 1.0 / 90.0, 1.0 / 120.0]
    retargeter.reset()
    q_hist = []
    for i in range(40):
        alpha = min(1.0, i / 15.0) if i < 25 else max(0.0, 1.0 - (i - 25) / 12.0)
        kp_t = (1.0 - alpha) * kp_open_r + alpha * kp_curl_r
        dt = dts[i % len(dts)]
        outs = retargeter.step({"right": kp_t, "left": retargeter._sides["left"].rest_kp}, dt, in_palm_frame=True)
        hr = outs["right"]
        assert np.all(np.isfinite(hr.q_actuated))
        assert np.all(np.isfinite(hr.q_moving))
        assert hr.nonfinite_fallback is False
        # Strict joint limits.
        assert np.all(hr.q_actuated >= spec_r.joint_lower - 1e-6)
        assert np.all(hr.q_actuated <= spec_r.joint_upper + 1e-6)
        # Strict <mimic> coupling invariant verified against CoupledFrax.expand!
        x_chk = jnp.concatenate([jnp.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]), jnp.asarray(hr.q_actuated)])
        q_mov_expected = np.asarray(side_r.dhm.coupled.expand(x_chk)[7:], dtype=np.float64)
        assert np.allclose(hr.q_moving, q_mov_expected, atol=1e-10)
        q_hist.append(hr.q_actuated.copy())

    # Zero recompilations across variable dt!
    assert retargeter.compile_count == compiles0
    # Hand actually curled toward q_curl around frame 20 and opened back by frame 39!
    assert float(np.mean(np.abs(q_hist[22] - q_curl))) < 0.20
    assert float(np.mean(np.abs(q_hist[39]))) < float(np.mean(np.abs(q_hist[22])))

    # NaN frame holds previous valid pose cleanly.
    bad_kp = kp_open_r.copy()
    bad_kp[4, 0] = np.nan
    out_bad = retargeter.step({"right": bad_kp}, 1.0 / 60.0, in_palm_frame=True)["right"]
    assert out_bad.nonfinite_fallback is True
    assert np.allclose(out_bad.q_actuated, q_hist[-1], atol=1e-10)

    # Splicing into full robot joint_q writes moving hand joints cleanly without touching body joints.
    dof_names = tuple(robot.dof_names())
    body_q = np.zeros((7 + len(dof_names),), dtype=np.float32)
    body_q[2] = 1.0  # root z
    body_q[6] = 1.0  # quat w
    spliced = StreamingHandRetargeter.splice_into_joint_q(body_q, dof_names, {"right": out_bad})
    assert spliced[2] == pytest.approx(1.0)
    assert spliced[6] == pytest.approx(1.0)

    # Strict causality: mutating future frames >= 5 does not alter outputs 0..4 bit-for-bit.
    retargeter.reset()
    a_seq = [
        retargeter.step({"right": kp_curl_r}, 1.0 / 60.0, in_palm_frame=True)["right"].q_actuated.copy()
        for _ in range(10)
    ]
    retargeter.reset()
    b_seq = [
        retargeter.step(
            {"right": kp_open_r if i >= 5 else kp_curl_r}, 1.0 / 60.0, in_palm_frame=True
        )["right"].q_actuated.copy()
        for i in range(10)
    ]
    for i in range(5):
        assert np.array_equal(a_seq[i], b_seq[i])


def test_streaming_hands_graceful_degradation_on_handless_robot(tmp_path) -> None:
    """Handless robots (like toy humanoid or rp1) degrade cleanly with zero overhead."""
    from tests.retarget.frax_toy_robot import write_toy_robot

    robot = write_toy_robot(tmp_path)
    ret = StreamingHandRetargeter(robot, HandTeleopConfig(mode="auto"))
    assert ret.available_sides == ()
    assert ret.locked_joint_names == ()
    w = ret.warmup()
    assert w["sides"] == []
    assert ret.step({"right": np.zeros((21, 3))}, 1.0 / 60.0) == {}
