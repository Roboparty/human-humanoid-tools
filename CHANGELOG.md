# Changelog

All notable changes to this project will be documented in this file. The format is based on
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- EMR v0.2.0 Phase 6A quality & anti-jitter upgrades: post-IK bounded `lax.while_loop` capsule
  self-collision correction (`self_collision_correction_steps`), opt-in push-off speed gating
  (`contact_speed_fade_mps` / `contact_speed_thresh_mps`), hip gimbal-lock avoidance margin in
  teleop (`hip_gimbal_margin_deg`), and opt-in HOI/dexterous smoothing and self-collision options.
- EMR v0.2.0 Phase 6C (`--window-repair`, H2 teleop fix, offline prep acceleration & WebUI/GUI
  SOTA EMR defaults): 21-frame local B-spline SQP pop repair (`frax_backend/window_repair.py`)
  with physical-unit fps-normalized pop detection (`m/s^3`, `deg/s^3` across 30/60/120 Hz), strict
  non-degradation guard, shared `_SOLVER_CACHE`, CLI `--window-repair`, and H2R/R2R/Batch Web API
  wiring; `TeleopLocomotionConfig.qp_max_iter` default `40 -> 60` with 2x cold-start Ruiz retry
  budget fixing Unitree H2 `full` non-convergence latch-up (`8.17% -> 0.00%` on 10x600f LAFAN1);
  vectorized `arms.py`, `quaternion.ensure_continuous`, and content-byte LRU `load_calibration`
  cutting 65,569-frame offline non-solve overhead ~3x; WebUI and Electron Desktop GUI default to
  the SOTA EMR route (`FRAX` + `frax_profile="emr"` + `window_repair=true` + refined object poses).
- EMR v0.2.0 Phase 6B full-pipeline speedups: shared-FK QP assembly (`AccelSmoothSolver.evaluate_qp`),
  `fast_qp` (`ruiz=False, target_kappa=0.0` with `ruiz=True` fallback) and single-compilation
  `packed_tape` (`TAPE_BLOCK <= 64`) enabled on the `emr` profile (`legacy` unchanged; scene/HOI
  paths remain on standard `DiffIKSolver`), pure-Python scalar fast paths and `fast_qp=True` default
  for streaming teleop (with `qp_ruiz_fallback` diagnostics in `TeleopStepResult` / `LatencySummary`),
  and broadphase-culled + vectorized `emr_eval.py`.
- Initial project scaffold: `pyproject.toml`, Apache-2.0 `LICENSE`, README (bilingual), contribution
  guidelines, GitHub Actions CI, and the `hhtools` Python package skeleton.
- Core data model: `Hierarchy`, `Skeleton`, `Motion`, `AnimationBuffer`, and a vectorised math
  layer (quaternion, rotation, transform, vector utilities) in `hhtools.core`.
- Unified internal NPZ schema at `hhtools.io.npz` together with a self-written Apache-2.0 BVH
  parser and exporter at `hhtools.io.bvh`.
- `hhtools convert` CLI entry point for headless BVH/GLB to NPZ batch conversion.
- Minimal Viser + FastAPI viewer (`hhtools ui`) that loads an NPZ and draws a playable skeleton.
