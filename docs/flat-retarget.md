# Flat FRAX retargeting through P2

A motion without terrain or interaction objects uses the flat pipeline. Its
default FRAX profile is EMR with single-level sole support and P2 shank
alignment. The rule applies to human and robot sources, single clips and
batches. Each clip in a mixed batch keeps its own route. Scene clips retain
the scene solver's profile selection. Newton and interaction-mesh are unchanged.

Use `FraxScenePipeline` for terrain and object constraints in Python. If a
scene clip reaches the low-level `FraxPipeline` directly, its flat support
rows stay inactive, including in mixed batches. It skips P2, flat window
repair and floor snapping. This guard does not solve the scene geometry.

## What changed

1. **Support.** Starting from the EMR alignment fixes, the PriMoRetarget-inspired
   contact model classifies each foot using source ankle and toe motion.
   During a heel strike, for example, the solver can support the heel without
   pulling the raised toe down. During swing it releases the support constraint.
   The solver uses mapped sole geometry and limits sliding of the same physical
   point on the foot. See `build_foot_contact_plan` in `stance.py` and
   `SupportContactConstraint` in `support.py`.
2. **Lift-off and repair (R0).** The single-level solve follows horizontal ankle
   motion for the first 100 ms after lift-off (weight 4). Local repair checks
   weak support as well as firm stance, penalizes horizontal ankle jerk across
   lift-off using four frames (weight 12), and retries a single-window QP only
   when needed. Speed fade stays at zero. These are the B, C12, E4 and F changes
   in `pipeline.py`, `solvers.py` and `window_repair.py`.
3. **Shank alignment (P2).** The robot axis runs from the knee to the first
   movable ankle joint. For each leg, `align_shank_targets` in `flat_shank.py`
   estimates the source direction in the calibrated knee frame using actual
   motion frames. It corrects half the angular mismatch **once per clip**
   before rotation smoothing. A 20° mismatch therefore rotates the target by
   10° throughout that clip. It leaves the pelvis and ankle position targets
   and the contact labels alone. The final pose can still change at other
   joints because the solver fits all objectives together.

No dataset name, file extension, robot name or frame ID selects the correction.
A leg with missing or ambiguous mappings, an unstable axis, nearly opposite
axes or no rotation target keeps its original targets. Position-only clips and
clips shorter than three frames skip the correction. Implicit support falls
back to `off` if the robot lacks usable sole geometry. A request that explicitly
requires unsupported contact fails with a diagnostic.

## Reproduction and controls

The effective defaults are defined in `PROFILE_EXPANSIONS` and
`FLAT_SUPPORT_DEFAULTS` in [policies.py](../hhtools/retarget/frax_backend/policies.py).
Explicit call options take priority over `robot.yaml`, which takes priority
over these defaults. The Python profile factory is `FraxConfig.from_profile()`.
The low-level `FraxConfig()` constructor retains legacy defaults.

To reproduce **R0** on a robot using the new defaults, disable just P2 in
`robot.yaml`.

```yaml
retarget:
  frax:
    flat_shank_axis_blend: 0.0
```

- Restore P2 by removing that key or setting it to `0.5`.
- Disable just the repair pass with `--no-window-repair` or `window_repair: false`.
  Omitting the option inherits the resolved preset.
- Select the prior legacy profile with `--frax-profile legacy --no-window-repair`
  on a standard preset. To disable sole support under EMR, set
  `contact_mode: "off"`. The optional `hierarchical` solver has separate defaults.
- Inspect `motion.meta["frax"]` on the returned motion. Check `profile`,
  `contact_mode`, `window_repair` and `flat_shank_axis_deg`. An empty angle
  map means no leg was rotated.

## Historical paired comparison

The frozen experiment used 40 LAFAN1 BVHs at 30 Hz, 264,705 frames per robot
and configuration. R0 and P2 used the same source clips, calibration and
robot geometry. The experimental snapshot was based on `dc29d71` with the
flat patch `2bf97e7509e5`. Only the shank blend changed from R0 to P2.

| Metric | G1 R0 | G1 P2 | RP1 R0 | RP1 P2 |
|---|---:|---:|---:|---:|
| Mean shank direction error (°) | 11.16 | 9.14 | 16.47 | 12.35 |
| Clear source lift with sole still grounded (foot-frames) | 118 | 29 | 563 | 53 |
| Same-point slip on a fixed near-ground mask (cm/s) | 4.083 | 3.866 | 4.223 | 3.828 |
| Severe whole-body jerk windows | 4,329 | 4,191 | 2,512 | 2,391 |
| Floating during all source support (%) | 0.590 | 0.619 | 1.197 | 1.289 |
| Floating during stable support (foot-frames) | 160 | 151 | 223 | 223 |
| Any body part below ground by over 2 mm (frames) | 587 | 589 | 1,632 | 1,770 |
| Self-penetration over 10 mm (frames) | 359 | 356 | 91 | 89 |

A clear lift requires both ankle and toe more than 100 mm above their
individual low positions for three frames. The center frame counts as
grounded at up to 10 mm sole clearance. Floating means over 30 mm clearance
during source support. Stable support uses the center of five consecutive
support frames. Severe jerk uses non-finger link third differences above
2,700 m/s³ or 540,000°/s³.

**Trade-offs.** Both robots had fewer severe self-penetration frames overall,
but 10 G1 frames and 2 RP1 frames newly crossed 10 mm. Both missed the
experiment's zero-new-frame criterion. More low-amplitude swings crossed
30 mm and one G1 swing lost that crossing. RP1's main timing run increased
by 2.06% against a 2% budget, with mixed repeat measurements. These clips
were used for diagnosis. The figures do not establish held-out performance,
physical trackability or training gains. The broader source-format coverage
in this branch still needs independent quality evaluation.
