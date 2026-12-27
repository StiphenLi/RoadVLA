# Architecture and learning objectives

## Policy inputs and outputs

The surround profile consumes RGB pixels `[B,6,3,H,W]`, a navigation command, ego global XY/heading and current speed/acceleration/yaw rate. It also consumes calibrated camera geometry. Neither the future ego trajectory nor future obstacle annotations are input to the policy.

Camera order is fixed by the configuration and checkpoint: front, front-left, front-right, back, back-left, back-right. Each view is encoded with the **same SigLIP tower**, not six independent networks. View-specific identity embeddings and a learned projection of 22 calibration features are added to each view's patch tokens. The tokens are concatenated and fused with Qwen text tokens and ego-state tokens by learned Perceiver latent queries.

The 22 features are: camera translation in the reference ego frame divided by 10 metres (3), camera-to-reference rotation (9), intrinsic matrix with its first/second row divided by original image width/height (9), and capture-time offset in seconds (1). The camera transform includes ego motion between each capture timestamp and the reference CAM_FRONT timestamp. This is motion compensation of camera poses, not of moving objects.

This fusion is not a metric BEV reconstruction or a pretrained surround perception stack. Geometry is encoded as features; the model must learn how to use it. Additional temporal frames or an explicit occupancy/tracking module would be separate extensions.

The action decoder proposes signed XY increments, integrates them into positions and derives headings/speeds. It optionally estimates diagonal positional uncertainty and auxiliary acceleration/curvature. The default output has 12 points at 0.5 s, in the **fixed current ego frame**: +X forward, +Y left, counter-clockwise yaw. The base surround configuration freezes SigLIP and trains the last two Qwen blocks, fusion, camera modules and action head.

## Imitation and navigation

For observations x, command c and recorded trajectory y, training minimizes an objective on f(x,c) versus y. The command must correspond to the demonstration. One scene provides one recorded continuation; other examples teach other maneuvers. The model is not given three ground-truth continuations at every junction.

The default preprocessing derives the coarse command from the recorded maneuver. This is declared `source=trajectory_oracle, target_independent=false`. It supplies maneuver information, not the future waypoint coordinates. Evaluation under this condition is imitation **given the recorded maneuver**, not proof of autonomous route selection. Independent route instructions are also supported; see [data](DATASET.md).

## Existing trajectory terms

With uncertainty enabled, the main trajectory term is diagonal Gaussian NLL up to an additive constant:

```text
mean_valid [ 0.5 * (proposed_xy - target_xy)^2 * exp(-2*log_std) + log_std ]
```

Without uncertainty, Huber error is used. Additional weighted terms are final-point SmoothL1, second-difference matching, heading cosine error, speed SmoothL1, auxiliary control SmoothL1, log-standard-deviation regularization and optional cumulative traveled-distance SmoothL1. Invalid/padded targets are excluded. These terms retain imitation and progression rather than rewarding a planner solely for stopping.

## Collision supervision

Annotations provide tracked oriented obstacle boxes on times 0, 0.5, ..., 6 seconds. Each box is `(x,y,yaw,length,width)` in the same reference ego frame. nuScenes stores object size as width/length/height; preprocessing converts that order. All annotated instances encountered within the time window are retained, including those appearing in later frames. No nearest-N truncation is used.

Translation and size are linearly interpolated between sufficiently close annotations of the same instance; yaw follows its shortest angular path. No extrapolation is performed past track observations or scene boundaries. Agent validity and scene-observation coverage are separate masks.

For the planned ego rectangle and an obstacle rectangle, project their centers and half-extents onto both rectangles' longitudinal/lateral axes. For each of these four axes a:

```text
gap_a = abs((obstacle_center - ego_center) dot a)
        - projected_ego_half_extent - projected_obstacle_half_extent
g = max_a gap_a
```

This separating-axis gap is positive for separated rectangles, nonpositive for touching/overlapping rectangles. It is **not exact Euclidean clearance**.

The collision penalty at an observed instant is:

```text
max_over_valid_obstacles relu(margin - g)^2
```

Average across observed instants and then observed examples. Taking the worst obstacle avoids diluting the loss when more distant objects are present. The default margin is 0.5 m in this SAT-gap definition. The penalty is piecewise differentiable in the proposed positions and headings; symmetric/tied configurations can have zero subgradients, so this objective is combined with imitation.

Both ego and obstacle boxes are sampled five times per 0.5-second interval by default, including its endpoint. At interior samples both endpoint observations must be valid; a newly observed actor can still be checked at its first valid endpoint. This reduces missed between-waypoint collisions but is **not continuous-time collision detection**.

The configurable ego footprint defaults to length 4.084 m, width 1.85 m, with zero longitudinal center offset. These are modeling assumptions, not a guarantee that the footprint exactly matches every dataset vehicle. Adjust dimensions and `ego_center_offset_meters` to the reference point used in your experiment. Evaluation uses the same footprint but zero proximity margin for actual overlap.

## Complete objective and selection

```text
L = L_existing_trajectory_terms
    + collision_weight * L_collision
```

The main profile also enables a cumulative-distance term. The training objective has no drivable-area penalty. Static lane geometry is used during inference after the planner selects progress.

The default checkpoint selection minimizes:

```text
planning_score = validation_ADE + 20 * validation_collision_rate
```

Collision rate is a fraction in [0,1]; 20 is an explicit configurable scalarization coefficient with metre units. It is not a proven optimum. Inspect FDE, progress, command compliance, collision coverage and ground-truth collision rate before interpreting the selected checkpoint. Alternative weights must be chosen on validation, never on the internal test set.

## Motion correction at inference

The checkpoint contains a separate 18,136-parameter motion branch fitted on the same training split. A ten-dimensional input combines a five-way command encoding with speed, acceleration, yaw rate, speed times yaw rate and a low-speed indicator. Three hidden layers of 96, 96 and 64 units use SiLU activations. The output gives twelve XY displacement residuals relative to a constant-speed path.

For a non-stop command with reliable motion history, the reference position at each time is 35% of the calibrated six-camera trajectory plus 65% of the motion prior. Both paths are expressed in the same fixed ego frame. The code recomputes heading and speed from the combined displacements. First observations use the visual proposal with heading stabilization for non-stop commands. See [inference](INFERENCE.md) for the stop rule and the input contract.

The motion branch changes inference only. Future obstacles remain training and evaluation targets. See [evaluation](EVALUATION.md) for definitions and limits, and [training](TRAINING.md) for reproducibility.


## Recent motion and braking

The visual network uses the original keyframe state from the manifest. [Recent motion](../dataset/recent_motion.py) refines the state for speed adjustment, motion fusion and braking. The benchmark reads the two local metadata tables `sample_data.json` and `ego_pose.json`. It matches each current front camera keyframe by sample token and timestamp and follows only `prev` links. A missing predecessor, a nonpositive time step or a gap of 160 ms or more ends the history.

The planner estimates speed from planar distance over two camera intervals (about 0.17 s) and turn rate from the wrapped heading change over the same time. When six more intervals are available, it estimates acceleration by dividing the speed difference between the two windows by the time between their midpoints. Missing measurements fall back to the keyframe state. The first observation of a scene never uses this refinement.

An explicit stop with history uses speed `v` and deceleration `b = max(1, −a)` in SI units. For a waypoint at time `t`, set `u = min(t, v / b)` and set `x = v u − b u² / 2` with zero lateral displacement. The vehicle holds still below 0.15 m/s. With no history the forward coordinate is the running maximum of zero and the proposed visual X positions. Both rules prevent backward drift. This is an open-loop approximation that assumes a straight stop.

## Speed profile selection

[The planner](../models/progress.py) reuses the frozen SigLIP features of the current front camera. It averages the central 6 × 6 cells of the 14 × 14 patch grid before adding pose and camera embeddings. A small network combines those features with current and keyframe motion and the command to produce a preferred speed curve. The reference path already incorporates all six cameras.

For non-stop commands with reliable history, the planner generates five speed profiles. Each blends the reference speeds with the preferred curve using a weight of 0, 0.25, 0.5, 0.75 or 1. It applies any requested speed limit, then bounds changes in interval speed to −2.5 through +1.5 m/s per half-second step, starting from measured speed.

Let `s` be cumulative distance, `a` finite-difference acceleration and `Δa` the change between successive accelerations. The planner minimizes this cost over the five profiles.

```text
0.5 mean((s − s_reference)²) + 0.5 mean((s − s_preferred)²)
+ 3 mean(a²) + 3 mean((Δa)²)
```

The selected step lengths are integrated along the reference directions before lane guidance. This search optimizes longitudinal progress along one route. It does not guarantee steering feasibility, obstacle clearance or traffic compliance.

## Heading alignment

The [heading planner](../models/heading.py) operates after speed selection and any lane guidance. It leaves explicit stops and plans without speed history unchanged. The four most recent front camera intervals give a displacement direction. Subtracting the body heading at the midpoint of that window gives the signed course offset. The midpoint heading uses half the wrapped change between the first and last headings. A missing offset defaults to zero.

1. Smooth each interior segment heading with weights ¼, ½, ¼ using the shortest signed angular differences. Keep the two endpoints of this smoothing step unchanged.
2. At the midpoint of each half-second interval, estimate the direction from course offset plus measured yaw rate times elapsed time. Bound the rate to ±0.6 rad/s and the offset to ±0.08 rad. The offset has zero weight at or below 1 m/s and full weight at 3 m/s, with a linear ramp between.
3. Rotate the smoothed heading toward that estimate by a fraction `exp(−0.5 × (t / τ)²)` of the wrapped angular difference. The time scale τ is 1.2 s for straight travel, 0.8 s for lane following and 0.4 s for turns. This lets a turning plan follow the curve sooner.
4. Integrate the original segment lengths along the new directions. Recompute headings and retain the last moving heading below 0.10 m/s. Distances and interval speeds stay fixed, but the final position can move.

See the [heading alignment comparison](EVALUATION.md#effect-of-heading-alignment) for the isolated effect of this step.

## Cruise refinement

After heading alignment, `go_straight` and `follow_lane` can use two acceleration estimates. One comes from the keyframes, the other from recent camera poses. The planner requires an active speed profile and a recent acceleration measurement. Other commands and examples with missing history keep their previous plans.

1. Clip each estimate to [−3, 2] m/s². Average them if both have the same nonzero sign. Otherwise set the trend to zero.
2. For a half-second segment with midpoint time `t` in seconds and speed `u` in m/s, add `trend × (t / 12) × confidence × clamp(u, 0, 1)` to the speed. Confidence rises linearly from zero at 2 m/s to one at 6 m/s of measured speed. This limits the effect to less than half a second of acceleration even at the last waypoint.
3. Keep speeds nonnegative, apply any supplied speed limit and reapply the same acceleration and braking bounds as in profile selection. If the initial speed exceeds the limit, reaching it can take several steps.
4. For `go_straight` only, subtract up to 75% of the heading clipped to ±0.05 rad. This correction ramps up linearly from 1.5 to 3.5 s and runs independently of the acceleration agreement. Lane following keeps the route directions.
5. Integrate the adjusted speeds along the resulting headings. Hold the last moving heading below 0.10 m/s. Stop lines and track checks operate on this refined geometry.

This step introduces no learned parameters. See [the paired comparison](EVALUATION.md#effect-of-cruise-refinement) for its effect on endpoint errors and contacts.

## Retiming a route

A [supplied stop line](INFERENCE.md#stop-at-a-supplied-line) constrains travel after lane guidance. The route starts at the ego origin. The travel budget equals the supplied distance minus 1 m and a conservative footprint radius `hypot(abs(center_offset) + length / 2, width / 2)`. This is a one-dimensional route constraint. There is no mapped stop bar or signal classifier.

The planner uses a braking envelope of 2 m/s², increasing it if the initial stopping distance exceeds the budget. It rejects a request that would require more than 5 m/s². It keeps the nominal prefix while each step leaves room for braking at that interval's speed. At the first conflicting step it solves `v Δt + v² / (2 b) = remaining distance` for the highest cruise speed compatible with subsequent braking. If already above that speed, it begins braking within the interval. The resulting travel increments cannot exceed the original increments. Arc-length interpolation places the waypoints back on the route. The reported speeds use the resulting chord lengths.

### Track interval checks

With [optional current tracks](INFERENCE.md#optional-current-actor-tracks), the planner samples the route by arc length and checks its nominal timing and five braking envelopes from 1 through 5 m/s². It checks each half-second interval against the actors supplied at the current timestamp. Positions interpolate linearly. The ego heading follows the shortest rotation. Other actors hold their headings and ground velocities.

For fixed orientations, [the interval checker](../models/swept.py) intersects the times of overlap on all four rectangle axes. For a turning vehicle it bounds corner motion around the midpoint orientation using the footprint radius and half the angular change, including the center offset. It bisects ambiguous intervals up to eight times. Remaining ambiguity at roughly 2 ms counts as blocked, which can reject a close pass. It checks only the supplied tracks and assumed geometry. It cannot steer around a blockage or model reactions.

The optional [yield maneuver](INFERENCE.md#yield-and-resume) keeps the selected braking prefix and tries recovery at half-second boundaries. It measures the preceding displacement on bends, limits the recovery speed increase to 1 m/s per interval and caps each speed at the original plan's value. A new check applies 0.5 m of additional separation on the projection axes throughout the candidate. The first qualifying release that improves progress is selected.

This pass runs only with external tracks. The nuScenes training loss and release benchmark continue to use their original sampled annotation protocol. Neither receives external tracks as planning inputs.

## Static lane guidance

[Lane guidance](../models/lane_guidance.py) accepts the planned path, the current global ego pose, the nuScenes location and the requested maneuver. It never receives the recorded future path, the future ego pose, object annotations or any per-record identifiers. It does not change checkpoint weights.

1. Discretize the directed lanes and connectors of the local expansion map every 0.5 m. For each eligible plan, query the 48 nearest points and keep lane entrances within 2.6 m and 0.55 radians of the current pose.
2. Follow outgoing edges until the route covers the planned travel distance. Reject cycles and discontinuous connections. The search examines at most 96 states and 12 segments per route.
3. Transform candidate centerlines into the current ego frame. Sample each at the plan's cumulative travel distances and ease the initial offset toward the lane over a 10 m length scale. Rank by pose alignment, deviation from the reference path and agreement with the requested turn. Retain the original plan when no complete candidate scores 11 or less.
4. Blend the planned and mapped displacement vectors, then rescale each to its original length. A turn gives the map a weight of 0.85. A follow-lane command uses 0.35, increasing to 0.75 if the mapped endpoint bearing exceeds 0.12 radians in magnitude. Recompute heading after blending and preserve the previous heading for near-stationary steps.

Straight and stop commands bypass guidance. The algorithm assumes accurate localization and connected lane geometry. An ambiguous fork, a lane change or an outdated map may select a poor route. Map matching does not check traffic lights, right of way or moving obstacles.
