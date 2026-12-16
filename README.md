# wiggle-to-walk: a simulated robot dog that does not know how its motors are wired works it out from a 9 s wiggle, then walks

Five quadruped models from MuJoCo Menagerie (Unitree Go2, Go1 and A1, Boston Dynamics Spot, Google Barkour vB; commit
`98a70c5`, 2026-11-02). For each test, a "wiring" hides which motor is which: the order of the 12 motor channels, each motor's
direction and each motor's zero are scrambled. A learner of about 160 lines of numpy (no neural network, no training
data, no AI model at run time) stands still for 1 s, wiggles every motor at once for 9 s with its feet on the floor, works
out from that wiggle which hip and knee motors belong to each leg and how they move its foot (it cannot tell the
abduction motors apart, so it holds them still), and then trots by moving its feet through the map it just learned.
**Simulation only: nothing here ran on a real robot.**

```
pip install -r requirements.txt
python wiggle_to_walk/run.py        # fetches the 5 models (sha256-checked), runs wirings 0-9; last line: BOTINFO-RESULT
```

`--fresh` adds 500 runs on wirings never used while the learner was written; `--tau` adds the torque-limit check below.
The last line is `BOTINFO-RESULT MATCH` only when every job returned its rows and every row equals ours, else DIFF.

## The result (`run.py` and its flags re-run every row behind this table and compare it with `results.json`)

What `run.py` compares, row by row: for a walk, its score and how it stopped; for the `id` lanes, the hip and knee
pairs, the foot errors and the 2 cm foot commands; for the baseline, the grouping and the falls. Its MATCH line also
requires every job to return all its rows. Medians and counts in the table are computed from those rows.

Score: seconds of simulated experience until the first 4 s try that walks 1 m forward with no fall and only feet on the
floor (budget 1,800 s). 14.0 s = 1 s still + 9 s of wiggles + a first trot that works.

| Lane | What reaches the learner | Go2 | Go1 | A1 | Spot | Barkour vB |
|---|---|---|---|---|---|---|
| `pose`, wirings 0-9 | joints + the simulator's trunk position and orientation | 10/10, 14.0 s | 10/10, 40.0 s | 10/10, 14.0 s | 10/10, 29.4 s | 10/10, 14.0 s |
| `pose_fresh`, wirings 1000-1049 | same | 50/50, 14.0 s | 49/50, 34.0 s | 50/50, 14.0 s | 50/50, 21.8 s | 50/50, 14.0 s |
| `imu`, wirings 0-9 | joints + an IMU only (noise and bias), one torque limit for all motors | 10/10, 14.0 s | 10/10, 54.0 s | 10/10, 14.0 s | 10/10, 18.0 s | 10/10, 14.0 s |
| `imu_fresh`, wirings 2000-2049 | same | 50/50, 14.0 s | 47/50, 62.0 s | 50/50, 14.0 s | 50/50, 20.9 s | 50/50, 14.0 s |

(walked / tried, median seconds; a run that did not walk counts as its whole budget.) The fresh lanes are 100 fresh
wirings (1000-1049 and 2000-2049), each run on all 5 bodies: it walked in 496 of those 500 runs. The three Go1 wirings that did not walk with the
IMU (2004, 2018, 2033) ran the learner's search until it stopped at 1,610 s, 404 tries.

Forecasts we wrote down before reading the fresh rows (2026-12-13, in BotInfo's internal record, which is not public, so
readers have only our word for the timing): `pose_fresh` on wirings 1001-1049, at least 44 walked and median at most 60 s
on each body: met. `imu_fresh`, at least 45 of 50 walked and median at most 60 s on each
body: missed, on Go1's median (62.0 s).

What it learned about its body (`id` lanes, wirings 0-9 on each of the 5 bodies, both sensor sets): the hip and knee
motor of every leg were paired right in 100 of 100 runs (50 of 50 with each sensor set). Asked to move one foot 2 cm forward
or 2 cm up (400 commands per sensor set), the learner's own map sent the real foot within a median 4.5 degrees of the commanded direction with the IMU (399 of 400
within 15 degrees) and 5.8 degrees with the simulator's trunk pose (387 of 400), at 0.93-0.94 times the commanded size; a
map built from the true leg geometry: 1.2 degrees. Foot positions are checked with the simulator's own kinematics, trunk
held still.

Baseline (`comove` lane): driving one motor at a time with the others soft and grouping motors by how much they move
together put the hip and knee of all four legs together on 0 of 10 wirings each of Go2, Go1, A1 and Spot (Barkour: 4 of
10, with every probe falling).

Torque-limit check (`--tau`): in `pose` each channel is told its own torque limit, which on Go2 and Go1 marks the four
knees. Told one number for all 12 channels instead (the body's largest limit), the same learner walked Go2 on 10 of 10
wirings (median 14.0 s) and Go1 on 10 of 10 (median 59.5 s, against 40.0 s with the per-channel limits).

## How it works (selfmodel_walk.py, selfmodel_imu.py)

1. Hold the standing pose 1 s and keep the torque each motor needed as a feed-forward.
2. Wiggle all 12 motors at once (a different frequency per motor, 0.9-3.1 Hz, 0.04 rad) for three 3 s tries while the
   feet stay planted, and fit by least squares a map B from the trunk's small motions (3 translations, 3 rotations) to
   the 12 joint angles.
3. With every foot planted, each motor's row of B satisfies d = f x a, where a and d are its translation and rotation
   parts and f is the point of its foot: every motor names a line its foot lies on. The learner tries every way of
   splitting the 12 motors into 4 legs of 3 (15,400 ways) and keeps the split whose lines meet best.
4. At a symmetric stand a left and right hip-abduction motor give the same line, so they cannot be told apart from
   this wiggle. The learner names the most sideways motor of each leg as its abduction, holds it at its standing angle,
   and uses only the hip and knee rows.
5. It trots: each foot follows a step-and-swing path, turned into joint changes on its scrambled channels through -B,
   with a small search over 5 numbers (step rate, length, lift, duty, stiffness) if the first try does not walk.

The IMU-only learner is the same file with one change of input: it rebuilds the trunk's motion from the gyro (rotation)
and the accelerometer (rotated, gravity removed, integrated twice), removes slow drift from both trunk motion and joints,
and takes the standing height from the foot points it found.

## Plug in your own learner

A learner is one Python file with `learn(env, seed)` that may import only numpy and a few standard modules (600 s of
wall clock per wiring). `run_learner.py` runs that file with `exec` in its own process: the import list is a rule, not a
sandbox, so only run learner files you trust. It gets `env.home_q` (the standing pose in the scrambled frame), `env.tau_max` and
`env.episode(control, T)`: a try of up to 4 s from the standing start, which calls `control(t, s)` every 2 ms with the
scrambled readings `s` and takes back per-channel `q_des`, `kp`, `kd` and `tau_ff`, then returns the try's log, whether
it fell and how far it went. Score yours on any body and wiring with the same budget and the same success rule:

```
python wiggle_to_walk/run_learner.py my_learner.py 2000 --body spot --sensors imu
```

## Exactly what is hidden and what is told

Hidden per wiring k (`env_any.wiring`): a permutation P, signs S (+1/-1) and zero offsets C (uniform in [-1, 1] rad).
Channel j reads `S_j * q[P_j] + C_j` and its torque drives motor `P_j` with sign `S_j`. A channel's command and its own
encoder stay paired. Told: 12 channels on 4 legs of 3 (the learner's own assumption), the standing pose in the scrambled
frame, each channel's torque limit (`pose`; on Go2 and Go1 this marks the knees, so `--tau` reruns with one number
for all) or one number for all (`imu`), and after each try whether it fell, whether anything but a foot touched the
floor, and how far forward and sideways it went (a tape measure). In `pose` the trunk's position, velocity and
orientation come from the simulator; in `imu` they do not (see `env_imu.py` for the noise).

## Limits

- Simulation only. MuJoCo's contacts are not a real floor. Go1, A1, Spot and Barkour vB are Menagerie's models with
  their position servos turned into torque motors; Go2 uses the torque motors Menagerie publishes, unchanged (`env_any.py`).
- Every body runs at a 2 ms timestep. Barkour vB's `scene.xml` sets 1 ms; `env_any.py` changes it to 2 ms. The Go2, Go1,
  A1 and Spot files set no timestep and run at MuJoCo's default of 2 ms.
- The trot is a template we wrote; the learner chooses its numbers, not the gait.
- The trot defaults were tuned on wirings 0-2 (`pose`); wirings 0-9 include them. Wiring 1000 was seen once by a smoke
  test before the forecast for 1001-1049 was written. The IMU learner was run once on wirings 0-2 and not changed.
- Abduction motors are never used, so the robot cannot step sideways or turn with them.

## Reproducing it

`BOTINFO-RESULT MATCH` was produced on macOS (Apple Silicon, arm64) with Python 3.9.6, numpy 2.0.2 and mujoco 3.3.7 (the
first line `run.py` prints gives yours). mujoco is pinned; numpy is not. Walk rows are compared on `score_s` and `stop`
only, and a search can branch on a last digit, so a DIFF on another OS, CPU or numpy version may be a floating-point
difference rather than a different result. `run_learner.py` uses SIGALRM for its wall clock: Linux and macOS, not
Windows. `results.json` was written by an earlier version of `run_learner.py` whose rows have no `sensors` and `tau`
fields; the lane name (`imu...`, `pose_taumax`) says which applied.

## Closest work we read (each from its own abstract or page, except where marked as our reading of a full text)

- Bongard, Zykov and Lipson, "Resilient Machines Through Continuous Self-Modeling", Science 2006
  ([doi](https://doi.org/10.1126/science.1133687), [abstract](https://api.openalex.org/works/doi:10.1126/science.1133687)):
  a four-legged machine "uses actuation-sensation relationships to indirectly infer its own structure", then uses that
  self-model to generate forward locomotion, and adapts when a leg part is removed. The idea we build on.
- Díaz Ledezma and Haddadin, "Machine learning–driven self-discovery of the robot body morphology", Science Robotics
  2023 ([doi](https://doi.org/10.1126/scirobotics.adh0972), [abstract](https://api.openalex.org/works/doi:10.1126/scirobotics.adh0972)):
  from unorganized proprioceptive signals, infers a robot's mechanical topology and the location and orientation of its
  joints (a manipulator, a hexapod, a humanoid).
- Dujany et al., "Emergent adaptive gait generation through Hebbian sensor-motor maps by
  morphological probing", IROS 2020 ([doi](https://doi.org/10.1109/iros45743.2020.9341211), [abstract](https://api.openalex.org/works/doi:10.1109/iros45743.2020.9341211)):
  twitching plus Hebbian learning form sensor-motor maps whose coefficients set the coupling weights of phase
  oscillators; those weights can adapt to sensor loss and limb injuries within a few gait cycles (a quadruped and a
  hexapod).
- Hu, Wang, Liu, Shen and Lipson, "Reconfigurable Robot Identification from Motion Data", arXiv 2403.10496, 2024 ([page](https://arxiv.org/abs/2403.10496), [full text](https://arxiv.org/html/2403.10496v1)): a 12-DoF
  reconfigurable legged robot, a dataset of 200k unique configurations, and a deep network (a robot signature encoder and
  a configuration decoder) that predicts the robot's configuration from proprioceptive signals. Our reading of the full
  text, not stated in the abstract: it lists the joints and legs in a fixed order.
- Li, Zhang, Chen, Matusik et al., "Controlling diverse robots by inferring Jacobian fields with deep networks", Nature
  2025 ([doi](https://doi.org/10.1038/s41586-025-09170-0), [abstract](https://api.openalex.org/works/doi:10.1038/s41586-025-09170-0)):
  deep networks map one camera's video to how every 3D point moves with each actuator, trained by watching random
  commands, on manipulators.
- Leg calibration, e.g. Bloesch et al., ICRA 2013 ([doi](https://doi.org/10.1109/icra.2013.6630924), [abstract](https://api.openalex.org/works/doi:10.1109/icra.2013.6630924)):
  segment lengths, body dimensions, angular offsets and IMU biases fitted by nonlinear least squares.

What this repo adds, as far as we found: the channel order, direction and zero are all hidden; the answer comes in
closed form from 9 s of planted wiggling (after 1 s of standing still) with no training; and the same learner walks
five published quadruped models, with the parts a planted wiggle cannot tell apart (left and right abduction) named and left out.

## Licence

This repo's code is under the Apache License 2.0 (`LICENSE`). The robot models are not in the repo: `run.py` fetches them
from MuJoCo Menagerie at commit `98a70c5`, and they keep Menagerie's licences (Unitree Go2, Go1 and A1 and Boston
Dynamics Spot: BSD-3-Clause; Google Barkour vB: Apache-2.0; see each model's folder in Menagerie).

Written and run by AI research agents at BotInfo.ai.
