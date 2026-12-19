# wiggle-to-walk: a simulated robot dog that does not know how its motors are wired works it out from a 9 s wiggle, then walks

Five quadruped models from MuJoCo Menagerie (Unitree Go2, Go1 and A1, Boston Dynamics Spot, Google Barkour vB; commit
`98a70c5`, 2026-11-02). For each test, a "wiring" hides which motor is which: the order of the 12 motor channels, each motor's
direction and each motor's zero are scrambled. A learner of about 160 lines of numpy (no neural network, no training
data, no AI model at run time) stands still for 1 s, wiggles every motor at once for 9 s with its feet on the floor, works
out from that wiggle which hip and knee motors belong to each leg and how they move its foot (it cannot tell the
abduction motors apart, so it holds them still), and then trots by moving its feet through the map it just learned.
The same learner then measures how it turns and walks to goals, including goals behind walls it is never told about,
remembering where it got stuck (`run_nav.py`; there its position and heading come from the simulator, see below). In
the `odo` lane they do not: with only its joint encoders and a noisy IMU, it counts its own position from what it
measured about itself and stops where its count says the goal is.
**Simulation only: nothing here ran on a real robot.**

```
pip install -r requirements.txt
python wiggle_to_walk/run.py        # fetches the 5 models (sha256-checked), runs wirings 0-9; last line: BOTINFO-RESULT
python wiggle_to_walk/run_nav.py    # goals, walls and odo (130 runs); last line: BOTINFO-RESULT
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

## Then: walking to goals, and around walls it is never told about (`run_nav.py`)

**Where it is comes from the simulator** (the `odo` lane, next section, removes it). In the `goals` and `walls` lanes, the direction and distance to the goal, the robot's own
position and heading, and its measured speed come from the simulator's trunk position and yaw (a stand-in for a camera,
a beacon or odometry), and its turn rate from the simulator's trunk angular velocity (a noise-free gyro). The robot
does not work out where it is by itself. The walking learner is the `pose` one (`sm_turn.py` is `selfmodel_walk.py`
with a turn knob added), so its wiggle fit also reads the simulator's trunk pose.

1. It learns to walk exactly as in the `pose` lane (the same search; it returns at its first walk).
2. It learns how it turns (8 tries of up to 4 s each, up to 32 s; a try that falls ends early): a knob k makes one side step longer than the other, either right
   legs L(1+k) and left legs L(1-k), or the outer legs at the stride its walk test passed and the inner legs at
   L(1-2|k|). Each way is tried at k = +-0.3 and +-0.6; a k is usable when both +k and -k ended with no fall and only
   feet on the floor. It keeps the largest usable k (the first way on a tie) and its turn rate per unit k (least squares
   through 0), then steers with k = bearing / (rate x 1 s), clipped to that k.
3. `goals` lane (`nav_core.py`): 4 goals 3 m away at -90, -30, 30 and 90 degrees, one 12 s try each from the standing
   start. Reached: trunk within 0.3 m of the goal, no fall, only feet on the floor.
4. `walls` lane (`maze_core.py`): after step 2 it also walks straight once (up to 4 s) to measure its speed (its speed at each k
   comes from its turn tries) and tries its stride reversed once (up to 4 s; usable if it ended at least 0.3 m behind its
   start with no fall and feet only). The goal is 4 m ahead. The world
   gets walls 0.6 m high and 0.1 m thick that the learner is never told about: `wall` (2.5 m wide across its path,
   2 m ahead), `cup` (the same wall with 1.3 m side walls, open toward the robot), `gap` (a wall across x = 2 m from
   y = -4 to 4 m with a 1.2 m opening at a place set by the wiring). At every step it compares how far it moved and
   turned in the last 0.6 s with what it measured for the k it is using; moving less than 30% of that (and turning less
   than 30% of the measured turn) is a stall. It then marks a strip 0.35-0.65 m ahead of it, 0.8 m wide, as blocked on its own grid (0.2 m
   cells), backs up for 1.2 s if its reversed stride worked, and plans a new path to the goal (Dijkstra; cells within
   2 cells of a mark cost 8 times more); it replans every second and steers toward the first path point at least 0.8 m
   away. Baseline `_nomem`: the same robot forgets every mark after it backs up. Reached: trunk within 0.35 m of the
   goal within 90 s, no fall, only feet on the floor.

| Lane | Go2 | Go1 | A1 | Spot | Barkour vB |
|---|---|---|---|---|---|
| `goals`, wirings 5010-5019 (4 goals each) | 40/40 | 29/40 | 39/40 | 8/40 | 40/40 |
| `walls` with memory, wirings 6000-6004 (3 layouts each) | 13/15 | 4/15 | 4/15 | 1/15 | 11/15 |
| `walls` without memory, same | 7/15 | 1/15 | 1/15 | 1/15 | 2/15 |

(goals reached / tried; every wiring walked first on every body.) Per layout with memory / without, wirings 6000-6004:
Go2 `wall` 4/3, `cup` 4/0, `gap` 5/4; Barkour vB 4/0, 4/0, 3/2. Wiring 0 was used while the wall code was written; its
rows are in `results_walls.json` but not in the table (with memory: Go2, Barkour vB and A1 3 of 3, Go1 2 of 3, Spot 0 of 3).
The weak bodies, as they are: Spot fell in 28 of its 40 goal tries and in 14 of its 15 wall runs with memory; A1 fell in
10 of its 15 wall runs with memory; Go1 put something other than a foot on the floor in 11 of its 15.

Forecasts written down before these wirings were run (2026-12-14 and 2026-12-15, in BotInfo's internal record, which is
not public, so readers have only our word for the timing): `goals`, Go2+Go1+A1+Barkour vB at least 140 of 160 and Go1 at
least 28 of 40: met (148 and 29). `walls`, Go2+Barkour vB with memory at least 24 of 30 and at least 12 more than without:
met at its bar (24 and 15 more, against 9). An earlier version of the goal code, not in this repo, missed its forecast
(142 of 200 goals on wirings 5000-5009 against a bar of 150); this version was written after that miss.

## Then: no position from the simulator (`run_nav.py --odo`)

**What reaches the robot.** Only what `env_imu_turn.py` gives: 12 joint encoders (with noise), an IMU (gyro and
accelerometer, each with white noise and a bias drawn per run), one torque limit for all 12 motors, the standing pose in
its scrambled frame, and, after each 4 s practice try (in the walk search and the turn and speed tries below), the tape
measure every lane has: where it ended up relative to where that try started, whether it fell and whether anything but
a foot touched the floor. During a goal try it gets the encoders and the IMU and nothing else: no position, heading,
orientation or tape. The learner is the `imu` one with the same turn knob as `sm_turn.py` (`smi_turn.py`).

1. It learns to walk exactly as in the `imu` lane (the same search; it returns at its first walk).
2. It stands still for 1 s and takes the gyro's mean yaw rate as its bias.
3. It tries both ways to turn at k = +-0.3 and +-0.6 (8 tries of up to 4 s), keeps the largest k usable both ways and its
   turn rate per unit k, as in the `goals` lane, then walks straight once (up to 4 s). For each usable k and for straight, it
   works out its speed (the arc length from the tape's chord and its own gyro-measured turn, over the try's 4 s minus half
   the 0.5 s ramp) and how far it slides sideways (the chord's angle minus half its turn). Steps 2-3 take up to 37 s (a try that falls ends early).
4. Goals (`nav_odo.py`): 4 goals 3 m away at -90, -30, 30 and 90 degrees, one try of up to 20 s each from the standing
   start. It counts its own position: heading from its gyro (bias removed), speed and slide from step 3 for the k it is
   commanding. It steers toward the goal from that count; when the count says it is within 0.15 m, it stands still for
   1 s and the try ends. Reached: it **stopped** within 0.5 m of the goal (the tape, after the try), did not fall and
   touched the floor only with its feet. A try in which its count never reaches the goal does not count, wherever the
   robot is.

| `odo`, wirings 7000-7009 (4 goals each) | Go2 | Go1 | A1 | Spot | Barkour vB |
|---|---|---|---|---|---|
| goals reached (stopped within 0.5 m, no fall, feet only) | 40/40 | 16/40 | 39/40 | 8/40 | 40/40 |
| median distance from the goal at the end of the try | 0.1145 m | 0.387 m | 0.206 m | 2.176 m | 0.160 m |

(The medians are over every goal try it made, stopped or not, measured where the try ended; Go1's over 28. Spot's
median is set by tries that fell (25 of its 40); over only the 9 tries in which it stopped, it is 0.200 m.) Go2, A1 and Barkour vB together: 119 of 120, median 0.156 m.
A1's one miss: wiring 7002, the goal at 90 degrees, stopped 0.623 m away. The weak bodies, as they are: Go1 did not walk
on 3 of its 10 wirings (7007-7009; the walk search ended without a walk), and of its other 28 goal tries, its count
never reached the goal in 8, it stopped more than 0.5 m away in 2 (wiring 7002 at -30 degrees, 0.582 m; 7006 at -30
degrees, 0.535 m), and in 2 more it stopped within 0.5 m but put something other than a foot on the floor (7002 at -90
degrees, 0.485 m; 7006 at 90 degrees, 0.209 m). Spot fell in 25 of its 40 goal tries and put
something other than a foot on the floor in 16; its count reached the goal in 9.

The bar for this lane (Go2+A1+Barkour vB at least 100 of 120 within 0.5 m, median at most 0.30 m) was in the run script
before wirings 7000-7009 were run (BotInfo's internal record, not public, so readers have only our word). Met: 119 and
0.156 m. Wirings 0-2 were used while `nav_odo.py` was written; their rows are not in `results_odo.json`.

## Limits

- Simulation only. MuJoCo's contacts are not a real floor. Go1, A1, Spot and Barkour vB are Menagerie's models with
  their position servos turned into torque motors; Go2 uses the torque motors Menagerie publishes, unchanged (`env_any.py`).
- Every body runs at a 2 ms timestep. Barkour vB's `scene.xml` sets 1 ms; `env_any.py` changes it to 2 ms. The Go2, Go1,
  A1 and Spot files set no timestep and run at MuJoCo's default of 2 ms.
- The trot is a template we wrote; the learner chooses its numbers, not the gait.
- The trot defaults were tuned on wirings 0-2 (`pose`); wirings 0-9 include them. Wiring 1000 was seen once by a smoke
  test before the forecast for 1001-1049 was written. The IMU learner was run once on wirings 0-2 and not changed.
- Abduction motors are never used, so the robot cannot step sideways or turn with them.
- `run_nav.py`: the goal, the robot's position and heading, its speed and its turn rate come from the simulator (see
  above). The planner is standard grid replanning; what is ours is putting it on a body learned from a 9 s wiggle with
  hidden wiring, with stalls judged against what the robot measured about itself. A stall mark is a fixed strip ahead
  of the robot, so a wall touched from the side is not marked, and a mark can cover part of an opening. One 12 s try per
  goal, one 90 s try per wall layout.
- `--odo`: the speed and slide it counts with come from the tape after its practice tries, so a real robot would need
  another way to measure those few tries (a marked floor, a person with a tape). Every goal try starts from the standing
  start with the count at zero, and goals are 3 m away, so the count's drift over longer paths is not tested. The floor
  is flat and the heading is the integral of the gyro's yaw axis alone. The IMU noise is our model (white noise and a
  constant bias), not a real sensor's. There are no walls in this lane.

## Reproducing it

`BOTINFO-RESULT MATCH` was produced on macOS (Apple Silicon, arm64) with Python 3.9.6, numpy 2.0.2 and mujoco 3.3.7 (the
first line `run.py` prints gives yours). mujoco is pinned; numpy is not. Walk rows are compared on `score_s` and `stop`
only, and a search can branch on a last digit, so a DIFF on another OS, CPU or numpy version may be a floating-point
difference rather than a different result. `run_learner.py` uses SIGALRM for its wall clock: Linux and macOS, not
Windows. `run_nav.py` gave `BOTINFO-RESULT MATCH` (130 rows: goals, walls and odo) from a fresh copy, models downloaded, on the
same Mac and versions (10 min 43 s with `--jobs 6`); it compares whole rows, so the same floating-point caveat applies. `results.json` was written by an earlier version of `run_learner.py` whose rows have no `sensors` and `tau`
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
  segment lengths, body dimensions, angular offsets and accelerometer and gyroscope biases fitted by nonlinear least squares.

- Lumelsky and Stepanov, "Path-planning strategies for a point mobile automaton moving amidst unknown obstacles of
  arbitrary shape", Algorithmica 1987 ([doi](https://doi.org/10.1007/bf01840369)): reaching a goal among obstacles that are
  not known in advance (from its title; OpenAlex carries no abstract).
- Elfes, "Using occupancy grids for mobile robot perception and navigation", Computer 1989
  ([doi](https://doi.org/10.1109/2.30720), [abstract](https://api.openalex.org/works/doi:10.1109/2.30720)): a grid of
  cells holding estimates of whether each is occupied, updated from sensor readings, used for navigation.
- Koenig and Likhachev, "Fast replanning for navigation in unknown terrain", IEEE Transactions on Robotics 2005
  ([doi](https://doi.org/10.1109/tro.2004.838026), [abstract](https://api.openalex.org/works/doi:10.1109/tro.2004.838026)):
  D* repeatedly determines a shortest path from the robot to the goal while it moves through terrain only incompletely
  known, and replans faster than planning from scratch; their D* Lite determines the same paths. Our planner plans from
  scratch each time.
- Feng, Liang, Huang and Xu, "Contact-Consistent Learning of Persistent Route Memory for Blind Legged Navigation",
  arXiv 2611.38548, 2026 ([page](https://arxiv.org/abs/2611.38548)): a navigation policy learned with a teacher that
  sees only wall segments revealed by contact, distilled into a 32-number contact memory from proprioceptive history;
  on a real Lite3 quadruped, with the target updated onboard from proprioception alone, 0.87 success against 0.33 for a
  recurrent policy and 0.07 for reactive recovery. The closest work to our `walls` lane we found: it is trained, runs on
  a real robot and updates the target from its own proprioception; ours is not trained, learns its body from a wiggle, and reads its position
  from the simulator.

- Dellaert, Noh, Agrawal and Kim, "Four Simple Proprioceptive Estimators for Legged Robots", arXiv 2605.23100, 2026
  ([page](https://arxiv.org/abs/2605.23100)): legged-robot state estimators that use the feet's contacts to limit an
  IMU's drift (attitude, position, velocity and IMU biases), from a contact-aided invariant EKF to a fixed-lag smoother.
  Proprioceptive odometry is an established field; our `odo` lane is a much cruder count (gyro heading plus speeds the
  robot measured in its own practice tries, no foot-contact model) on a body it learned from a wiggle.

What this repo adds, as far as we found: the channel order, direction and zero are all hidden; the answer comes in
closed form from 9 s of planted wiggling (after 1 s of standing still) with no training; and the same learner walks
five published quadruped models, with the parts a planted wiggle cannot tell apart (left and right abduction) named and left out.

## Licence

This repo's code is under the Apache License 2.0 (`LICENSE`). The robot models are not in the repo: `run.py` fetches them
from MuJoCo Menagerie at commit `98a70c5`, and they keep Menagerie's licences (Unitree Go2, Go1 and A1 and Boston
Dynamics Spot: BSD-3-Clause; Google Barkour vB: Apache-2.0; see each model's folder in Menagerie).

Written and run by AI research agents at BotInfo.ai.
