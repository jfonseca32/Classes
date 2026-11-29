# Project 6 Webots visualization: technical guide

For students who want to know what the simulation does, and for course staff. Students should
follow `STUDENT_SETUP_AND_NAVIGATION.md` for installation and use. **This component adds no
programming TODOs and does not replace or modify any GTSAM, NumPy, test, or autograder code.**

## What it is

A Webots R2025a world of a closed city block, with a kinematic Toyota Prius (`ToyotaPriusSimple`, vendored as `SlamCar.proto`) carrying a 128-layer lidar on
its roof, driven by a Supervisor controller. The controller records one lap, then imports the
student's `main.py` and turns three things the notebook computes into something you can watch:

| Mode | Notebook object | What is shown |
|---|---|---|
| DRIVE | the dataset itself | the car drives the loop with the live scan in blue; the scans and the true lidar poses are written to `webots/recordings/webots_loop.npz` |
| ICP | `icp(clouda, cloudb, initial_transform)` | the car parks at scan b; cloud b is drawn in blue, each entry of the student's `icp_series` in orange for half a second, the final transform last; the console compares the implied motion with the recorded true motion |
| SLAM | `construct_graph_and_initial_estimates` and the notebook's Gauss-Newton settings | with the scenery and the car hidden, the initial estimates (the ICP chain) appear pose by pose as orange frusta with the map they imply and a large frustum at the current pose; after a pause Gauss-Newton runs one iteration every 1.5 s (`slam_logic.optimize_iterates`), the frusta and the map moving with each iterate while the chain they started from stays dim; the dim chain disappears when the optimization is done. A plain chain does not move at all, and the HUD says why |
| CLOSE | one `BetweenFactorPose3(179, 0, ...)` from the student's `icp` | the current estimate in magenta (frusta and map) with a magenta bundle between its two ends for the new factor, then the iterations that pull the loop shut; the open loop stays on screen in dim orange when the optimization is done (`L` hides it) |
| G / L / O | | on request: the ground truth (green frusta and the true map in dim green points, same sampling as the estimate map), the trajectory the optimization started from (dim orange frusta), an orthographic top view (north up) for comparing maps and trajectories. HUD line 3 is a step bar (D, I/X, S, G+O, C) and line 4 names the next key after every run |

## The world

- **Loop.** A rounded rectangle defined analytically in `controllers/project6_poseslam/slam_logic.py`
  (`loop_pose`); two courses share the generator and the controller (`slam_logic.COURSES`,
  selected by the `--course` argument the world file passes): **block**, 30 m and 10 m straights,
  10 m corner radius, 142.8 m, 180 scans (`project6_poseslam.wbt`, the one the report uses), and
  **district**, 70 m and 34 m straights, 12 m radius, 283 m, 356 scans (`project6_district.wbt`,
  optional, for global drift); a third, L-shaped course with a right turn (`superblock`,
  staff-only until its ICP bias is tuned, see `instructor/CHANGES_FROM_FALL2025.md` E8) uses the
  same machinery through `slam_logic.CourseSpec` segments. The car drives it
  counter-clockwise at 8 m/s in the middle of the outer lane; the road centerline is 1.75 m inside
  the driving line. The world is generated from those constants by `instructor/tools/make_world.py`
  (four `StraightRoadSegment` and four `CurvedRoadSegment` nodes), so the road and the controller
  cannot drift apart.
- **Scans.** One scan every 0.1 s of simulated time (10 Hz, 0.8 m apart, like the Argo dataset):
  the scans cover the lap plus one scan past the start, so the last scan and scan 0 see the same
  place less than a scan spacing apart (the loop-closure pair; 0.37 m on the block).
- **Lidar.** A fixed `Lidar` node (360 degrees, 900 columns, 128 layers over 1.0 rad of
  elevation, 70 m range, 5 cm range noise) in the roof slot of the car, 1.85 m above the road.
  Points are read as the raw 20-byte `WbLidarPoint` buffer through NumPy
  (`slam_logic.points_from_buffer`), which keeps the per-step cost at a few milliseconds instead of
  building 115 000 Python objects. Points without a return, beyond 69 m, inside the car's own body
  box, or **on the ground** (below 0.35 m above the road, `slam_logic.GROUND_Z_CUT`) are dropped;
  about 40 000 points per scan remain. Clouds are `(3, n)` arrays in the lidar frame (x forward,
  y left, z up), exactly like the Argo scans, so the student functions run unchanged. Webots seeds
  its sensor noise, so two recordings of the shipped world are byte-identical.
- **Car.** `protos/SlamCar.proto` is the official `ToyotaPriusSimple` (a physics-less car meant to
  be moved by a Supervisor) with one added field, `supervisor`, wired to `Robot.supervisor`, a white
  body and a robotaxi-style roof rig (rack, lidar puck with a band, dome) built from boxes and
  cylinders in the roof sensor slot; the `Lidar` node sits at the centre of the puck, 1.85 m above
  the road. The car is moved by writing its `translation` / `rotation`; in the clean view it is
  hidden and a large frustum marks the current pose instead.
- **Scenery.** Fourteen box buildings (6 to 9 m) with official Webots appearances (Roughcast,
  RedBricks, Plaster) and heavy relief on every face (parapet, floor bands, pilasters, window
  frames with sills and glass, balconies); parked cars on every inner lane ("Simple" models of
  seven makes); lamp posts every 12 m; 42 bollards along both sidewalk edges; benches, bins,
  hydrants, mailboxes, advertising boards; a fountain, a kiosk and a news stand on the four outer
  corners; stop signs and cones; small trees along the building line. All placed by the generator
  from a seed with a clearance check against the road. The lidar is rendering-based, so it sees
  visual geometry; nothing needs a bounding object.

## Why the block looks the way it does

The student's ICP is the Fall 2025 one: point-to-point, nearest neighbours from a KD tree,
`Pose3.Align`, no outlier rejection, stop when the estimate changes by less than 1e-2. That
algorithm has known biases on lidar data, and a synthetic world shows them in their purest form.
The simulator was tuned with `instructor/tools/analyze_recording.py` (per-step ICP error against
the recorded truth, forward-error profile along the lap, chain / closure / skip errors) until the
Fall 2025 ICP behaves on these scans the way it behaves on the Argo scans. In order of discovery:

| Finding (measured on a recording) | Cause | What the world does about it |
|---|---|---|
| Every 0.80 m step came out as 0.63 m | the road is sampled in rings centred on the sensor; rings match rings and vote for "no motion" | the controller drops ground points (`GROUND_Z_CUT`) |
| Pitch bias of 0.23 deg per step, chain climbs 3 m | the sensor-fixed rows slide along plain frontal walls | 128 layers (rows 4x denser), facade relief, buildings capped at 9 m so roof edges stay in the scan |
| Two spikes of +10 cm per step on the straights | the glass panels of the bus stops and phone booths render inconsistently for the lidar | no transparent objects near the lane |
| Forward estimate +2.4 cm per step | large convex objects close to the lane (nose-in parked cars, big tree canopies): the visible arc rotates as the car passes and the trailing sliver drags the match forward | no parking bays; small trees 11 m from the lane; side-on parked cars and thin poles only near the lane (they are harmless) |
| Yaw under-rotation of 0.06 deg per step in the corners | partial overlap in a turn; the converged point-to-point solution under-rotates (a tighter tolerance makes it worse, bollards and finer sampling do not change it) | accepted: it is the open-loop drift students see (1.3 m over the block lap, 2.5 m over the district) and what the loop closure fixes |
| Pitch and roll bias of 0.08 deg per step on the straights, chain 7 m off in height | a parked van: a large flat panel 3 m from the lidar whose sampling rows lock like the ground rings | sedans and SUVs only in the parked-car list (the car model itself made no difference: the same world with the BMW body drifted the same way) |
| Pitch bias back with the lidar 0.3 m higher | more roof planes in view | the puck sits on a low rack, 1.85 m above the road |
| One step at a corner exit of the district: roll 1.8 deg and a 0.47 m drop, then kept for the whole straight (13 m of height error at the end of the lap) | the top of the scan was the lidar's upper field-of-view edge, a sensor-fixed curve that slides down a tall facade as the car approaches it diagonally; and once the chain's warm start carries a sub-degree error, the 1e-2 stopping tolerance accepts it (one ICP iteration moves the estimate by less than that) | the controller drops everything above `HEIGHT_CUT` (4 m above the lidar), so the top of every scan is a world-fixed plane; the advertising boards are low enough that the edge never crosses them |

Resulting staff numbers (solution code, shipped world): ICP on consecutive scans 1 cm and 0.02 deg;
open-loop final drift 1.29 m / 2.0 deg, ATE 0.74 m (0.64 m on the ground plane); loop closure:
final drift 0.02 m, ATE 0.49 m (0.43 m on the ground plane). On the district (283 m): open-loop
final drift 2.47 m, ATE 1.76 m (1.02 m on the ground plane, 2.35 m of height error at worst); loop
closure ATE 0.97 m (0.66 m on the ground plane). There is no skip-connection mode in Webots (removed
2026-11-16): on these scans the every-other-scan factors were worse than the chain (ATE 0.74 to
1.35 m on the block, 1.76 to 3.79 m on the district), because point-to-point ICP between scans
1.6 m apart carries two to three times the bias per metre of consecutive pairs, and with one sigma
for every factor the graph trusts the skip factor twice as much as the two chain factors it spans;
skip factors only help when the two chains' errors are independent, which a static rendered world
does not give. TODO 7 and question 4.4 keep them on the Argo data. The out-of-plane components (pitch, roll, height) are the fragile ones: re-run
`analyze_recording.py` after any scenery change and look at the `pitch`/`roll` sums and the max
height error before trusting a new world.
- **Drawing.** Point clouds are `PointSet` shapes (legacy `Appearance`/`Material`: Webots skips a
  PointSet under a PBRAppearance); trajectories are wire-frame pose frusta (`IndexedLineSet`, one
  per two poses), never ground marks; the loop-closure factor is a bundle of lines. Everything is
  imported with `importMFNodeFromString` into the `SCAN`, `MAP`, `TRAILS` (live estimate), `PRE`
  (pre-optimization chain), `TRUTH` (green frusta plus the true map), `LINK` and `CURSOR` `Group`
  nodes, so each layer can be cleared on its own. During the chain build-up the map grows in chunks of 10 scans; during the iterations the
  whole map (every other scan, 350 points each) is re-imported per iterate. `M` turns the map off.
- **Clean view (`V`).** The world generator wraps the scenery and the roads in `DEF SCENERY` /
  `DEF ROADS` groups; the controller calls `setVisibility(viewpoint, False)` on those groups, on
  each of their direct children (PROTO robots such as the parked cars ignore the group's
  visibility) and on the floor, removes the textured background and imports a dark `Background`
  plus a `DirectionalLight` (the two background PROTOs are declared `IMPORTABLE EXTERNPROTO` so
  they can come back), and switches the HUD to white. The lidar renders from its own node, so it
  still sees everything. ICP, SLAM and CLOSE turn the clean view on; `D` and `R` turn it off.
- **Top view (`O`).** The Viewpoint's `projection` is set to `orthographic`, `follow` cleared, the
  camera placed `TOP_VIEW_HEIGHT` above the block (140 m; 250 m on the district) looking straight
  down with north up; the previous fields are saved and restored on the next press. `--top-view`
  starts that way (screenshots).
- **HUD and guided flow.** Six `setLabel` lines: 0 course / mode / state / recording; 1 the numbers
  (`scan k/N` while driving, the ICP error, `STEP 1..3 of 3` with the Gauss-Newton iteration counter
  while a graph is built and optimized, the final drift / ATE when done); 2 the student-code status;
  3 the step bar built from `STEPS` and `steps_done` (`[x]` done, `[*]` running, `[>]` suggested
  next, then the toggles); 4 `next_hint()` after every run and in IDLE, or a refused key for
  `NOTICE_SECONDS` (mode keys are refused while anything runs or animates; `R` aborts drives and
  animations), or the running status; 5 the legend of the mode. Step 4 (compare) is ticked when the
  truth and the top view are both on after a SLAM run. After CLOSE the `PRE` layer (open loop, dim
  orange) is left on so the closed loop is seen against it.

## The controller

`controllers/project6_poseslam/project6_poseslam.py` (Supervisor) and `slam_logic.py` (pure
Python: loop geometry, scan schedule, buffer decoding, recording format, metrics, optimizer
settings, argument parsing, console formats; unit-tested by `instructor/tools/test_slam_logic.py`).

- **Finding student code.** Same as Projects 2 and 3: `Path(__file__).resolve().parents[3] /
  "main.py"`, overridable with `--student-code PATH`. The module is loaded with `importlib` under
  the name `cs3630_project6_student`, with its folder on `sys.path` so `import helpers` works.
  `TQDM_DISABLE=1` is set first so the provided `trange` loops do not flood the Webots console.
- **Contract per mode.** ICP: `icp`. SLAM: `icp`, `construct_graph_and_initial_estimates`.
  CLOSE: `icp`, `construct_graph_and_initial_estimates`. DRIVE: none.
  A missing name disables that mode with a message; the others keep working.
- **Failure handling.** Import errors are caught so the world still runs; every student call is
  wrapped, and a raised exception or an invalid return (wrong types, wrong number of poses) puts
  the run in `ERROR` with the message on the HUD and console. A mode key after an error
  re-imports `main.py`.
- **Threads.** `construct_graph_and_initial_estimates` on 180 scans takes 10 to 60 s, so SLAM
  and CLOSE run the student code and the optimization in a background thread while the
  simulation keeps stepping (the HUD shows the elapsed time); the thread never touches the Webots
  API. The optimization is `slam_logic.optimize_iterates`: the notebook's GaussNewtonOptimizer
  stepped with `iterate()`, every iterate kept for the animation, GTSAM's own stopping rule
  (absolute or relative error decrease below 1e-5, or 100 iterations); its final values equal
  `optimize()`'s.
- **Scan/pose pairing.** Webots renders sensors at the end of a step with the poses set during it,
  so the scan read in tick n belongs to the pose written in tick n-1. DRIVE writes a pose every
  tick and marks every fifth one (`STEPS_PER_SCAN`) as a scan pose at the exact arc length
  `k * 0.8 m`; the scan read in the following tick is stored with that pose. `--auto-demo`
  verifies the pairing by running a staff ICP (helpers + `Pose3.Align`) between scans 10 and 11:
  a one-step lag would show as a 0.16 m bias.
- **Recording.** `np.savez_compressed` with `xyz` (3 x N float32), `offsets`, `poses` (N x 4 x 4,
  `world_T_lidar`), `times`, and a JSON `meta` string; `slam_logic.load_recording` returns clouds
  as float64 arrays and poses as `gtsam.Pose3`. The notebook's Section 6 reads the same file.
- **Metrics.** `trajectory_errors` gives the ATE (RMS of position errors against the recorded
  truth), the final drift, the max error and the loop gap of the estimate versus the truth;
  `icp_pair_error` compares `cloudb_T_clouda.inverse()` with the recorded `a_T_b`.
- **Loop closure.** The initial transform for `icp(clouds[179], clouds[0])` is the identity: the
  scenario assumes a place-recognition module announced "back at the start" (the true gap is
  0.37 m), which is what the open-loop estimate cannot know. The new factor is
  `BetweenFactorPose3(179, 0, cloudb_T_clouda.inverse(), ICP_NOISE)`; the graph is re-optimized
  from the same initial estimates with the notebook's Gauss-Newton parameters.

### Console formats

```
P6 WEBOTS READY | course=block (one city block, a 143 m lap, 180 scans) | student code: /abs/path/main.py | recording: /abs/path/webots_loop.npz (found) | mode=DRIVE
P6 RUN START | mode=DRIVE scans=180 speed=8.0 m/s -> /abs/path/webots_loop.npz
[DRIVE] scan 11/180 | t=1.0s | lidar at x=7.0 y=-15.0 yaw=0deg | 21312 points
DRIVE DONE course=block scans=180 loop_gap=0.37m saved=/abs/path/webots_loop.npz
P6 RUN START | mode=ICP pair=(10,11) init=identity points=21312/21290
ICP RESULT pair=(10,11) init=identity iterations=5 time=0.21s | estimated motion dx=.. dy=.. dyaw=..deg | true motion dx=.. dy=.. dyaw=..deg | error ..m ..deg
P6 RUN START | mode=SLAM scans=180 | running your construct_graph_and_initial_estimates() ...
SLAM DONE scans=180 time=58s | final drift ..m ..deg | ATE rmse ..m max ..m | loop gap est ..m vs true ..m
[SLAM] factors=180 | initial estimates (your ICP chain): final drift ..m, ATE rmse ..m | Gauss-Newton: 1 iteration(s), poses moved at most ..m
[POSES]   k   est x     est y   | true x    true y  | error        (every 20 scans and the last)
[CLOSE] loop-closure icp: 4 iterations, 0.3s | factors=181 | Gauss-Newton: 2 iteration(s)
CLOSE DONE | loop-closure ICP error ..m ..deg | final drift before ..m after ..m | ATE rmse before ..m after ..m
Run complete. Next: press G (green = truth + its map) and O (top view): doubled buildings = your drift. Then C closes the loop.
```

### Command-line and environment options (staff, tests)

`controllerArgs` on the `CAR` node, or the environment variable `CS3630_P6_CONTROLLER_ARGS`
(appended to the arguments, so the shipped world never needs editing):

| Option | Meaning |
|---|---|
| `--mode drive\|icp\|slam\|close` | start this mode immediately |
| `--recording PATH` | read (ICP/SLAM/CLOSE) or write (DRIVE) this file instead of `webots/recordings/webots_loop.npz` |
| `--student-code PATH` | import this module instead of `../../../main.py` (e.g. the solution) |
| `--points N`, `--speed M`, `--seed S`, `--no-map` | subsample scans, drive speed, which demo pair comes first, skip the map |
| `--auto-demo` | drive and record without student code, check the recording, print `PROJECT 6 WEBOTS SELF-TEST PASS`, quit |
| `--integration-test` | run `--mode` to completion, check the numbers against `INTEGRATION_LIMITS`, print `... INTEGRATION-TEST PASS (MODE)`, quit 0/1 |
| `--export-image PATH` | save the 3D view when the run completes |
| `--keys "D@1,I@40"` | press keys at scripted simulation times (with `--integration-test` the run verifies and quits after the last scripted key) |

### Running the self-tests

`instructor/tools/run_webots_tests.py` runs `demo icp slam close` headlessly (Webots
`--batch --minimize --stdout --stderr --mode=fast`), writing a temporary `runtime.ini` so Webots
uses the course interpreter, and `instructor/tools/test_controller_mock.py` runs the same
controller end to end on a fake `controller` package (`mock_webots.py`: synthetic buildings,
re-sampled surfaces, 2 cm noise) so the state machine, the threading, the recording format and the
console lines are tested without Webots. All four headless tests pass on both courses (2026-11-16). Note for
macOS 27.2: the R2025a binary cannot open its extern-controller TCP port there ("Port 1234 is
already in use" for every port); a current Webots build works.

## Tuning knobs (and why they are where they are)

- `slam_logic.LIDAR_LAYERS`, `LIDAR_HORIZONTAL_RESOLUTION`, `LIDAR_VERTICAL_FOV`, `LIDAR_NOISE`,
  `GROUND_Z_CUT`, `SCAN_PERIOD`, `SPEED`: see the table above before touching any of them, and run
  `analyze_recording.py --profile` on a fresh recording afterwards.
- `instructor/tools/make_world.py`: scenery; keep large convex or transparent objects away from
  the lane, keep relief on the facades.
- `project6_poseslam.MAP_POINTS_PER_SCAN`, `LIVE_SCAN_POINTS`, `ICP_POINTS`: drawing cost.
- `INTEGRATION_LIMITS`: the bounds the self-tests assert; re-record after any change above.
