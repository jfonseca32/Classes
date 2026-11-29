# Project 6 in Webots: setup and navigation

This folder puts your PoseSLAM code on a car. A Prius with a 128-layer lidar puck on its roof drives one lap
of a city block in Webots and records what it sees; then the controller **imports your `main.py` and
calls your functions live** on that recording: ICP on a pair of scans, the pose graph of the whole
lap, and a loop closure. Nothing here is autograded. Report questions 5.1, 5.2
and 5.3 ask for console lines and screenshots from it, and Section 6 of the notebook reads the same
recording.

## 1. Before you start

- Finish Tasks 1 to 5 of the notebook first. Each Webots mode calls a few of your `main.py`
  functions (table in section 4 below); a mode whose functions are missing or crash shows
  `STUDENT CODE ERROR` in the console and on the HUD, and the other modes still work. DRIVE needs
  no student code at all.
- You installed **Webots R2025a** in Project 1B. Keep that version: the world and every model in
  it are pinned to R2025a. (macOS 27 users: R2025a has a start-up bug there; see the last item of
  the troubleshooting list in section 6.)
- Keep this `webots/` folder **next to `main.py`**, exactly as shipped. The controller finds your
  code by walking up from `webots/controllers/project6_poseslam/` to the folder that holds `main.py`
  and `helpers.py`. Do not move, rename or copy the world elsewhere.

## 2. Point Webots at your Python

`main.py` imports NumPy, GTSAM, gtbook, scikit-learn and tqdm at module scope, so Webots must run
the same interpreter you use for the notebook (the `cs3630_p6` environment). Print its path:

```bash
conda activate cs3630_p6
python -c "import numpy, gtsam, gtbook, sklearn; print('Project 6 imports OK')"
python -c "import sys; print(sys.executable)"
```

Then in Webots: **Tools > Preferences** (macOS: **Webots > Preferences**) > **General** > **Python
command** > paste the full path printed above > OK. Restart Webots. This is the same step as in
Projects 1B, 2 and 3, just with the `cs3630_p6` path. (WSL users: Webots runs inside WSL, as before.)

## 3. Open the world and run

1. **File > Open World...** > `webots/worlds/project6_poseslam.wbt`. The first open downloads the
   official Webots models (roads, cars, trees, textures) from GitHub and caches them; later opens
   are instant.
2. Press the **Run** (play) button. The console should show
   `P6 WEBOTS READY | course=block (...) | student code: /.../main.py | recording: ... (not recorded yet) | mode=DRIVE`.
   If it says `STUDENT CODE ERROR: ...` instead, read section 6.
3. **Click once inside the 3D view** so it has keyboard focus, then press `D`. The car drives the
   lap (18 s of simulation, about half a minute of real time); the blue points are what the lidar
   sees at that moment. When `DRIVE DONE` appears in the console, the recording is saved in
   `webots/recordings/`. The fourth HUD line is the **step bar**: `[x] 1 D drive  [>] 2 I/X icp ...`.
   Follow the `[>]`, and read the line under it: it names the next key and what it will show.
4. The camera follows the car. Left-drag orbits, right-drag pans, scroll zooms; **View > Restore
   Viewpoint** brings it back. Press `M` if the map slows your computer down.

## 4. The steps and the keys

The HUD walks you through five steps (`[x]` done, `[*]` running, `[>]` next); the toggles work at any time.

| Step | Key | What happens | Your `main.py` functions it calls |
|---|---|---|---|
| 1 | `D` | **DRIVE.** One lap; 180 scans and the true lidar poses are recorded to `webots/recordings/webots_loop.npz`. Only the live scan (blue) is drawn. Press again for a fresh recording. | none |
| 2 | `I` | **ICP.** Your ICP on the next demo pair of scans (10-11 on a straight, 28-29 in a corner, 80-90 eight metres apart). The scenery disappears, the car parks at the second scan; blue = cloudb, orange = your transformed clouda, one animation frame per ICP iteration; the console compares the implied motion with the true one. | `icp` |
| 2 | `X` | **ICP** on the same pair again with a deliberately wrong initial transform (2 m, 1 m, 25 degrees off). | `icp` |
| 3 | `S` | **SLAM.** Your `construct_graph_and_initial_estimates` on all 180 scans (the HUD counts the seconds while it runs). Then the show, with the scenery and the car hidden: STEP 1, your initial estimates appear pose by pose as orange frusta with the map they imply; STEP 2, a pause on the result; STEP 3, Gauss-Newton one iteration every 1.5 s, with the chain it started from left dim. For a plain chain nothing moves, and the HUD says why: a chain of odometry factors is already consistent. | `construct_graph_and_initial_estimates`, `icp` |
| 4 | `G` + `O` | **Compare.** `G` shows the ground truth: the true trajectory as green frusta and the true map as dim green points. `O` switches to the orthographic view straight down on the block, north up (scroll to zoom; press again for the chase camera). Doubled walls between the orange map and the dim green one, and orange frusta ending far from the green ones, are your drift. | |
| 5 | `C` | **CLOSE.** Your `icp` between scan 179 and scan 0 becomes one more between factor. STEP 1: your open loop in magenta (frusta and map) with a magenta bundle of lines between its two ends, the new factor; STEP 2: the Gauss-Newton iterations pull the loop shut; STEP 3: done, and the open loop stays on screen in dim orange next to the magenta closed loop. | `icp` |
| | `L` | Show / hide the trajectory the optimization started from (dim orange frusta): the ICP chain after SLAM, the open loop after CLOSE (on by itself). | |
| | `V` | Clean view on / off: scenery and car hidden, dark sky, only points and frusta. ICP, SLAM and CLOSE switch it on by themselves; `D` and `R` switch it off. | |
| | `M` | Show / hide the maps (the estimate's and, with `G`, the true one); off = faster. | |
| | `R` | Clear the scene and park the car at the start (the step bar keeps what you have done). | |

Mode keys are refused while a drive, a computation or an animation is in progress; the HUD's fifth
line says so for a few seconds. `R` aborts a drive or an animation; nothing can stop a computation
until your code returns. After an error, the mode key itself re-imports `main.py`.

**Reading the picture.** The last HUD line is the legend of the current mode. Blue is the live
scan (DRIVE) or cloudb (ICP). Orange is your estimate in SLAM: the frusta are your poses,
the large frustum is the current one, the orange points are the scans placed with those poses (the
map SLAM builds). Magenta is the same in CLOSE, and the magenta bundle is the loop-closure factor.
`G` adds the ground truth in green: the true frusta and, dimmer, the true map, so doubled walls
between your map and the true one are plain to see. `L` adds the trajectory the optimization started
from in dim orange; after `C` it is on by itself, the open loop next to the magenta closed loop. A
frustum is a pose: its apex is where the lidar was, it opens towards where the car was heading.

## 5. What to put in the report

Copy console lines from the Webots console (select, Ctrl/Cmd-C). The lines the questions ask for:

```
DRIVE DONE course=block scans=180 loop_gap=0.37m saved=/.../webots/recordings/webots_loop.npz
ICP RESULT pair=(10,11) init=identity iterations=9 time=0.41s | estimated motion dx=0.794 dy=0.002 dyaw=-0.02deg | true motion dx=0.800 dy=0.000 dyaw=0.00deg | error 0.010m 0.02deg
ICP RESULT pair=(10,11) init=poisoned(2.0m,1.0m,25deg) iterations=25 time=1.1s | ... | error 1.8m 21deg
SLAM DONE scans=180 time=9s | final drift 1.29m 2.0deg | ATE rmse 0.74m max 1.29m | loop gap est 1.09m vs true 0.37m
[POSES]   k   est x     est y   | true x    true y  | error
[POSES]   0     0.00   -15.00  |    0.00   -15.00 | 0.00m
CLOSE DONE | loop-closure ICP error 0.013m 0.01deg | final drift before 1.29m after 0.02m | ATE rmse before 0.74m after 0.49m
```

(These are the staff solution's numbers on the shipped world; yours depend on your implementation.)
Screenshots must show the HUD (mode, state) and the scene; any run is valid evidence except one
whose HUD shows `STUDENT CODE ERROR`.

## 6. Troubleshooting

- **`STUDENT CODE ERROR: No module named 'gtsam'` (or `sklearn`, `gtbook`, `tqdm`).** Webots is
  running a different Python than your notebook. Redo section 2 with the exact path from
  `sys.executable`, restart Webots.
- **`STUDENT CODE ERROR: Project 6 main.py was not found ...`.** The `webots/` folder is not next
  to `main.py`. Restore the shipped layout.
- **`STUDENT CODE ERROR: main.py is missing icp for mode ICP`.** That mode needs a function you have
  not implemented yet. DRIVE still works. Fix `main.py` and press the mode key again (it re-imports your file).
- **`no recording at ...: press D first`.** ICP/SLAM/CLOSE need a recording; drive the lap first.
- **A mode raises inside your code** (traceback in the console, HUD shows `ERROR`). Fix `main.py`
  and press the mode key again (it re-imports your file; `R` only clears the scene).
- **SLAM takes many minutes.** Your `icp` is probably not warm-started with `initial_transform`, or
  never stops early. The notebook's Task 4 has the same symptom. The HUD keeps counting; `R` is
  ignored until your code returns (the HUD says so).
- **With `G` and `O` the orange frusta end far from the green ones, or the orange and the dim green
  maps show doubled walls.** That is your estimate drifting; it is what question 5.2 is about. Press
  `C` to see the loop closure fix it.
- **`ModuleNotFoundError: No module named 'controller'`.** You ran `project6_poseslam.py` from a
  terminal. It only runs inside Webots.
- **The view is a strange close-up or sideways.** Webots saved a per-user view file
  (`.project6_poseslam.wbproj`) from an earlier session. **View > Restore Viewpoint**; or delete
  that hidden file next to the world.
- **First load is slow / grey placeholders.** The models are downloading; wait for the console to
  settle. If a download fails, check your network and reload the world.
- **Keys do nothing.** Click inside the 3D view first so it has keyboard focus.
- **On macOS 27, Webots prints `Port ... already in use` for every port and no controller ever
  starts.** A Webots bug on macOS 27 (cyberbotics/webots issue 6977, fixed in October 2026), not a
  project problem. Install the macOS build attached to the newest *nightly build* at
  https://github.com/cyberbotics/webots/releases (`webots-R2025a.dmg` under the latest
  `nightly_...` entry). It still reports R2025a, opens the same worlds, and is what the staff
  tested with.
- **Webots crashes while the world is loading.** Do not click the toolbar or the 3D view until
  the console has settled after opening a world; then reopen it. (A Webots quirk during asset
  downloads.)

## 7. A second course: the district (optional, no report questions)

`webots/worlds/project6_district.wbt` is the same simulation on a lap twice as long (283 m, 356
scans, 70 m straights with a two-row inner block). Same keys, same controller, same `main.py`; the
recording goes to `webots/recordings/webots_district.npz` so the block's recording is kept. The
point of the longer lap is global drift: the ICP chain is just as accurate per step, so by the end
of the lap the estimate is further off (about 2.5 m against 1.3 m on the block, for the staff
solution) and the map in the top view (`O`) shows doubled buildings;
one loop closure (`C`) still pulls the whole lap back into place. Run SLAM (`S`) here after the block if you want to see the difference the length of the
route makes; nothing in the report asks about it.
