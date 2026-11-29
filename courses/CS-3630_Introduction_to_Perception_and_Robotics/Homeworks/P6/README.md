# CS 3630 Project 6 (Fall 2026): PoseSLAM with ICP

Iterative Closest Points and pose-graph optimization with GTSAM, on 180 lidar scans from an Argo AI
self-driving car. This is Chapter 6 of [roboticsbook.org](https://www.roboticsbook.org). New this
year: after you finish the code, a robotaxi-style car in Webots records its own lidar scans around a city block and
your `main.py` localizes it and finally closes the loop.

## 1. Set up (once)

You need a conda environment like the one from Projects 2 and 3. Windows users: `gtsam` has no
Windows wheels, use WSL as in the earlier projects.

```bash
conda create -n cs3630_p6 python=3.12
conda activate cs3630_p6
python -m pip install -r requirements.txt
python -c "import numpy, gtsam, gtbook, sklearn, plotly; print('Project 6 imports OK')"
```

Then open `CS3630Proj6.ipynb` with the `cs3630_p6` kernel (VS Code or JupyterLab). We do not
support Colab for this assignment. Keep the folder exactly as you unzipped it: `main.py`,
`helpers.py`, `project6_assets/lidar/` (the 180 scans, 227 MB) and `webots/` must stay together.

## 2. Work on the project

- **All the code you write goes in `main.py`**, between the `START OF YOUR CODE` /
  `END OF YOUR CODE` markers of each of the 7 TODOs. Do not change function signatures and do not
  add helper functions outside the markers: the autograder keeps only what is between the markers.
  The staff code you call (`helpers.assign_closest_pairs_KDTree`, `helpers.estimate_transform`,
  the given poses of Task 1) is in `helpers.py`.
- **The notebook explains each step and checks your work.** It imports `main.py` with
  `%autoreload 2`, so save `main.py` and re-run a check cell; no kernel restart needed.
- **Run all checks at once** from a terminal: `python -m pytest project6_test.py -q`.
- **Answer the `Reflection Questions`** (they are in the notebook and in `project6_report.pptx`).

## 3. Webots (Section 6)

After Task 5, follow [`webots/STUDENT_SETUP_AND_NAVIGATION.md`](webots/STUDENT_SETUP_AND_NAVIGATION.md).
In short: point Webots' *Python command* preference at your `cs3630_p6` interpreter, open
`webots/worlds/project6_poseslam.wbt`, press Run, click the 3D view, and follow the step bar on the
HUD (`[x]` done, `[>]` next; the line under it names the key to press):

| Step | Key | What it shows |
|---|---|---|
| 1 | `D` | DRIVE: the car drives one lap of the block with the live scan in blue; scans and true poses are recorded |
| 2 | `I` / `X` | ICP: your `icp` on a pair of your scans, animated, with a good / a deliberately bad initial transform |
| 3 | `S` | SLAM: your initial estimates built pose by pose (orange frusta and map), then Gauss-Newton iteration by iteration |
| 4 | `G` + `O` | compare: the ground truth (green frusta and the true map in dim green) in an orthographic top view, against your orange map |
| 5 | `C` | CLOSE: your open loop in magenta with the loop-closure factor from your `icp` between its ends, then the iterations that pull the loop shut; the open loop stays on in dim orange |
| | `L` / `V` / `M` / `R` | the trajectory before the optimization on or off / clean view on or off / maps on or off / clear the scene |

A second, longer course (`webots/worlds/project6_district.wbt`, 283 m, 356 scans) uses the same keys
and shows how drift grows with the length of the route; it has no report questions.

Keep the `webots/` folder next to `main.py`: the controller finds your code by that relative path.
Report questions 5.1, 5.2 and 5.3 ask for console lines and screenshots from these modes, and
Section 6 of the notebook runs the same pipeline on the recording.

## 4. Submit

Released Wednesday, November 18, 2026. **Due Thursday, December 3, 2026, 11:59 pm** on Gradescope (both
assignments; the course late policy applies). Individual assignment: see the collaboration policy at the top of
the notebook.

| Assignment | File | Points |
|---|---|---|
| Project 6 code | `main.py` (exactly that name) | 50 + 2 extra credit, autograded |
| Project 6 report | `project6_report.pptx` exported to PDF, every question assigned to its page | 53 |

## 5. Files

| File | Purpose |
|---|---|
| `main.py` | your code (the only file you edit and submit) |
| `helpers.py` | provided staff code: scan reader, KD-tree correspondences, `estimate_transform`, the given poses of Task 1 |
| `CS3630Proj6.ipynb` | the guided notebook with explanations, demos and checks |
| `project6_test.py` | the sanity checks the notebook runs (`pytest`-able) |
| `project6_report.pptx` | the report template |
| `project6_assets/lidar/` | the 180 Argo AI scans (`.ply`) |
| `requirements.txt` | Python dependencies |
| `webots/` | the Webots world, the controller that imports your `main.py`, the recording it writes, and the guides |
