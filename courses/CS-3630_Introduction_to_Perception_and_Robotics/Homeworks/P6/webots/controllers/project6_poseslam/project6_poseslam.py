"""Supplied Webots visualization controller for CS 3630 Project 6 (PoseSLAM with ICP).

Students do not modify this file. The Supervisor drives a car with a 128-layer
roof lidar around a closed city block, records the scans, and then runs the
student's `main.py` (the same file the notebook imports) on that recording,
live in the 3D view: ICP on a pair of scans, the full pose graph, and the loop
closure the Argo AI drive could never make.

Order of steps (the HUD step bar shows it: [x] done, [*] running, [>] next):
    D drive -> I/X icp -> S slam -> G truth + O top view to compare -> C closure

Modes (keyboard first, then controllerArgs / CS3630_P6_CONTROLLER_ARGS):
    D  DRIVE  one lap: the live scan in blue, recording saved to webots/recordings/
    I  ICP    your icp() on the next demo pair, animated iteration by iteration
    X  ICP    the same pair with a deliberately wrong initial transform
    S  SLAM   your construct_graph_and_initial_estimates() on the recording: the orange
              chain of initial estimates is built frustum by frustum with its map, then
              Gauss-Newton runs iteration by iteration (the pre-optimization chain stays dim)
    C  CLOSE  one loop-closure factor (your icp() between the last and first scan): the current
              estimate in magenta with the new factor drawn between its two ends, then the
              iterations that pull the loop shut
    G  show / hide the ground truth: the true trajectory (green frusta) and the true map
       (dim green points), to compare with your orange / magenta estimate
    L  show / hide the trajectory before the optimization (dim orange frusta: the ICP chain in
       SLAM, the open loop in CLOSE, where it stays on by itself)
    O  orthographic top view on / off      V  clean view (scenery and cars hidden) on / off
    M  show / hide the estimated map       R  clear the scene and park the car at the start

Flags (controllerArgs in the world, or the CS3630_P6_CONTROLLER_ARGS environment
variable so tests never edit the shipped world):
    --mode drive|icp|slam|close        start this mode immediately
    --recording PATH                   recording to read (ICP/SLAM/CLOSE) or write (DRIVE)
    --student-code PATH                import this module instead of ../../../main.py
    --points N                         subsample every recorded scan to at most N points
    --speed 8.0                        m/s along the loop
    --auto-demo                        DRIVE without student code, check the recording, exit 0/1
    --integration-test                 run --mode to completion, check the result, exit 0/1
    --export-image PATH                staff: save the 3D view when the run completes
    --keys "D@1,S@30"                  staff/tests: press keys at scripted simulation times
    --no-map                           do not draw the estimated map (faster)
    --top-view                         start in the orthographic top view (screenshots)
"""

import ctypes
import importlib.util
import math
import os
import shlex
import sys
import threading
import time
import traceback
from contextlib import suppress
from pathlib import Path

import numpy as np
from controller import Supervisor
from controller.wb import wb

sys.path.insert(0, str(Path(__file__).resolve().parent))
import slam_logic as sl  # noqa: E402

# Tests never edit the shipped world: extra arguments come from the environment.
sys.argv.extend(shlex.split(os.environ.get("CS3630_P6_CONTROLLER_ARGS", "")))
# The provided loops in main.py wrap their range in tqdm's trange; its progress bar would flood
# the Webots console (no carriage returns there), so it is silenced for the controller process.
os.environ.setdefault("TQDM_DISABLE", "1")

HUD_FONT = "Lucida Console"
HUD_SIZE = 0.05
HUD_COLOR = 0x101820
HUD_COLOR_CLEAN = 0xF2F2F2
LIVE_SCAN_POINTS = 6000  # points of the live scan drawn in DRIVE
ICP_POINTS = 6000  # points drawn per cloud in the ICP animation
MAP_POINTS_PER_SCAN = 350  # points of each scan kept in the estimated map
MAP_CHUNK_SCANS = 10  # scans per imported PointSet node while the chain is built
FRUSTUM_EVERY = 2  # one pose frustum per this many poses
CURSOR_SCALE = 2.2  # the current pose is a frustum this many times larger
BUILD_SCANS_PER_TICK = 3  # chain build-up speed
ICP_FRAME_SECONDS = 0.5  # simulated seconds per ICP iteration in the animation
ITERATION_SECONDS = 1.5  # simulated seconds per Gauss-Newton iteration in the animation
HOLD_SECONDS = 2.5  # pause on the initial estimates before optimizing

COLOR_TRUE = (0.15, 0.9, 0.35)
COLOR_TRUE_MAP = (0.12, 0.55, 0.25)  # the true map, dimmer than the frusta
COLOR_EST = (1.0, 0.6, 0.1)
COLOR_EST_DIM = (0.5, 0.32, 0.1)
COLOR_EST_MAP = (0.78, 0.46, 0.14)
COLOR_CLOSED = (0.95, 0.3, 0.9)
COLOR_CLOSED_MAP = (0.7, 0.3, 0.68)
COLOR_SCAN = (0.3, 0.75, 1.0)
COLOR_CLOUD_A = (1.0, 0.6, 0.1)
COLOR_CLOUD_B = (0.3, 0.6, 1.0)
COLOR_LINK = (0.95, 0.3, 0.9)

# The guided flow: numbered steps on HUD line 3, and what line 4 suggests next.  COMPARE is the
# "look at it" step: the truth (G) and the top view (O) both on after a SLAM run.
STEPS = (
    ("DRIVE", "D", "drive"),
    ("ICP", "I/X", "icp"),
    ("SLAM", "S", "slam"),
    ("COMPARE", "G+O", "compare"),
    ("CLOSE", "C", "closure"),
)
RUN_STATES = ("DRIVING", "ICP_ANIM", "WORKING", "BUILD", "HOLD", "OPTIMIZE")
TOGGLE_KEYS = "G truth  O top  L before  V clean  M map  R reset"
NOTICE_SECONDS = 4.0  # how long a refused key stays on HUD line 4
PHASES = {
    "SLAM": {"BUILD": 1, "HOLD": 2, "OPTIMIZE": 3},
    "CLOSE": {"HOLD": 1, "OPTIMIZE": 2, "COMPLETE": 3},
}

# Per-mode names the student module must provide (checked when a run starts, never fatal
# for the world: DRIVE works without any student code).
MODE_CONTRACT = {
    "DRIVE": (),
    "ICP": ("icp",),
    "SLAM": ("icp", "construct_graph_and_initial_estimates"),
    "CLOSE": ("icp", "construct_graph_and_initial_estimates"),
}

# Limits for --integration-test (recorded against main_sols.py and the staff recording).
INTEGRATION_LIMITS = {
    "ICP": {"max_translation_error": 0.25, "max_yaw_error_deg": 2.0},
    "SLAM": {"max_ate_rmse": 15.0},
    # One closure can only promise that the end of the chain snaps back to the start; with a
    # single factor and uniform noise the optimizer spreads the residual along the loop, so the
    # mid-loop error (and the ATE) may stay where it was.
    "CLOSE": {"max_final_after": 0.3, "max_ate_increase": 0.5},
}


def log(text):
    print(text, flush=True)


def argument_value(flag):
    if flag not in sys.argv:
        return None
    index = sys.argv.index(flag)
    if index + 1 >= len(sys.argv):
        raise RuntimeError(f"{flag} requires a value.")
    return sys.argv[index + 1]


def project_root():
    """The folder that holds main.py: webots/controllers/project6_poseslam/ -> up three."""
    return Path(__file__).resolve().parents[3]


def find_student_code():
    configured = argument_value("--student-code")
    if configured:
        path = Path(configured).expanduser()
        if not path.is_absolute():
            path = (Path.cwd() / path).resolve()
        return path
    student_module = project_root() / "main.py"
    if not student_module.is_file():
        raise RuntimeError(
            f"Project 6 main.py was not found beside the assignment notebook: {student_module}."
        )
    return student_module


def import_student_code(path):
    """Import the same student work used by the Jupyter notebook (and its helpers.py)."""
    if not path.is_file():
        raise RuntimeError(f"Student module does not exist: {path}")
    module_folder = str(path.parent)
    if module_folder not in sys.path:
        sys.path.insert(0, module_folder)
    spec = importlib.util.spec_from_file_location("cs3630_project6_student", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not create an import specification for {path}.")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def missing_contract(module, mode):
    missing = []
    for name in MODE_CONTRACT[mode]:
        value = getattr(module, name, None)
        if value is None or not callable(value):
            missing.append(name)
    return missing


class StudentCodeError(RuntimeError):
    """Raised when a student function fails or returns an invalid value."""


class SelfTestFailure(RuntimeError):
    """Raised when --auto-demo / --integration-test checks fail."""


# ---------------------------------------------------------------------------
# Node strings (everything drawn is imported with importMFNodeFromString)
# ---------------------------------------------------------------------------
def line_material(rgb):
    r, g, b = rgb
    return (
        f"Appearance {{ material Material {{ diffuseColor {r} {g} {b} emissiveColor {r} {g} {b} }} "
        f"}}"
    )


def point_set_string(points, rgb):
    """A Shape with a PointSet (points: (3, n) array in world coordinates).  Webots draws a
    PointSet only under the legacy Appearance/Material (it skips the node under a PBRAppearance)."""
    coords = " ".join(f"{x:.2f} {y:.2f} {z:.2f}," for x, y, z in points.T)
    return (
        f"Shape {{ appearance {line_material(rgb)} geometry PointSet {{ coord Coordinate {{ point "
        f"[ {coords} ] }} }} }}"
    )


def frusta_string(poses, rgb, length=0.9, half_w=0.45, half_h=0.28):
    """Wire-frame pyramids (apex at the lidar, base ahead of it) for a list of gtsam.Pose3."""
    points = []
    index = []
    for pose in poses:
        base = len(points)
        apex = pose.translation()
        corners = [
            pose.transformFrom(np.array([length, sy * half_w, sz * half_h]))
            for sy, sz in ((1, 1), (-1, 1), (-1, -1), (1, -1))
        ]
        points.append(apex)
        points.extend(corners)
        for i in range(1, 5):
            index += [base, base + i, -1]
        index += [base + 1, base + 2, base + 3, base + 4, base + 1, -1]
    coords = " ".join(f"{p[0]:.2f} {p[1]:.2f} {p[2]:.2f}," for p in points)
    idx = " ".join(str(i) for i in index)
    return (
        f"Shape {{ appearance {line_material(rgb)} geometry IndexedLineSet {{ "
        f"coord Coordinate {{ point [ {coords} ] }} coordIndex [ {idx} ] }} }}"
    )


def link_string(p0, p1, rgb, strands=7, spread=0.12):
    """A bundle of parallel lines between two world points (the loop-closure factor)."""
    p0 = np.asarray(p0, dtype=float)
    p1 = np.asarray(p1, dtype=float)
    points = []
    index = []
    for i in range(strands):
        off = np.array([0.0, 0.0, 0.2 + spread * i])
        points += [p0 + off, p1 + off]
        index += [2 * i, 2 * i + 1, -1]
    coords = " ".join(f"{p[0]:.2f} {p[1]:.2f} {p[2]:.2f}," for p in points)
    idx = " ".join(str(i) for i in index)
    return (
        f"Shape {{ appearance {line_material(rgb)} geometry IndexedLineSet {{ "
        f"coord Coordinate {{ point [ {coords} ] }} coordIndex [ {idx} ] }} }}"
    )


def sampled(poses, every=FRUSTUM_EVERY):
    out = list(poses[::every])
    if poses and poses[-1] is not out[-1]:
        out.append(poses[-1])
    return out


class PoseSlamDemo:
    def __init__(self):
        self.robot = Supervisor()
        self.time_step = int(self.robot.getBasicTimeStep())
        self.dt = self.time_step / 1000.0

        self.args_error = None
        try:
            self.args = sl.parse_args(sys.argv[1:])
        except (ValueError, SystemExit) as error:
            self.args_error = str(error)
            self.args = sl.parse_args([])
        sl.set_course(self.args.course)  # the world file passes --course; the block is the default
        self.auto_demo = self.args.auto_demo
        self.integration_test = self.args.integration_test
        self.self_test = self.auto_demo or self.integration_test
        self.key_script = sl.parse_key_script(self.args.keys)
        self.scripted_keys = bool(self.key_script)
        self.speed = self.args.speed
        self.show_map = not self.args.no_map

        self.lidar = self.robot.getDevice("lidar")
        self.lidar.enable(self.time_step)
        self.lidar.enablePointCloud()
        self.keyboard = self.robot.getKeyboard()
        self.keyboard.enable(self.time_step)

        self.self_node = self.robot.getSelf()
        self.translation_field = self.self_node.getField("translation")
        self.rotation_field = self.self_node.getField("rotation")
        self.ghost = self.robot.getFromDef("GHOST")
        self.ghost_translation = self.ghost.getField("translation") if self.ghost else None
        self.ghost_rotation = self.ghost.getField("rotation") if self.ghost else None
        self.ghost_shown = True
        self.groups = {}
        for name in ("SCAN", "MAP", "TRAILS", "PRE", "TRUTH", "LINK", "CURSOR"):
            node = self.robot.getFromDef(name)
            if node is not None:
                self.groups[name] = node.getField("children")
        self.imported = {name: [] for name in self.groups}

        # Clean view: scenery hidden from the viewpoint only (the lidar renders from its own node).
        # setVisibility on a Group does not reach PROTO robots inside it (the parked cars), so every
        # direct child of the groups is hidden on its own as well.
        self.viewpoint = self.robot.getFromDef("VIEWPOINT")
        self.hideable = []
        for d in ("SCENERY", "ROADS", "FLOOR"):
            node = self.robot.getFromDef(d)
            if node is None:
                continue
            self.hideable.append(node)
            try:
                children = node.getField("children")
                if children is not None:
                    self.hideable.extend(children.getMFNode(i) for i in range(children.getCount()))
            except Exception:  # noqa: BLE001  (a Floor has no children field)
                pass
        self.background_nodes = [
            n
            for n in (self.robot.getFromDef(d) for d in ("BACKGROUND", "BACKGROUND_LIGHT"))
            if n is not None
        ]
        self.root_children = self.robot.getRoot().getField("children")
        self.clean_view = False
        self.clean_nodes = []
        self.top_view = False
        self.saved_view = None
        self.truth_shown = False
        self.pre_poses = None  # the trajectory before the optimization (L toggles it)
        self.pre_shown = False

        # Recording (clouds + true poses) shared by every mode after DRIVE.
        self.recordings_dir = Path(__file__).resolve().parents[2] / "recordings"
        self.recording_path = (
            Path(self.args.recording).expanduser()
            if self.args.recording
            else self.recordings_dir / sl.DEFAULT_RECORDING
        )
        if not self.recording_path.is_absolute():
            self.recording_path = (Path.cwd() / self.recording_path).resolve()
        self.recording = None

        # DRIVE bookkeeping.
        self.drive_k = 0
        self.drive_tick = 0
        self.drive_clouds = []
        self.drive_poses = []
        self.drive_times = []
        self.pose_sent = None
        self.pending_scan_pose = None

        # ICP bookkeeping.
        self.icp_pairs = sl.seeded_pairs(self.args.seed)
        self.icp_next = 0
        self.icp_anim = None

        # SLAM bookkeeping.
        self.worker = None
        self.worker_result = None
        self.worker_error = None
        self.worker_label = ""
        self.after_worker = None
        self.graph = None
        self.initial = None
        self.chain_poses = None  # the student's initial estimates (ICP chain)
        self.est_poses = None  # the optimized estimate of the last SLAM run
        self.slam_errors = None
        self.before_close_errors = None  # the estimate CLOSE started from
        self.closed_poses = None
        self.closed_errors = None
        self.closure_error = None
        self.drive_gap = None
        self.anim = None  # the build / optimize animation in progress
        self.map_buffer = []
        self.frusta_buffer = []

        self.mode = None
        self.pending_mode = self.args.mode or "DRIVE"
        self.status = ""
        self.steps_done = {"DRIVE"} if self.recording_path.is_file() else set()
        self.notice_text = ""
        self.notice_until = 0.0
        self.deferred_quit = False
        self.done_line = ""
        self.hud_lines = {}
        self.state = "LOADING"
        self.state_started = 0.0
        self.auto_start_armed = self.args.mode is not None and not self.self_test
        self.export_done = False
        self.keys_down = frozenset()
        if self.ghost is not None and self.viewpoint is not None:
            self.hide_ghost()

        self.student_code = None
        self.student_code_path = None
        self.student_error = None
        if not self.auto_demo:
            try:
                self.student_code_path = find_student_code()
                self.student_code = import_student_code(self.student_code_path)
            except Exception as error:  # noqa: BLE001
                self.student_error = f"{type(error).__name__}: {error}"

        code_text = (
            str(self.student_code_path) if self.student_code_path else "none (self-test mode)"
        )
        log(
            f"P6 WEBOTS READY | course={sl.COURSE} ({sl.COURSES[sl.COURSE][4]}) | student "
            f"code: {code_text} | "
            f"recording: {self.recording_path} "
            f"({'found' if self.recording_path.is_file() else 'not recorded yet'}) | "
            f"mode={self.pending_mode}"
        )
        if self.student_code is not None:
            log("Webots will call your main.py: icp and construct_graph_and_initial_estimates.")
        elif self.student_error:
            log(f"STUDENT CODE ERROR: {self.student_error}")
            log(
                "DRIVE mode (D) still works without student code; fix main.py and press the "
                "mode key again."
            )
        if self.args_error:
            log(f"CONTROLLER ARGUMENT ERROR: {self.args_error} (using defaults)")
        if self.auto_demo:
            log(
                "Self-test mode enabled: driving one lap without student code and checking the "
                "recording."
            )
        elif self.integration_test:
            log(f"Integration-test mode enabled: running {self.pending_mode} to completion.")
        else:
            log(
                "Steps: D drive -> I/X icp -> S slam -> G truth + O top view to compare -> C "
                "closure. "
                "HUD bar: [x] done, [*] running, [>] next. Toggles: " + TOGGLE_KEYS
            )

    # ------------------------------------------------------------------
    # Generic helpers
    # ------------------------------------------------------------------
    def now(self):
        return self.robot.getTime()

    def transition(self, state):
        self.state = state
        self.state_started = self.now()

    def elapsed(self):
        return self.now() - self.state_started

    def quit(self, code):
        self.update_hud()
        for _ in range(10):
            if self.robot.step(self.time_step) == -1:
                break
        self.robot.simulationQuit(code)

    def write_car(self, pose):
        translation, rotation = sl.car_fields_from_lidar_pose(pose)
        self.translation_field.setSFVec3f(translation)
        self.rotation_field.setSFRotation(rotation)
        self.pose_sent = pose

    def write_ghost(self, pose):
        if self.ghost_translation is None:
            return
        translation, rotation = sl.car_fields_from_lidar_pose(pose)
        self.ghost_translation.setSFVec3f(translation)
        self.ghost_rotation.setSFRotation(rotation)
        if not self.ghost_shown:
            self.ghost.setVisibility(self.viewpoint, True)
            self.ghost_shown = True

    def hide_ghost(self):
        # Parked below the floor AND hidden from the viewpoint: the clean view removes the floor.
        if self.ghost_translation is not None:
            self.ghost_translation.setSFVec3f([0.0, 0.0, -5.0])
            self.ghost.setVisibility(self.viewpoint, False)
            self.ghost_shown = False

    def import_node(self, group, node_string):
        field = self.groups[group]
        field.importMFNodeFromString(-1, node_string)
        node = field.getMFNode(field.getCount() - 1)
        self.imported[group].append(node)
        return node

    def clear_group(self, group):
        for node in self.imported.get(group, []):
            with suppress(Exception):
                node.remove()
        self.imported[group] = []

    def notice(self, text, seconds=NOTICE_SECONDS):
        """A refused key or a hint that must be seen: console, and HUD line 4 for a few seconds."""
        log(text)
        self.notice_text = text
        self.notice_until = self.now() + seconds

    def clear_scene(self, keep_truth=False):
        for group in self.groups:
            if keep_truth and group == "TRUTH":
                continue
            self.clear_group(group)
        if not keep_truth:
            self.truth_shown = False
        self.pre_shown = False
        self.pre_poses = None
        self.map_buffer = []
        self.frusta_buffer = []
        self.hide_ghost()

    def cursor(self, pose, rgb):
        """The current pose: one large frustum (the cars are hidden in the clean view)."""
        if "CURSOR" not in self.groups:
            return
        self.clear_group("CURSOR")
        self.import_node(
            "CURSOR",
            frusta_string(
                [pose],
                rgb,
                length=0.9 * CURSOR_SCALE,
                half_w=0.45 * CURSOR_SCALE,
                half_h=0.28 * CURSOR_SCALE,
            ),
        )

    def set_clean_view(self, on):
        """Hide everything but the points, the frusta and the two cars; dark sky; white HUD."""
        if on == self.clean_view:
            return
        self.clean_view = on
        for node in self.hideable:
            node.setVisibility(self.viewpoint, not on)
        for node in (self.self_node, self.ghost):
            if node is not None:
                node.setVisibility(self.viewpoint, not on)
        if not on and self.ghost is not None and not self.ghost_shown:
            self.ghost.setVisibility(self.viewpoint, False)
        if on:
            for node in self.background_nodes:
                node.remove()
            self.background_nodes = []
            for text in (
                "Background { skyColor [ 0.05 0.05 0.08 ] }",
                (
                    "DirectionalLight { ambientIntensity 0.7 direction -0.3 -0.5 -1 intensity 1.0 "
                    "castShadows FALSE }"
                ),
            ):
                self.root_children.importMFNodeFromString(-1, text)
                self.clean_nodes.append(
                    self.root_children.getMFNode(self.root_children.getCount() - 1)
                )
            log("Clean view on (V toggles): scenery and cars hidden, only points and frusta.")
        else:
            for node in self.clean_nodes:
                node.remove()
            self.clean_nodes = []
            for text in (
                'TexturedBackground { texture "noon_cloudy_countryside" }',
                'TexturedBackgroundLight { texture "noon_cloudy_countryside" }',
            ):
                self.root_children.importMFNodeFromString(-1, text)
                self.background_nodes.append(
                    self.root_children.getMFNode(self.root_children.getCount() - 1)
                )
            log("Clean view off.")
        self.hud_lines = {}  # force a redraw in the other colour

    def set_top_view(self, on):
        """Orthographic view straight down on the block (north up), or back to the chase camera."""
        if on == self.top_view or self.viewpoint is None:
            return
        fields = {
            name: self.viewpoint.getField(name)
            for name in ("position", "orientation", "follow", "projection")
        }
        if on:
            self.saved_view = {
                "position": fields["position"].getSFVec3f(),
                "orientation": fields["orientation"].getSFRotation(),
                "follow": fields["follow"].getSFString() if fields["follow"] else "car",
                "projection": fields["projection"].getSFString()
                if fields["projection"]
                else "perspective",
            }
            if fields["follow"]:
                fields["follow"].setSFString("")
            if fields["projection"]:
                fields["projection"].setSFString("orthographic")
            # look along -z with +y (north) up: yaw 90 deg then pitch 90 deg
            rot = sl.gtsam.Rot3.Yaw(math.pi / 2).compose(sl.gtsam.Rot3.Pitch(math.pi / 2))
            axis, angle = rot.axisAngle()
            axis = axis.point3()
            fields["position"].setSFVec3f([0.0, 0.0, sl.TOP_VIEW_HEIGHT])
            fields["orientation"].setSFRotation(
                [float(axis[0]), float(axis[1]), float(axis[2]), float(angle)]
            )
            log("Top view on (O toggles): orthographic, north up, scroll to zoom.")
        else:
            saved = self.saved_view or {}
            if fields["projection"]:
                fields["projection"].setSFString(saved.get("projection", "perspective"))
            fields["position"].setSFVec3f(saved.get("position", [-12.0, -35.0, 30.0]))
            fields["orientation"].setSFRotation(
                saved.get("orientation", [-0.321, 0.567, 0.759, 1.282])
            )
            if fields["follow"]:
                fields["follow"].setSFString(saved.get("follow", "car"))
            log("Top view off.")
        self.top_view = on
        self.note_compare()

    def draw_truth(self):
        """The ground truth: green frusta and, unless the map is off, the true map in dim green."""
        self.clear_group("TRUTH")
        rec = self.recording
        if rec is None:
            return
        self.import_node("TRUTH", frusta_string(sampled(rec.poses), COLOR_TRUE))
        points = self.map_points(rec.poses) if self.show_map else None
        if points is not None:
            self.import_node("TRUTH", point_set_string(points, COLOR_TRUE_MAP))

    def set_truth_shown(self, on):
        if on == self.truth_shown:
            return
        self.truth_shown = on
        if on and self.recording is not None:
            self.draw_truth()
            log(
                "Ground-truth trajectory shown (green frusta) with the true map (dim green "
                "points); G hides them."
            )
        else:
            self.clear_group("TRUTH")
            if not on:
                log("Ground-truth trajectory hidden.")
        self.note_compare()

    def note_compare(self):
        """Step 4 (compare) is done once the truth and the top view are both on after a SLAM run."""
        if self.truth_shown and self.top_view and "SLAM" in self.steps_done:
            self.steps_done.add("COMPARE")

    def set_pre_shown(self, on):
        if on == self.pre_shown:
            return
        self.pre_shown = on
        self.clear_group("PRE")
        if on and self.pre_poses is not None:
            self.import_node("PRE", frusta_string(sampled(self.pre_poses), COLOR_EST_DIM))
            log("Trajectory before the optimization shown (dim orange frusta); L hides it.")
        elif not on:
            log("Trajectory before the optimization hidden.")

    def read_scan(self):
        """The current lidar point cloud as a (3, n) array in the lidar frame."""
        n = self.lidar.getNumberOfPoints()
        raw = ctypes.string_at(
            wb.wb_lidar_get_point_cloud(self.lidar._tag), n * sl.LIDAR_POINT_DTYPE.itemsize
        )
        cloud = sl.points_from_buffer(raw, n)
        return sl.subsample(cloud, self.args.points)

    def show_points(self, cloud, pose, rgb, max_points, clear=True):
        if clear:
            self.clear_group("SCAN")
        if cloud.shape[1] == 0:
            return
        self.import_node(
            "SCAN", point_set_string(pose.transformFrom(sl.subsample(cloud, max_points)), rgb)
        )

    def draw_trajectory(self, group, poses, rgb):
        """Frusta for a whole pose list, in one node (clears the group first)."""
        self.clear_group(group)
        self.import_node(group, frusta_string(sampled(poses), rgb))

    def map_points(self, poses):
        """Every other scan placed with the given poses (MAP_POINTS_PER_SCAN each), or None."""
        rec = self.recording
        if rec is None:
            return None
        chunks = [
            poses[k].transformFrom(sl.subsample(rec.clouds[k], MAP_POINTS_PER_SCAN))
            for k in range(0, len(poses), 2)
        ]
        return np.hstack(chunks) if chunks else None

    def draw_map(self, poses, rgb):
        """The estimated map: every other scan placed with the given poses, in one node."""
        self.clear_group("MAP")
        if not self.show_map:
            return
        points = self.map_points(poses)
        if points is not None:
            self.import_node("MAP", point_set_string(points, rgb))

    # ------------------------------------------------------------------
    # Student code
    # ------------------------------------------------------------------
    def require_student(self, mode):
        if not MODE_CONTRACT[mode]:
            return  # DRIVE needs no student code
        if self.student_code is None:
            raise StudentCodeError(self.student_error or "main.py could not be imported")
        missing = missing_contract(self.student_code, mode)
        if missing:
            raise StudentCodeError(f"main.py is missing {', '.join(missing)} for mode {mode}")

    def reload_student(self):
        if self.auto_demo:
            return
        try:
            self.student_code_path = find_student_code()
            self.student_code = import_student_code(self.student_code_path)
            self.student_error = None
            log(f"Re-imported {self.student_code_path}")
        except Exception as error:  # noqa: BLE001
            self.student_code = None
            self.student_error = f"{type(error).__name__}: {error}"
            log(f"STUDENT CODE ERROR: {self.student_error}")

    def require_recording(self):
        if self.recording is not None:
            return self.recording
        if not self.recording_path.is_file():
            raise StudentCodeError(
                f"no recording at {self.recording_path}: press D first to drive the lap and "
                f"record the scans"
            )
        self.recording = sl.load_recording(str(self.recording_path))
        if self.args.points:
            self.recording.clouds = [
                sl.subsample(c, self.args.points) for c in self.recording.clouds
            ]
        log(
            f"Loaded recording {self.recording_path.name}: {len(self.recording)} scans, "
            f"{int(np.mean([c.shape[1] for c in self.recording.clouds]))} points per scan on "
            f"average"
        )
        return self.recording

    def call_student(self, name, *args, **kwargs):
        function = getattr(self.student_code, name)
        try:
            return function(*args, **kwargs)
        except Exception as error:  # noqa: BLE001
            traceback.print_exc()
            raise StudentCodeError(f"{name}() raised {type(error).__name__}: {error}") from error

    def start_worker(self, label, target):
        """Run a (slow) student computation in a thread so the simulation keeps stepping."""
        self.worker_result = None
        self.worker_error = None
        self.worker_label = label

        def run():
            try:
                self.worker_result = target()
            except Exception as error:  # noqa: BLE001
                if not isinstance(error, StudentCodeError):
                    traceback.print_exc()
                self.worker_error = f"{type(error).__name__}: {error}"

        self.worker = threading.Thread(target=run, daemon=True)
        self.worker.start()

    # ------------------------------------------------------------------
    # Mode starts
    # ------------------------------------------------------------------
    def start_run(self, mode):
        try:
            self.require_student(mode)
            if mode == "DRIVE":
                self.start_drive()
            elif mode == "ICP":
                self.start_icp(poison=False)
            elif mode == "SLAM":
                self.start_slam()
            elif mode == "CLOSE":
                self.start_close()
        except StudentCodeError as error:
            self.fail_run(str(error))

    def fail_run(self, detail):
        self.after_worker = None
        self.student_error = detail
        self.done_line = f"STUDENT CODE ERROR: {detail}"
        log(self.done_line)
        if self.integration_test:
            raise SelfTestFailure(detail)
        self.transition("ERROR")

    def start_drive(self):
        self.mode = "DRIVE"
        self.clear_scene()
        self.set_clean_view(False)
        self.set_top_view(False)
        self.drive_k = 0
        self.drive_tick = 0
        self.drive_clouds = []
        self.drive_poses = []
        self.drive_times = []
        self.pending_scan_pose = None
        self.write_car(sl.lidar_pose(0.0))
        self.status = (
            f"DRIVE: one lap, recording a scan every {sl.SCAN_PERIOD:.1f} s; blue = what the "
            f"lidar sees right now"
        )
        log(
            f"P6 RUN START | mode=DRIVE scans={sl.N_SCANS} speed={self.speed:.1f} m/s -> "
            f"{self.recording_path}"
        )
        self.transition("DRIVING")

    def start_icp(self, poison):
        rec = self.require_recording()
        # I walks through the demo pairs; X repeats the pair of the last I so the two runs compare.
        if poison and self.icp_next > 0:
            pair = self.icp_pairs[(self.icp_next - 1) % len(self.icp_pairs)]
        else:
            pair = self.icp_pairs[self.icp_next % len(self.icp_pairs)]
            self.icp_next += 1
        a, b = pair
        clouda, cloudb = rec.clouds[a], rec.clouds[b]
        truth = rec.true_relative(a, b)
        if poison:
            init = sl.poisoned_initial_transform(truth)
            label = "poisoned({:.1f}m,{:.1f}m,{:.0f}deg)".format(*sl.ICP_POISON)
        else:
            init = sl.gtsam.Pose3()
            label = "identity"
        self.mode = "ICP"
        self.clear_scene()
        log(
            f"P6 RUN START | mode=ICP pair=({a},{b}) init={label} "
            f"points={clouda.shape[1]}/{cloudb.shape[1]}"
        )
        started = time.time()
        result = self.call_student("icp", clouda, cloudb, initial_transform=init)
        seconds = time.time() - started
        if not (
            isinstance(result, tuple)
            and len(result) == 2
            and isinstance(result[0], sl.gtsam.Pose3)
            and isinstance(result[1], list)
        ):
            raise StudentCodeError("icp() must return (gtsam.Pose3, list)")
        cloudb_T_clouda, series = result
        line = sl.format_icp_result(pair, label, len(series), cloudb_T_clouda, truth, seconds)
        self.icp_anim = {
            "pair": pair,
            "label": label,
            "pose_b": rec.poses[b],
            "cloudb": sl.subsample(cloudb, ICP_POINTS),
            "clouda": sl.subsample(clouda, ICP_POINTS),
            "series": series,
            "final": cloudb_T_clouda,
            "truth": truth,
            "frame": -1,
            "line": line,
            "errors": sl.icp_pair_error(cloudb_T_clouda, truth),
        }
        # The car parks at scan b's true pose; cloud b is drawn there in blue.
        self.set_clean_view(True)
        self.write_car(rec.poses[b])
        self.cursor(rec.poses[b], COLOR_CLOUD_B)
        self.import_node(
            "MAP",
            point_set_string(rec.poses[b].transformFrom(self.icp_anim["cloudb"]), COLOR_CLOUD_B),
        )
        self.status = f"ICP pair ({a},{b}): animating {len(series)} iterations"
        self.transition("ICP_ANIM")

    def start_slam(self):
        rec = self.require_recording()
        self.mode = "SLAM"
        self.clear_scene(keep_truth=True)
        label = self.mode
        log(
            f"P6 RUN START | mode={label} scans={len(rec)} | running your "
            f"construct_graph_and_initial_estimates()"
            " (this takes a while; the HUD shows the elapsed time)"
        )
        student = self.student_code
        prior = sl.prior_noise()
        noise = sl.icp_noise()
        n = len(rec)

        def work():
            started = time.time()
            graph, initial = student.construct_graph_and_initial_estimates(
                rec.poses[0], rec.clouds, prior, noise
            )
            if not isinstance(graph, sl.gtsam.NonlinearFactorGraph) or not isinstance(
                initial, sl.gtsam.Values
            ):
                raise StudentCodeError(
                    "construct_graph_and_initial_estimates() must return "
                    "(NonlinearFactorGraph, Values)"
                )
            if initial.size() != n:
                raise StudentCodeError(
                    f"initial estimates hold {initial.size()} poses for {n} scans"
                )
            final, iterates, errors = sl.optimize_iterates(graph, initial, n)
            return {
                "graph": graph,
                "initial": initial,
                "iterates": iterates,
                "errors": errors,
                "seconds": time.time() - started,
                "poses": iterates[-1],
            }

        self.start_worker(label, work)
        self.status = f"{label}: your pose graph is being built in the background"
        self.transition("WORKING")

    def start_close(self):
        rec = self.require_recording()
        if self.graph is None or self.est_poses is None:
            log("CLOSE needs a pose graph: running SLAM first.")
            self.start_slam()
            self.after_worker = "CLOSE"
            return
        self.mode = "CLOSE"
        self.clear_scene(keep_truth=True)
        student = self.student_code
        graph = self.graph
        initial = self.initial
        noise = sl.icp_noise()
        n = len(rec)
        log(
            f"P6 RUN START | mode=CLOSE | your icp() between scan {n - 1} and scan 0, one "
            f"BetweenFactor, re-optimize"
        )

        def work():
            started = time.time()
            # A place-recognition oracle says scan n-1 is back at the start, so the initial
            # guess for the loop-closure ICP is the identity (the true gap is below one scan
            # spacing).
            cloudb_T_clouda, series = student.icp(
                rec.clouds[n - 1], rec.clouds[0], initial_transform=sl.gtsam.Pose3()
            )
            a_T_b = sl.relative_from_icp(cloudb_T_clouda)
            closed_graph = sl.gtsam.NonlinearFactorGraph(graph)
            closed_graph.add(sl.gtsam.BetweenFactorPose3(n - 1, 0, a_T_b, noise))
            final, iterates, errors = sl.optimize_iterates(closed_graph, initial, n)
            return {
                "graph": closed_graph,
                "iterates": iterates,
                "errors": errors,
                "poses": iterates[-1],
                "closure": cloudb_T_clouda,
                "icp_iterations": len(series),
                "seconds": time.time() - started,
            }

        self.start_worker("CLOSE", work)
        self.status = "CLOSE: loop-closure ICP and re-optimization running"
        self.transition("WORKING")

    # ------------------------------------------------------------------
    # Per-state updates
    # ------------------------------------------------------------------
    def drive_tick_update(self):
        rec_n = sl.N_SCANS
        # The scan read now was rendered with the pose written in the previous tick.
        if self.pending_scan_pose is not None:
            cloud = self.read_scan()
            pose = self.pending_scan_pose
            self.pending_scan_pose = None
            k = self.drive_k
            self.drive_clouds.append(cloud)
            self.drive_poses.append(pose)
            self.drive_times.append(k * sl.SCAN_PERIOD)
            self.show_points(cloud, pose, COLOR_SCAN, LIVE_SCAN_POINTS)
            if k % 10 == 0 or k == rec_n - 1:
                log(sl.format_drive_step(k, rec_n, k * sl.SCAN_PERIOD, pose, cloud.shape[1]))
            self.drive_k += 1
            if self.drive_k >= rec_n:
                self.finish_drive()
                return
        self.drive_tick += 1
        s = self.drive_tick * self.speed * self.dt
        pose = sl.lidar_pose(s)
        self.write_car(pose)
        if self.drive_tick % sl.STEPS_PER_SCAN == 0 and self.drive_k < rec_n:
            pose = sl.lidar_pose(sl.scan_arclength(self.drive_k) if self.speed == sl.SPEED else s)
            self.write_car(pose)
            self.pending_scan_pose = pose
        self.status = (
            f"DRIVE: scan {self.drive_k}/{rec_n} | "
            f"{len(self.drive_clouds) and self.drive_clouds[-1].shape[1] or 0} points in the last "
            f"scan"
        )

    def finish_drive(self):
        poses = self.drive_poses
        gap = sl.translation_error(poses[-1], poses[0])
        meta = {
            "course": sl.COURSE,
            "speed": self.speed,
            "scan_period": sl.SCAN_PERIOD,
            "lidar_layers": sl.LIDAR_LAYERS,
            "lidar_horizontal_resolution": sl.LIDAR_HORIZONTAL_RESOLUTION,
            "lidar_noise": sl.LIDAR_NOISE,
            "world": sl.WORLD_FILES[sl.COURSE],
            "created": time.strftime("%Y-%m-%d %H:%M:%S"),
            "points_cap": self.args.points,
            "ground_cut": sl.GROUND_Z_CUT,
            "height_cut": sl.HEIGHT_CUT,
        }
        path = sl.save_recording(
            str(self.recording_path), self.drive_clouds, poses, self.drive_times, meta
        )
        self.recording = sl.Recording(self.drive_clouds, poses, self.drive_times, meta)
        self.graph = self.initial = self.est_poses = self.chain_poses = (
            None  # a new recording invalidates old graphs
        )
        self.slam_errors = self.closed_errors = None
        self.steps_done = {"DRIVE"}
        self.drive_gap = gap
        self.done_line = sl.format_drive_done(len(poses), path, gap)
        log(self.done_line)
        self.clear_group("SCAN")
        self.transition("COMPLETE")

    def icp_tick_update(self):
        anim = self.icp_anim
        frame = int(self.elapsed() / ICP_FRAME_SECONDS)
        total = len(anim["series"])
        if frame == anim["frame"]:
            return
        anim["frame"] = frame
        self.clear_group("SCAN")
        pose_b = anim["pose_b"]
        if frame < total:
            transformed = anim["series"][frame][0]
            if (
                isinstance(transformed, np.ndarray)
                and transformed.ndim == 2
                and transformed.shape[0] == 3
            ):
                self.import_node(
                    "SCAN",
                    point_set_string(
                        pose_b.transformFrom(sl.subsample(transformed, ICP_POINTS)), COLOR_CLOUD_A
                    ),
                )
            self.status = (
                f"ICP pair {anim['pair']}: iteration {frame + 1}/{total} (orange = your "
                f"transformed clouda, blue = cloudb)"
            )
        else:
            final = anim["final"].transformFrom(anim["clouda"])
            self.import_node("SCAN", point_set_string(pose_b.transformFrom(final), COLOR_CLOUD_A))
            self.done_line = anim["line"]
            log(anim["line"])
            self.steps_done.add("ICP")
            self.transition("COMPLETE")

    def working_tick_update(self):
        if self.worker is not None and self.worker.is_alive():
            self.status = (
                f"{self.worker_label}: running your code, {self.elapsed():.0f} s elapsed (console "
                f"shows nothing until it returns)"
            )
            return
        self.worker = None
        if self.worker_error is not None:
            self.fail_run(self.worker_error)
            return
        result = self.worker_result
        rec = self.recording
        n = len(rec)
        if self.mode == "SLAM":
            self.graph, self.initial = result["graph"], result["initial"]
            self.chain_poses = result["iterates"][0]
            self.est_poses = result["poses"]
            errors = sl.trajectory_errors(self.est_poses, rec.poses)
            chain_errors = sl.trajectory_errors(self.chain_poses, rec.poses)
            line = sl.format_slam_done(self.mode, n, errors, result["seconds"])
            log(line)
            log(
                f"[{self.mode}] factors={self.graph.size()} | initial estimates (your ICP "
                f"chain): final drift "
                f"{chain_errors['final_error']:.2f}m, ATE rmse {chain_errors['ate_rmse']:.2f}m "
                f"| Gauss-Newton: "
                f"{len(result['iterates']) - 1} iteration(s), poses moved at most "
                f"{sl.max_pose_move(result['iterates'][0], result['iterates'][-1]):.2f} m"
            )
            log(sl.format_pose_table(self.est_poses, rec.poses))
            self.slam_errors = errors
            self.done_line = line
            self.begin_build(result)
        elif self.mode == "CLOSE":
            self.closed_poses = result["poses"]
            before = sl.trajectory_errors(self.est_poses, rec.poses)
            after = sl.trajectory_errors(self.closed_poses, rec.poses)
            self.closure_error = sl.icp_pair_error(result["closure"], rec.true_relative(n - 1, 0))
            self.before_close_errors = before
            self.closed_errors = after
            line = sl.format_close_result(before, after, self.closure_error)
            log(
                f"[CLOSE] loop-closure icp: {result['icp_iterations']} iterations, "
                f"{result['seconds']:.1f}s | "
                f"factors={result['graph'].size()} | Gauss-Newton: "
                f"{len(result['iterates']) - 1} iteration(s)"
            )
            log(line)
            log(sl.format_pose_table(self.closed_poses, rec.poses))
            self.done_line = line
            self.begin_close_intro(result)

    # --- SLAM: build the chain, then optimize -------------------------------------------------
    def begin_build(self, result):
        """Animate the student's initial estimates: frusta and map grow along the chain."""
        self.set_clean_view(True)
        for group in ("SCAN", "MAP", "TRAILS", "PRE", "LINK"):
            self.clear_group(group)
        self.map_buffer = []
        self.frusta_buffer = []
        self.anim = {
            "iterates": result["iterates"],
            "errors": result["errors"],
            "k": 0,
            "iteration": 0,
            "color": COLOR_EST,
            "map_color": COLOR_EST_MAP,
        }
        self.pre_poses = result["iterates"][0]
        self.pre_shown = False
        self.clear_group("CURSOR")
        self.write_car(self.recording.poses[-1])
        self.status = (
            "Initial estimates: your ICP chain, pose by pose (orange frusta) with the map it "
            "implies"
        )
        log(
            "Building your initial estimates pose by pose; then Gauss-Newton runs iteration by "
            "iteration."
        )
        self.transition("BUILD")

    def build_tick_update(self):
        anim = self.anim
        chain = anim["iterates"][0]
        n = len(chain)
        rec = self.recording
        for _ in range(BUILD_SCANS_PER_TICK):
            k = anim["k"]
            if k >= n:
                break
            pose = chain[k]
            self.cursor(pose, anim["color"])
            if k % FRUSTUM_EVERY == 0 or k == n - 1:
                self.frusta_buffer.append(pose)
            if k % 2 == 0 and self.show_map:
                self.map_buffer.append(
                    pose.transformFrom(sl.subsample(rec.clouds[k], MAP_POINTS_PER_SCAN))
                )
            last = k == n - 1
            if len(self.frusta_buffer) >= 6 or last:
                self.import_node("TRAILS", frusta_string(self.frusta_buffer, anim["color"]))
                self.frusta_buffer = []
            if (len(self.map_buffer) >= MAP_CHUNK_SCANS or last) and self.map_buffer:
                self.import_node(
                    "MAP", point_set_string(np.hstack(self.map_buffer), anim["map_color"])
                )
                self.map_buffer = []
            anim["k"] += 1
        if anim["k"] >= n:
            gap = sl.translation_error(chain[-1], chain[0])
            self.status = (
                f"Initial estimates done: the chain ends {gap:.2f} m from where it started "
                f"(truth {sl.translation_error(rec.poses[-1], rec.poses[0]):.2f} m). "
                f"Gauss-Newton next."
            )
            self.transition("HOLD")
        else:
            self.status = f"Initial estimates: pose {anim['k']}/{n} of your ICP chain"

    def hold_tick_update(self):
        if self.elapsed() >= HOLD_SECONDS:
            self.begin_optimize()

    def begin_optimize(self):
        """Show the pre-optimization trajectory dim while the live estimate moves per iteration;
        it is hidden again when the optimization is done (L brings it back)."""
        anim = self.anim
        self.pre_shown = False
        self.set_pre_shown(True)
        anim["iteration"] = 0
        anim["next_at"] = self.now()
        self.transition("OPTIMIZE")

    def optimize_tick_update(self):
        anim = self.anim
        if self.now() < anim["next_at"]:
            return
        iterates, errors = anim["iterates"], anim["errors"]
        total = len(iterates) - 1
        i = anim["iteration"] + 1
        if i > total:
            self.finish_optimize()
            return
        anim["iteration"] = i
        anim["next_at"] = self.now() + ITERATION_SECONDS
        poses = iterates[i]
        moved = sl.max_pose_move(iterates[i - 1], poses)
        anim["last_move"] = moved
        self.draw_trajectory("TRAILS", poses, anim["color"])
        self.draw_map(poses, anim["map_color"])
        self.cursor(poses[-1], anim["color"])
        if self.mode == "CLOSE":
            self.clear_group("LINK")
            self.import_node(
                "LINK", link_string(poses[-1].translation(), poses[0].translation(), COLOR_LINK)
            )
        self.status = (
            f"Gauss-Newton iteration {i}/{total}: graph error {errors[i - 1]:.3g} -> "
            f"{errors[i]:.3g}, "
            f"poses moved at most {moved:.2f} m"
        )
        log(f"[{self.mode}] {self.status}")

    def finish_optimize(self):
        anim = self.anim
        total = len(anim["iterates"]) - 1
        moved = sl.max_pose_move(anim["iterates"][0], anim["iterates"][-1])
        anim["moved_total"] = moved
        self.clear_group("LINK")
        self.steps_done.add(self.mode)
        if self.mode == "CLOSE":
            # the open loop (dim orange, the L layer) stays on screen next to the magenta closed
            # loop
            note = (
                "The closure pulled the loop shut: magenta = closed loop, dim orange = the "
                "open loop it started "
                "from (L hides it). G shows the truth, O the top view."
            )
        else:
            self.set_pre_shown(False)
            if moved < 0.05:
                note = (
                    "A chain of odometry factors is already consistent: Gauss-Newton has "
                    "nothing to trade off, "
                    "so the optimized poses are your initial estimates. Press G and O to "
                    "compare them with the truth."
                )
            else:
                note = (
                    f"Done after {total} iteration(s); poses moved at most {moved:.2f} m. Press G "
                    f"and O to compare with the truth."
                )
        log(note)
        self.status = note
        self.transition("COMPLETE")

    # --- CLOSE: the open loop, the two end scans and the factor, then the iterations ----------
    def begin_close_intro(self, result):
        rec = self.recording
        n = len(rec)
        self.set_clean_view(True)
        for group in ("SCAN", "MAP", "TRAILS", "PRE", "LINK"):
            self.clear_group(group)
        self.anim = {
            "iterates": result["iterates"],
            "errors": result["errors"],
            "k": n,
            "iteration": 0,
            "color": COLOR_CLOSED,
            "map_color": COLOR_CLOSED_MAP,
        }
        open_loop = result["iterates"][0]
        self.pre_poses = open_loop
        self.pre_shown = False
        self.draw_trajectory("TRAILS", open_loop, COLOR_CLOSED)
        self.draw_map(open_loop, COLOR_CLOSED_MAP)
        self.import_node(
            "LINK", link_string(open_loop[-1].translation(), open_loop[0].translation(), COLOR_LINK)
        )
        self.write_car(rec.poses[0])
        self.cursor(open_loop[-1], COLOR_CLOSED)
        gap = sl.translation_error(open_loop[-1], open_loop[0])
        self.status = (
            f"Your estimate before the closure: the chain ends {gap:.2f} m from where it "
            f"started. The magenta bundle "
            f"is the new factor your icp produced between scan {n - 1} and scan 0. "
            f"Gauss-Newton next."
        )
        self.transition("HOLD")

    # ------------------------------------------------------------------
    # Keyboard
    # ------------------------------------------------------------------
    def read_keyboard(self):
        down = set()
        key = self.keyboard.getKey()
        while key != -1:
            down.add(key & 0xFFFF)
            key = self.keyboard.getKey()
        for key in sorted(down - set(self.keys_down)):
            self.handle_key(key)
        self.keys_down = frozenset(down)

    def press_scripted_keys(self):
        while self.key_script and self.now() >= self.key_script[0][0]:
            _, key = self.key_script.pop(0)
            log(f"[KEYS] pressing {key} at t={self.now():.1f}s")
            self.handle_key(ord(key), scripted=True)
        if self.deferred_quit and not self.key_script:
            # --integration-test waited for the scripted keys: verify and quit on the next tick
            self.deferred_quit = False
            self._complete_handled = False

    def handle_key(self, key, scripted=False):
        if self.state in ("LOADING",) or (self.self_test and not scripted):
            return
        if key >= ord("a"):
            key -= 32
        busy = self.state in RUN_STATES
        self.auto_start_armed = False
        if key == ord("R"):
            if self.state == "WORKING":
                self.notice("R ignored while your code is running; wait for it to return.")
                return
            self.reset_scene()
            return
        if key == ord("V"):
            self.set_clean_view(not self.clean_view)
            return
        if key == ord("O"):
            self.set_top_view(not self.top_view)
            return
        if key == ord("G"):
            if self.recording is None:
                try:
                    self.require_recording()  # an existing recording file is enough
                    self.steps_done.add("DRIVE")
                except StudentCodeError as error:
                    self.notice(f"G: {error}")
                    return
            self.set_truth_shown(not self.truth_shown)
            return
        if key == ord("L"):
            if self.pre_poses is None:
                self.notice(
                    "L needs a finished SLAM or CLOSE run (it shows the trajectory the "
                    "optimization started from)."
                )
                return
            self.set_pre_shown(not self.pre_shown)
            return
        if key == ord("M"):
            self.show_map = not self.show_map
            if not self.show_map:
                self.clear_group("MAP")
            elif (
                self.state == "COMPLETE"
                and self.anim is not None
                and self.mode in ("SLAM", "CLOSE")
            ):
                self.draw_map(self.anim["iterates"][-1], self.anim["map_color"])
            if self.truth_shown:
                self.draw_truth()
            log(f"Map display {'on' if self.show_map else 'off'}")
            return
        mode = {
            ord("D"): "DRIVE",
            ord("I"): "ICP",
            ord("X"): "ICP_POISON",
            ord("S"): "SLAM",
            ord("C"): "CLOSE",
        }.get(key)
        if mode is None:
            return
        if busy:
            what = {
                "WORKING": "your code is running (wait for it to return)",
                "DRIVING": "the drive is in progress (R stops it)",
                "ICP_ANIM": "the ICP animation is playing (R stops it)",
            }.get(self.state, f"the {self.mode} animation is playing (R stops it)")
            self.notice(f"{chr(key)} ignored: {what}")
            return
        if self.state == "ERROR" or self.student_error:
            self.reload_student()
        if mode == "ICP_POISON":
            try:
                self.require_student("ICP")
                self.start_icp(poison=True)
            except StudentCodeError as error:
                self.fail_run(str(error))
            return
        self.start_run(mode)

    def reset_scene(self):
        self.clear_scene()
        self.set_clean_view(False)
        self.set_top_view(False)
        self.mode = None
        self.icp_anim = None
        self.anim = None
        self.done_line = ""
        self.after_worker = None
        self.notice_text = ""
        self.write_car(sl.lidar_pose(0.0))
        self.transition("IDLE")
        self.status = self.next_hint()
        log("Reset: scene cleared, car parked at the start. " + self.status)

    # ------------------------------------------------------------------
    # Self-tests
    # ------------------------------------------------------------------
    def verify_auto_demo(self):
        rec = self.recording
        if len(rec) != sl.N_SCANS:
            raise SelfTestFailure(f"recorded {len(rec)} scans, expected {sl.N_SCANS}")
        sizes = [c.shape[1] for c in rec.clouds]
        if min(sizes) < 1000:
            raise SelfTestFailure(f"a scan has only {min(sizes)} points")
        gap = sl.translation_error(rec.poses[-1], rec.poses[0])
        if gap >= sl.SCAN_SPACING:
            raise SelfTestFailure(f"loop gap {gap:.2f} m is not below one scan spacing")
        # Staff ICP (helpers + Pose3.Align) between two consecutive scans must recover the true
        # motion: this catches a scan/pose pairing error (a one-step lag shows as a 0.16 m bias).
        sys.path.insert(0, str(project_root()))
        import helpers  # noqa: E402

        a, b = 10, 11
        clouda, cloudb = rec.clouds[a], rec.clouds[b]
        truth = rec.true_relative(a, b)
        bTa = sl.gtsam.Pose3()
        for _ in range(25):
            moved = bTa.transformFrom(clouda)
            paired = helpers.assign_closest_pairs_KDTree(moved, cloudb)
            new = helpers.estimate_transform(clouda, paired)
            done = new.equals(bTa, 1e-3)
            bTa = new
            if done:
                break
        t_err, yaw_err = sl.icp_pair_error(bTa, truth)
        log(
            f"[DEMO] staff ICP on scans ({a},{b}): error {t_err:.3f} m {yaw_err:.2f} deg "
            f"against the recorded poses "
            f"(true motion {truth.x():.3f} m forward)"
        )
        if t_err > 0.10 or yaw_err > 1.0:
            raise SelfTestFailure(
                f"staff ICP error {t_err:.3f} m / {yaw_err:.2f} deg: scans and poses are not "
                f"consistent"
            )
        log(
            f"PROJECT 6 WEBOTS SELF-TEST PASS: {len(rec)} scans recorded, "
            f"{int(np.mean(sizes))} points per scan, "
            f"loop gap {gap:.2f} m, scans consistent with poses"
        )

    def verify_integration(self):
        mode = self.mode
        limits = INTEGRATION_LIMITS.get(mode, {})
        if mode == "ICP":
            t_err, yaw_err = self.icp_anim["errors"]
            if t_err > limits["max_translation_error"] or yaw_err > limits["max_yaw_error_deg"]:
                raise SelfTestFailure(
                    f"ICP error {t_err:.3f} m / {yaw_err:.2f} deg exceeds the limit"
                )
        elif mode == "SLAM":
            errors = self.slam_errors
            if (
                errors is None
                or not math.isfinite(errors["ate_rmse"])
                or errors["ate_rmse"] > limits["max_ate_rmse"]
            ):
                raise SelfTestFailure(
                    f"{mode} ATE rmse {errors and errors['ate_rmse']} exceeds the limit"
                )
        elif mode == "CLOSE":
            after, before = self.closed_errors, self.before_close_errors or self.slam_errors
            if after is None or before is None:
                raise SelfTestFailure("CLOSE finished without errors to compare")
            if after["final_error"] > limits["max_final_after"]:
                raise SelfTestFailure(
                    f"final drift after the loop closure is {after['final_error']:.2f} m "
                    f"(limit {limits['max_final_after']})"
                )
            if after["ate_rmse"] > before["ate_rmse"] + limits["max_ate_increase"]:
                raise SelfTestFailure(
                    f"ATE rose from {before['ate_rmse']:.2f} to {after['ate_rmse']:.2f} m "
                    f"after the loop closure"
                )
        elif mode == "DRIVE":
            self.verify_auto_demo()
        log(f"PROJECT 6 WEBOTS INTEGRATION-TEST PASS ({mode})")

    def export_image_if_requested(self):
        if self.args.export_image and not self.export_done:
            self.export_done = True
            self.update_hud()
            self.robot.simulationSetMode(self.robot.SIMULATION_MODE_REAL_TIME)
            for _ in range(15):
                if self.robot.step(self.time_step) == -1:
                    return
            self.robot.exportImage(self.args.export_image, 95)
            log(f"Exported viewport image to {self.args.export_image}")

    # ------------------------------------------------------------------
    # HUD
    # ------------------------------------------------------------------
    def hud(self, line_id, text):
        text = text[:170]
        if self.hud_lines.get(line_id) == text:
            return
        self.hud_lines[line_id] = text
        self.robot.setLabel(
            line_id,
            text,
            0.01,
            0.02 + 0.04 * line_id,
            HUD_SIZE,
            HUD_COLOR_CLEAN if self.clean_view else HUD_COLOR,
            0.0,
            HUD_FONT,
        )

    def phase_line(self):
        """Line 1 of the HUD while a pose graph is built and optimized (and when CLOSE is done):
        which phase of three, which step."""
        anim = self.anim or {}
        total = max(len(anim.get("iterates", [])) - 1, 0)
        step = PHASES.get(self.mode, PHASES["SLAM"]).get(self.state, 3)
        head = f"STEP {step} of 3 | "
        if self.state == "BUILD":
            n = len(anim["iterates"][0]) if anim else 0
            return (
                head + f"initial estimates: pose {min(anim.get('k', 0), n)}/{n} of your ICP chain"
            )
        if self.state == "HOLD":
            wait = max(HOLD_SECONDS - self.elapsed(), 0)
            if self.mode == "CLOSE" and anim:
                open_loop = anim["iterates"][0]
                gap = sl.translation_error(open_loop[-1], open_loop[0])
                return head + (
                    f"your open loop (magenta) ends {gap:.2f} m from its start; the bundle is "
                    f"the new factor "
                    f"from your icp | Gauss-Newton in {wait:.0f} s"
                )
            return head + (
                f"initial estimates complete; Gauss-Newton starts in {wait:.0f} s ({total} "
                f"iteration(s) to show)"
            )
        if self.state == "COMPLETE":
            before, after = self.before_close_errors, self.closed_errors
            if before and after:
                return head + (
                    f"CLOSE done after {total} Gauss-Newton iteration(s): final drift "
                    f"{before['final_error']:.2f} -> "
                    f"{after['final_error']:.2f} m | ATE rmse {before['ate_rmse']:.2f} -> "
                    f"{after['ate_rmse']:.2f} m | compare L and G"
                )
            return head + f"CLOSE done after {total} Gauss-Newton iteration(s)"
        i = anim.get("iteration", 0)
        errors = anim.get("errors", [])
        if i == 0:
            return head + (
                f"Gauss-Newton iteration 0/{total}: graph error {errors[0]:.3g}"
                if errors
                else "Gauss-Newton"
            )
        return head + (
            f"Gauss-Newton iteration {i}/{total}: graph error {errors[i - 1]:.3g} -> "
            f"{errors[i]:.3g}"
            f" | poses moved up to {anim.get('last_move', 0.0):.2f} m"
        )

    def next_step(self):
        """The step to suggest: the first one not done after the last one done (so after S the bar
        points at G+O even when the ICP demo was skipped), else the first one not done, else
        None."""
        modes = [mode for mode, _, _ in STEPS]
        done = [i for i, mode in enumerate(modes) if mode in self.steps_done]
        start = max(done) + 1 if done else 0
        for mode in modes[start:] + modes[:start]:
            if mode not in self.steps_done:
                return mode
        return None

    def step_bar(self):
        """HUD line 3: [x] done, [*] running, [>] suggested next, [ ] to do, then the toggles."""
        running = self.mode if self.state in RUN_STATES else None
        nxt = self.next_step()
        parts = []
        for number, (mode, key, name) in enumerate(STEPS, start=1):
            if mode in self.steps_done:
                mark = "[x]"
            elif mode == running:
                mark = "[*]"
            elif mode == nxt:
                mark = "[>]"
            else:
                mark = "[ ]"
            parts.append(f"{mark} {number} {key} {name}")
        return "  ".join(parts) + "   " + TOGGLE_KEYS

    def next_hint(self):
        """HUD line 4 when nothing is running: what to press next, and why."""
        rec_name = self.recording_path.name
        if self.state == "COMPLETE" and self.mode == "CLOSE":
            return (
                "Done: magenta = closed loop, dim orange = the open loop it started from (L "
                "hides it). "
                "G adds the truth, O the top view."
            )
        if self.state == "COMPLETE" and self.mode == "SLAM":
            return (
                "Next: press G (green = truth + its map) and O (top view): doubled buildings = "
                "your drift. "
                "Then C closes the loop."
            )
        if self.state == "COMPLETE" and self.mode == "ICP" and self.icp_anim is not None:
            seen = min(self.icp_next, len(self.icp_pairs))
            if self.icp_anim["label"] == "identity" and seen < len(self.icp_pairs):
                return (
                    f"Next: I again (demo pair {seen + 1} of {len(self.icp_pairs)}), X (this "
                    f"pair with a bad initial guess), "
                    "then S (your pose graph on the whole lap)."
                )
            if self.icp_anim["label"] == "identity":
                return (
                    "Next: X (this pair with a bad initial guess), then S (your pose graph on the "
                    "whole lap)."
                )
            return "Next: S (your pose graph on the whole lap). I / X repeat the ICP demo."
        if self.state == "COMPLETE" and self.mode == "DRIVE":
            n = len(self.recording) if self.recording is not None else sl.N_SCANS
            gap = f", loop gap {self.drive_gap:.2f} m" if self.drive_gap is not None else ""
            return (
                f"Next: press I (your icp on a pair of the scans you just recorded). Recorded {n} "
                f"scans{gap}."
            )
        nxt = self.next_step()
        if nxt == "DRIVE":
            return (
                "Next: press D to drive one lap and record the scans "
                f"({sl.N_SCANS * sl.SCAN_PERIOD:.0f} s of simulation; no student code needed)."
            )
        if nxt == "ICP":
            return (
                f"Recording found ({rec_name}): press I (your icp on a pair of your scans), or D "
                f"to drive a fresh lap."
            )
        if nxt == "SLAM":
            return (
                "Next: press S (your pose graph on the whole lap: initial estimates, then "
                "Gauss-Newton)."
            )
        if nxt == "COMPARE":
            return (
                "Next: press G (truth, green) and O (top view) to compare your map with the true "
                "one. Then C."
            )
        if nxt == "CLOSE":
            return (
                "Next: press C (one loop-closure factor from your icp between the last and the "
                "first scan)."
            )
        return (
            "All steps done. Compare with G (truth), O (top view), L (open loop); D records a "
            "fresh lap."
        )

    def update_hud(self):
        mode = self.mode or self.pending_mode
        rec_text = (
            f"{len(self.recording)} scans"
            if self.recording is not None
            else ("file found" if self.recording_path.is_file() else "none yet (press D)")
        )
        self.hud(
            0, f"P6 POSESLAM | {sl.COURSE} | mode {mode} | {self.state} | recording: {rec_text}"
        )
        if self.state == "DRIVING":
            x, y, yaw = sl.pose_xyyaw(self.pose_sent) if self.pose_sent else (0, 0, 0)
            self.hud(
                1,
                (
                    f"scan {self.drive_k}/{sl.N_SCANS} | lidar x={x:.1f} y={y:.1f} "
                    f"yaw={math.degrees(yaw):.0f}"
                ),
            )
        elif self.icp_anim is not None and self.mode == "ICP":
            a = self.icp_anim
            t_err, yaw_err = a["errors"]
            self.hud(
                1,
                (
                    f"ICP pair {a['pair']} init={a['label']} | {len(a['series'])} iterations | "
                    f"error vs truth {t_err:.3f} m {yaw_err:.2f} deg"
                ),
            )
        elif (
            self.mode in ("SLAM", "CLOSE")
            and self.state in ("BUILD", "HOLD", "OPTIMIZE")
            or self.mode == "CLOSE"
            and self.state == "COMPLETE"
        ):
            self.hud(1, self.phase_line())
        elif self.mode == "SLAM" and self.state == "COMPLETE":
            errors = self.slam_errors
            anim = self.anim or {}
            total = max(len(anim.get("iterates", [])) - 1, 0)
            if errors:
                text = (
                    f"SLAM done after {total} Gauss-Newton iteration(s): final drift "
                    f"{errors['final_error']:.2f} m | "
                    f"ATE rmse {errors['ate_rmse']:.2f} m | loop gap est "
                    f"{errors['loop_gap_est']:.2f} m vs true {errors['loop_gap_true']:.2f} m"
                )
                if anim.get("moved_total", 1.0) < 0.05:
                    text += " | moved 0.00 m: a plain chain is already consistent"
                self.hud(1, text)
        elif self.mode == "DRIVE" and self.state == "COMPLETE" and self.recording is not None:
            gap = f", loop gap {self.drive_gap:.2f} m" if self.drive_gap is not None else ""
            self.hud(
                1, f"recorded {len(self.recording)} scans{gap} | saved {self.recording_path.name}"
            )
        elif self.state == "WORKING":
            self.hud(1, f"{self.worker_label}: your code is running ({self.elapsed():.0f} s)")
        else:
            self.hud(1, "")
        if self.student_code is not None and not self.student_error:
            self.hud(2, f"student code: {self.student_code_path.name} imported")
        else:
            self.hud(2, f"STUDENT CODE: {self.student_error or 'none (self-test)'}"[:170])
        self.hud(3, self.step_bar())
        if self.notice_text and self.now() < self.notice_until:
            status = self.notice_text
        elif self.state == "ERROR":
            status = f"STUDENT CODE ERROR: {self.student_error}"
        elif self.state in ("COMPLETE", "IDLE"):
            status = self.next_hint()
        else:
            status = self.status
        self.hud(4, status)
        if self.mode == "ICP":
            legend = "blue = cloudb (where the car is) | orange = your transformed clouda"
        elif self.mode == "SLAM":
            legend = (
                "orange frusta = your poses (large = current), orange points = their map | "
                "green = truth + true map (G) | dim orange = before optimization (L)"
            )
        elif self.mode == "CLOSE":
            legend = (
                "magenta frusta + map = your closed loop, bundle = the closure factor | "
                "dim orange frusta = the open loop (L) | green = truth + true map (G)"
            )
        else:
            legend = "blue points = what the lidar sees right now"
        self.hud(5, legend)

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------
    def tick(self):
        self.press_scripted_keys()
        self.read_keyboard()

        if self.state == "LOADING":
            self.write_car(sl.lidar_pose(0.0))
            if self.auto_demo:
                self.pending_mode = "DRIVE"
            if self.args.top_view:
                self.set_top_view(True)
            self.transition("IDLE")
            if not self.self_test and not self.auto_start_armed:
                self.status = self.next_hint()
        elif self.state == "IDLE":
            if self.self_test:
                self.start_run(self.pending_mode)
            elif self.auto_start_armed and self.elapsed() >= 0.5:
                self.auto_start_armed = False
                self.start_run(self.pending_mode)
        elif self.state == "DRIVING":
            self.drive_tick_update()
        elif self.state == "ICP_ANIM":
            self.icp_tick_update()
        elif self.state == "WORKING":
            self.working_tick_update()
        elif self.state == "BUILD":
            self.build_tick_update()
        elif self.state == "HOLD":
            self.hold_tick_update()
        elif self.state == "OPTIMIZE":
            self.optimize_tick_update()
        elif self.state == "COMPLETE":
            if not getattr(self, "_complete_handled", False):
                self._complete_handled = True
                if self.after_worker == "CLOSE" and self.mode == "SLAM":
                    self.after_worker = None
                    self.start_run("CLOSE")
                    return
                if self.auto_demo:
                    self.verify_auto_demo()
                    self.export_image_if_requested()
                    self.quit(0)
                elif self.integration_test and self.key_script:
                    log(
                        f"Run complete; {len(self.key_script)} scripted key press(es) still "
                        f"pending."
                    )
                    self.deferred_quit = True
                elif self.integration_test:
                    self.verify_integration()
                    self.export_image_if_requested()
                    self.quit(0)
                else:
                    self.export_image_if_requested()
                    log("Run complete. " + self.next_hint())
        elif self.state == "ERROR":
            pass

        if self.state != "COMPLETE":
            self._complete_handled = False
        self.update_hud()

    def run(self):
        while self.robot.step(self.time_step) != -1:
            try:
                self.tick()
            except SelfTestFailure as error:
                log(f"PROJECT 6 WEBOTS SELF-TEST FAIL: {error}")
                self.quit(1)
                return
            except Exception as error:  # noqa: BLE001
                traceback.print_exc()
                self.student_error = f"{type(error).__name__}: {error}"
                log(f"CONTROLLER ERROR: {self.student_error}")
                if self.self_test:
                    self.quit(1)
                    return
                self.transition("ERROR")


if __name__ == "__main__":
    PoseSlamDemo().run()
