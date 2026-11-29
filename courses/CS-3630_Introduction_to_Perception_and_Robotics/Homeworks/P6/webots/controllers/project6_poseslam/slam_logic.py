"""Pure-Python logic for the CS 3630 Project 6 Webots world.

This module deliberately does NOT import the Webots ``controller`` package so
it can be unit-tested with plain pytest, imported by the world generator, and
imported by the notebook to load a recording.  Everything that is not Webots
I/O lives here: the closed loop the car drives, the scan schedule, the lidar
point-cloud buffer decoding, the recording file format, the ground-truth
comparisons (ICP pair error, trajectory drift, loop gap), the pose-graph
optimizer settings (identical to the notebook's), the controller's
command-line parser, and the console line formats students paste into the
report.

Frames.  The world frame is Webots' (x east, y north, z up).  Every pose in a
recording is the pose of the LIDAR, ``world_T_lidar`` as a ``gtsam.Pose3``;
every cloud is a ``(3, n)`` array in that lidar frame (x forward, y left, z
up), exactly the convention of the Argo AI scans in the notebook.  The student
functions therefore run unchanged on both datasets.
"""

import argparse
import json
import math
import os
from collections import namedtuple

import gtsam
import numpy as np

# ---------------------------------------------------------------------------
# The courses.  A course is a start pose and a list of (length, curvature) segments driven in
# order (curvature in 1/m, positive = left turn, 0 = straight); every course is closed and
# centred on the origin, starts on a straight heading east, and is driven once.  The block and
# the district are rounded rectangles (driven counter-clockwise from the middle of the south
# straight); the superblock is an L-shaped loop with one right turn and an S-bend.  All courses
# share the world generator and the controller; `set_course` selects one and rebinds the loop
# constants below (the world file passes `--course` to the controller).
# ---------------------------------------------------------------------------
CourseSpec = namedtuple(
    "CourseSpec", "straight_x straight_y radius top_view_height blurb start segments"
)


def rect_segments(lx, ly, r):
    """A rounded rectangle, counter-clockwise from the middle of the south straight."""
    quarter = math.pi / 2 * r
    return (
        (lx / 2, 0.0),
        (quarter, 1 / r),
        (ly, 0.0),
        (quarter, 1 / r),
        (lx, 0.0),
        (quarter, 1 / r),
        (ly, 0.0),
        (quarter, 1 / r),
        (lx / 2, 0.0),
    )


def rect_course(lx, ly, r, top_view_height, blurb):
    return CourseSpec(
        lx, ly, r, top_view_height, blurb, (0.0, -(ly / 2 + r), 0.0), rect_segments(lx, ly, r)
    )


def superblock_segments(W=160.0, H=110.0, w=70.0, h=50.0, R=13.0, R2=16.0, Rs=35.0, bend_deg=20.0):
    """An L-shaped superblock, counter-clockwise: outer box W x H with its north-east quadrant
    (w x h) cut out (a park), left corners of radius R, the one right turn around the park corner
    of radius R2, and an S-bend of radius Rs and angle bend_deg on the west leg.  Five left turns,
    one right, two opposite bends; the loop closes by construction."""
    bend = math.radians(bend_deg)
    d = 2 * Rs * (1 - math.cos(bend))  # lateral jog of the S-bend (west)
    s_len = 2 * Rs * math.sin(bend)  # its extent along the leg
    quarter = math.pi / 2
    return (
        ((W + d) / 2 - R, 0.0),  # half of the south leg
        (quarter * R, 1 / R),  # SE corner
        ((H - h) - 2 * R, 0.0),  # east leg
        (quarter * R, 1 / R),
        (w - R - R2, 0.0),  # the shelf west, park on the right
        (quarter * R2, -1 / R2),  # the one right turn, around the park corner
        (h - R2 - R, 0.0),  # inner north leg, park on the right
        (quarter * R, 1 / R),
        ((W - w) - 2 * R, 0.0),  # north leg, the longest clean straight
        (quarter * R, 1 / R),  # NW corner
        (36.0, 0.0),  # upper west leg
        (bend * Rs, -1 / Rs),  # S-bend out
        (bend * Rs, 1 / Rs),  # S-bend back
        ((H - 2 * R) - s_len - 36.0, 0.0),  # lower west leg
        (quarter * R, 1 / R),  # SW corner
        ((W + d) / 2 - R, 0.0),
    )  # back to the start


COURSES = {
    "block": rect_course(30.0, 10.0, 10.0, 140.0, "one city block, a 143 m lap, 180 scans"),
    "district": rect_course(
        70.0,
        34.0,
        12.0,
        250.0,
        "a long lap around a district, 283 m, 356 scans: more drift for the closure to fix",
    ),
    "superblock": CourseSpec(
        None,
        None,
        None,
        400.0,
        (
            "an L-shaped superblock with a park: 510 m, 639 scans, five left turns, one right, an "
            "S-bend"
        ),
        (0.0, -55.0, 0.0),
        superblock_segments(),
    ),
}
DEFAULT_COURSE = "block"
COURSE = DEFAULT_COURSE
COURSE_SPEC = COURSES[COURSE]
COURSE_START = COURSE_SPEC.start
LOOP_STRAIGHT_X = 30.0  # rounded-rectangle courses only (None otherwise): east/west straights
LOOP_STRAIGHT_Y = 10.0  # north/south straights
LOOP_RADIUS = 10.0  # corner radius of the centerline
LOOP_PERIMETER = 2 * LOOP_STRAIGHT_X + 2 * LOOP_STRAIGHT_Y + 2 * math.pi * LOOP_RADIUS
TOP_VIEW_HEIGHT = 140.0

SPEED = 8.0  # m/s along the loop (about 18 mph)
SCAN_PERIOD = 0.1  # s between scans (10 Hz, like the Argo dataset)
SCAN_SPACING = SPEED * SCAN_PERIOD
# One full loop plus the scan that lands just past the start, so the last scan
# and the first scan see the same place (the loop-closure pair).
N_SCANS = int(math.ceil(LOOP_PERIMETER / SCAN_SPACING)) + 1

# Car and lidar geometry (ToyotaPriusSimple: robot origin at the rear axle, 0.4 m up; roof
# sensor slot at (1.1, 0, 1.3) in the robot frame; the lidar puck sits on a low roof rack, its
# centre 0.15 m above the slot, i.e. 1.85 m above the road.  Higher mounts were tried: at 2.15 m
# the pitch bias of the point-to-point ICP came back (more roof planes in view), so the puck stays
# low.)
CAR_Z = 0.4
LIDAR_IN_CAR = (1.1, 0.0, 1.45)
LIDAR_HEIGHT = CAR_Z + LIDAR_IN_CAR[2]
# Points inside this box (lidar frame) are the car's own body and roof rig: dropped from every scan.
EGO_BOX = ((-2.4, 3.0), (-1.3, 1.3), (-2.8, 0.6))
# Ground removal: points below this height in the lidar frame (0.35 m above the road, i.e. the
# road, the sidewalks and the curbs) are dropped from every scan.  A spinning lidar samples the
# ground in rings centred on the sensor; those rings look identical from one scan to the next,
# so point-to-point ICP matches ring to ring and votes for 'no motion'.  On the first Webots
# recording this shortened every 0.80 m step to about 0.63 m (a 22 % scale error that would
# have dominated the drift); without the ground the same ICP is accurate to 1 cm.
GROUND_Z_CUT = -(LIDAR_HEIGHT - 0.35)
# Height cut (lidar frame): points above this are dropped, so the top of every scan is a
# world-fixed plane (HEIGHT_CUT + LIDAR_HEIGHT above the ground) instead of the lidar's upper
# field-of-view edge.  That edge is a sensor-fixed curve on anything taller than it reaches, and
# when the car approaches a tall facade diagonally (a corner exit) it slides down the wall from one
# scan to the next; a point-to-point ICP reads that as the car rolling and dropping (1.8 deg and
# 0.47 m in one step on the district course, then kept by the warm start for the whole straight).
HEIGHT_CUT = 4.0
LIDAR_MAX_RANGE = 70.0
LIDAR_LAYERS = 128
LIDAR_HORIZONTAL_RESOLUTION = 900
LIDAR_VERTICAL_FOV = (
    1.00  # +-29 deg: roof edges of the (<= 9 m) buildings stay inside the scan beyond 13 m
)
LIDAR_NOISE = 0.0007  # Webots: std dev as a fraction of maxRange (0.0007 * 70 m = 5 cm)
BASIC_TIME_STEP_MS = 20  # WorldInfo.basicTimeStep; SCAN_PERIOD is an exact multiple (5 steps)
STEPS_PER_SCAN = int(round(SCAN_PERIOD * 1000 / BASIC_TIME_STEP_MS))

# Pose-graph settings: identical to the notebook (Task 4).
PRIOR_SIGMAS = np.array([1e-6, 1e-6, 1e-6, 1e-4, 1e-4, 1e-4])
ICP_SIGMAS = np.array([1e-6, 1e-6, 1e-6, 1e-4, 1e-4, 1e-4])
OPT_RELATIVE_ERROR_TOL = 1e-5
OPT_ABSOLUTE_ERROR_TOL = 1e-5  # GaussNewtonParams default; the notebook leaves it untouched
OPT_MAX_ITERATIONS = 100

# ICP demo pairs (scan indices), chosen from the scan schedule: consecutive scans
# on the first straight, consecutive scans inside the first corner, and two scans
# eight metres apart on the long north straight (block: (10, 11), (28, 29), (80, 90)).
# (ICP_PAIRS is computed from the course by _icp_pairs below.)
# Initial guess used by the "poisoned" ICP demo (X key): the true relative motion
# plus this offset (metres, metres, degrees).
ICP_POISON = (2.0, 1.0, 25.0)

DEFAULT_RECORDING = "webots_loop.npz"
RECORDING_NAMES = {
    "block": "webots_loop.npz",
    "district": "webots_district.npz",
    "superblock": "webots_superblock.npz",
}
WORLD_FILES = {
    "block": "project6_poseslam.wbt",
    "district": "project6_district.wbt",
    "superblock": "project6_superblock.wbt",
}
MODES = ("DRIVE", "ICP", "SLAM", "CLOSE")
DEMO_SEED = 3630


# ---------------------------------------------------------------------------
# Loop geometry
# ---------------------------------------------------------------------------
def wrap_angle(angle):
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def _cos_sin(angle):
    """cos and sin, exact at multiples of pi/2 so axis-aligned courses compile to exact
    coordinates."""
    k = round(angle / (math.pi / 2))
    if abs(angle - k * math.pi / 2) < 1e-12:
        return (1.0, 0.0, -1.0, 0.0)[k % 4], (0.0, 1.0, 0.0, -1.0)[k % 4]
    return math.cos(angle), math.sin(angle)


def compile_segments(start, segments):
    """Integrate (length, curvature) segments from the start pose into the centerline pieces
    `loop_pose` walks: (length, "line", ((x0, y0), yaw)) or (length, "arc", ((cx, cy), start_angle,
    radius, sign)) with sign +1 for a left turn and -1 for a right turn."""
    x, y, yaw = start
    out = []
    for length, curvature in segments:
        if abs(curvature) < 1e-12:
            out.append((length, "line", ((x, y), wrap_angle(yaw))))
            c, s_ = _cos_sin(yaw)
            x, y = x + length * c, y + length * s_
            continue
        sign = 1.0 if curvature > 0 else -1.0
        r = 1.0 / abs(curvature)
        c, s_ = _cos_sin(yaw)
        cx, cy = x - sign * r * s_, y + sign * r * c  # the centre is on the inside of the turn
        a0 = wrap_angle(yaw - sign * math.pi / 2)
        out.append((length, "arc", ((cx, cy), a0, r, sign)))
        a1 = a0 + sign * length / r
        c1, s1 = _cos_sin(a1)
        x, y, yaw = cx + r * c1, cy + r * s1, yaw + sign * length / r
    return out


def _icp_pairs():
    """The three demo pairs for the current course: consecutive scans on the first straight,
    consecutive scans nine scans into the first turn, and two scans eight metres apart on the
    longest straight (block: (10, 11), (28, 29), (80, 90))."""
    first_turn = int(math.ceil(SEGMENTS[0][0] / SCAN_SPACING))
    longest, longest_start, s = -1.0, 0.0, 0.0
    for i, (length, kind, _) in enumerate(SEGMENTS):
        if kind == "line" and 0 < i < len(SEGMENTS) - 1 and length > longest:
            longest, longest_start = length, s
        s += length
    k1 = int(math.ceil(longest_start / SCAN_SPACING))
    return [(10, 11), (first_turn + 9, first_turn + 10), (k1 + 9, k1 + 19)]


def set_course(name):
    """Select a course: rebinds the loop constants, the scan count, the demo pairs and the
    default recording name.  Called by the controller from `--course` and by make_world."""
    global COURSE, COURSE_SPEC, COURSE_START, LOOP_STRAIGHT_X, LOOP_STRAIGHT_Y, LOOP_RADIUS
    global LOOP_PERIMETER, N_SCANS, SEGMENTS, ICP_PAIRS, DEFAULT_RECORDING, TOP_VIEW_HEIGHT
    if name not in COURSES:
        raise ValueError(f"unknown course {name!r}; choose from {', '.join(COURSES)}")
    COURSE = name
    COURSE_SPEC = COURSES[name]
    COURSE_START = COURSE_SPEC.start
    LOOP_STRAIGHT_X, LOOP_STRAIGHT_Y, LOOP_RADIUS = (
        COURSE_SPEC.straight_x,
        COURSE_SPEC.straight_y,
        COURSE_SPEC.radius,
    )
    TOP_VIEW_HEIGHT = COURSE_SPEC.top_view_height
    SEGMENTS = compile_segments(COURSE_SPEC.start, COURSE_SPEC.segments)
    LOOP_PERIMETER = sum(length for length, _, _ in SEGMENTS)
    N_SCANS = int(math.ceil(LOOP_PERIMETER / SCAN_SPACING)) + 1
    ICP_PAIRS = _icp_pairs()
    DEFAULT_RECORDING = RECORDING_NAMES[name]


def loop_pose(s):
    """(x, y, yaw) of the lidar on the loop centerline at arc length s (periodic)."""
    s = s % LOOP_PERIMETER
    for length, kind, data in SEGMENTS:
        if s <= length + 1e-9:
            if kind == "line":
                (x0, y0), yaw = data
                c, s_ = _cos_sin(yaw)
                return (x0 + s * c, y0 + s * s_, yaw)
            (cx, cy), start_angle, r, sign = data
            angle = start_angle + sign * s / r
            return (
                cx + r * math.cos(angle),
                cy + r * math.sin(angle),
                wrap_angle(angle + sign * math.pi / 2),
            )
        s -= length
    return COURSE_START


def segment_at(s):
    """(index, kind, sign) of the segment that contains arc length s (sign 0 on a line)."""
    s = s % LOOP_PERIMETER
    for i, (length, kind, data) in enumerate(SEGMENTS):
        if s <= length + 1e-9:
            return i, kind, (0 if kind == "line" else int(data[3]))
        s -= length
    return len(SEGMENTS) - 1, SEGMENTS[-1][1], 0


def course_extents(step=0.25):
    """(xmin, xmax, ymin, ymax) of the centerline."""
    xs, ys = [], []
    s = 0.0
    while s < LOOP_PERIMETER:
        x, y, _ = loop_pose(s)
        xs.append(x)
        ys.append(y)
        s += step
    return min(xs), max(xs), min(ys), max(ys)


def course_center():
    xmin, xmax, ymin, ymax = course_extents()
    return (xmin + xmax) / 2, (ymin + ymax) / 2


def turn_summary():
    """Arc length driven in left turns and in right turns, and the signed total turn (rad)."""
    left = right = total = 0.0
    for length, kind, data in SEGMENTS:
        if kind != "arc":
            continue
        (_, _), _, r, sign = data
        total += sign * length / r
        if sign > 0:
            left += length
        else:
            right += length
    return {"left_m": left, "right_m": right, "total_turn_rad": total}


SEGMENTS = compile_segments(COURSE_START, COURSE_SPEC.segments)
ICP_PAIRS = _icp_pairs()


def scan_arclength(k):
    """Arc length of scan k on the schedule."""
    return k * SCAN_SPACING


def lidar_pose(s):
    """gtsam.Pose3 world_T_lidar at arc length s (lidar on the roof, LIDAR_HEIGHT up)."""
    x, y, yaw = loop_pose(s)
    return gtsam.Pose3(gtsam.Rot3.Yaw(yaw), gtsam.Point3(x, y, LIDAR_HEIGHT))


def car_fields_from_lidar_pose(pose):
    """Webots translation / axis-angle rotation of the car's robot origin for a lidar pose."""
    car = pose.compose(
        gtsam.Pose3(
            gtsam.Rot3(), gtsam.Point3(-LIDAR_IN_CAR[0], -LIDAR_IN_CAR[1], -LIDAR_IN_CAR[2])
        )
    )
    t = car.translation()
    yaw = car.rotation().yaw()
    return [float(t[0]), float(t[1]), float(t[2])], [0.0, 0.0, 1.0, float(yaw)]


def pose_xyyaw(pose):
    t = pose.translation()
    return float(t[0]), float(t[1]), float(pose.rotation().yaw())


# ---------------------------------------------------------------------------
# Lidar point-cloud buffer
# ---------------------------------------------------------------------------
# Webots' WbLidarPoint is 20 bytes: x, y, z (float32), layer_id (int32), time (float32).
LIDAR_POINT_DTYPE = np.dtype(
    [("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("layer", "<i4"), ("time", "<f4")]
)


def points_from_buffer(buffer, number_of_points):
    """Decode a raw Webots lidar point-cloud buffer into a (3, n) float64 array.

    Drops non-finite points (no return within range), points at or beyond the
    maximum range, the ground (GROUND_Z_CUT), everything above HEIGHT_CUT and the car's own body
    (EGO_BOX).
    """
    data = np.frombuffer(buffer, dtype=LIDAR_POINT_DTYPE, count=number_of_points)
    xyz = np.vstack([data["x"], data["y"], data["z"]]).astype(np.float64)
    return clean_cloud(xyz)


def clean_cloud(xyz):
    finite = np.all(np.isfinite(xyz), axis=0)
    r = np.linalg.norm(xyz, axis=0)
    keep = (
        finite
        & (r < LIDAR_MAX_RANGE * 0.99)
        & (r > 0.05)
        & (xyz[2] > GROUND_Z_CUT)
        & (xyz[2] < HEIGHT_CUT)
    )
    (x0, x1), (y0, y1), (z0, z1) = EGO_BOX
    ego = (
        (xyz[0] > x0)
        & (xyz[0] < x1)
        & (xyz[1] > y0)
        & (xyz[1] < y1)
        & (xyz[2] > z0)
        & (xyz[2] < z1)
    )
    return xyz[:, keep & ~ego]


def subsample(cloud, max_points):
    """Every k-th point so that at most max_points remain (deterministic)."""
    n = cloud.shape[1]
    if max_points is None or n <= max_points:
        return cloud
    step = int(math.ceil(n / max_points))
    return cloud[:, ::step]


# ---------------------------------------------------------------------------
# Recording file (numpy .npz)
# ---------------------------------------------------------------------------
class Recording:
    """clouds: list of (3, n_i) float64 arrays in the lidar frame; poses: list of gtsam.Pose3
    world_T_lidar; times: simulation time of each scan; meta: dict."""

    def __init__(self, clouds, poses, times, meta):
        self.clouds = clouds
        self.poses = poses
        self.times = list(times)
        self.meta = dict(meta)

    def __len__(self):
        return len(self.clouds)

    def pose_matrices(self):
        return np.array([p.matrix() for p in self.poses])

    def true_relative(self, i, j):
        """i_T_j: the pose of lidar frame j expressed in lidar frame i."""
        return self.poses[i].between(self.poses[j])


def save_recording(path, clouds, poses, times, meta):
    offsets = np.zeros(len(clouds) + 1, dtype=np.int64)
    for i, c in enumerate(clouds):
        offsets[i + 1] = offsets[i] + c.shape[1]
    xyz = np.hstack(clouds).astype(np.float32) if clouds else np.zeros((3, 0), np.float32)
    mats = np.array([p.matrix() for p in poses], dtype=np.float64)
    meta = dict(meta)
    meta.setdefault("format", "cs3630-p6-recording-1")
    meta.setdefault("frame", "lidar: x forward, y left, z up; poses are world_T_lidar")
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    np.savez_compressed(
        path,
        xyz=xyz,
        offsets=offsets,
        poses=mats,
        times=np.array(times, dtype=np.float64),
        meta=json.dumps(meta),
    )
    return os.path.abspath(path)


def load_recording(path):
    with np.load(path, allow_pickle=False) as data:
        xyz = data["xyz"].astype(np.float64)
        offsets = data["offsets"]
        mats = data["poses"]
        times = data["times"]
        meta = json.loads(str(data["meta"]))
    clouds = [xyz[:, offsets[i] : offsets[i + 1]] for i in range(len(offsets) - 1)]
    poses = [gtsam.Pose3(m) for m in mats]
    return Recording(clouds, poses, times, meta)


# ---------------------------------------------------------------------------
# Pose-graph helpers (the notebook's optimizer, verbatim settings)
# ---------------------------------------------------------------------------
def prior_noise():
    return gtsam.noiseModel.Diagonal.Sigmas(PRIOR_SIGMAS)


def icp_noise():
    return gtsam.noiseModel.Diagonal.Sigmas(ICP_SIGMAS)


def optimize(graph, initial_estimates):
    parameters = gtsam.GaussNewtonParams()
    parameters.setRelativeErrorTol(OPT_RELATIVE_ERROR_TOL)
    parameters.setMaxIterations(OPT_MAX_ITERATIONS)
    optimizer = gtsam.GaussNewtonOptimizer(graph, initial_estimates, parameters)
    return optimizer.optimize()


def optimize_iterates(graph, initial_estimates, n):
    """Gauss-Newton with the notebook's settings, one iteration at a time.

    Returns (final_values, iterates, errors): `iterates[i]` is the list of n poses after i
    iterations (iterates[0] is the initial estimate) and `errors[i]` the graph error there.  The
    stopping rule mirrors GTSAM's checkConvergence: absolute error decrease below
    OPT_ABSOLUTE_ERROR_TOL or relative decrease below OPT_RELATIVE_ERROR_TOL, or
    OPT_MAX_ITERATIONS.  The final values equal `optimize(graph, initial_estimates)`.
    """
    parameters = gtsam.GaussNewtonParams()
    parameters.setRelativeErrorTol(OPT_RELATIVE_ERROR_TOL)
    parameters.setMaxIterations(OPT_MAX_ITERATIONS)
    optimizer = gtsam.GaussNewtonOptimizer(graph, initial_estimates, parameters)
    iterates = [poses_from_values(initial_estimates, n)]
    errors = [optimizer.error()]
    for _ in range(OPT_MAX_ITERATIONS):
        optimizer.iterate()
        iterates.append(poses_from_values(optimizer.values(), n))
        errors.append(optimizer.error())
        decrease = abs(errors[-2] - errors[-1])
        if (
            decrease <= OPT_ABSOLUTE_ERROR_TOL
            or errors[-2] <= 0
            or decrease <= OPT_RELATIVE_ERROR_TOL * errors[-2]
        ):
            break
    return optimizer.values(), iterates, errors


def max_pose_move(before, after):
    """Largest position change (m) between two pose lists."""
    return max((translation_error(a, b) for a, b in zip(before, after, strict=False)), default=0.0)


def poses_from_values(values, n):
    return [values.atPose3(i) for i in range(n)]


def translation_error(a, b):
    """Euclidean distance between the origins of two poses."""
    return float(np.linalg.norm(a.translation() - b.translation()))


def yaw_error_deg(a, b):
    return abs(math.degrees(wrap_angle(a.rotation().yaw() - b.rotation().yaw())))


def trajectory_errors(est, truth):
    """Absolute errors of an estimated trajectory against the true one (same length).

    Returns a dict: ate_rmse (m), max_error (m), final_error (m), final_yaw_deg,
    loop_gap_est (m, between the last and the first estimated pose),
    loop_gap_true (m, the same for the truth)."""
    n = min(len(est), len(truth))
    errors = np.array([translation_error(est[i], truth[i]) for i in range(n)])
    return {
        "ate_rmse": float(np.sqrt(np.mean(errors**2))) if n else float("nan"),
        "max_error": float(errors.max()) if n else float("nan"),
        "final_error": float(errors[-1]) if n else float("nan"),
        "final_yaw_deg": yaw_error_deg(est[n - 1], truth[n - 1]) if n else float("nan"),
        "loop_gap_est": translation_error(est[n - 1], est[0]) if n else float("nan"),
        "loop_gap_true": translation_error(truth[n - 1], truth[0]) if n else float("nan"),
        "errors": errors,
    }


def relative_from_icp(cloudb_T_clouda):
    """The relative vehicle pose a_T_b implied by an ICP point transform (the notebook's
    inverse())."""
    return cloudb_T_clouda.inverse()


def icp_pair_error(cloudb_T_clouda, truth_a_T_b):
    """Translation (m) and yaw (deg) error of an ICP result against the true relative pose."""
    est = relative_from_icp(cloudb_T_clouda)
    return translation_error(est, truth_a_T_b), yaw_error_deg(est, truth_a_T_b)


def poisoned_initial_transform(truth_a_T_b, offset=ICP_POISON):
    """An initial guess for icp(clouda, cloudb) that is deliberately wrong by `offset`."""
    dx, dy, dyaw_deg = offset
    wrong_a_T_b = truth_a_T_b.compose(
        gtsam.Pose3(gtsam.Rot3.Yaw(math.radians(dyaw_deg)), gtsam.Point3(dx, dy, 0.0))
    )
    return wrong_a_T_b.inverse()  # icp wants cloudb_T_clouda


def loop_closure_initial_transform(est_poses):
    """Initial guess for icp(clouds[-1], clouds[0]) from the current estimate: cloud0_T_cloudN."""
    a_T_b = est_poses[-1].between(est_poses[0])
    return a_T_b.inverse()


def seeded_pairs(seed, count=None):
    """The ICP demo pairs; the seed only rotates the starting pair so repeated runs differ."""
    pairs = ICP_PAIRS
    count = len(pairs) if count is None else count
    offset = (seed - DEMO_SEED) % len(pairs)
    return [pairs[(offset + i) % len(pairs)] for i in range(count)]


# ---------------------------------------------------------------------------
# Command-line (controllerArgs / CS3630_P6_CONTROLLER_ARGS)
# ---------------------------------------------------------------------------
def parse_key_script(text):
    """Parse "D@2,I@40" into [(2.0, "D"), (40.0, "I")], sorted by time."""
    if not text:
        return []
    presses = []
    for item in text.split(","):
        item = item.strip()
        if not item:
            continue
        key, _, when = item.partition("@")
        key = key.strip()
        if len(key) != 1 or not when.strip():
            raise ValueError(f"bad key script entry {item!r}; expected KEY@SECONDS such as D@2")
        presses.append((float(when), key.upper()))
    return sorted(presses)


def parse_args(argv):
    """Parse controllerArgs. Unknown flags are ignored.

    Returns an argparse.Namespace with: mode (upper-case or None), recording (path or None),
    student_code, speed, points, auto_demo, integration_test, export_image, keys, seed, time_scale.
    """
    parser = argparse.ArgumentParser(prog="project6_poseslam", add_help=False)
    parser.add_argument("--mode", default=None, type=lambda s: s.strip().upper())
    parser.add_argument("--recording", default=None)
    parser.add_argument("--student-code", dest="student_code", default=None)
    parser.add_argument("--speed", default=SPEED, type=float)
    parser.add_argument(
        "--points",
        default=None,
        type=int,
        help="subsample every recorded scan to at most this many points",
    )
    parser.add_argument("--seed", default=DEMO_SEED, type=int)
    parser.add_argument("--auto-demo", dest="auto_demo", action="store_true")
    parser.add_argument("--integration-test", dest="integration_test", action="store_true")
    parser.add_argument("--export-image", dest="export_image", default=None)
    parser.add_argument("--keys", default=None)
    parser.add_argument("--no-map", dest="no_map", action="store_true")
    parser.add_argument(
        "--top-view",
        dest="top_view",
        action="store_true",
        help="start with the orthographic top view (screenshots)",
    )
    parser.add_argument(
        "--course",
        default=DEFAULT_COURSE,
        choices=sorted(COURSES),
        help="which loop this world is (the world file sets it)",
    )
    args, _unknown = parser.parse_known_args(list(argv))
    if args.mode is not None and args.mode not in MODES:
        raise ValueError(
            f"--mode must be one of {', '.join(m.lower() for m in MODES)}; got "
            f"{args.mode.lower()!r}"
        )
    if args.speed <= 0:
        raise ValueError("--speed must be positive")
    if args.points is not None and args.points < 100:
        raise ValueError("--points must be at least 100")
    return args


# ---------------------------------------------------------------------------
# Console line formats (students paste these into the report; keep stable)
# ---------------------------------------------------------------------------
def format_drive_step(k, n, t, pose, n_points):
    x, y, yaw = pose_xyyaw(pose)
    return (
        f"[DRIVE] scan {k + 1}/{n} | t={t:.1f}s | lidar at x={x:.1f} y={y:.1f} "
        f"yaw={math.degrees(yaw):.0f}deg | {n_points} points"
    )


def format_drive_done(n, path, loop_gap):
    return f"DRIVE DONE course={COURSE} scans={n} loop_gap={loop_gap:.2f}m saved={path}"


def format_icp_result(pair, label, iterations, cloudb_T_clouda, truth_a_T_b, seconds):
    a, b = pair
    est = relative_from_icp(cloudb_T_clouda)
    ex, ey, eyaw = pose_xyyaw(est)
    tx, ty, tyaw = pose_xyyaw(truth_a_T_b)
    t_err, yaw_err = icp_pair_error(cloudb_T_clouda, truth_a_T_b)
    return (
        f"ICP RESULT pair=({a},{b}) init={label} iterations={iterations} time={seconds:.2f}s | "
        f"estimated motion dx={ex:.3f} dy={ey:.3f} dyaw={math.degrees(eyaw):.2f}deg | "
        f"true motion dx={tx:.3f} dy={ty:.3f} dyaw={math.degrees(tyaw):.2f}deg | "
        f"error {t_err:.3f}m {yaw_err:.2f}deg"
    )


def format_slam_done(label, n, errors, seconds):
    return (
        f"{label} DONE scans={n} time={seconds:.0f}s | final drift {errors['final_error']:.2f}m "
        f"{errors['final_yaw_deg']:.1f}deg | ATE rmse {errors['ate_rmse']:.2f}m max "
        f"{errors['max_error']:.2f}m | "
        f"loop gap est {errors['loop_gap_est']:.2f}m vs true {errors['loop_gap_true']:.2f}m"
    )


def format_close_result(before, after, closure_error):
    return (
        f"CLOSE DONE | loop-closure ICP error {closure_error[0]:.3f}m {closure_error[1]:.2f}deg | "
        f"final drift before {before['final_error']:.2f}m after {after['final_error']:.2f}m | "
        f"ATE rmse before {before['ate_rmse']:.2f}m after {after['ate_rmse']:.2f}m"
    )


def format_pose_table(est, truth, every=20):
    """A short table of estimated vs true positions, every `every` scans."""
    lines = ["[POSES]   k   est x     est y   | true x    true y  | error"]
    n = min(len(est), len(truth))
    for k in list(range(0, n, every)) + ([n - 1] if (n - 1) % every else []):
        ex, ey, _ = pose_xyyaw(est[k])
        tx, ty, _ = pose_xyyaw(truth[k])
        lines.append(
            f"[POSES] {k:3d} {ex:8.2f} {ey:8.2f}  | {tx:8.2f} {ty:8.2f} | "
            f"{translation_error(est[k], truth[k]):.2f}m"
        )
    return "\n".join(lines)
