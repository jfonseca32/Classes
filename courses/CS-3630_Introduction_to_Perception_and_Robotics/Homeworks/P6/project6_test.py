"""
CS 3630 Project 6 (Fall 2026): local sanity checks.

These are lightweight versions of the autograder tests.  The notebook calls them as
    from project6_test import TestProject6, verify
    unit_test = TestProject6()
    print(verify(unit_test.test_icp, icp))
and you can also run the whole file from a terminal against your main.py:
    python -m pytest project6_test.py -q
(or against the solution, for staff: CS3630_P6_MODULE=main_sols python -m pytest project6_test.py
-q).

Passing these does not guarantee full credit; the autograder has more cases.
"""

import importlib
import os
import unittest

import gtsam
import helpers
import numpy as np

PRIOR_NOISE = gtsam.noiseModel.Diagonal.Sigmas(np.array([1e-6, 1e-6, 1e-6, 1e-4, 1e-4, 1e-4]))
ICP_NOISE = gtsam.noiseModel.Diagonal.Sigmas(np.array([1e-6, 1e-6, 1e-6, 1e-4, 1e-4, 1e-4]))
# The given pose of the first scan in Argo's world frame (the same constant the notebook uses).
INITIAL_POSE = gtsam.Pose3(
    gtsam.Rot3(
        0.9982740,
        -0.0572837,
        0.0129474,
        0.0575611,
        0.9980955,
        -0.0221840,
        -0.0116519,
        0.0228910,
        0.9996701,
    ),
    gtsam.Point3(-263.9464864482589, 2467.3015467381383, -19.374652610889633),
)
# Staff result of icp(scan 0, scan 10) with the identity initial transform (yaw, x, y); the
# autograder compares against the staff solution with the same 0.5 tolerance.
ICP_0_10_EXPECTED = gtsam.Pose3(gtsam.Rot3.Yaw(-0.2280), gtsam.Point3(-2.765, 0.434, -0.008))


def verify(function, *args) -> str:
    """Will indicate with a print statement whether assertions passed or failed
    within function argument call.
    Args:
    - function: Python function object
    - *args: arguments to pass to the function
    Returns:
    - string
    """
    try:
        function(*args)
        return '\x1b[32m"Correct"\x1b[0m'
    except AssertionError as e:
        return f'\x1b[31m"Incorrect"\x1b[0m: {e}'
    except Exception as e:
        return f'\x1b[31m"Error"\x1b[0m: {type(e).__name__}: {e}'


def _student():
    """The module under test: main (default) or $CS3630_P6_MODULE."""
    return importlib.import_module(os.environ.get("CS3630_P6_MODULE", "main"))


_CLOUD_CACHE = {}


def _argo(index):
    """Argo scan `index` (cached), via the module's scans_fnames list."""
    if index not in _CLOUD_CACHE:
        fnames = _student().scans_fnames
        if len(fnames) < 180:
            raise AssertionError(
                f"expected 180 scans in project6_assets/lidar, found {len(fnames)}"
            )
        _CLOUD_CACHE[index] = helpers.read_ply(fnames[index])[0]
    return _CLOUD_CACHE[index]


class TestProject6(unittest.TestCase):
    """Each test takes the function under test as an optional argument so the notebook can pass
    the freshly autoreloaded one; pytest passes nothing and the module's function is used."""

    # ---- Task 1: Mapping (given poses) --------------------------------------------------------
    def test_transform_cloud_naive(self, transform_cloud_naive=None):
        f = transform_cloud_naive or _student().transform_cloud_naive
        pose = gtsam.Pose3(gtsam.Rot3(), gtsam.Point3(1, 1, 1))
        out = f(pose, np.array([[1.0], [1.0], [1.0]]))
        self.assertIsInstance(out, np.ndarray, "return a numpy array")
        self.assertEqual(out.shape, (3, 1), "output shape must be (3, n)")
        np.testing.assert_allclose(
            out, [[2.0], [2.0], [2.0]], err_msg="translation by (1,1,1) is wrong"
        )
        R = gtsam.Rot3(
            np.array(
                [
                    [0.57367956, 0.4419256, 0.87448758],
                    [0.94397185, 0.06276365, 0.60304828],
                    [0.92277076, 0.43834417, 0.20227668],
                ]
            )
        )
        T = gtsam.Pose3(R, gtsam.Point3(6, 8, 5))
        body = np.array(
            [[4.0, 4.0, 7.0, 9.0, 6.0], [8.0, 3.0, 6.0, 0.0, 8.0], [7.0, 8.0, 5.0, 7.0, 7.0]]
        )
        expected = np.array(
            [
                [17.9515361, 16.61639568, 17.03974842, 17.2845291, 19.09889522],
                [16.49933456, 16.78856459, 17.99962625, 20.71708461, 18.38727826],
                [13.61377316, 11.62432899, 15.10084374, 14.7208736, 15.45931468],
            ]
        )
        np.testing.assert_allclose(
            f(T, body), expected, atol=1e-6, err_msg="general pose transform is wrong"
        )

    def test_transform_cloud_numpy(self, transform_cloud_numpy=None):
        f = transform_cloud_numpy or _student().transform_cloud_numpy
        self.test_transform_cloud_naive(f)  # same values expected
        import ast
        import inspect

        has_for = any(isinstance(n, ast.For) for n in ast.walk(ast.parse(inspect.getsource(f))))
        self.assertFalse(has_for, "transform_cloud_numpy must not use a for loop")
        pose = gtsam.Pose3(gtsam.Rot3.Ypr(0.3, 0.1, -0.2), gtsam.Point3(1, 2, 3))
        cloud = _argo(0)
        np.testing.assert_allclose(
            f(pose, cloud),
            pose.transformFrom(cloud),
            atol=1e-6,
            err_msg="dense cloud transform differs from GTSAM's transformFrom",
        )

    def test_transform_map(self, transform_map=None):
        f = transform_map or _student().transform_map
        T = gtsam.Pose3(gtsam.Rot3(), gtsam.Point3(1, 0, 0))
        cloud = np.array([[1, 1], [1, 1], [1, 1]], dtype=float)
        out = f([T, T, T, T], [cloud, cloud, cloud, cloud])
        self.assertIsInstance(out, list, "return a list of clouds")
        self.assertEqual(len(out), 2, "the provided loop visits every other cloud: 4 clouds give 2")
        for c in out:
            np.testing.assert_allclose(c, [[2, 2], [1, 1], [1, 1]])

    # ---- Task 2 / 3: ICP -----------------------------------------------------------------------
    def test_assign_closest_pairs_naive(self, assign_closest_pairs_naive=None):
        f = assign_closest_pairs_naive or _student().assign_closest_pairs_naive
        clouda = np.array([[1], [1], [1]])
        cloudb = np.array([[2, 10], [1, 1], [1, 1]])
        out = f(clouda, cloudb)
        self.assertIsInstance(out, np.ndarray)
        self.assertEqual(out.shape, (3, 1), "output has the shape of clouda")
        self.assertEqual(out[0][0], 2, "the closest point of cloudb to (1,1,1) is (2,1,1)")
        e = np.array([[0, 20, 10], [0, 0, 0], [0, 0, 0]])
        g = np.array([[1, 21, 11], [0.5, 0.5, 0.5], [0, 0, 0]])
        np.testing.assert_array_equal(
            f(e, g[:, ::-1]),
            helpers.assign_closest_pairs_KDTree(e, g[:, ::-1]),
            err_msg="does not match the KD-tree reference",
        )

    def test_icp(self, icp=None):
        f = icp or _student().icp
        e = np.array([[0, 20, 10], [0, 0, 0], [0, 0, 0]])
        g = np.array([[1, 21, 11], [0.5, 0.5, 0.5], [0, 0, 0]])
        ret = f(e, g)
        self.assertIsInstance(ret, tuple, "icp returns (cloudb_T_clouda, icp_series)")
        self.assertEqual(len(ret), 2)
        bTa, series = ret
        self.assertIsInstance(bTa, gtsam.Pose3)
        self.assertIsInstance(series, list)
        self.assertTrue(
            len(series) >= 1 and isinstance(series[0], list) and len(series[0]) == 2,
            "icp_series is a list of [transformed_clouda, cloudb] pairs",
        )
        self.assertAlmostEqual(bTa.x(), 1.0, places=6)
        self.assertAlmostEqual(bTa.y(), 0.5, places=6)
        tri = np.array([[0.0, 0.0, 2.0], [0.0, 1.0, 0.0], [1.0, 1.0, 2.0]])
        bTa, _ = f(tri + 1.0, tri)
        self.assertTrue(
            bTa.equals(gtsam.Pose3(gtsam.Rot3(), gtsam.Point3(-1, -1, -1)), 0.3),
            f"triangle test: expected translation (-1,-1,-1), got {bTa.translation()}",
        )

    def test_icp_clouds(self, icp=None):
        f = icp or _student().icp
        import time

        t = time.time()
        bTa, series = f(_argo(0), _argo(10))
        time.time() - t
        self.assertTrue(
            bTa.equals(ICP_0_10_EXPECTED, 0.5),
            (
                f"icp(scan 0, scan 10) should be close to yaw -0.23 rad, t=(-2.77, 0.43, 0.0); "
                f"got\n{bTa}"
            ),
        )
        self.assertLessEqual(len(series), 25, "at most max_iterations entries in icp_series")
        t = time.time()
        f(_argo(0), _argo(10), initial_transform=bTa)
        self.assertLess(
            time.time() - t,
            5.0,
            "warm-started ICP should stop almost immediately (did you implement the threshold?)",
        )

    # ---- Task 4 / 5: pose graph ----------------------------------------------------------------
    def test_construct_graph_and_initial_estimates(
        self, construct_graph_and_initial_estimates=None
    ):
        f = (
            construct_graph_and_initial_estimates
            or _student().construct_graph_and_initial_estimates
        )
        clouds = [_argo(i) for i in range(6)]
        graph, values = f(INITIAL_POSE, clouds, PRIOR_NOISE, ICP_NOISE)
        self.assertIsInstance(graph, gtsam.NonlinearFactorGraph)
        self.assertIsInstance(values, gtsam.Values)
        self.assertEqual(graph.size(), 6, "6 clouds: 1 prior + 5 between factors")
        self.assertEqual(values.size(), 6, "one initial estimate per cloud")
        for i in range(6):
            self.assertTrue(values.exists(i), f"missing initial estimate for key {i}")
        keys = sorted(tuple(graph.at(k).keys()) for k in range(1, graph.size()))
        self.assertEqual(
            keys,
            [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5)],
            "between factors must link consecutive keys",
        )
        gt = helpers.get_partial_map_results()
        for i in range(6):
            err = np.linalg.norm(values.atPose3(i).between(gt.atPose3(i)).translation())
            self.assertLess(
                err,
                0.5,
                (
                    f"initial estimate {i} is {err:.2f} m from the reference pose (did you forget "
                    f"inverse() or compose()?)"
                ),
            )

    def test_add_skip_connections(self, add_skip_connections=None):
        f = add_skip_connections or _student().add_skip_connections
        clouds = [_argo(i) for i in range(6)]
        graph, _ = _student().construct_graph_and_initial_estimates(
            INITIAL_POSE, clouds, PRIOR_NOISE, ICP_NOISE
        )
        graph = f(graph, clouds, ICP_NOISE)
        self.assertIsInstance(graph, gtsam.NonlinearFactorGraph)
        self.assertEqual(graph.size(), 8, "6 clouds: 6 factors + skip connections (0,2) and (2,4)")
        keys = sorted(tuple(graph.at(k).keys()) for k in range(6, 8))
        self.assertEqual(keys, [(0, 2), (2, 4)])
        measured = graph.at(6).measured()
        gt = helpers.get_partial_map_results()
        expected = gt.atPose3(0).between(gt.atPose3(2))
        self.assertLess(
            np.linalg.norm(measured.between(expected).translation()),
            0.5,
            "skip connection (0,2) is far from the reference relative pose (inverse() missing?)",
        )


if __name__ == "__main__":
    unittest.main()
