"""
CS 3630 Project 6 (Fall 2026): PoseSLAM with ICP -- STUDENT FILE

This file is the Fall 2025 notebook's TODO cells, moved into a module so that
(a) the notebook can `from main import *` and (b) the Webots visualization can
import the same functions live.  Every student TODO keeps its Fall 2025 name,
signature, docstring and marker block (the autograder's `skeleton.py` is this
file with the marker regions emptied).  Provided (non-TODO) code is carried over
verbatim except where noted in instructor/CHANGES_FROM_FALL2025.md.

Layout of this file mirrors the notebook sections:
    Task 1  Mapping (given poses)            TODO 1-3
    Task 2  ICP inner components             TODO 4
    Task 3  Complete ICP                     TODO 5
    Task 4  Pose graph optimization          TODO 6
    Task 5  Skip connections (extra credit)  TODO 7
"""

import os

import gtsam
import helpers
import numpy as np
from tqdm import trange

_IDENTITY_TRANSFORM = gtsam.Pose3()

# Fall 2026: the scans live next to this file, so the path no longer depends on the
# working directory (the notebook, pytest and the Webots controller all import main.py
# from different folders).  See CHANGES_FROM_FALL2025.md, B2.
LIDAR_FPATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "project6_assets", "lidar")

scans_fnames = []
if os.path.isdir(LIDAR_FPATH):
    for file in sorted(os.listdir(LIDAR_FPATH)):
        if file.endswith(".ply"):
            scans_fnames.append(os.path.join(LIDAR_FPATH, file))
if not scans_fnames:
    print(
        f"WARNING: no .ply scans found in {LIDAR_FPATH}. Keep the project6_assets/ folder next "
        f"to main.py "
        "(unzip the project where you downloaded it; the 180 Argo AI scans are part of the "
        "download)."
    )


def transform_cloud_naive(pose: gtsam.Pose3, clouda: np.ndarray) -> np.ndarray:
    """Transforms each point in a cloud given a gtsam.Pose3 transform.

    Uses a for loop to iterate over every point and transform each. Not optimal, simply a brute
    force
    example for better understanding of the mechanics.

    Parameters
    ----------
    pose : gtsam.Pose3
        The transform used on each point in the cloud (e.g. worldTbody, Special Euclidean Group).
    clouda : np.ndarray, shape (3, n)
        The cloud that we want to transform. (3, n) where 3 is the x, y, z coordinates of each point
        and n is the number of points in the point cloud.

    Returns
    -------
    np.ndarray, shape (3, n)
        A numpy array of shape (3, n), where each 3D point is transformed by the pose. Where 3 is
        the x, y, z coordinates of each point and n is the number of points in the point cloud.
    """
    transformed_cloud: np.ndarray = np.zeros(
        clouda.shape, dtype=np.result_type(clouda.dtype, np.float64)
    )

    # Transposed as Python iterates row by row
    for i, point in enumerate(clouda.T):
        transformed_cloud[:, i] = pose.transformFrom(point=point)

    return transformed_cloud


def transform_cloud_numpy(pose: gtsam.Pose3, clouda: np.ndarray) -> np.ndarray:
    """Transform a 3D point cloud via 4x4 homogeneous matrix multiplication.

    Parameters
    ----------
    pose : gtsam.Pose3
        Rigid-body transformation (:math:`SE(3)`) mapping points from the
        source frame to the target frame.
    clouda : np.ndarray, shape (3, N)
        Input 3D point cloud where rows correspond to ``(x, y, z)``
        coordinates and each column represents a point.

    Returns
    -------
    np.ndarray, shape (3, N)
        Transformed 3D point cloud with rows ``(x, y, z)`` and ``N`` columns.

    Notes
    -----
    The transformation appends a row of ones to form homogeneous coordinates
    and multiplies by the :math:`4 \\times 4` pose matrix ``T = pose.matrix()``:

    .. math::

        \\begin{bmatrix} X' \\\\ Y' \\\\ Z' \\\\ 1 \\end{bmatrix} =
        \\begin{bmatrix} R & t \\\\ 0^T & 1 \\end{bmatrix}
        \\begin{bmatrix} X \\\\ Y \\\\ Z \\\\ 1 \\end{bmatrix}

    where :math:`R \\in SO(3)` is the :math:`3 \\times 3` rotation matrix,
    :math:`t \\in \\mathbb{R}^3` is the :math:`3 \\times 1` translation vector,
    and the final :math:`(3, N)` cloud is recovered by dropping the bottom row.
    """
    clouda_homogenous = np.vstack((clouda, np.ones((1, clouda.shape[1]))))  # add row of 1s
    transformation_homogenous = pose.matrix()  # 4x4 transformation matrix
    return (transformation_homogenous @ clouda_homogenous)[:3, :]  # remove row of 1s


def transform_map(transforms: list[gtsam.Pose3], clouds: list[np.ndarray]) -> list[np.ndarray]:
    """Transform odd-indexed point clouds in `clouds` by their corresponding poses.

    Parameters
    ----------
    transforms : list[gtsam.Pose3]
        The list of transforms for each point cloud. Must match the order and
        length of `clouds`.
    clouds : list[np.ndarray]
        The list of point clouds, each of shape (3, n). Must match the order and
        length of `transforms`.

    Returns
    -------
    list[np.ndarray]
        The transformed odd-indexed point clouds, each of shape (3, n).

    Raises
    ------
    ValueError
        If `transforms` and `clouds` do not have the same length.
    """
    cloud_map = [
        transform_cloud_numpy(pose=pose, clouda=cloud)
        for pose, cloud in zip(transforms[1::2], clouds[1::2], strict=True)
    ]  # every odd index for reduced resolution
    return cloud_map


def assign_closest_pairs_naive(clouda, cloudb):
    """Returns a rearranged version of cloudb, where index-wise corresponding points in
    clouda and rearranged cloudb are closest based on euclidean distance.

    Parameters
    ----------
    clouda : np.ndarray, shape (3, n)
        Point cloud A
    cloudb : np.ndarray, shape (3, m)
        Point cloud B

    Returns
    -------
    np.ndarray, shape (3, n)
        A numpy array where each 3D point is a point from cloudb closest to the point
        at the same index in clouda.

    Notes
    -----
    Does not modify clouda or cloudb in-place.
    """
    rearranged_b: np.ndarray = np.zeros(clouda.shape, dtype=cloudb.dtype)

    for i, point_a in enumerate(clouda.T):
        closest = np.inf
        for point_b in cloudb.T:
            dist = np.linalg.norm(point_a - point_b)
            if dist < closest:
                closest = dist
                rearranged_b[:, i] = point_b

    return rearranged_b


def icp(
    clouda: np.ndarray,
    cloudb: np.ndarray,
    initial_transform: gtsam.Pose3 = _IDENTITY_TRANSFORM,
    max_iterations: int = 25,
) -> tuple[gtsam.Pose3, list[list[np.ndarray]]]:
    """
    Align two 3D point clouds using Iterative Closest Point (ICP).

    Iteratively transforms cloud A into cloud B's coordinate frame, finds
    nearest-neighbor correspondences, and estimates the rigid transformation
    that best aligns the matched points.

    Iteration stops when transformation estimates differ by less than 1e-2 or the
    maximum number of iterations is reached.

    Parameters
    ----------
    clouda : np.ndarray, shape (3, n)
        Source point cloud expressed in frame A. Each column is a 3D point.
    cloudb : np.ndarray, shape (3, m)
        Target point cloud expressed in frame B. Each column is a 3D point.
        This cloud remains fixed throughout ICP.
    initial_transform : gtsam.Pose3, optional
        Initial estimate of the rigid transformation from frame A to frame B.
        Defaults to the identity transformation.
    max_iterations : int, optional
        Maximum number of ICP iterations. Defaults to 25.

    Returns
    -------
    cloudb_T_clouda : gtsam.Pose3
        Estimated rigid transformation from frame A to frame B, mapping
        points in cloud A into cloud B's coordinate frame.
    icp_series : list[list[np.ndarray]]
        Point cloud pairs recorded at each iteration for visualization.
        Each entry contains the source cloud transformed using the current
        estimate and the unchanged target cloud B.

    Notes
    -----
    Each iteration estimates the full transformation using the original
    source cloud, rather than accumulating incremental transformations.
    Convergence is determined using gtsam.Pose3.equals() with a tolerance
    of 1e-2.
    """
    cloudb_T_clouda: gtsam.Pose3 = initial_transform
    icp_series: list[list[np.ndarray]] = []

    # Continue until maximum number of iterations
    while max_iterations > 0:
        # Apply current transformation estimate to cloud A
        transformed_clouda = transform_cloud_numpy(pose=cloudb_T_clouda, clouda=clouda)

        # Find closest corresponding points in cloud B
        rearranged_cloudb = helpers.assign_closest_pairs_KDTree(
            clouda=transformed_clouda, cloudb=cloudb
        )

        # Estimate new transformation using original cloud A and corresponding points from cloud B
        new_transform = helpers.estimate_transform(clouda=clouda, cloudb=rearranged_cloudb)

        # Store clouds from this iteration for visualization
        icp_series.append([transformed_clouda, cloudb])

        # Check if estimated transformation converged
        if new_transform.equals(cloudb_T_clouda, 1e-2):
            cloudb_T_clouda = new_transform
            break

        cloudb_T_clouda = new_transform
        max_iterations -= 1

    return (cloudb_T_clouda, icp_series)


def construct_graph_and_initial_estimates(
    initial_pose: gtsam.Pose3,
    clouds: np.ndarray,
    prior_noise: gtsam.noiseModel.Base,
    icp_noise: gtsam.noiseModel.Base,
) -> tuple[gtsam.NonlinearFactorGraph, gtsam.Values]:
    """
    Construct a PoseSLAM factor graph and initial pose estimates using ICP.

    Align consecutive point clouds to estimate relative transformations,
    add them as between factors, and compose the inverse ICP transformations
    to obtain initial world-frame poses.

    Parameters
    ----------
    initial_pose : gtsam.Pose3
        Initial robot pose, transforming points from body frame 0 to world.
    clouds : np.ndarray, shape (k, 3, n)
        Sequence of k point clouds expressed in their respective body frames.
    prior_noise : gtsam.noiseModel.Base
        Noise model for the initial pose prior.
    icp_noise : gtsam.noiseModel.Base
        Noise model for the ICP relative-pose measurements.

    Returns
    -------
    graph : gtsam.NonlinearFactorGraph
        Factor graph containing one prior factor and k-1 between factors.
    initial_estimates : gtsam.Values
        Initial world-frame pose estimates indexed from 0 to k-1.
    """
    graph = gtsam.NonlinearFactorGraph()

    # Anchor the first pose to its known initial world frame estimate
    graph.add(gtsam.PriorFactorPose3(key=0, prior=initial_pose, noiseModel=prior_noise))

    # Initialize the pose estimates with the first robot pose
    initial_estimates = gtsam.Values()
    initial_estimates.insert(j=0, pose3=initial_pose)

    # Track the current world frame pose and previous ICP transformation
    factor_pose = initial_pose
    prev_T = gtsam.Pose3()

    # Estimate relative transformations between LiDAR scans
    for k in range(len(clouds) - 1):
        # ICP maps points from k into k+1
        curr_T = icp(clouda=clouds[k], cloudb=clouds[k + 1], initial_transform=prev_T)[0]

        inverse_curr_T = curr_T.inverse()  # Invert to obtain relative pose from k+1 to k

        graph.add(
            gtsam.BetweenFactorPose3(
                key1=k, key2=k + 1, relativePose=inverse_curr_T, noiseModel=icp_noise
            )
        )  # Add relative pose to graph as a constraint

        # Compose relative transformation with preceding world pose
        factor_pose = factor_pose.compose(pose=inverse_curr_T)

        # Store the estimated world-frame pose of the next scan.
        initial_estimates.insert(j=k + 1, pose3=factor_pose)

        prev_T = curr_T

    return graph, initial_estimates


def add_skip_connections(
    graph: gtsam.NonlinearFactorGraph,
    clouds: np.ndarray,
    icp_noise: gtsam.noiseModel.Base,
) -> gtsam.NonlinearFactorGraph:
    """Add skip-connection constraints to an existing PoseSLAM factor graph.

    Align non-consecutive point clouds using ICP to estimate relative pose
    transformations. Add the resulting measurements as between factors
    connecting every other robot pose, providing additional constraints
    for pose-graph optimization.

    Parameters
    ----------
    graph : gtsam.NonlinearFactorGraph
        Existing factor graph containing pose variables and constraints.
    clouds : np.ndarray, shape (k, 3, n)
        Sequence of k point clouds, each containing n points expressed
        in the corresponding robot body frame.
    icp_noise : gtsam.noiseModel.Base
        Noise model describing the uncertainty of relative pose
        measurements obtained from ICP.

    Returns
    -------
    graph : gtsam.NonlinearFactorGraph
        Updated factor graph containing the original factors and the
        additional skip-connection factors.

    Notes
    -----
    - Skip connections are added between poses (i, i+2), starting at i=0
      and incrementing i by 2.
    - Each skip connection is represented by a BetweenFactorPose3 using
      the relative transformation estimated by ICP.
    - The original factors remain unchanged.

    For example, with 6 point clouds, the following factors are added:
        Between factor connecting poses (0, 2)
        Between factor connecting poses (2, 4)
    """
    prev_T = gtsam.Pose3()
    for k in trange(0, len(clouds) - 2, 2):
        curr_T = icp(clouda=clouds[k], cloudb=clouds[k + 2], initial_transform=prev_T)[0]

        inverse_curr_T = curr_T.inverse()  # Invert to obtain relative pose from k+1 to k

        graph.add(
            gtsam.BetweenFactorPose3(
                key1=k, key2=k + 2, relativePose=inverse_curr_T, noiseModel=icp_noise
            )
        )  # Add relative pose to graph as a constraint

        prev_T = curr_T

    return graph
