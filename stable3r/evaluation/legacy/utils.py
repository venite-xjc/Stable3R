# Adapted from Pi3 / StreamVGGT reconstruction evaluation utilities.
# See PROVENANCE.md and the retained upstream licenses.

import numpy as np
from scipy.spatial import cKDTree as KDTree


def accuracy(
    gt_points,
    rec_points,
    gt_normals=None,
    rec_normals=None,
    *,
    workers=-1,
):
    gt_points_kd_tree = KDTree(gt_points)
    distances, idx = gt_points_kd_tree.query(rec_points, workers=workers)
    acc = np.mean(distances)

    acc_median = np.median(distances)

    if gt_normals is not None and rec_normals is not None:
        normal_dot = np.sum(gt_normals[idx] * rec_normals, axis=-1)
        normal_dot = np.abs(normal_dot)

        return acc, acc_median, np.mean(normal_dot), np.median(normal_dot)

    return acc, acc_median


def completion(
    gt_points,
    rec_points,
    gt_normals=None,
    rec_normals=None,
    *,
    workers=-1,
):
    gt_points_kd_tree = KDTree(rec_points)
    distances, idx = gt_points_kd_tree.query(gt_points, workers=workers)
    comp = np.mean(distances)
    comp_median = np.median(distances)

    if gt_normals is not None and rec_normals is not None:
        normal_dot = np.sum(gt_normals * rec_normals[idx], axis=-1)
        normal_dot = np.abs(normal_dot)

        return comp, comp_median, np.mean(normal_dot), np.median(normal_dot)

    return comp, comp_median
