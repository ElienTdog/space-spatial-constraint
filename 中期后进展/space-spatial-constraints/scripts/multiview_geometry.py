#!/usr/bin/env python3
"""Deterministic small-scale feature geometry for one to five images."""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import cv2
import numpy as np
from scipy.optimize import least_squares

from camera_geometry import intrinsic_matrix


CAMERA_BASIS = np.asarray(
    [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, -1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)


@dataclass
class FeatureSet:
    image_id: str
    points: np.ndarray
    descriptors: np.ndarray
    detector: str
    scale_x: float
    scale_y: float


class UnionFind:
    def __init__(self) -> None:
        self.parent: Dict[Tuple[str, int], Tuple[str, int]] = {}

    def find(self, value: Tuple[str, int]) -> Tuple[str, int]:
        self.parent.setdefault(value, value)
        if self.parent[value] != value:
            self.parent[value] = self.find(self.parent[value])
        return self.parent[value]

    def union(self, first: Tuple[str, int], second: Tuple[str, int]) -> None:
        root_first = self.find(first)
        root_second = self.find(second)
        if root_first != root_second:
            self.parent[root_second] = root_first


def _read_gray(path: Path, long_side: int) -> Tuple[np.ndarray, float, float]:
    image = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"failed_to_read_image:{path}")
    height, width = image.shape
    scale = min(1.0, float(long_side) / max(height, width))
    if scale < 1.0:
        resized = cv2.resize(
            image,
            (max(1, int(round(width * scale))), max(1, int(round(height * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        resized = image
    return resized, width / resized.shape[1], height / resized.shape[0]


def extract_features(
    image_id: str,
    path: Path,
    long_side: int,
    maximum_features: int,
) -> FeatureSet:
    image, scale_x, scale_y = _read_gray(path, long_side)
    if hasattr(cv2, "SIFT_create"):
        detector = cv2.SIFT_create(nfeatures=maximum_features)
        name = "sift"
    else:
        detector = cv2.ORB_create(nfeatures=maximum_features)
        name = "orb"
    keypoints, descriptors = detector.detectAndCompute(image, None)
    if not keypoints or descriptors is None:
        points = np.empty((0, 2), dtype=np.float64)
        descriptors = np.empty((0, 128 if name == "sift" else 32), dtype=np.float32)
    else:
        points = np.asarray(
            [[point.pt[0] * scale_x, point.pt[1] * scale_y] for point in keypoints],
            dtype=np.float64,
        )
    return FeatureSet(image_id, points, descriptors, name, scale_x, scale_y)


def mutual_ratio_matches(
    first: FeatureSet,
    second: FeatureSet,
    ratio: float,
) -> List[Tuple[int, int, float]]:
    if len(first.descriptors) < 2 or len(second.descriptors) < 2:
        return []
    norm = cv2.NORM_L2 if first.detector == "sift" else cv2.NORM_HAMMING
    matcher = cv2.BFMatcher(norm)

    def accepted(a: np.ndarray, b: np.ndarray) -> Dict[int, Tuple[int, float]]:
        result: Dict[int, Tuple[int, float]] = {}
        for pair in matcher.knnMatch(a, b, k=2):
            if len(pair) != 2:
                continue
            best, next_best = pair
            if best.distance < ratio * next_best.distance:
                result[int(best.queryIdx)] = (int(best.trainIdx), float(best.distance))
        return result

    forward = accepted(first.descriptors, second.descriptors)
    backward = accepted(second.descriptors, first.descriptors)
    matches = []
    for first_index, (second_index, distance) in forward.items():
        reverse = backward.get(second_index)
        if reverse is not None and reverse[0] == first_index:
            matches.append((first_index, second_index, distance))
    return sorted(matches)


def _normalized_points(points: np.ndarray, camera: Mapping[str, Any]) -> np.ndarray:
    return cv2.undistortPoints(
        points.reshape((-1, 1, 2)).astype(np.float64),
        intrinsic_matrix(camera),
        None,
    ).reshape((-1, 2))


def _triangulate(
    first_points: np.ndarray,
    second_points: np.ndarray,
    rotation: np.ndarray,
    translation: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    projection_first = np.column_stack([np.eye(3), np.zeros(3)])
    projection_second = np.column_stack([rotation, translation.reshape(3)])
    homogeneous = cv2.triangulatePoints(
        projection_first,
        projection_second,
        first_points.T,
        second_points.T,
    )
    valid_w = np.abs(homogeneous[3]) > 1e-9
    points = np.full((homogeneous.shape[1], 3), np.nan, dtype=np.float64)
    points[valid_w] = (homogeneous[:3, valid_w] / homogeneous[3, valid_w]).T
    second_depth = np.full(len(points), np.nan, dtype=np.float64)
    second_depth[valid_w] = (
        rotation @ points[valid_w].T + translation.reshape(3, 1)
    ).T[:, 2]
    valid = valid_w & (points[:, 2] > 0) & (second_depth > 0)
    return points, valid


def _median_parallax_degrees(
    points: np.ndarray,
    valid: np.ndarray,
    rotation: np.ndarray,
    translation: np.ndarray,
) -> float:
    if not np.any(valid):
        return 0.0
    camera_two_center = -rotation.T @ translation.reshape(3)
    ray_one = points[valid]
    ray_two = points[valid] - camera_two_center[None, :]
    ray_one /= np.linalg.norm(ray_one, axis=1, keepdims=True)
    ray_two /= np.linalg.norm(ray_two, axis=1, keepdims=True)
    cosine = np.clip(np.sum(ray_one * ray_two, axis=1), -1.0, 1.0)
    return float(np.median(np.degrees(np.arccos(cosine))))


def analyze_pair(
    first: FeatureSet,
    second: FeatureSet,
    first_camera: Mapping[str, Any],
    second_camera: Mapping[str, Any],
    first_size: Tuple[int, int],
    second_size: Tuple[int, int],
    config: Mapping[str, Any],
    duplicate_content: bool = False,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    pair_id = f"{first.image_id}__{second.image_id}"
    if duplicate_content:
        public = {
            "pair_id": pair_id,
            "image_ids": [first.image_id, second.image_id],
            "status": "unavailable",
            "detector": first.detector,
            "match_count": 0,
            "inlier_count": 0,
            "inlier_ratio": 0.0,
            "degeneracy": "duplicate_image_content",
            "failure_reasons": ["duplicate_image_content"],
        }
        return public, {"matches": [], "inlier_mask": np.zeros(0, dtype=bool)}

    matches = mutual_ratio_matches(first, second, float(config["feature_ratio_test"]))
    if len(matches) < 8:
        public = {
            "pair_id": pair_id,
            "image_ids": [first.image_id, second.image_id],
            "status": "unavailable",
            "detector": first.detector,
            "match_count": len(matches),
            "inlier_count": 0,
            "inlier_ratio": 0.0,
            "degeneracy": None,
            "failure_reasons": ["insufficient_feature_matches"],
        }
        return public, {"matches": matches, "inlier_mask": np.zeros(len(matches), dtype=bool)}

    first_points = np.asarray([first.points[item[0]] for item in matches], dtype=np.float64)
    second_points = np.asarray([second.points[item[1]] for item in matches], dtype=np.float64)
    diagonal = max(math.hypot(*first_size), math.hypot(*second_size))
    threshold_px = max(1.5, diagonal * float(config["ransac_diagonal_ratio"]))
    fundamental, fundamental_mask = cv2.findFundamentalMat(
        first_points,
        second_points,
        cv2.USAC_MAGSAC,
        threshold_px,
        0.999,
        10000,
    )
    homography, homography_mask = cv2.findHomography(
        first_points,
        second_points,
        cv2.USAC_MAGSAC,
        threshold_px,
        maxIters=10000,
        confidence=0.999,
    )
    fundamental_inliers = (
        fundamental_mask.reshape(-1).astype(bool)
        if fundamental is not None and fundamental_mask is not None
        else np.zeros(len(matches), dtype=bool)
    )
    homography_count = (
        int(np.count_nonzero(homography_mask))
        if homography is not None and homography_mask is not None
        else 0
    )
    inlier_count = int(np.count_nonzero(fundamental_inliers))
    inlier_ratio = inlier_count / max(len(matches), 1)
    runtime: Dict[str, Any] = {
        "matches": matches,
        "first_points": first_points,
        "second_points": second_points,
        "inlier_mask": fundamental_inliers,
        "rotation": None,
        "translation": None,
        "points_3d": np.empty((0, 3), dtype=np.float64),
        "triangulated_valid": np.zeros(0, dtype=bool),
    }

    parallax = 0.0
    cheirality_ratio = 0.0
    if inlier_count >= 5:
        normalized_first = _normalized_points(first_points[fundamental_inliers], first_camera)
        normalized_second = _normalized_points(second_points[fundamental_inliers], second_camera)
        focal_scale = max(
            float(first_camera["intrinsics"]["fx"]),
            float(second_camera["intrinsics"]["fx"]),
            1.0,
        )
        essential, essential_mask = cv2.findEssentialMat(
            normalized_first,
            normalized_second,
            np.eye(3),
            cv2.RANSAC,
            0.999,
            threshold_px / focal_scale,
        )
        if essential is not None:
            _, rotation, translation, pose_mask = cv2.recoverPose(
                essential,
                normalized_first,
                normalized_second,
                np.eye(3),
                mask=essential_mask,
            )
            pose_inliers = pose_mask.reshape(-1).astype(bool)
            points_3d, valid = _triangulate(
                normalized_first[pose_inliers],
                normalized_second[pose_inliers],
                rotation,
                translation,
            )
            cheirality_ratio = float(np.mean(valid)) if len(valid) else 0.0
            parallax = _median_parallax_degrees(points_3d, valid, rotation, translation)
            runtime.update(
                {
                    "rotation": rotation,
                    "translation": translation.reshape(3),
                    "points_3d": points_3d,
                    "triangulated_valid": valid,
                    "fundamental_inlier_indexes": np.flatnonzero(fundamental_inliers),
                    "pose_inlier_indexes": np.flatnonzero(fundamental_inliers)[pose_inliers],
                }
            )

    minimum_inliers = int(config["minimum_pair_inliers"])
    minimum_ratio = float(config["minimum_pair_inlier_ratio"])
    low_parallax = parallax < float(config["minimum_parallax_degrees"])
    homography_dominant = homography_count >= max(inlier_count * 0.9, minimum_inliers)
    reasons = []
    if inlier_count < minimum_inliers:
        reasons.append("insufficient_geometric_inliers")
    if inlier_ratio < minimum_ratio:
        reasons.append("insufficient_geometric_inlier_ratio")
    if cheirality_ratio < float(config["minimum_cheirality_ratio"]):
        reasons.append("insufficient_cheirality")
    if low_parallax:
        reasons.append("low_parallax")
    if homography_dominant and low_parallax:
        reasons.append("homography_dominant_degenerate_geometry")
    status = "passed" if not reasons else "partial" if inlier_count >= 8 else "unavailable"
    public = {
        "pair_id": pair_id,
        "image_ids": [first.image_id, second.image_id],
        "status": status,
        "detector": first.detector,
        "feature_count": [len(first.points), len(second.points)],
        "match_count": len(matches),
        "inlier_count": inlier_count,
        "inlier_ratio": round(inlier_ratio, 6),
        "homography_inlier_count": homography_count,
        "homography_dominant": homography_dominant,
        "cheirality_ratio": round(cheirality_ratio, 6),
        "median_parallax_degrees": round(parallax, 6),
        "ransac_threshold_px": round(threshold_px, 6),
        "scale_status": "relative",
        "failure_reasons": reasons,
    }
    return public, runtime


def connected_view_groups(
    image_ids: Sequence[str],
    pairs: Sequence[Mapping[str, Any]],
) -> List[List[str]]:
    adjacency = {image_id: set() for image_id in image_ids}
    for pair in pairs:
        if pair.get("status") != "passed":
            continue
        first, second = pair["image_ids"]
        adjacency[first].add(second)
        adjacency[second].add(first)
    groups = []
    unseen = set(image_ids)
    while unseen:
        start = sorted(unseen)[0]
        stack = [start]
        group = []
        unseen.remove(start)
        while stack:
            current = stack.pop()
            group.append(current)
            for neighbor in sorted(adjacency[current]):
                if neighbor in unseen:
                    unseen.remove(neighbor)
                    stack.append(neighbor)
        groups.append(sorted(group))
    return sorted(groups, key=lambda group: (-len(group), group))


def _pose_matrix(rotation: np.ndarray, translation: np.ndarray) -> List[List[float]]:
    camera_from_world = np.eye(4, dtype=np.float64)
    camera_from_world[:3, :3] = rotation
    camera_from_world[:3, 3] = translation.reshape(3)
    acquisition_from_camera = np.linalg.inv(camera_from_world)
    acquisition_from_camera = CAMERA_BASIS @ acquisition_from_camera
    return [
        [round(float(value), 10) for value in row]
        for row in acquisition_from_camera
    ]


def bundle_adjust_two_view(
    points_3d: np.ndarray,
    first_points: np.ndarray,
    second_points: np.ndarray,
    rotation: np.ndarray,
    translation: np.ndarray,
    maximum_points: int = 300,
) -> Dict[str, Any]:
    valid = np.isfinite(points_3d).all(axis=1)
    indexes = np.flatnonzero(valid)[:maximum_points]
    if len(indexes) < 8:
        return {
            "status": "unavailable",
            "failure_reasons": ["not_enough_points_for_bundle_adjustment"],
        }
    object_points = points_3d[indexes]
    observations_first = first_points[indexes]
    observations_second = second_points[indexes]
    initial_rotation, _ = cv2.Rodrigues(rotation)
    initial = np.concatenate(
        [initial_rotation.reshape(3), translation.reshape(3), object_points.reshape(-1)]
    )

    def residuals(parameters: np.ndarray) -> np.ndarray:
        rvec = parameters[:3]
        tvec = parameters[3:6]
        points = parameters[6:].reshape((-1, 3))
        fitted_rotation, _ = cv2.Rodrigues(rvec)
        first_projection = points[:, :2] / points[:, 2:3]
        second_camera = (fitted_rotation @ points.T).T + tvec[None, :]
        second_projection = second_camera[:, :2] / second_camera[:, 2:3]
        scale_residual = np.asarray([(np.linalg.norm(tvec) - 1.0) * 10.0])
        return np.concatenate(
            [
                (first_projection - observations_first).reshape(-1),
                (second_projection - observations_second).reshape(-1),
                scale_residual,
            ]
        )

    before = residuals(initial)
    optimized = least_squares(
        residuals,
        initial,
        loss="soft_l1",
        max_nfev=100,
    )
    after = residuals(optimized.x)
    optimized_rotation, _ = cv2.Rodrigues(optimized.x[:3])
    optimized_translation = optimized.x[3:6]
    optimized_points = optimized.x[6:].reshape((-1, 3))
    return {
        "status": "passed" if optimized.success else "partial",
        "point_count": len(indexes),
        "rmse_before": float(np.sqrt(np.mean(before[:-1] ** 2))),
        "rmse_after": float(np.sqrt(np.mean(after[:-1] ** 2))),
        "rotation": optimized_rotation,
        "translation": optimized_translation,
        "points_3d": optimized_points,
        "failure_reasons": [] if optimized.success else ["bundle_adjustment_not_converged"],
    }


def build_feature_tracks(
    public_pairs: Sequence[Mapping[str, Any]],
    runtime_pairs: Mapping[str, Mapping[str, Any]],
) -> Tuple[Dict[int, Dict[str, int]], Dict[Tuple[str, int], int]]:
    union = UnionFind()
    for pair in public_pairs:
        if pair.get("status") != "passed":
            continue
        first_id, second_id = pair["image_ids"]
        runtime = runtime_pairs[pair["pair_id"]]
        mask = np.asarray(runtime["inlier_mask"], dtype=bool)
        for match, accepted in zip(runtime["matches"], mask):
            if accepted:
                union.union((first_id, match[0]), (second_id, match[1]))
    grouped: Dict[Tuple[str, int], List[Tuple[str, int]]] = {}
    for key in list(union.parent):
        grouped.setdefault(union.find(key), []).append(key)
    tracks: Dict[int, Dict[str, int]] = {}
    key_to_track: Dict[Tuple[str, int], int] = {}
    for members in grouped.values():
        by_view: Dict[str, int] = {}
        conflict = False
        for image_id, keypoint_index in members:
            if image_id in by_view and by_view[image_id] != keypoint_index:
                conflict = True
                break
            by_view[image_id] = keypoint_index
        if conflict or len(by_view) < 2:
            continue
        track_id = len(tracks)
        tracks[track_id] = by_view
        for member in members:
            key_to_track[member] = track_id
    return tracks, key_to_track


def _initial_landmarks(
    pair: Mapping[str, Any],
    runtime: Mapping[str, Any],
    key_to_track: Mapping[Tuple[str, int], int],
) -> Dict[int, np.ndarray]:
    first_id, second_id = pair["image_ids"]
    indexes = np.asarray(runtime.get("pose_inlier_indexes", []), dtype=int)
    points = np.asarray(runtime.get("points_3d", []), dtype=np.float64)
    valid = np.asarray(runtime.get("triangulated_valid", []), dtype=bool)
    landmarks: Dict[int, np.ndarray] = {}
    for local_index, match_index in enumerate(indexes):
        if local_index >= len(points) or local_index >= len(valid) or not valid[local_index]:
            continue
        first_keypoint, second_keypoint, _ = runtime["matches"][int(match_index)]
        track_id = key_to_track.get((first_id, first_keypoint))
        if track_id is None:
            track_id = key_to_track.get((second_id, second_keypoint))
        if track_id is not None:
            landmarks[track_id] = points[local_index]
    return landmarks


def _register_view_pnp(
    image_id: str,
    tracks: Mapping[int, Mapping[str, int]],
    landmarks: Mapping[int, np.ndarray],
    features: Mapping[str, FeatureSet],
    camera: Mapping[str, Any],
    reprojection_threshold: float,
) -> Optional[Tuple[np.ndarray, np.ndarray, int, float]]:
    object_points = []
    image_points = []
    for track_id, observations in tracks.items():
        if track_id not in landmarks or image_id not in observations:
            continue
        object_points.append(landmarks[track_id])
        image_points.append(features[image_id].points[observations[image_id]])
    if len(object_points) < 6:
        return None
    success, rotation_vector, translation, inliers = cv2.solvePnPRansac(
        np.asarray(object_points, dtype=np.float64),
        np.asarray(image_points, dtype=np.float64),
        intrinsic_matrix(camera),
        None,
        reprojectionError=reprojection_threshold,
        confidence=0.999,
        iterationsCount=1000,
        flags=cv2.SOLVEPNP_EPNP,
    )
    if not success or inliers is None or len(inliers) < 6:
        return None
    rotation, _ = cv2.Rodrigues(rotation_vector)
    projected, _ = cv2.projectPoints(
        np.asarray(object_points, dtype=np.float64)[inliers[:, 0]],
        rotation_vector,
        translation,
        intrinsic_matrix(camera),
        None,
    )
    residual = np.linalg.norm(
        projected.reshape((-1, 2))
        - np.asarray(image_points, dtype=np.float64)[inliers[:, 0]],
        axis=1,
    )
    return rotation, translation.reshape(3), len(inliers), float(np.mean(residual))


def _triangulate_new_landmarks(
    new_image_id: str,
    poses: Mapping[str, Tuple[np.ndarray, np.ndarray]],
    tracks: Mapping[int, Mapping[str, int]],
    key_to_track: Mapping[Tuple[str, int], int],
    landmarks: Dict[int, np.ndarray],
    features: Mapping[str, FeatureSet],
    cameras: Mapping[str, Mapping[str, Any]],
    public_pairs: Sequence[Mapping[str, Any]],
    runtime_pairs: Mapping[str, Mapping[str, Any]],
) -> int:
    added = 0
    for pair in public_pairs:
        if pair.get("status") != "passed" or new_image_id not in pair["image_ids"]:
            continue
        first_id, second_id = pair["image_ids"]
        other_id = second_id if first_id == new_image_id else first_id
        if other_id not in poses or new_image_id not in poses:
            continue
        runtime = runtime_pairs[pair["pair_id"]]
        mask = np.asarray(runtime["inlier_mask"], dtype=bool)
        first_points = []
        second_points = []
        track_ids = []
        for match, accepted in zip(runtime["matches"], mask):
            if not accepted:
                continue
            track_id = key_to_track.get((first_id, match[0]))
            if track_id is None or track_id in landmarks:
                continue
            first_points.append(features[first_id].points[match[0]])
            second_points.append(features[second_id].points[match[1]])
            track_ids.append(track_id)
        if not track_ids:
            continue
        normalized_first = _normalized_points(np.asarray(first_points), cameras[first_id])
        normalized_second = _normalized_points(np.asarray(second_points), cameras[second_id])
        first_rotation, first_translation = poses[first_id]
        second_rotation, second_translation = poses[second_id]
        first_projection = np.column_stack([first_rotation, first_translation])
        second_projection = np.column_stack([second_rotation, second_translation])
        homogeneous = cv2.triangulatePoints(
            first_projection,
            second_projection,
            normalized_first.T,
            normalized_second.T,
        )
        valid_w = np.abs(homogeneous[3]) > 1e-9
        points = np.full((len(track_ids), 3), np.nan)
        points[valid_w] = (homogeneous[:3, valid_w] / homogeneous[3, valid_w]).T
        first_depth = (first_rotation @ points.T + first_translation.reshape(3, 1)).T[:, 2]
        second_depth = (second_rotation @ points.T + second_translation.reshape(3, 1)).T[:, 2]
        valid = valid_w & (first_depth > 0) & (second_depth > 0)
        for track_id, point, accepted in zip(track_ids, points, valid):
            if accepted:
                landmarks[track_id] = point
                added += 1
    return added


def bundle_adjust_scene(
    poses: Mapping[str, Tuple[np.ndarray, np.ndarray]],
    landmarks: Mapping[int, np.ndarray],
    tracks: Mapping[int, Mapping[str, int]],
    features: Mapping[str, FeatureSet],
    cameras: Mapping[str, Mapping[str, Any]],
    maximum_points: int = 300,
) -> Tuple[Dict[str, Tuple[np.ndarray, np.ndarray]], Dict[int, np.ndarray], Dict[str, Any]]:
    camera_ids = sorted(poses)
    usable_tracks = [
        track_id
        for track_id, observations in tracks.items()
        if track_id in landmarks
        and sum(image_id in poses for image_id in observations) >= 2
    ][:maximum_points]
    if len(camera_ids) < 2 or len(usable_tracks) < 8:
        return dict(poses), dict(landmarks), {
            "status": "unavailable",
            "failure_reasons": ["not_enough_scene_constraints_for_bundle_adjustment"],
        }
    anchor_id = camera_ids[0]
    variable_cameras = camera_ids[1:]
    camera_parameters = []
    for image_id in variable_cameras:
        rotation, translation = poses[image_id]
        rotation_vector, _ = cv2.Rodrigues(rotation)
        camera_parameters.extend(rotation_vector.reshape(3))
        camera_parameters.extend(translation.reshape(3))
    point_parameters = np.concatenate([landmarks[track_id] for track_id in usable_tracks])
    initial = np.asarray([*camera_parameters, *point_parameters], dtype=np.float64)
    initial_scale = max(float(np.linalg.norm(poses[variable_cameras[0]][1])), 1e-8)

    observations = []
    for point_index, track_id in enumerate(usable_tracks):
        for image_id, keypoint_index in tracks[track_id].items():
            if image_id not in poses:
                continue
            normalized = _normalized_points(
                features[image_id].points[keypoint_index][None, :],
                cameras[image_id],
            )[0]
            observations.append((point_index, image_id, normalized))

    def unpack(parameters: np.ndarray):
        result = {anchor_id: poses[anchor_id]}
        offset = 0
        for image_id in variable_cameras:
            rotation, _ = cv2.Rodrigues(parameters[offset:offset + 3])
            translation = parameters[offset + 3:offset + 6]
            result[image_id] = (rotation, translation)
            offset += 6
        points = parameters[offset:].reshape((-1, 3))
        return result, points

    def residuals(parameters: np.ndarray) -> np.ndarray:
        fitted_poses, points = unpack(parameters)
        values = []
        for point_index, image_id, observed in observations:
            rotation, translation = fitted_poses[image_id]
            camera_point = rotation @ points[point_index] + translation
            if camera_point[2] <= 1e-8:
                values.extend([10.0, 10.0])
            else:
                predicted = camera_point[:2] / camera_point[2]
                values.extend(predicted - observed)
        first_translation = fitted_poses[variable_cameras[0]][1]
        values.append((np.linalg.norm(first_translation) - initial_scale) * 10.0)
        return np.asarray(values, dtype=np.float64)

    before = residuals(initial)
    optimized = least_squares(
        residuals,
        initial,
        loss="soft_l1",
        max_nfev=100,
    )
    fitted_poses, fitted_points = unpack(optimized.x)
    after = residuals(optimized.x)
    updated_landmarks = dict(landmarks)
    for track_id, point in zip(usable_tracks, fitted_points):
        updated_landmarks[track_id] = point
    report = {
        "status": "passed" if optimized.success else "partial",
        "camera_count": len(camera_ids),
        "point_count": len(usable_tracks),
        "observation_count": len(observations),
        "rmse_before": float(np.sqrt(np.mean(before[:-1] ** 2))),
        "rmse_after": float(np.sqrt(np.mean(after[:-1] ** 2))),
        "failure_reasons": [] if optimized.success else ["bundle_adjustment_not_converged"],
    }
    return fitted_poses, updated_landmarks, report


def analyze_multiview(
    views: Sequence[Mapping[str, Any]],
    cameras: Mapping[str, Mapping[str, Any]],
    config: Mapping[str, Any],
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    image_ids = [str(view["image_id"]) for view in views]
    if len(views) == 1:
        public = {
            "status": "unavailable",
            "pairwise_geometry": [],
            "view_groups": [{"view_group_id": "group-01", "image_ids": image_ids, "status": "single_view"}],
            "camera_poses": {},
            "sparse_point_count": 0,
            "scale_status": "relative",
            "failure_reasons": ["single_view_only"],
        }
        return public, {"features": {}, "pairs": {}, "sparse_points": np.empty((0, 3))}

    features = {
        image_id: extract_features(
            image_id,
            Path(view["normalized_path"]),
            int(config["feature_long_side"]),
            int(config["sift_max_features"]),
        )
        for image_id, view in zip(image_ids, views)
    }
    public_pairs = []
    runtime_pairs: Dict[str, Any] = {}
    views_by_id = {str(view["image_id"]): view for view in views}
    for first_id, second_id in itertools.combinations(image_ids, 2):
        first_view = views_by_id[first_id]
        second_view = views_by_id[second_id]
        public, runtime = analyze_pair(
            features[first_id],
            features[second_id],
            cameras[first_id],
            cameras[second_id],
            (int(first_view["normalized_width"]), int(first_view["normalized_height"])),
            (int(second_view["normalized_width"]), int(second_view["normalized_height"])),
            config,
            duplicate_content=first_view["sha256"] == second_view["sha256"],
        )
        public_pairs.append(public)
        runtime_pairs[public["pair_id"]] = runtime

    groups = connected_view_groups(image_ids, public_pairs)
    tracks, key_to_track = build_feature_tracks(public_pairs, runtime_pairs)
    public_groups = []
    camera_poses: Dict[str, List[List[float]]] = {}
    sparse_points = np.empty((0, 3), dtype=np.float64)
    scene_landmarks: Dict[int, np.ndarray] = {}
    scene_poses: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    bundle_adjustment: Dict[str, Any] = {
        "status": "unavailable",
        "failure_reasons": ["no_accepted_multiview_pair"],
    }
    for group_index, group in enumerate(groups, 1):
        accepted_pairs = [
            pair
            for pair in public_pairs
            if pair["status"] == "passed"
            and set(pair["image_ids"]).issubset(group)
        ]
        group_status = "passed" if len(group) >= 2 and accepted_pairs else "unavailable"
        public_groups.append(
            {
                "view_group_id": f"group-{group_index:02d}",
                "image_ids": group,
                "status": group_status,
                "pair_ids": [pair["pair_id"] for pair in accepted_pairs],
            }
        )
        if group_status != "passed" or camera_poses:
            continue
        best = max(
            accepted_pairs,
            key=lambda item: (
                item["inlier_count"],
                item["median_parallax_degrees"],
            ),
        )
        runtime = runtime_pairs[best["pair_id"]]
        first_id, second_id = best["image_ids"]
        rotation = runtime["rotation"]
        translation = runtime["translation"]
        valid = runtime["triangulated_valid"]
        poses: Dict[str, Tuple[np.ndarray, np.ndarray]] = {
            first_id: (np.eye(3), np.zeros(3)),
            second_id: (rotation, translation),
        }
        landmarks = _initial_landmarks(best, runtime, key_to_track)
        pending = [image_id for image_id in group if image_id not in poses]
        registration = []
        while pending:
            progress = False
            for image_id in list(pending):
                result = _register_view_pnp(
                    image_id,
                    tracks,
                    landmarks,
                    features,
                    cameras[image_id],
                    max(1.5, math.hypot(
                        views_by_id[image_id]["normalized_width"],
                        views_by_id[image_id]["normalized_height"],
                    ) * float(config["ransac_diagonal_ratio"])),
                )
                if result is None:
                    continue
                registered_rotation, registered_translation, inlier_count, mean_error = result
                poses[image_id] = (registered_rotation, registered_translation)
                added = _triangulate_new_landmarks(
                    image_id,
                    poses,
                    tracks,
                    key_to_track,
                    landmarks,
                    features,
                    cameras,
                    public_pairs,
                    runtime_pairs,
                )
                registration.append(
                    {
                        "image_id": image_id,
                        "status": "passed",
                        "pnp_inlier_count": inlier_count,
                        "mean_reprojection_error_px": round(mean_error, 6),
                        "new_landmark_count": added,
                    }
                )
                pending.remove(image_id)
                progress = True
            if not progress:
                break
        for image_id in pending:
            registration.append(
                {
                    "image_id": image_id,
                    "status": "unavailable",
                    "failure_reasons": ["insufficient_2d_3d_tracks_for_pnp"],
                }
            )
        poses, landmarks, bundle_adjustment = bundle_adjust_scene(
            poses,
            landmarks,
            tracks,
            features,
            cameras,
        )
        scene_landmarks = landmarks
        scene_poses = poses
        sparse_points = (
            np.asarray(list(landmarks.values()), dtype=np.float64)
            if landmarks
            else np.empty((0, 3), dtype=np.float64)
        )
        camera_poses.update(
            {
                image_id: _pose_matrix(rotation_value, translation_value)
                for image_id, (rotation_value, translation_value) in poses.items()
            }
        )
        public_groups[-1]["registered_image_ids"] = sorted(poses)
        public_groups[-1]["registration"] = registration

    accepted_count = sum(pair["status"] == "passed" for pair in public_pairs)
    status = "passed" if accepted_count and any(len(group) >= 2 for group in groups) else "unavailable"
    reasons = [] if status == "passed" else ["no_accepted_multiview_group"]
    public = {
        "status": status,
        "pairwise_geometry": public_pairs,
        "view_groups": public_groups,
        "camera_poses": camera_poses,
        "sparse_point_count": int(len(sparse_points)),
        "feature_track_count": len(tracks),
        "scale_status": "relative",
        "bundle_adjustment": {
            key: value
            for key, value in bundle_adjustment.items()
            if key not in {"rotation", "translation", "points_3d"}
        },
        "failure_reasons": reasons,
        "validation_scope": "capability_implemented_real_multiview_accuracy_unvalidated",
    }
    return public, {
        "features": features,
        "pairs": runtime_pairs,
        "sparse_points": sparse_points,
        "camera_poses": camera_poses,
        "tracks": tracks,
        "landmarks": scene_landmarks,
        "poses": scene_poses,
    }
