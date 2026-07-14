"""
Head pose estimation (pitch / yaw / roll) via cv2.solvePnP
mapping a generic 3D face model to 2D MediaPipe landmarks.
"""
import cv2
import numpy as np
from utils.ear_mar import HEAD_POSE_POINTS

# Generic 3D model points (mm), approximate average human face geometry
MODEL_POINTS = np.array([
    (0.0, 0.0, 0.0),          # Nose tip
    (0.0, -330.0, -65.0),     # Chin
    (-225.0, 170.0, -135.0),  # Left eye left corner
    (225.0, 170.0, -135.0),   # Right eye right corner
    (-150.0, -150.0, -125.0), # Left mouth corner
    (150.0, -150.0, -125.0),  # Right mouth corner
], dtype=np.float64)


def estimate_head_pose(landmarks, w, h):
    image_points = np.array([
        (landmarks[HEAD_POSE_POINTS["nose_tip"]].x * w, landmarks[HEAD_POSE_POINTS["nose_tip"]].y * h),
        (landmarks[HEAD_POSE_POINTS["chin"]].x * w, landmarks[HEAD_POSE_POINTS["chin"]].y * h),
        (landmarks[HEAD_POSE_POINTS["left_eye_corner"]].x * w, landmarks[HEAD_POSE_POINTS["left_eye_corner"]].y * h),
        (landmarks[HEAD_POSE_POINTS["right_eye_corner"]].x * w, landmarks[HEAD_POSE_POINTS["right_eye_corner"]].y * h),
        (landmarks[HEAD_POSE_POINTS["left_mouth_corner"]].x * w, landmarks[HEAD_POSE_POINTS["left_mouth_corner"]].y * h),
        (landmarks[HEAD_POSE_POINTS["right_mouth_corner"]].x * w, landmarks[HEAD_POSE_POINTS["right_mouth_corner"]].y * h),
    ], dtype=np.float64)

    focal_length = w
    center = (w / 2, h / 2)
    camera_matrix = np.array([
        [focal_length, 0, center[0]],
        [0, focal_length, center[1]],
        [0, 0, 1]
    ], dtype=np.float64)

    dist_coeffs = np.zeros((4, 1))  # assume no lens distortion

    success, rotation_vector, _ = cv2.solvePnP(
        MODEL_POINTS, image_points, camera_matrix, dist_coeffs,
        flags=cv2.SOLVEPNP_ITERATIVE
    )
    if not success:
        return 0.0, 0.0, 0.0

    rotation_mat, _ = cv2.Rodrigues(rotation_vector)
    pose_mat = cv2.hconcat((rotation_mat, np.zeros((3, 1))))
    _, _, _, _, _, _, euler_angles = cv2.decomposeProjectionMatrix(pose_mat)

    pitch, yaw, roll = [float(a) for a in euler_angles]
    return pitch, yaw, roll
