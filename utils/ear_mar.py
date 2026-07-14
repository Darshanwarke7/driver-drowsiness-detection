"""
Eye Aspect Ratio (EAR) and Mouth Aspect Ratio (MAR) calculations
using MediaPipe FaceMesh 468-point landmarks.
"""
import numpy as np
from scipy.spatial import distance as dist

# MediaPipe FaceMesh landmark indices
LEFT_EYE = [362, 385, 387, 263, 373, 380]   # p1..p6 (outer, top1, top2, inner, bottom2, bottom1)
RIGHT_EYE = [33, 160, 158, 133, 153, 144]

# Mouth landmarks for MAR (inner lip top/bottom + corners)
MOUTH_TOP = 13
MOUTH_BOTTOM = 14
MOUTH_LEFT = 78
MOUTH_RIGHT = 308

# Head pose reference points (2D indices into landmarks)
HEAD_POSE_POINTS = {
    "nose_tip": 1,
    "chin": 152,
    "left_eye_corner": 33,
    "right_eye_corner": 263,
    "left_mouth_corner": 61,
    "right_mouth_corner": 291,
}


def _landmark_xy(landmarks, idx, w, h):
    lm = landmarks[idx]
    return np.array([lm.x * w, lm.y * h])


def eye_aspect_ratio(landmarks, eye_indices, w, h):
    pts = [_landmark_xy(landmarks, i, w, h) for i in eye_indices]
    p1, p2, p3, p4, p5, p6 = pts
    vertical_1 = dist.euclidean(p2, p6)
    vertical_2 = dist.euclidean(p3, p5)
    horizontal = dist.euclidean(p1, p4)
    if horizontal == 0:
        return 0.0
    return (vertical_1 + vertical_2) / (2.0 * horizontal)


def average_ear(landmarks, w, h):
    left = eye_aspect_ratio(landmarks, LEFT_EYE, w, h)
    right = eye_aspect_ratio(landmarks, RIGHT_EYE, w, h)
    return (left + right) / 2.0, left, right


def mouth_aspect_ratio(landmarks, w, h):
    top = _landmark_xy(landmarks, MOUTH_TOP, w, h)
    bottom = _landmark_xy(landmarks, MOUTH_BOTTOM, w, h)
    left = _landmark_xy(landmarks, MOUTH_LEFT, w, h)
    right = _landmark_xy(landmarks, MOUTH_RIGHT, w, h)

    vertical = dist.euclidean(top, bottom)
    horizontal = dist.euclidean(left, right)
    if horizontal == 0:
        return 0.0
    return vertical / horizontal
