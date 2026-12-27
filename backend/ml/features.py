"""
手部 21 关键点三维骨架几何特征提取模块（90 维 Sim-to-Real 鲁棒特征向量）。

针对真实摄像头（MediaPipe Hands）与仿真骨架的域差异进行了深度优化：
1. Z 轴衰减（Monocular Z-damping）：单目摄像头深度估计噪声较大，对 Z 分量做适度衰减，
   以高精度 XY 平面几何与关节角度为主导，显著提升实拍泛化能力。
2. 左右手与镜像不变性（Handedness / Mirror Invariance）：
   在手掌局部坐标系下自动统一左右手方向，同时保留 2D 竖直/水平/倒置倾角特征，
   无论左手、右手、是否开启镜像翻转，均可稳定识别。
3. 显式指尖成对距离与伸展比（10 维成对指尖距 + 5 维伸展比 + 5 维指尖到掌心距）：
   直接刻画 OK 捏合、V 字张开、并拢、撮指、握拳等关键拓扑关系。

特征构成（总计 90 维 float32）：
  - 15D: 15 个指关节弯曲角（每指 3 关节，归一化至 [0, 1]）
  -  5D: 5 指伸展比（tip-to-wrist / mcp-to-wrist）
  -  5D: 5 指尖到掌心中心归一化距离
  - 10D: 5 指尖两两成对归一化距离（C(5,2) = 10）
  -  4D: 相邻手指指间张角（归一化至 [0, 1]）
  -  6D: 2D 全局朝向特征（手掌主轴与食指轴的 |sin|, cos, |cos|，左右镜像不变）
  - 45D: 镜像规范化、掌心尺度归一化的 15 个关键关节点 3D 坐标（15 x 3）
"""

from __future__ import annotations

from typing import Any

import numpy as np

# Joint triplets (a, b, c) for computing bend angle at vertex b: 3 per finger = 15 angles
FINGER_ANGLE_TRIPLETS: list[tuple[int, int, int]] = [
    # Thumb
    (0, 1, 2), (1, 2, 3), (2, 3, 4),
    # Index
    (0, 5, 6), (5, 6, 7), (6, 7, 8),
    # Middle
    (0, 9, 10), (9, 10, 11), (10, 11, 12),
    # Ring
    (0, 13, 14), (13, 14, 15), (14, 15, 16),
    # Pinky
    (0, 17, 18), (17, 18, 19), (18, 19, 20),
]

FINGERTIP_INDICES: tuple[int, ...] = (4, 8, 12, 16, 20)
FINGER_MCP_INDICES: tuple[int, ...] = (2, 5, 9, 13, 17)
FINGER_PIP_INDICES: tuple[int, ...] = (3, 6, 10, 14, 18)

# 15 key anatomical joints for compact 45D coordinate encoding (MCPs, PIPs, TIPs of all 5 fingers)
KEY_JOINT_INDICES: tuple[int, ...] = (
    2, 3, 4,
    5, 6, 8,
    9, 10, 12,
    13, 14, 16,
    17, 18, 20,
)

# All 10 pairs among the 5 fingertips
TIP_PAIRS: tuple[tuple[int, int], ...] = (
    (4, 8), (4, 12), (4, 16), (4, 20),
    (8, 12), (8, 16), (8, 20),
    (12, 16), (12, 20),
    (16, 20),
)


def _angle_between(v1: np.ndarray, v2: np.ndarray) -> float:
    """Return angle in radians [0, pi] between vectors v1 and v2."""
    n1 = float(np.linalg.norm(v1))
    n2 = float(np.linalg.norm(v2))
    if n1 < 1e-8 or n2 < 1e-8:
        return 0.0
    cos_theta = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
    return float(np.arccos(cos_theta))


def extract_hand_features(landmarks: np.ndarray | list[list[float]]) -> tuple[np.ndarray, dict[str, Any]]:
    """
    Extract a 90D float32 sim-to-real geometric feature vector and interpretable summary.
    """
    pts = np.asarray(landmarks, dtype=np.float32)
    if pts.shape != (21, 3):
        raise ValueError(f"Expected landmarks shape (21, 3), got {pts.shape}")

    wrist = pts[0]
    rel = (pts - wrist).copy()  # (21, 3)

    # Dampen monocular Z noise (MediaPipe Z is noisy & depth-compressed vs XY)
    rel_damped = rel.copy()
    rel_damped[:, 2] *= 0.28

    # Robust palm scale using 2D+damped-Z average of wrist->index_mcp, wrist->middle_mcp, wrist->pinky_mcp
    d_idx = float(np.linalg.norm(rel_damped[5]))
    d_mid = float(np.linalg.norm(rel_damped[9]))
    d_pnk = float(np.linalg.norm(rel_damped[17]))
    palm_scale = (0.30 * d_idx + 0.45 * d_mid + 0.25 * d_pnk)
    if palm_scale < 1e-5:
        palm_scale = float(np.linalg.norm(rel_damped[9, :2])) + 1e-5
    if palm_scale < 1e-5:
        palm_scale = 1.0

    norm_pts = rel_damped / palm_scale  # (21, 3)

    # 1. 15D finger joint flexion angles (computed on Z-damped normalized coordinates)
    flexion_15 = np.zeros(15, dtype=np.float32)
    for idx, (a, b, c) in enumerate(FINGER_ANGLE_TRIPLETS):
        v_prev = norm_pts[b] - norm_pts[a]
        v_next = norm_pts[c] - norm_pts[b]
        flexion_15[idx] = _angle_between(v_prev, v_next) / np.pi

    # 2. 5D finger extension ratios: dist(tip, wrist) / dist(mcp, wrist)
    # Plus tip-vs-pip projection robustness for real MediaPipe monocular hands
    ext_ratios_5 = np.zeros(5, dtype=np.float32)
    for f_i, (mcp_i, tip_i) in enumerate(zip(FINGER_MCP_INDICES, FINGERTIP_INDICES)):
        d_tip = float(np.linalg.norm(norm_pts[tip_i]))
        d_mcp = float(np.linalg.norm(norm_pts[mcp_i])) + 1e-5
        if f_i == 0:
            d_thumb_span = float(np.linalg.norm(norm_pts[4] - norm_pts[17]))
            d_thumb_idx = float(np.linalg.norm(norm_pts[4] - norm_pts[5]))
            ext_ratios_5[0] = np.clip(0.55 * d_thumb_span + 0.45 * d_thumb_idx, 0.0, 2.5)
        else:
            d_pip = float(np.linalg.norm(norm_pts[FINGER_PIP_INDICES[f_i]])) + 1e-5
            # Real webcam curled fingers often curl toward camera so tip->wrist drops below pip->wrist
            ratio_mcp = d_tip / d_mcp
            ratio_pip = d_tip / d_pip
            ext_ratios_5[f_i] = np.clip(0.68 * ratio_mcp + 0.32 * (ratio_pip * 1.35), 0.0, 2.6)

    # 3. 5D fingertip-to-palm-center normalized distances
    palm_center = (norm_pts[0] + norm_pts[5] + norm_pts[9] + norm_pts[13] + norm_pts[17]) / 5.0
    tip_to_palm_5 = np.array(
        [float(np.linalg.norm(norm_pts[tip] - palm_center)) for tip in FINGERTIP_INDICES],
        dtype=np.float32,
    )

    # 4. 10D pairwise fingertip distances (mirror & rotation invariant!)
    tip_pairs_10 = np.array(
        [float(np.linalg.norm(norm_pts[a] - norm_pts[b])) for a, b in TIP_PAIRS],
        dtype=np.float32,
    )

    # 5. 4D inter-finger spread angles between adjacent finger rays (mcp -> tip)
    finger_dirs = [
        norm_pts[tip] - norm_pts[mcp]
        for mcp, tip in zip(FINGER_MCP_INDICES, FINGERTIP_INDICES)
    ]
    spread_4 = np.array(
        [_angle_between(finger_dirs[i], finger_dirs[i + 1]) / np.pi for i in range(4)],
        dtype=np.float32,
    )

    # 6. 6D global 2D orientation features (left/right mirror-invariant!)
    # Screen coords: +Y is down, so upright hand has palm_vec.y < 0.
    palm_vec_2d = norm_pts[9, :2]  # wrist -> middle_mcp in 2D
    pv_norm = float(np.linalg.norm(palm_vec_2d)) + 1e-6
    px_u = float(palm_vec_2d[0] / pv_norm)
    py_u = float(palm_vec_2d[1] / pv_norm)  # -1 = upright, 0 = horizontal, +1 = inverted/down

    idx_vec_2d = norm_pts[8, :2] - norm_pts[5, :2]  # index_mcp -> index_tip in 2D
    iv_norm = float(np.linalg.norm(idx_vec_2d)) + 1e-6
    ix_u = float(idx_vec_2d[0] / iv_norm)
    iy_u = float(idx_vec_2d[1] / iv_norm)

    # Use abs(x) so left-tilt and right-tilt map identically (100% mirror invariant!)
    orient_6 = np.array(
        [
            abs(px_u),          # 0=vertical, 1=horizontal
            py_u,               # -1=up, 0=horizontal, +1=down
            abs(py_u),          # 1=vertical, 0=horizontal
            abs(ix_u),          # index horizontalness
            iy_u,               # index up (-1) vs down (+1)
            float(np.clip(abs(px_u) * abs(py_u) * 2.0, 0.0, 1.0)),  # diagonalness (peaks at 45 deg!)
        ],
        dtype=np.float32,
    )

    # 7. 45D canonicalized hand-frame coordinates (mirror-invariant local frame!)
    # Build orthonormal 2D basis in XY: e_y along wrist->middle_mcp, e_x toward pinky (canonicalized!)
    e_y = np.array([px_u, py_u], dtype=np.float32)
    e_x = np.array([-py_u, px_u], dtype=np.float32)
    # Ensure pinky (17) is always on the +e_x side (eliminates left-hand / right-hand / mirror flip!)
    pinky_proj = float(np.dot(norm_pts[17, :2] - norm_pts[5, :2], e_x))
    if pinky_proj < 0.0:
        e_x = -e_x

    # Down-weight raw synthetic Z in canonical coords so real monocular MediaPipe Z noise never dominates
    canon_coords = np.zeros((len(KEY_JOINT_INDICES), 3), dtype=np.float32)
    for j_i, lm_idx in enumerate(KEY_JOINT_INDICES):
        p = norm_pts[lm_idx]
        canon_coords[j_i, 0] = float(np.dot(p[:2], e_x))
        canon_coords[j_i, 1] = float(np.dot(p[:2], e_y))
        canon_coords[j_i, 2] = float(p[2]) * 0.35
    coords_45 = canon_coords.reshape(-1)  # 45D

    # Concatenate -> 15 + 5 + 5 + 10 + 4 + 6 + 45 = 90D
    feature_vec = np.concatenate(
        [flexion_15, ext_ratios_5, tip_to_palm_5, tip_pairs_10, spread_4, orient_6, coords_45]
    ).astype(np.float32)

    # --- Interpretable feature summary for live HUD & debugging ---
    # Finger curl [0..1]: 0 = fully straight, 1 = fully curled
    finger_curl: list[float] = []
    # Thumb curl from thumb flexion + thumb-to-pinky reach
    thumb_bend = float(np.mean(flexion_15[1:3]))
    thumb_reach = float(ext_ratios_5[0])
    thumb_curl = float(np.clip(0.45 * (thumb_bend * 2.2) + 0.55 * (1.0 - (thumb_reach - 0.55) / 0.85), 0.0, 1.0))
    finger_curl.append(round(thumb_curl, 3))

    for f_i in range(1, 5):
        joint_bend = float(np.mean(flexion_15[f_i * 3 : (f_i + 1) * 3]))
        # Extended finger has ext_ratio ~1.75-2.05; curled finger has ext_ratio ~0.75-1.15
        ext_norm = float(np.clip((ext_ratios_5[f_i] - 0.90) / 0.90, 0.0, 1.0))
        curl_val = float(np.clip(0.55 * (1.0 - ext_norm) + 0.45 * np.clip(joint_bend * 2.1, 0.0, 1.0), 0.0, 1.0))
        finger_curl.append(round(curl_val, 3))

    avg_spread = float(np.clip(np.mean(spread_4) * 3.2, 0.0, 1.0))
    hand_openness = float(np.clip(0.78 * (1.0 - float(np.mean(finger_curl))) + 0.22 * avg_spread, 0.0, 1.0))

    # 2D readable palm orientation
    if py_u > 0.55:
        palm_orientation = "down"
    elif abs(px_u) > 0.72:
        palm_orientation = "side"
    elif abs(px_u) > 0.38:
        palm_orientation = "tilt"
    else:
        palm_orientation = "front"

    summary = {
        "finger_curl": finger_curl,
        "hand_openness": round(hand_openness, 3),
        "palm_orientation": palm_orientation,
        "tilt_deg": round(float(np.degrees(np.arctan2(abs(px_u), -py_u))), 1),
    }
    return feature_vec, summary


def _compute_damped_palm_stats(pts: np.ndarray) -> tuple[np.ndarray, float, np.ndarray, np.ndarray, np.ndarray]:
    """Return Z-damped points, robust palm scale, palm center, palm 2D unit axis, and index 2D unit axis."""
    p = pts.copy().astype(np.float32)
    p[:, 2] *= 0.28
    wrist = p[0]
    rel = p - wrist
    d_idx = float(np.linalg.norm(rel[5]))
    d_mid = float(np.linalg.norm(rel[9]))
    d_pnk = float(np.linalg.norm(rel[17]))
    palm_scale = 0.30 * d_idx + 0.45 * d_mid + 0.25 * d_pnk
    if palm_scale < 1e-5:
        palm_scale = float(np.linalg.norm(rel[9, :2])) + 1e-5
    if palm_scale < 1e-5:
        palm_scale = 1.0

    palm_center = (p[0] + p[5] + p[9] + p[13] + p[17]) / 5.0
    palm_vec_2d = rel[9, :2]
    palm_axis = palm_vec_2d / (float(np.linalg.norm(palm_vec_2d)) + 1e-6)
    idx_vec_2d = p[8, :2] - p[5, :2]
    idx_axis = idx_vec_2d / (float(np.linalg.norm(idx_vec_2d)) + 1e-6)
    return p, palm_scale, palm_center, palm_axis, idx_axis


def _bbox_iou_2d(pts_a: np.ndarray, pts_b: np.ndarray) -> float:
    """Compute 2D XY bounding box IoU between two hands."""
    ax1, ay1 = float(np.min(pts_a[:, 0])), float(np.min(pts_a[:, 1]))
    ax2, ay2 = float(np.max(pts_a[:, 0])), float(np.max(pts_a[:, 1]))
    bx1, by1 = float(np.min(pts_b[:, 0])), float(np.min(pts_b[:, 1]))
    bx2, by2 = float(np.max(pts_b[:, 0])), float(np.max(pts_b[:, 1]))

    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(1e-6, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(1e-6, (bx2 - bx1) * (by2 - by1))
    return float(np.clip(inter / (area_a + area_b - inter + 1e-6), 0.0, 1.0))


def extract_two_hand_features(
    hands_landmarks: np.ndarray | list[list[list[float]]],
) -> tuple[np.ndarray, dict[str, Any]]:
    """
    Extract a 200D float32 order-invariant & mirror-invariant dual-hand geometric feature vector.

    Composition (200D):
      - 90D: Symmetric mean of the two hands' 90D single-hand features: 0.5 * (f_a + f_b)
      - 90D: Symmetric absolute difference: |f_a - f_b| (captures asymmetric bimanual signs)
      - 20D: Inter-hand spatial & interaction geometry (wrist/palm/fingertip distances,
             cross-palm touch, relative palm/index orientation dot & cross products, 2D IoU)
    """
    arr = np.asarray(hands_landmarks, dtype=np.float32)
    if arr.shape != (2, 21, 3):
        raise ValueError(f"Expected two-hand landmarks shape (2, 21, 3), got {arr.shape}")

    feat_a, sum_a = extract_hand_features(arr[0])
    feat_b, sum_b = extract_hand_features(arr[1])

    feat_mean = 0.5 * (feat_a + feat_b)
    feat_diff = np.abs(feat_a - feat_b)

    pa, scale_a, pc_a, axis_a, idx_a = _compute_damped_palm_stats(arr[0])
    pb, scale_b, pc_b, axis_b, idx_b = _compute_damped_palm_stats(arr[1])
    avg_scale = max(0.5 * (scale_a + scale_b), 1e-4)

    def _nd(v: np.ndarray) -> float:
        return float(np.clip(np.linalg.norm(v) / avg_scale, 0.0, 6.0))

    d_wrist = _nd(pa[0] - pb[0])
    d_palm = _nd(pc_a - pc_b)
    abs_dx_palm = float(np.clip(abs(float(pc_a[0] - pc_b[0])) / avg_scale, 0.0, 6.0))
    abs_dy_palm = float(np.clip(abs(float(pc_a[1] - pc_b[1])) / avg_scale, 0.0, 6.0))
    abs_dx_wrist = float(np.clip(abs(float(pa[0, 0] - pb[0, 0])) / avg_scale, 0.0, 6.0))
    abs_dy_wrist = float(np.clip(abs(float(pa[0, 1] - pb[0, 1])) / avg_scale, 0.0, 6.0))

    # 5D corresponding fingertip distances
    corr_tip_5 = [_nd(pa[tip] - pb[tip]) for tip in FINGERTIP_INDICES]

    # All 25 fingertip pair distances between hand A and hand B
    tips_a = pa[list(FINGERTIP_INDICES)]  # (5, 3)
    tips_b = pb[list(FINGERTIP_INDICES)]  # (5, 3)
    all_pair_dists = np.linalg.norm(tips_a[:, None, :] - tips_b[None, :, :], axis=-1) / avg_scale
    min_tip_dist = float(np.clip(np.min(all_pair_dists), 0.0, 6.0))
    mean_tip_dist = float(np.clip(np.mean(all_pair_dists), 0.0, 6.0))

    # Cross-hand index-to-palm reach (order-invariant min/max)
    i2p_ab = _nd(pa[8] - pc_b)
    i2p_ba = _nd(pb[8] - pc_a)
    index_to_palm_min = min(i2p_ab, i2p_ba)
    index_to_palm_max = max(i2p_ab, i2p_ba)

    # Relative 2D orientation between palms & index fingers (both mirror & order invariant)
    palm_axis_dot = float(np.clip(np.dot(axis_a, axis_b), -1.0, 1.0))
    palm_axis_cross = float(np.clip(abs(float(axis_a[0] * axis_b[1] - axis_a[1] * axis_b[0])), 0.0, 1.0))
    idx_axis_dot = float(np.clip(np.dot(idx_a, idx_b), -1.0, 1.0))
    idx_axis_cross = float(np.clip(abs(float(idx_a[0] * idx_b[1] - idx_a[1] * idx_b[0])), 0.0, 1.0))

    # 2D bounding-box overlap IoU
    iou_2d = _bbox_iou_2d(pa, pb)

    rel_20 = np.array(
        [
            d_wrist,
            d_palm,
            abs_dx_palm,
            abs_dy_palm,
            abs_dx_wrist,
            abs_dy_wrist,
            *corr_tip_5,
            min_tip_dist,
            mean_tip_dist,
            index_to_palm_min,
            index_to_palm_max,
            palm_axis_dot,
            palm_axis_cross,
            idx_axis_dot,
            idx_axis_cross,
            iou_2d,
        ],
        dtype=np.float32,
    )

    feature_vec = np.concatenate([feat_mean, feat_diff, rel_20]).astype(np.float32)

    avg_curl = [
        round(0.5 * (sum_a["finger_curl"][i] + sum_b["finger_curl"][i]), 3)
        for i in range(5)
    ]
    avg_openness = round(0.5 * (sum_a["hand_openness"] + sum_b["hand_openness"]), 3)
    orient_label = (
        sum_a["palm_orientation"]
        if sum_a["palm_orientation"] == sum_b["palm_orientation"]
        else f"{sum_a['palm_orientation']}/{sum_b['palm_orientation']}"
    )

    summary = {
        "hand_count": 2,
        "finger_curl": avg_curl,
        "hand_openness": avg_openness,
        "palm_orientation": orient_label,
        "tilt_deg": round(0.5 * (sum_a["tilt_deg"] + sum_b["tilt_deg"]), 1),
        "inter_hand_distance": round(d_palm, 3),
        "min_tip_distance": round(min_tip_dist, 3),
        "hands_close": bool(min_tip_dist < 0.85 or d_palm < 1.45),
        "per_hand_summary": [sum_a, sum_b],
    }
    return feature_vec, summary


def compute_motion_energy(
    prev_hands: list[list[list[float]]] | np.ndarray | None,
    curr_hands: list[list[list[float]]] | np.ndarray | None,
) -> float:
    """
    Compute palm-scale-normalized inter-frame motion energy across 1 or 2 hands.

    Returns a non-negative scalar where:
      - < 0.12: stable / gentle static or small periodic motion
      - 0.12 .. 0.35: normal dynamic signing motion
      - > 0.45: rapid hand entry / exit / transition between signs (used for CSLR transition gating)
    """
    if prev_hands is None or curr_hands is None:
        return 0.0
    try:
        prev_arr = np.asarray(prev_hands, dtype=np.float32)
        curr_arr = np.asarray(curr_hands, dtype=np.float32)
    except Exception:
        return 0.0

    if prev_arr.ndim == 2 and prev_arr.shape == (21, 3):
        prev_arr = prev_arr[None, :, :]
    if curr_arr.ndim == 2 and curr_arr.shape == (21, 3):
        curr_arr = curr_arr[None, :, :]

    if prev_arr.ndim != 3 or curr_arr.ndim != 3 or prev_arr.shape[0] != curr_arr.shape[0]:
        return 0.0
    if prev_arr.shape[1:] != (21, 3) or curr_arr.shape[1:] != (21, 3):
        return 0.0

    # Match hand ordering cleanly by wrist X so left/right swaps don't spike motion energy
    if prev_arr.shape[0] == 2:
        prev_order = np.argsort(prev_arr[:, 0, 0])
        curr_order = np.argsort(curr_arr[:, 0, 0])
        prev_arr = prev_arr[prev_order]
        curr_arr = curr_arr[curr_order]

    energies: list[float] = []
    key_pts = [0, 4, 8, 9, 12, 16, 20]
    for h_i in range(curr_arr.shape[0]):
        p0 = prev_arr[h_i]
        p1 = curr_arr[h_i]
        palm_scale = float(np.linalg.norm(p1[9, :2] - p1[0, :2]))
        if palm_scale < 1e-4:
            palm_scale = 0.15
        diff_xy = p1[key_pts, :2] - p0[key_pts, :2]
        disp = float(np.mean(np.linalg.norm(diff_xy, axis=-1))) / palm_scale
        energies.append(disp)

    return round(float(np.mean(energies)), 4)

