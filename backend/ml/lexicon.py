"""
国家通用手语大容量词表（200 核心词：66 单手词 + 134 双手词）+ 独立 26 字母汉语手指字母（A-Z）
与三维骨架原型生成器。

覆盖 6 大生活场景 + 汉语指拼：
  - 日常问候 (27 词)
  - 紧急求助 (29 词)
  - 生活高频 (69 词)
  - 情感社交 (32 词)
  - 时间形容 (29 词)
  - 数字手势 (14 词：零～十 + 百、千、万全套)
  - 汉语指拼 (26 字母：A～Z 独立分支，专用于拼写人名、地名与词表外生僻词)

几何可分性保证：
  - 全部 66 个单手词均具备唯一的「手指伸展/弯钩/捏合拓扑 + 2D 朝向」组合，并对高混淆近邻对做了间距优化；
  - 全部 134 个双手词（29 个对称双手词 + 105 个非对称双手词）两两组合完全无冲突，
    在单手 90D 与双手 200D 特征空间中均可稳定高置信度识别；
  - 26 个汉语手指字母位于独立分类分支，不挤占主词典单手特征空间。
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np


def _rotation_matrix(pitch_deg: float, yaw_deg: float, roll_deg: float) -> np.ndarray:
    """Build 3x3 rotation matrix Rz(roll) @ Ry(yaw) @ Rx(pitch)."""
    rx = math.radians(pitch_deg)
    ry = math.radians(yaw_deg)
    rz = math.radians(roll_deg)

    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)

    Rx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], dtype=np.float64)
    Ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
    Rz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return Rz @ Ry @ Rx


def _build_hand_landmarks(
    curls: tuple[float, float, float, float, float],
    spread: float = 1.0,
    thumb_abduction: float = 0.7,
    thumb_oppose: float = 0.0,
    pitch: float = 0.0,
    yaw: float = 0.0,
    roll: float = 0.0,
    wrist_pos: tuple[float, float, float] = (0.50, 0.74, 0.0),
    scale: float = 0.22,
    pinch_all: float = 0.0,
    ok_pinch: float = 0.0,
    three_pinch: float = 0.0,
    finger_length_scale: tuple[float, float, float, float, float] = (1.0, 1.0, 1.0, 1.0, 1.0),
    mirror_x: bool = False,
) -> np.ndarray:
    """Generate an anatomically realistic 21x3 hand skeleton in normalized [0, 1] screen coords."""
    pts = np.zeros((21, 3), dtype=np.float64)
    pts[0] = [0.0, 0.0, 0.0]

    thumb_cmc = np.array([-0.26, 0.22, 0.02], dtype=np.float64)
    finger_mcps = [
        np.array([-0.29, 0.95, 0.00], dtype=np.float64),  # Index (5)
        np.array([-0.06, 1.02, 0.00], dtype=np.float64),  # Middle (9)
        np.array([0.16, 0.96, 0.00], dtype=np.float64),   # Ring (13)
        np.array([0.36, 0.85, -0.01], dtype=np.float64),  # Pinky (17)
    ]

    base_finger_lengths = [
        (0.39, 0.25, 0.20),
        (0.44, 0.28, 0.22),
        (0.40, 0.26, 0.20),
        (0.32, 0.21, 0.17),
    ]
    finger_lengths = [
        tuple(seg * finger_length_scale[i + 1] for seg in base_finger_lengths[i])
        for i in range(4)
    ]

    base_splays = [-0.21, -0.04, 0.11, 0.26]

    # --- Thumb (1..4) ---
    t_curl = float(np.clip(curls[0], 0.0, 1.0))
    pts[1] = thumb_cmc
    ab_angle = math.radians(22.0 + 40.0 * thumb_abduction)
    opp = float(np.clip(thumb_oppose, 0.0, 1.0))

    t_dir0 = np.array([
        -math.sin(ab_angle) * (1.0 - 0.85 * opp) + 0.42 * opp,
        math.cos(ab_angle) * (1.0 - 0.18 * opp),
        0.08 + 0.22 * opp,
    ])
    t_dir0 /= np.linalg.norm(t_dir0) + 1e-8

    bend_axis_t = np.array([0.65 + 0.30 * opp, 0.08, 0.25], dtype=np.float64)
    bend_axis_t /= np.linalg.norm(bend_axis_t) + 1e-8

    thumb_segs = tuple(s * finger_length_scale[0] for s in (0.30, 0.26, 0.22))
    curr = pts[1].copy()
    curr_dir = t_dir0.copy()
    for seg_i, seg_len in enumerate(thumb_segs):
        bend = t_curl * (0.30 if seg_i == 0 else (0.72 if seg_i == 1 else 0.92))
        curr_dir = (1.0 - 0.68 * bend) * curr_dir + (0.68 * bend) * bend_axis_t
        if ok_pinch > 0.0 and seg_i >= 1:
            target = np.array([-0.20, 1.05, 0.16])
            pull = target - curr
            pull /= np.linalg.norm(pull) + 1e-8
            curr_dir = (1.0 - 0.72 * ok_pinch) * curr_dir + (0.72 * ok_pinch) * pull
        elif three_pinch > 0.0 and seg_i >= 1:
            target = np.array([-0.14, 1.00, 0.22])
            pull = target - curr
            pull /= np.linalg.norm(pull) + 1e-8
            curr_dir = (1.0 - 0.74 * three_pinch) * curr_dir + (0.74 * three_pinch) * pull
        curr_dir /= np.linalg.norm(curr_dir) + 1e-8
        curr = curr + seg_len * curr_dir
        pts[2 + seg_i] = curr

    # --- Four fingers ---
    for f_idx in range(4):
        base_idx = 5 + f_idx * 4
        mcp = finger_mcps[f_idx]
        pts[base_idx] = mcp

        curl = float(np.clip(curls[f_idx + 1], 0.0, 1.0))
        splay = base_splays[f_idx] * spread

        u_along = np.array([math.sin(splay), math.cos(splay), 0.0], dtype=np.float64)
        u_palmar = np.array([0.0, 0.0, 1.0], dtype=np.float64)

        if pinch_all > 0.0:
            a1 = 0.62 * pinch_all + 0.30 * curl
            a2 = 0.55 * pinch_all + 0.40 * curl
            a3 = 0.35 * pinch_all + 0.30 * curl
        elif three_pinch > 0.0 and f_idx in (0, 1):
            a1 = 0.64 * three_pinch + 0.22 * curl
            a2 = 0.70 * three_pinch + 0.25 * curl
            a3 = 0.45 * three_pinch + 0.20 * curl
        elif ok_pinch > 0.0 and f_idx == 0:
            a1 = 0.72 * ok_pinch
            a2 = 0.85 * ok_pinch
            a3 = 0.55 * ok_pinch
        else:
            a1 = curl * 1.32
            a2 = curl * 1.52
            a3 = curl * 1.02

        angles = [a1, a1 + a2, a1 + a2 + a3]
        curr = mcp.copy()
        for seg_j, (seg_len, theta) in enumerate(zip(finger_lengths[f_idx], angles)):
            seg_dir = math.cos(theta) * u_along + math.sin(theta) * u_palmar
            if pinch_all > 0.0:
                target = np.array([-0.04, 0.86, 0.28])
                pull = target - curr
                pull /= np.linalg.norm(pull) + 1e-8
                seg_dir = (1.0 - 0.58 * pinch_all) * seg_dir + (0.58 * pinch_all) * pull
            elif three_pinch > 0.0 and f_idx in (0, 1):
                target = np.array([-0.14, 1.00, 0.22])
                pull = target - curr
                pull /= np.linalg.norm(pull) + 1e-8
                seg_dir = (1.0 - 0.64 * three_pinch) * seg_dir + (0.64 * three_pinch) * pull
            elif ok_pinch > 0.0 and f_idx == 0:
                target = np.array([-0.20, 1.05, 0.16])
                pull = target - curr
                pull /= np.linalg.norm(pull) + 1e-8
                seg_dir = (1.0 - 0.68 * ok_pinch) * seg_dir + (0.68 * ok_pinch) * pull
            seg_dir /= np.linalg.norm(seg_dir) + 1e-8
            curr = curr + seg_len * seg_dir
            pts[base_idx + 1 + seg_j] = curr

    if mirror_x:
        pts[:, 0] = -pts[:, 0]

    R = _rotation_matrix(pitch, yaw, roll)
    pts_rot = pts @ R.T

    out = np.zeros_like(pts_rot)
    out[:, 0] = wrist_pos[0] + scale * pts_rot[:, 0]
    out[:, 1] = wrist_pos[1] - scale * pts_rot[:, 1]
    out[:, 2] = wrist_pos[2] + scale * pts_rot[:, 2] * 0.55
    out[:, 0] = np.clip(out[:, 0], 0.04, 0.96)
    out[:, 1] = np.clip(out[:, 1], 0.04, 0.96)
    return out.astype(np.float32)


def _generate_animation_frames(base_params: dict[str, Any], motion: str, num_frames: int = 12) -> list[list[list[float]]]:
    """Generate a smooth 12-frame [12, 21, 3] motion sequence for a single-hand sign."""
    frames: list[list[list[float]]] = []
    for i in range(num_frames):
        phase = 2.0 * math.pi * (i / num_frames)
        s = math.sin(phase)
        c = math.cos(phase)
        p = dict(base_params)
        wx, wy, wz = p.get("wrist_pos", (0.50, 0.74, 0.0))

        if motion == "wave":
            p["roll"] = p.get("roll", 0.0) + 10.0 * s
            p["wrist_pos"] = (wx + 0.025 * s, wy, wz)
        elif motion == "nod":
            p["pitch"] = p.get("pitch", 0.0) + 8.0 * s
            p["wrist_pos"] = (wx, wy + 0.018 * s, wz)
        elif motion == "sweep":
            p["wrist_pos"] = (wx + 0.035 * s, wy, wz)
        elif motion == "tap":
            p["wrist_pos"] = (wx, wy + 0.022 * abs(s), wz)
        elif motion == "pulse_curl":
            curls = list(p["curls"])
            delta = 0.08 * (0.5 - 0.5 * c)
            p["curls"] = tuple(float(np.clip(v + delta, 0.0, 1.0)) for v in curls)
        else:
            p["wrist_pos"] = (wx + 0.005 * s, wy + 0.006 * c, wz)
            p["roll"] = p.get("roll", 0.0) + 2.0 * s

        lm = _build_hand_landmarks(**p)
        frames.append(np.round(lm, 5).tolist())
    return frames


def _generate_two_hand_animation_frames(
    left_params: dict[str, Any],
    right_params: dict[str, Any],
    motion: str,
    num_frames: int = 12,
) -> list[list[list[list[float]]]]:
    """Generate a smooth 12-frame [12, 2, 21, 3] two-hand motion sequence."""
    frames: list[list[list[list[float]]]] = []
    for i in range(num_frames):
        phase = 2.0 * math.pi * (i / num_frames)
        s = math.sin(phase)
        c = math.cos(phase)
        lp = dict(left_params)
        rp = dict(right_params)
        lwx, lwy, lwz = lp.get("wrist_pos", (0.34, 0.74, 0.0))
        rwx, rwy, rwz = rp.get("wrist_pos", (0.66, 0.74, 0.0))

        if motion == "dual_pump":
            lp["wrist_pos"] = (lwx, lwy - 0.022 * abs(s), lwz)
            rp["wrist_pos"] = (rwx, rwy - 0.022 * abs(s), rwz)
        elif motion == "dual_open":
            lp["wrist_pos"] = (lwx - 0.020 * s, lwy, lwz)
            rp["wrist_pos"] = (rwx + 0.020 * s, rwy, rwz)
            lp["roll"] = lp.get("roll", 0.0) - 6.0 * s
            rp["roll"] = rp.get("roll", 0.0) + 6.0 * s
        elif motion == "dual_nod":
            lp["pitch"] = lp.get("pitch", 0.0) + 7.0 * s
            rp["pitch"] = rp.get("pitch", 0.0) + 7.0 * s
            lp["wrist_pos"] = (lwx, lwy + 0.014 * s, lwz)
            rp["wrist_pos"] = (rwx, rwy + 0.014 * s, rwz)
        elif motion == "dual_close":
            dx = 0.015 * (0.5 - 0.5 * c)
            lp["wrist_pos"] = (lwx + dx, lwy, lwz)
            rp["wrist_pos"] = (rwx - dx, rwy, rwz)
        elif motion == "dual_wave":
            lp["roll"] = lp.get("roll", 0.0) + 8.0 * s
            rp["roll"] = rp.get("roll", 0.0) - 8.0 * s
        elif motion == "dual_step":
            rp["wrist_pos"] = (rwx + 0.016 * s, rwy + 0.012 * abs(c), rwz)
        else:
            lp["wrist_pos"] = (lwx + 0.005 * s, lwy + 0.005 * c, lwz)
            rp["wrist_pos"] = (rwx - 0.005 * s, rwy + 0.005 * c, rwz)

        lm_l = _build_hand_landmarks(**lp)
        lm_r = _build_hand_landmarks(**rp)
        frames.append([np.round(lm_l, 5).tolist(), np.round(lm_r, 5).tolist()])
    return frames


# Reusable canonical handshape templates (optimized inter-class separation!)
_SHAPES: dict[str, dict[str, Any]] = {
    "flat_closed": {"curls": (0.05, 0.03, 0.03, 0.03, 0.04), "spread": 0.10, "thumb_abduction": 0.12, "thumb_oppose": 0.08},
    "open_five": {"curls": (0.03, 0.03, 0.03, 0.03, 0.03), "spread": 1.95, "thumb_abduction": 1.0, "thumb_oppose": 0.0},
    "four_closed": {"curls": (0.92, 0.03, 0.03, 0.03, 0.04), "spread": 0.08, "thumb_abduction": 0.10, "thumb_oppose": 0.90},
    "four_wide": {"curls": (0.92, 0.03, 0.03, 0.03, 0.03), "spread": 2.02, "thumb_abduction": 0.10, "thumb_oppose": 0.90},
    "three_mid": {"curls": (0.88, 0.03, 0.03, 0.03, 0.96), "spread": 1.45, "thumb_abduction": 0.16, "thumb_oppose": 0.82},
    "three_thumb": {"curls": (0.03, 0.03, 0.03, 0.96, 0.96), "spread": 1.45, "thumb_abduction": 1.0, "thumb_oppose": 0.0},
    "two_closed": {"curls": (0.88, 0.03, 0.03, 0.96, 0.96), "spread": 0.04, "thumb_abduction": 0.18, "thumb_oppose": 0.80},
    "two_v": {"curls": (0.88, 0.03, 0.03, 0.96, 0.96), "spread": 2.12, "thumb_abduction": 0.18, "thumb_oppose": 0.80},
    "index_only": {"curls": (0.86, 0.02, 0.96, 0.96, 0.96), "spread": 0.30, "thumb_abduction": 0.20, "thumb_oppose": 0.78},
    "index_hook": {"curls": (0.88, 0.66, 0.96, 0.96, 0.96), "spread": 0.30, "thumb_abduction": 0.20, "thumb_oppose": 0.80},
    "l_shape": {"curls": (0.03, 0.03, 0.96, 0.96, 0.96), "spread": 1.20, "thumb_abduction": 1.0, "thumb_oppose": 0.0},
    "thumb_only": {"curls": (0.02, 0.96, 0.97, 0.97, 0.97), "spread": 0.30, "thumb_abduction": 1.0, "thumb_oppose": 0.0},
    "pinky_only": {"curls": (0.88, 0.96, 0.97, 0.96, 0.03), "spread": 0.55, "thumb_abduction": 0.20, "thumb_oppose": 0.78},
    "shaka": {"curls": (0.03, 0.96, 0.97, 0.96, 0.03), "spread": 1.35, "thumb_abduction": 1.0, "thumb_oppose": 0.0},
    "rock": {"curls": (0.86, 0.03, 0.96, 0.96, 0.03), "spread": 1.20, "thumb_abduction": 0.20, "thumb_oppose": 0.78},
    "ily": {"curls": (0.03, 0.03, 0.96, 0.96, 0.03), "spread": 1.30, "thumb_abduction": 1.0, "thumb_oppose": 0.0},
    "love_3": {"curls": (0.86, 0.03, 0.03, 0.96, 0.03), "spread": 1.30, "thumb_abduction": 0.18, "thumb_oppose": 0.78},
    "ok": {"curls": (0.35, 0.42, 0.04, 0.04, 0.05), "spread": 1.18, "thumb_abduction": 0.55, "thumb_oppose": 0.65, "ok_pinch": 1.0},
    "pinch_3": {"curls": (0.42, 0.42, 0.42, 0.96, 0.96), "spread": 0.14, "thumb_abduction": 0.30, "thumb_oppose": 0.80, "three_pinch": 1.0},
    "pinch_all": {"curls": (0.44, 0.42, 0.42, 0.44, 0.46), "spread": 0.10, "thumb_abduction": 0.22, "thumb_oppose": 0.85, "pinch_all": 0.95},
    "claw": {"curls": (0.42, 0.56, 0.56, 0.58, 0.58), "spread": 1.75, "thumb_abduction": 0.95, "thumb_oppose": 0.18},
    "fist": {"curls": (0.95, 0.98, 0.98, 0.98, 0.98), "spread": 0.18, "thumb_abduction": 0.14, "thumb_oppose": 0.90},
}


def _s(shape: str, roll: float = 0.0, wrist_pos: tuple[float, float, float] | None = None, **extra: Any) -> dict[str, Any]:
    p = dict(_SHAPES[shape])
    p["roll"] = roll
    if wrist_pos is not None:
        p["wrist_pos"] = wrist_pos
    else:
        if abs(roll) >= 140:
            p["wrist_pos"] = (0.50, 0.30, 0.0)
        elif abs(roll) >= 65:
            p["wrist_pos"] = (0.34, 0.55, 0.0)
        elif abs(roll) >= 30:
            p["wrist_pos"] = (0.40, 0.72, 0.0)
        else:
            p["wrist_pos"] = (0.50, 0.75, 0.0)
    p.update(extra)
    return p


def _h(shape: str, side: str, roll: float = 0.0, wx: float = 0.32, wy: float = 0.75, scale: float = 0.20) -> dict[str, Any]:
    p = dict(_SHAPES[shape])
    p["roll"] = roll
    p["wrist_pos"] = (wx, wy, 0.0)
    p["scale"] = scale
    p["mirror_x"] = side == "left"
    return p


def _orient_bucket(roll: float) -> str:
    ar = abs(float(roll))
    if ar >= 135:
        return "down"
    if ar >= 65:
        return "horiz"
    if ar >= 25:
        return "diag"
    return "up"


# ==============================================================================
# 66 Single-Hand CSL Signs (Unique (handshape, 2D orientation) signatures)
# ==============================================================================
_SIGN_SPECS: list[dict[str, Any]] = [
    # ---- 日常问候 (7) ----
    {"id": "nihao", "gloss": "你好", "pinyin": "nǐ hǎo", "category": "日常问候", "gesture_type": "dynamic",
     "handshape": "五指并拢竖掌", "description": "五指伸直紧并、手掌竖直向上打招呼。", "motion": "tap",
     "shape_key": "flat_closed", "params": _s("flat_closed", 0.0, (0.50, 0.76, 0.0))},
    {"id": "zaoan", "gloss": "早安", "pinyin": "zǎo ān", "category": "日常问候", "gesture_type": "dynamic",
     "handshape": "五指并拢斜倾致意", "description": "五指并拢向侧上方倾斜 50° 轻抬问候早安。", "motion": "wave",
     "shape_key": "flat_closed", "params": _s("flat_closed", 50.0, (0.40, 0.72, 0.0))},
    {"id": "xiexie", "gloss": "谢谢", "pinyin": "xiè xie", "category": "日常问候", "gesture_type": "static",
     "handshape": "食指+小指竖起（🤘）", "description": "食指与小指竖直伸展，其余三指收拢，表达感谢。", "motion": "nod",
     "shape_key": "rock", "params": _s("rock", 0.0)},
    {"id": "zaijian", "gloss": "再见", "pinyin": "zài jiàn", "category": "日常问候", "gesture_type": "dynamic",
     "handshape": "五指张开斜倾挥手", "description": "五指张开并倾斜约 50° 轻摇挥手告别。", "motion": "wave",
     "shape_key": "open_five", "params": _s("open_five", 50.0, (0.40, 0.72, 0.0))},
    {"id": "duibuqi", "gloss": "对不起", "pinyin": "duì bù qǐ", "category": "日常问候", "gesture_type": "static",
     "handshape": "单竖小指致歉", "description": "仅小指竖直伸展，其余四指握紧，表示抱歉。", "motion": "tap",
     "shape_key": "pinky_only", "params": _s("pinky_only", 0.0)},
    {"id": "meiguanxi", "gloss": "没关系", "pinyin": "méi guān xi", "category": "日常问候", "gesture_type": "dynamic",
     "handshape": "五指并拢水平横掌", "description": "五指并拢横向水平平摆，回应没关系。", "motion": "sweep",
     "shape_key": "flat_closed", "params": _s("flat_closed", 86.0)},
    {"id": "qingwen", "gloss": "请问", "pinyin": "qǐng wèn", "category": "日常问候", "gesture_type": "static",
     "handshape": "OK 捏圈竖立（👌）", "description": "拇指与食指指尖捏圈，中无名小指伸直竖立，礼貌发问。", "motion": "nod",
     "shape_key": "ok", "params": _s("ok", 0.0)},

    # ---- 紧急求助 (10) ----
    {"id": "bangzhu", "gloss": "帮助", "pinyin": "bāng zhù", "category": "紧急求助", "gesture_type": "dynamic",
     "handshape": "竖大拇指点赞求助（👍）", "description": "大拇指充分竖起，其余四指握拳，示意请求帮助。", "motion": "tap",
     "shape_key": "thumb_only", "params": _s("thumb_only", 0.0)},
    {"id": "yiyuan", "gloss": "医院", "pinyin": "yī yuàn", "category": "紧急求助", "gesture_type": "static",
     "handshape": "食中指并拢竖直", "description": "食指与中指紧并竖直向上（无张角），代表医院。", "motion": "static",
     "shape_key": "two_closed", "params": _s("two_closed", 0.0)},
    {"id": "jingcha", "gloss": "警察", "pinyin": "jǐng chá", "category": "紧急求助", "gesture_type": "static",
     "handshape": "食中指并拢横向敬礼", "description": "食指与中指并拢横向举起呈敬礼状，代表警察。", "motion": "static",
     "shape_key": "two_closed", "params": _s("two_closed", 86.0)},
    {"id": "weixian", "gloss": "危险", "pinyin": "wēi xiǎn", "category": "紧急求助", "gesture_type": "dynamic",
     "handshape": "五指张开半曲爪状", "description": "五指大幅张开并半屈呈虎爪状警示危险。", "motion": "pulse_curl",
     "shape_key": "claw", "params": _s("claw", 0.0)},
    {"id": "tengtong", "gloss": "疼痛", "pinyin": "téng tòng", "category": "紧急求助", "gesture_type": "dynamic",
     "handshape": "五指紧握拳头（✊）", "description": "五指完全紧握成拳，表达身体疼痛或不适。", "motion": "tap",
     "shape_key": "fist", "params": _s("fist", 0.0, (0.50, 0.70, 0.0))},
    {"id": "zainali", "gloss": "在哪里", "pinyin": "zài nǎ lǐ", "category": "紧急求助", "gesture_type": "dynamic",
     "handshape": "单食指水平侧指（👉）", "description": "仅食指伸直并水平指向侧面，询问方向或位置。", "motion": "sweep",
     "shape_key": "index_only", "params": _s("index_only", 86.0)},
    {"id": "chiyao", "gloss": "吃药", "pinyin": "chī yào", "category": "紧急求助", "gesture_type": "dynamic",
     "handshape": "OK 捏圈横向送口", "description": "拇食指捏圆并横向平举如拿药丸，表示吃药。", "motion": "tap",
     "shape_key": "ok", "params": _s("ok", 86.0)},
    {"id": "shengbing", "gloss": "生病", "pinyin": "shēng bìng", "category": "紧急求助", "gesture_type": "static",
     "handshape": "五指张开向下垂掌", "description": "手腕在上、五指张开垂直向下，表示生病虚弱。", "motion": "nod",
     "shape_key": "open_five", "params": _s("open_five", 176.0, (0.50, 0.28, 0.0))},
    {"id": "haipa", "gloss": "害怕", "pinyin": "hài pà", "category": "紧急求助", "gesture_type": "dynamic",
     "handshape": "五指半曲爪状向下", "description": "五指呈虎爪状垂直向下微颤，表达害怕或紧张。", "motion": "pulse_curl",
     "shape_key": "claw", "params": _s("claw", 176.0, (0.50, 0.30, 0.0))},
    {"id": "wen", "gloss": "问", "pinyin": "wèn", "category": "紧急求助", "gesture_type": "static",
     "handshape": "单食指横向弯成问号钩", "description": "食指深曲成钩并横向展开，形似问号，表示提问或问题。", "motion": "nod",
     "shape_key": "index_hook", "params": _s("index_hook", 88.0)},

    # ---- 生活高频 (21) ----
    {"id": "wo", "gloss": "我", "pinyin": "wǒ", "category": "生活高频", "gesture_type": "static",
     "handshape": "拇指+食指竖直 L 形", "description": "大拇指与食指充分张开呈竖直 L 形，指代自己。", "motion": "static",
     "shape_key": "l_shape", "params": _s("l_shape", 0.0)},
    {"id": "ni", "gloss": "你", "pinyin": "nǐ", "category": "生活高频", "gesture_type": "static",
     "handshape": "单食指向下指（👇）", "description": "手腕在上、食指垂直向下指，指代对话对象。", "motion": "tap",
     "shape_key": "index_only", "params": _s("index_only", 176.0)},
    {"id": "ta", "gloss": "他", "pinyin": "tā", "category": "生活高频", "gesture_type": "static",
     "handshape": "食中指并拢向下指", "description": "食指与中指并拢垂直向下指，指代第三人称“他/她”。", "motion": "static",
     "shape_key": "two_closed", "params": _s("two_closed", 176.0)},
    {"id": "xuyao", "gloss": "需要", "pinyin": "xū yào", "category": "生活高频", "gesture_type": "static",
     "handshape": "拇指+食指+小指（🤟）", "description": "大拇指、食指、小指三指伸展，表示需要或想要。", "motion": "nod",
     "shape_key": "ily", "params": _s("ily", 0.0)},
    {"id": "shui", "gloss": "水", "pinyin": "shuǐ", "category": "生活高频", "gesture_type": "dynamic",
     "handshape": "拇食中三指竖直张开", "description": "大拇指、食指、中指三指张开竖立，表示水。", "motion": "tap",
     "shape_key": "three_thumb", "params": _s("three_thumb", 0.0)},
    {"id": "chifan", "gloss": "吃饭", "pinyin": "chī fàn", "category": "生活高频", "gesture_type": "dynamic",
     "handshape": "五指指尖撮合竖立（🤌）", "description": "五指指尖向中央聚拢撮合轻点，表示吃饭。", "motion": "tap",
     "shape_key": "pinch_all", "params": _s("pinch_all", 0.0, (0.50, 0.72, 0.0))},
    {"id": "xuexi", "gloss": "学习", "pinyin": "xué xí", "category": "生活高频", "gesture_type": "static",
     "handshape": "四指并拢竖立（拇指内收）", "description": "食中无名小四指紧并竖立、拇指内扣，表示学习。", "motion": "nod",
     "shape_key": "four_closed", "params": _s("four_closed", 0.0)},
    {"id": "jia", "gloss": "家", "pinyin": "jiā", "category": "生活高频", "gesture_type": "static",
     "handshape": "四指并拢斜倾屋顶", "description": "四指伸直并拢、拇指内收，斜倾 50° 勾勒屋顶。", "motion": "static",
     "shape_key": "four_closed", "params": _s("four_closed", 50.0, (0.40, 0.72, 0.0))},
    {"id": "xuexiao", "gloss": "学校", "pinyin": "xué xiào", "category": "生活高频", "gesture_type": "static",
     "handshape": "食中指并拢斜指向上", "description": "食指与中指并拢向侧上方斜倾 50°，代表学校。", "motion": "nod",
     "shape_key": "two_closed", "params": _s("two_closed", 50.0, (0.40, 0.72, 0.0))},
    {"id": "qu", "gloss": "去", "pinyin": "qù", "category": "生活高频", "gesture_type": "dynamic",
     "handshape": "五指张开水平横推", "description": "五指充分张开并横向水平摆出，表示前往出发。", "motion": "sweep",
     "shape_key": "open_five", "params": _s("open_five", 86.0)},
    {"id": "lai", "gloss": "来", "pinyin": "lái", "category": "生活高频", "gesture_type": "dynamic",
     "handshape": "食中指 V 字横向招手", "description": "食指与中指大角度张开呈横向 V 字，表示过来。", "motion": "sweep",
     "shape_key": "two_v", "params": _s("two_v", 86.0)},
    {"id": "xiuxi", "gloss": "休息", "pinyin": "xiū xi", "category": "生活高频", "gesture_type": "static",
     "handshape": "四指并拢水平放平", "description": "四指并拢、拇指内收水平平放，表达放松与休息。", "motion": "static",
     "shape_key": "four_closed", "params": _s("four_closed", 86.0)},
    {"id": "zuoxia", "gloss": "坐下", "pinyin": "zuò xià", "category": "生活高频", "gesture_type": "dynamic",
     "handshape": "四指并拢向下轻按", "description": "四指并拢、拇指内收垂直向下轻压，示意坐下。", "motion": "tap",
     "shape_key": "four_closed", "params": _s("four_closed", 176.0)},
    {"id": "shuijiao", "gloss": "睡觉", "pinyin": "shuì jiào", "category": "生活高频", "gesture_type": "static",
     "handshape": "食中指 V 字向下垂指", "description": "食指与中指呈 V 字张开垂直向下，表示入睡。", "motion": "static",
     "shape_key": "two_v", "params": _s("two_v", 176.0)},
    {"id": "dadianhua", "gloss": "打电话", "pinyin": "dǎ diàn huà", "category": "生活高频", "gesture_type": "dynamic",
     "handshape": "拇小指听筒斜向下（🤙）", "description": "大拇指与小指张开呈倒置听筒状，表示打电话联系。", "motion": "nod",
     "shape_key": "shaka", "params": _s("shaka", 176.0)},
    {"id": "xiezi", "gloss": "写字", "pinyin": "xiě zì", "category": "生活高频", "gesture_type": "dynamic",
     "handshape": "拇食中三指横向捏笔", "description": "拇指、食指、中指横向撮合如握笔写字状。", "motion": "sweep",
     "shape_key": "pinch_3", "params": _s("pinch_3", 86.0)},
    {"id": "qian", "gloss": "钱", "pinyin": "qián", "category": "生活高频", "gesture_type": "static",
     "handshape": "OK 捏圈向下（硬币）", "description": "拇指与食指捏圈向下展示，代表钱、费用或付款。", "motion": "tap",
     "shape_key": "ok", "params": _s("ok", 176.0)},
    {"id": "kan", "gloss": "看", "pinyin": "kàn", "category": "生活高频", "gesture_type": "static",
     "handshape": "单食指斜倾前指", "description": "单食指伸直并向斜上方倾斜 50° 指向前方，表示看/查看。", "motion": "nod",
     "shape_key": "index_only", "params": _s("index_only", 50.0, (0.40, 0.72, 0.0))},
    {"id": "ting", "gloss": "听", "pinyin": "tīng", "category": "生活高频", "gesture_type": "static",
     "handshape": "食指+小指横向指耳", "description": "食指与小指伸直并横向指向耳侧，表示倾听。", "motion": "nod",
     "shape_key": "rock", "params": _s("rock", 86.0)},
    {"id": "shuo", "gloss": "说", "pinyin": "shuō", "category": "生活高频", "gesture_type": "dynamic",
     "handshape": "🤟 横向口部外伸", "description": "拇指、食指与小指横向平伸，表示说话、交流。", "motion": "sweep",
     "shape_key": "ily", "params": _s("ily", 86.0)},
    {"id": "gongjiao", "gloss": "公交", "pinyin": "gōng jiāo", "category": "生活高频", "gesture_type": "static",
     "handshape": "食中无名三指横向行进", "description": "食指、中指、无名指三指横向展开前行，代表公交车/乘车。", "motion": "sweep",
     "shape_key": "three_mid", "params": _s("three_mid", 86.0)},

    # ---- 情感社交 (8) ----
    {"id": "kaixin", "gloss": "开心", "pinyin": "kāi xīn", "category": "情感社交", "gesture_type": "dynamic",
     "handshape": "拇指+小指竖直张开（🤙）", "description": "大拇指与小指竖直充分张开轻摇，表达喜悦开心。", "motion": "wave",
     "shape_key": "shaka", "params": _s("shaka", 0.0)},
    {"id": "ai", "gloss": "爱", "pinyin": "ài", "category": "情感社交", "gesture_type": "static",
     "handshape": "食中+小指竖起", "description": "食指、中指、小指伸直竖立，拇指与无名指收拢，表达关爱。", "motion": "nod",
     "shape_key": "love_3", "params": _s("love_3", 0.0)},
    {"id": "laoshi", "gloss": "老师", "pinyin": "lǎo shī", "category": "情感社交", "gesture_type": "static",
     "handshape": "食中+小指横向舒展", "description": "食指、中指与小指横向水平伸出，代表老师。", "motion": "nod",
     "shape_key": "love_3", "params": _s("love_3", 86.0)},
    {"id": "dui", "gloss": "对", "pinyin": "duì", "category": "情感社交", "gesture_type": "static",
     "handshape": "单大拇指横向确认", "description": "大拇指伸直并横向平指，表示正确、可以、没问题。", "motion": "nod",
     "shape_key": "thumb_only", "params": _s("thumb_only", 86.0)},
    {"id": "cuo", "gloss": "错", "pinyin": "cuò", "category": "情感社交", "gesture_type": "static",
     "handshape": "单小指垂直向下", "description": "仅小指垂直向下指，表示错误、不对。", "motion": "tap",
     "shape_key": "pinky_only", "params": _s("pinky_only", 176.0)},
    {"id": "buhao", "gloss": "不好", "pinyin": "bù hǎo", "category": "情感社交", "gesture_type": "static",
     "handshape": "大拇指垂直向下（👎）", "description": "大拇指垂直向下伸出，其余四指握拳，表示否定或不好。", "motion": "tap",
     "shape_key": "thumb_only", "params": _s("thumb_only", 176.0, (0.50, 0.32, 0.0))},
    {"id": "shengqi", "gloss": "生气", "pinyin": "shēng qì", "category": "情感社交", "gesture_type": "dynamic",
     "handshape": "五指虎爪横向紧抓", "description": "五指张开半曲呈虎爪状并横向挥动，表达生气不满。", "motion": "pulse_curl",
     "shape_key": "claw", "params": _s("claw", 86.0)},
    {"id": "zhidao", "gloss": "知道", "pinyin": "zhī dào", "category": "情感社交", "gesture_type": "static",
     "handshape": "🤟 垂直向下轻点", "description": "拇指、食指、小指张开垂直向下点头确认，表示知道、了解。", "motion": "tap",
     "shape_key": "ily", "params": _s("ily", 176.0)},

    # ---- 时间形容与状态 (10) ----
    {"id": "jintian", "gloss": "今天", "pinyin": "jīn tiān", "category": "时间形容", "gesture_type": "dynamic",
     "handshape": "五指并拢掌面向下压", "description": "五指并拢垂直向下轻按，表示“今天”。", "motion": "tap",
     "shape_key": "flat_closed", "params": _s("flat_closed", 176.0, (0.50, 0.28, 0.0))},
    {"id": "mingtian", "gloss": "明天", "pinyin": "míng tiān", "category": "时间形容", "gesture_type": "dynamic",
     "handshape": "拇食 L 形向下指示", "description": "大拇指与食指张开呈倒置 L 形，表示“明天”。", "motion": "nod",
     "shape_key": "l_shape", "params": _s("l_shape", 176.0)},
    {"id": "kuai", "gloss": "快", "pinyin": "kuài", "category": "时间形容", "gesture_type": "dynamic",
     "handshape": "拇食中三指水平侧伸", "description": "拇指、食指、中指三指横向水平前伸，表示快速、赶紧。", "motion": "sweep",
     "shape_key": "three_thumb", "params": _s("three_thumb", 86.0)},
    {"id": "man", "gloss": "慢", "pinyin": "màn", "category": "时间形容", "gesture_type": "dynamic",
     "handshape": "单小指横向缓移", "description": "仅小指水平横向轻缓移动，表示缓慢、慢慢来。", "motion": "sweep",
     "shape_key": "pinky_only", "params": _s("pinky_only", 86.0)},
    {"id": "leng", "gloss": "冷", "pinyin": "lěng", "category": "时间形容", "gesture_type": "dynamic",
     "handshape": "四指大幅张开横向轻颤", "description": "食中无名小四指充分张开横向轻颤，表达天气寒冷。", "motion": "wave",
     "shape_key": "four_wide", "params": _s("four_wide", 86.0)},
    {"id": "xiayu", "gloss": "下雨", "pinyin": "xià yǔ", "category": "时间形容", "gesture_type": "dynamic",
     "handshape": "四指张开垂直下垂", "description": "四指大幅张开垂直向下落雨状，表示下雨天气。", "motion": "tap",
     "shape_key": "four_wide", "params": _s("four_wide", 176.0)},
    {"id": "e", "gloss": "饿", "pinyin": "è", "category": "时间形容", "gesture_type": "dynamic",
     "handshape": "五指撮合向下指腹", "description": "五指指尖撮合垂直向下，表达肚子饿了。", "motion": "tap",
     "shape_key": "pinch_all", "params": _s("pinch_all", 176.0)},
    {"id": "ke", "gloss": "渴", "pinyin": "kě", "category": "时间形容", "gesture_type": "dynamic",
     "handshape": "拇食中三指向下倾倒", "description": "拇指、食指、中指三指张开向下倾倒状，表示口渴。", "motion": "nod",
     "shape_key": "three_thumb", "params": _s("three_thumb", 176.0)},
    {"id": "lei", "gloss": "累", "pinyin": "lèi", "category": "时间形容", "gesture_type": "static",
     "handshape": "食指+小指垂直下垂", "description": "食指与小指垂直向下垂落，表达疲惫、累了。", "motion": "nod",
     "shape_key": "rock", "params": _s("rock", 176.0)},
    {"id": "xiamian", "gloss": "下面", "pinyin": "xià miàn", "category": "时间形容", "gesture_type": "static",
     "handshape": "食中无名三指垂直下指", "description": "食指、中指、无名指三指垂直向下指示，表示下面/楼下。", "motion": "tap",
     "shape_key": "three_mid", "params": _s("three_mid", 176.0)},

    # ---- 数字手势 0-9 单手全套 (10) ----
    {"id": "num_0", "gloss": "零", "pinyin": "líng", "category": "数字手势", "gesture_type": "static",
     "handshape": "五指横向弯圆 O 形（0）", "description": "五指并拢撮合呈横向 O 形空心环，代表数字 0。", "motion": "static",
     "shape_key": "pinch_all", "params": _s("pinch_all", 86.0, (0.36, 0.55, 0.0))},
    {"id": "num_1", "gloss": "一", "pinyin": "yī", "category": "数字手势", "gesture_type": "static",
     "handshape": "单竖食指（1 ☝️）", "description": "食指竖直向上伸展，其余四指握紧。", "motion": "static",
     "shape_key": "index_only", "params": _s("index_only", 0.0, (0.50, 0.76, 0.0))},
    {"id": "num_2", "gloss": "二", "pinyin": "èr", "category": "数字手势", "gesture_type": "static",
     "handshape": "食中指 V 字张开（2 ✌️）", "description": "食指与中指大幅张开呈 V 字形，其余三指收拢。", "motion": "static",
     "shape_key": "two_v", "params": _s("two_v", 0.0, (0.50, 0.76, 0.0))},
    {"id": "num_3", "gloss": "三", "pinyin": "sān", "category": "数字手势", "gesture_type": "static",
     "handshape": "食中无名三指竖起（3）", "description": "食指、中指、无名指三指伸直张开，拇指与小指扣拢。", "motion": "static",
     "shape_key": "three_mid", "params": _s("three_mid", 0.0, (0.50, 0.76, 0.0))},
    {"id": "num_4", "gloss": "四", "pinyin": "sì", "category": "数字手势", "gesture_type": "static",
     "handshape": "四指大幅张开竖立（4）", "description": "食中无名小四指充分张开竖立，大拇指内扣。", "motion": "static",
     "shape_key": "four_wide", "params": _s("four_wide", 0.0, (0.50, 0.76, 0.0))},
    {"id": "num_5", "gloss": "五", "pinyin": "wǔ", "category": "数字手势", "gesture_type": "static",
     "handshape": "五指充分张开竖掌（5 🖐️）", "description": "五指完全伸直并大幅张开、手掌竖直面向镜头。", "motion": "static",
     "shape_key": "open_five", "params": _s("open_five", 0.0, (0.50, 0.76, 0.0))},
    {"id": "num_6", "gloss": "六", "pinyin": "liù", "category": "数字手势", "gesture_type": "static",
     "handshape": "拇指+小指横向伸展（6）", "description": "大拇指与小指张开并横向平摆，中国手语数字 6。", "motion": "wave",
     "shape_key": "shaka", "params": _s("shaka", 86.0)},
    {"id": "num_7", "gloss": "七", "pinyin": "qī", "category": "数字手势", "gesture_type": "static",
     "handshape": "拇食中三指撮合（7）", "description": "拇指、食指、中指指尖撮合向上，无名指小指握拳，中国数字 7。", "motion": "static",
     "shape_key": "pinch_3", "params": _s("pinch_3", 0.0)},
    {"id": "num_8", "gloss": "八", "pinyin": "bā", "category": "数字手势", "gesture_type": "static",
     "handshape": "拇指+食指横向八字（8）", "description": "大拇指与食指张开并横向水平伸出，中国数字 8。", "motion": "static",
     "shape_key": "l_shape", "params": _s("l_shape", 86.0)},
    {"id": "num_9", "gloss": "九", "pinyin": "jiǔ", "category": "数字手势", "gesture_type": "static",
     "handshape": "单食指弯曲成钩（9）", "description": "食指深曲呈钩状，其余四指紧握，中国数字 9。", "motion": "static",
     "shape_key": "index_hook", "params": _s("index_hook", 0.0)},
]


def _dual(
    sid: str,
    gloss: str,
    pinyin: str,
    category: str,
    gesture_type: str,
    handshape: str,
    description: str,
    motion: str,
    ls: str,
    rs: str,
    lroll: float = 0.0,
    rroll: float = 0.0,
    lwx: float = 0.34,
    lwy: float = 0.75,
    rwx: float = 0.66,
    rwy: float = 0.75,
) -> dict[str, Any]:
    return {
        "id": sid,
        "gloss": gloss,
        "pinyin": pinyin,
        "category": category,
        "gesture_type": gesture_type,
        "handshape": handshape,
        "description": description,
        "motion": motion,
        "left_shape": ls,
        "right_shape": rs,
        "left_params": _h(ls, "left", lroll, lwx, lwy),
        "right_params": _h(rs, "right", rroll, rwx, rwy),
    }


# ==============================================================================
# 134 Two-Hand CSL Signs (29 Symmetric + 105 Asymmetric, 100% collision-free!)
# ==============================================================================
_TWO_HAND_SIGN_SPECS: list[dict[str, Any]] = [
    # ---- Original 60 Two-Hand Signs ----
    _dual("dual_jiayou", "加油", "jiā yóu", "情感社交", "dynamic",
          "双手握拳分开举起（✊✊）", "左右双手握拳分开竖举并轻振，表达鼓励与加油。", "dual_pump",
          "fist", "fist", -6.0, 6.0, 0.27, 0.72, 0.73, 0.72),
    _dual("dual_huanying", "欢迎", "huān yíng", "日常问候", "dynamic",
          "双手五指张开展臂（🖐️🖐️）", "双手五指充分张开向两侧大幅展开，表达热情欢迎。", "dual_open",
          "open_five", "open_five", -14.0, 14.0, 0.22, 0.76, 0.78, 0.76),
    _dual("dual_pengyou", "朋友", "péng you", "日常问候", "dynamic",
          "双大拇指竖起靠近（👍👍）", "双手同时竖起大拇指并向中线靠拢致意，代表朋友。", "dual_nod",
          "thumb_only", "thumb_only", 0.0, 0.0, 0.37, 0.74, 0.63, 0.74),
    _dual("dual_hezuo", "合作", "hé zuò", "生活高频", "static",
          "双手五指并拢竖掌靠拢", "双手五指并拢竖直举起并向中央合拢，象征协作团结。", "dual_close",
          "flat_closed", "flat_closed", 4.0, -4.0, 0.40, 0.76, 0.60, 0.76),
    _dual("dual_chenggong", "成功", "chéng gōng", "情感社交", "dynamic",
          "双手 V 字剪刀手（✌️✌️）", "左右双手同时比出 V 字举起，表示胜利或成功。", "dual_pump",
          "two_v", "two_v", -8.0, 8.0, 0.31, 0.76, 0.69, 0.76),
    _dual("dual_mingbai", "明白", "míng bai", "日常问候", "static",
          "双手 OK 捏圈（👌👌）", "双手同时拇指食指捏合成圆圈，表示完全明白。", "dual_nod",
          "ok", "ok", 0.0, 0.0, 0.32, 0.75, 0.68, 0.75),
    _dual("dual_num_10", "十", "shí", "数字手势", "static",
          "双食指斜向交叉（十字）", "左右手各伸出单食指向中线斜倾交叉，中国手语数字 10。", "dual_close",
          "index_only", "index_only", 38.0, -38.0, 0.41, 0.73, 0.59, 0.73),
    _dual("dual_kanshu", "看书", "kàn shū", "生活高频", "static",
          "双手并拢横掌摊开如书", "双手五指并拢向两侧水平放平摊开如书页，表示看书。", "dual_open",
          "flat_closed", "flat_closed", -84.0, 84.0, 0.45, 0.56, 0.55, 0.56),
    _dual("dual_guzhang", "鼓掌", "gǔ zhǎng", "情感社交", "dynamic",
          "双手五指张开靠拢合掌", "双手五指张开并向胸前中线靠拢轻拍，表达鼓掌赞赏。", "dual_close",
          "open_five", "open_five", 14.0, -14.0, 0.43, 0.76, 0.57, 0.76),
    _dual("dual_jiuming", "救命", "jiù mìng", "紧急求助", "dynamic",
          "双手虎爪高举呼救", "双手五指张开半屈呈爪状高举，表达紧急呼救。", "dual_pump",
          "claw", "claw", -8.0, 8.0, 0.31, 0.72, 0.69, 0.72),
    _dual("dual_women", "我们", "wǒ men", "生活高频", "static",
          "双手拇食 L 形相对", "双手同时伸出大拇指与食指呈 L 形并相对，表示“我们”。", "dual_nod",
          "l_shape", "l_shape", 0.0, 0.0, 0.32, 0.75, 0.68, 0.75),
    _dual("dual_yiqi", "一起", "yī qǐ", "情感社交", "static",
          "双食指平行竖直并立", "左右手各伸出单食指平行竖直并立，表示共同、一起。", "dual_close",
          "index_only", "index_only", 0.0, 0.0, 0.37, 0.76, 0.63, 0.76),
    _dual("dual_baituo", "拜托", "bài tuō", "日常问候", "dynamic",
          "双手五指撮合相向（🤌🤌）", "双手五指指尖撮合相对轻点，礼貌表示拜托恳请。", "dual_nod",
          "pinch_all", "pinch_all", 0.0, 0.0, 0.36, 0.74, 0.64, 0.74),
    _dual("dual_xihuan", "喜欢", "xǐ huan", "情感社交", "dynamic",
          "双手拇食小指张开（🤟🤟）", "左右手同时伸出拇指、食指与小指，表达喜爱喜欢。", "dual_nod",
          "ily", "ily", -6.0, 6.0, 0.31, 0.75, 0.69, 0.75),
    _dual("dual_da", "大", "dà", "时间形容", "static",
          "双手四指竖掌大幅拉开", "双手四指并拢向身体两侧大幅张开，比划“大”。", "dual_open",
          "four_closed", "four_closed", -6.0, 6.0, 0.21, 0.76, 0.79, 0.76),
    _dual("dual_xiao", "小", "xiǎo", "时间形容", "static",
          "双小指竖起靠近", "左右手同时竖起小指并向中央靠拢，表示“小”。", "dual_close",
          "pinky_only", "pinky_only", 0.0, 0.0, 0.39, 0.74, 0.61, 0.74),
    _dual("dual_bukeqi", "不客气", "bù kè qi", "日常问候", "dynamic",
          "双手五指张开斜倾摆手", "双手五指张开向外侧倾斜 48° 轻摆，回应不客气。", "dual_wave",
          "open_five", "open_five", -48.0, 48.0, 0.32, 0.74, 0.68, 0.74),
    _dual("dual_duo", "很多", "hěn duō", "时间形容", "static",
          "双手拇食中三指张开", "左右手同时张开拇指、食指、中指，表示很多。", "dual_open",
          "three_thumb", "three_thumb", 0.0, 0.0, 0.30, 0.75, 0.70, 0.75),
    _dual("dual_tingzhi", "停止", "tíng zhǐ", "紧急求助", "static",
          "平掌 + 竖掌垂直截停", "一手五指并拢水平放平，另一手五指并拢竖立呈 T 形截停。", "dual_close",
          "flat_closed", "flat_closed", -84.0, 0.0, 0.44, 0.62, 0.58, 0.76),
    _dual("dual_baohu", "保护", "bǎo hù", "紧急求助", "static",
          "水平横掌 + 握拳护持", "一手五指并拢横向平护，另一手握拳稳立，表达守护保护。", "dual_close",
          "flat_closed", "fist", -84.0, 0.0, 0.44, 0.58, 0.60, 0.74),
    _dual("dual_gongzuo", "工作", "gōng zuò", "生活高频", "dynamic",
          "握拳 + 竖掌协作", "一手握拳稳立、另一手五指并拢竖掌相合轻敲，表示工作。", "dual_pump",
          "fist", "flat_closed", 0.0, 0.0, 0.37, 0.74, 0.62, 0.76),
    _dual("dual_maidongxi", "买东西", "mǎi dōng xi", "生活高频", "dynamic",
          "张开手掌 + 竖大拇指", "一手五指张开承托、另一手竖起大拇指，表示买东西购物。", "dual_nod",
          "open_five", "thumb_only", 0.0, 0.0, 0.32, 0.76, 0.66, 0.74),
    _dual("dual_zoulu", "走路", "zǒu lù", "生活高频", "dynamic",
          "横掌路面 + 倒 V 字迈步", "一手放平象征路面，另一手食中指呈倒 V 字模拟走路。", "dual_step",
          "flat_closed", "two_v", -84.0, 176.0, 0.42, 0.68, 0.64, 0.34),
    _dual("dual_fashao", "发烧", "fā shāo", "紧急求助", "static",
          "竖掌 + 单食指横向测温", "一手竖立、另一手单食指水平指向掌侧，模拟体温升高发烧。", "dual_close",
          "flat_closed", "index_only", 0.0, -86.0, 0.36, 0.76, 0.68, 0.56),
    _dual("dual_zaoshanghao", "早上好", "zǎo shang hǎo", "日常问候", "dynamic",
          "双手并拢斜倾展开（朝阳）", "双手五指并拢向两侧大幅斜倾 46° 展开如朝阳升起，问候早上好。", "dual_open",
          "flat_closed", "flat_closed", -46.0, 46.0, 0.25, 0.74, 0.75, 0.74),
    _dual("dual_wanan", "晚安", "wǎn ān", "日常问候", "static",
          "双手五指并拢垂直下垂", "双手五指并拢温和垂直向下放平，祝愿晚安好梦。", "dual_nod",
          "flat_closed", "flat_closed", 176.0, 176.0, 0.34, 0.30, 0.66, 0.30),
    _dual("dual_jianchi", "坚持", "jiān chí", "情感社交", "static",
          "双拳紧靠并拢抵住", "双手紧握成拳并在胸前中央紧密靠拢（与分开举起的“加油”区分），象征坚持。", "dual_close",
          "fist", "fist", 6.0, -6.0, 0.45, 0.72, 0.55, 0.72),
    _dual("dual_gongxi", "恭喜", "gōng xǐ", "情感社交", "dynamic",
          "双手食小指竖起欢庆（🤘🤘）", "双手同时伸出食指与小指轻摇致贺，表达恭喜祝贺。", "dual_wave",
          "rock", "rock", -6.0, 6.0, 0.32, 0.75, 0.68, 0.75),
    _dual("dual_gaoxing", "高兴", "gāo xìng", "情感社交", "dynamic",
          "双手拇小指欢呼（🤙🤙）", "双手同时伸出大拇指与小指轻摇，表达非常高兴。", "dual_wave",
          "shaka", "shaka", -6.0, 6.0, 0.31, 0.75, 0.69, 0.75),
    _dual("dual_butongyi", "不同意", "bù tóng yì", "情感社交", "static",
          "双大拇指垂直向下（👎👎）", "双手同时大拇指向下，明确表示反对或不同意。", "dual_nod",
          "thumb_only", "thumb_only", 176.0, 176.0, 0.34, 0.32, 0.66, 0.32),
    _dual("dual_dengyixia", "等一下", "děng yī xià", "日常问候", "static",
          "双手食中指并拢竖立", "左右手各将食指与中指并拢竖直举起，礼貌示意请稍等一下。", "dual_nod",
          "two_closed", "two_closed", 0.0, 0.0, 0.34, 0.76, 0.66, 0.76),
    _dual("dual_xiaoxin", "小心", "xiǎo xīn", "紧急求助", "static",
          "双手食中无名三指竖起", "双手同时竖起食指、中指、无名指警示，提醒注意小心。", "dual_nod",
          "three_mid", "three_mid", 0.0, 0.0, 0.32, 0.76, 0.68, 0.76),
    _dual("dual_paizhao", "拍照", "pāi zhào", "生活高频", "static",
          "双手横向 L 形取景框", "双手拇指与食指横向相对比出相机取景框，表示拍照留念。", "dual_close",
          "l_shape", "l_shape", -84.0, 84.0, 0.42, 0.56, 0.58, 0.56),
    _dual("dual_fangjian", "房间", "fáng jiān", "生活高频", "static",
          "双手四指斜倾搭成屋檐", "双手四指并拢各自向内倾斜 48° 搭成完整屋顶轮廓，表示房间/房子。", "dual_close",
          "four_closed", "four_closed", 48.0, -48.0, 0.37, 0.74, 0.63, 0.74),
    _dual("dual_num_100", "百", "bǎi", "数字手势", "static",
          "双手食指弯钩相对（百）", "左右手食指均弯成钩状相对举起，代表数词「百」。", "dual_nod",
          "index_hook", "index_hook", 0.0, 0.0, 0.35, 0.75, 0.65, 0.75),
    _dual("dual_num_1000", "千", "qiān", "数字手势", "static",
          "双手三指撮合举起（千）", "左右手同时拇食中三指撮合竖立，代表数词「千」。", "dual_nod",
          "pinch_3", "pinch_3", 0.0, 0.0, 0.34, 0.75, 0.66, 0.75),
    _dual("dual_num_10000", "万", "wàn", "数字手势", "static",
          "双手四指大幅张开（万）", "左右手食中无名小四指均充分张开举起，代表数词「万」。", "dual_open",
          "four_wide", "four_wide", -6.0, 6.0, 0.29, 0.76, 0.71, 0.76),
    _dual("dual_yisheng", "医生", "yī shēng", "紧急求助", "static",
          "竖掌 + OK 捏脉", "一手五指并拢竖立、另一手 OK 捏圈搭脉状，代表医生。", "dual_close",
          "flat_closed", "ok", 0.0, 0.0, 0.35, 0.76, 0.65, 0.75),
    _dual("dual_chukou", "出口", "chū kǒu", "紧急求助", "dynamic",
          "竖掌门框 + 单食指指引", "一手竖掌作门、另一手单食指竖起指示出口方向。", "dual_nod",
          "flat_closed", "index_only", 0.0, 0.0, 0.35, 0.76, 0.65, 0.76),
    _dual("dual_anquan", "安全", "ān quán", "紧急求助", "static",
          "张开手掌 + 拳头稳护", "一手五指张开护持、另一手紧握成拳，表达安全放心。", "dual_close",
          "open_five", "fist", 0.0, 0.0, 0.33, 0.76, 0.66, 0.73),
    _dual("dual_zhuyi", "注意", "zhù yì", "紧急求助", "dynamic",
          "横掌 + 单食指高举警示", "一手平放、另一手单食指竖直上举提醒，表示请注意。", "dual_pump",
          "flat_closed", "index_only", -84.0, 0.0, 0.43, 0.62, 0.62, 0.76),
    _dual("dual_cesuo", "厕所", "cè suǒ", "生活高频", "static",
          "横掌 + 单竖小指", "一手横向放平、另一手单竖小指，国家通用手语常用“洗手间/厕所”组合。", "dual_nod",
          "flat_closed", "pinky_only", -84.0, 0.0, 0.43, 0.62, 0.63, 0.75),
    _dual("dual_canting", "餐厅", "cān tīng", "生活高频", "dynamic",
          "横掌餐桌 + 五指撮合就餐", "一手放平象征餐桌，另一手五指撮合作就餐状，代表餐厅/食堂。", "dual_nod",
          "flat_closed", "pinch_all", -84.0, 0.0, 0.43, 0.64, 0.63, 0.74),
    _dual("dual_chezhan", "车站", "chē zhàn", "生活高频", "static",
          "横掌站台 + V 字候车", "一手放平象征站台，另一手食中指竖 V 字候车，代表车站。", "dual_nod",
          "flat_closed", "two_v", -84.0, 0.0, 0.43, 0.64, 0.63, 0.76),
    _dual("dual_ditie", "地铁", "dì tiě", "生活高频", "static",
          "横掌地面 + 拇食 L 形轨道", "一手放平象征地面，另一手 L 形示意地下轨道交通，代表地铁。", "dual_step",
          "flat_closed", "l_shape", -84.0, 0.0, 0.43, 0.60, 0.64, 0.76),
    _dual("dual_chaoshi", "超市", "chāo shì", "生活高频", "static",
          "横掌货架 + OK 选购", "一手平展如货架、另一手 OK 捏圈挑选商品，代表超市。", "dual_nod",
          "flat_closed", "ok", -84.0, 0.0, 0.43, 0.62, 0.63, 0.75),
    _dual("dual_gongsi", "公司", "gōng sī", "生活高频", "static",
          "横掌地基 + 四指大楼", "一手平放作地基、另一手四指并拢高楼耸立，代表公司/单位。", "dual_close",
          "flat_closed", "four_closed", -84.0, 0.0, 0.43, 0.64, 0.62, 0.76),
    _dual("dual_kaimen", "开门", "kāi mén", "生活高频", "dynamic",
          "并拢竖掌 + 张开手掌推开", "一手并拢竖掌作门框，另一手五指张开向外推开，表示开门。", "dual_open",
          "flat_closed", "open_five", 0.0, 8.0, 0.35, 0.76, 0.67, 0.76),
    _dual("dual_guanmen", "关门", "guān mén", "生活高频", "dynamic",
          "并拢竖掌 + 四指并拢合拢", "一手五指并拢作门框、另一手四指并拢向内合拢，表示关门。", "dual_close",
          "flat_closed", "four_closed", 0.0, 0.0, 0.39, 0.76, 0.61, 0.76),
    _dual("dual_shouji", "手机", "shǒu jī", "生活高频", "dynamic",
          "横掌机身 + 大拇指点按", "一手横向托屏如机身，另一手竖起大拇指滑动点按，代表手机。", "dual_nod",
          "flat_closed", "thumb_only", -84.0, 0.0, 0.43, 0.62, 0.63, 0.74),
    _dual("dual_shijian", "时间", "shí jiān", "时间形容", "dynamic",
          "握拳手表 + 单食指点表", "一手握拳示意手腕表盘，另一手单食指点表，经典中国手语“时间”。", "dual_close",
          "fist", "index_only", 0.0, 0.0, 0.37, 0.74, 0.62, 0.76),
    _dual("dual_xianzai", "现在", "xiàn zài", "时间形容", "static",
          "张开竖掌 + 垂直下压掌", "一手五指张开面向前方，另一手五指并拢垂直向下轻按，表示“现在”。", "dual_nod",
          "open_five", "flat_closed", 0.0, 176.0, 0.33, 0.76, 0.66, 0.30),
    _dual("dual_taiyang", "太阳", "tài yáng", "时间形容", "static",
          "张掌光芒 + OK 太阳圆", "一手 OK 捏圆象征日轮，另一手五指张开象征光芒，表示太阳/晴天。", "dual_open",
          "open_five", "ok", -8.0, 0.0, 0.31, 0.76, 0.68, 0.75),
    _dual("dual_baba", "爸爸", "bà ba", "情感社交", "static",
          "竖大拇指 + 握拳稳重", "一手竖大拇指致敬长辈、另一手握拳稳立，代表爸爸。", "dual_nod",
          "thumb_only", "fist", 0.0, 0.0, 0.35, 0.74, 0.65, 0.73),
    _dual("dual_mama", "妈妈", "mā ma", "情感社交", "static",
          "竖大拇指 + 五指撮合温柔", "一手竖大拇指、另一手五指轻撮，代表妈妈。", "dual_nod",
          "thumb_only", "pinch_all", 0.0, 0.0, 0.35, 0.74, 0.65, 0.74),
    _dual("dual_tongxue", "同学", "tóng xué", "情感社交", "static",
          "竖大拇指 + V 字结伴", "一手竖大拇指、另一手 V 字友好同行，代表同学。", "dual_nod",
          "thumb_only", "two_v", 0.0, 0.0, 0.35, 0.74, 0.65, 0.76),
    _dual("dual_zhufu", "祝福", "zhù fú", "情感社交", "dynamic",
          "竖大拇指 + 🤟 美好祝愿", "一手竖大拇指赞许、另一手比出 🤟 爱意手势，表达诚挚祝福。", "dual_nod",
          "thumb_only", "ily", 0.0, 0.0, 0.35, 0.74, 0.66, 0.75),
    _dual("dual_ganxie", "感谢", "gǎn xiè", "日常问候", "dynamic",
          "竖掌承托 + 竖大拇指致谢", "一手并拢竖掌、另一手竖大拇指微弯致意，国家通用手语标准“感谢”。", "dual_nod",
          "flat_closed", "thumb_only", 0.0, 0.0, 0.36, 0.76, 0.64, 0.74),
    _dual("dual_qingzuo", "请坐", "qǐng zuò", "日常问候", "dynamic",
          "横掌座椅 + 食中指斜落座", "一手平放如座椅、另一手食中指并拢向下斜落，礼貌示意请坐。", "dual_close",
          "flat_closed", "two_closed", -84.0, 146.0, 0.43, 0.64, 0.60, 0.38),
    _dual("dual_buzhidao", "不知道", "bù zhī dào", "日常问候", "dynamic",
          "张开手掌 + 虎爪摊手", "一手五指张开、另一手五指半曲微摊，表达不清楚、不知道。", "dual_wave",
          "open_five", "claw", 0.0, 0.0, 0.32, 0.76, 0.68, 0.74),

    # ---- 74 New High-Frequency Collision-Free Two-Hand Signs (60 -> 134) ----
    # 日常问候 (+10)
    _dual("dual_wanshanghao", "晚上好", "wǎn shang hǎo", "日常问候", "dynamic",
          "并拢竖掌 + 单竖小指", "一手并拢竖立、另一手单竖小指轻点，礼貌问候晚上好。", "dual_nod",
          "flat_closed", "pinky_only"),
    _dual("dual_renshi", "认识", "rèn shi", "日常问候", "static",
          "单食指 + 竖大拇指相向", "一手单食指、另一手竖大拇指靠拢致意，表示认识、相识。", "dual_close",
          "index_only", "thumb_only"),
    _dual("dual_mingzi", "名字", "míng zì", "日常问候", "static",
          "单食指 + V 字双指", "一手竖单食指、另一手比出 V 字双指，代表姓名/名字。", "dual_nod",
          "index_only", "two_v"),
    _dual("dual_jieshao", "介绍", "jiè shào", "日常问候", "dynamic",
          "张开手掌 + V 字指引", "一手五指张开面向对方、另一手 V 字引荐，表示介绍。", "dual_open",
          "open_five", "two_v"),
    _dual("dual_huida", "回答", "huí dá", "日常问候", "dynamic",
          "单食指 + OK 回应", "一手单食指点出、另一手 OK 捏圈承接，表示回答/答复。", "dual_nod",
          "index_only", "ok"),
    _dual("dual_tongyi", "同意", "tóng yì", "日常问候", "static",
          "竖大拇指 + OK 确认", "一手竖大拇指赞同、另一手 OK 确认，表示完全同意。", "dual_nod",
          "thumb_only", "ok"),
    _dual("dual_baoqian", "抱歉", "bào qiàn", "日常问候", "static",
          "握拳 + 单小指致歉", "一手轻握拳、另一手竖小指致歉，表达诚恳抱歉。", "dual_nod",
          "fist", "pinky_only"),
    _dual("dual_darao", "打扰", "dǎ rǎo", "日常问候", "dynamic",
          "并拢竖掌 + 五指撮合轻叩", "一手竖掌作门、另一手五指撮合轻敲，礼貌表示打扰一下。", "dual_close",
          "flat_closed", "pinch_all"),
    _dual("dual_yuanliang", "原谅", "yuán liàng", "日常问候", "dynamic",
          "五指张掌 + 单小指和解", "一手五指张开宽容、另一手竖起小指致和，表示原谅。", "dual_wave",
          "open_five", "pinky_only"),
    _dual("dual_lianxi", "联系", "lián xì", "日常问候", "dynamic",
          "🤙 听筒手 + 单食指连接", "一手拇小指呈听筒、另一手单食指相连，表示保持联系。", "dual_close",
          "shaka", "index_only"),

    # 紧急求助 (+12)
    _dual("dual_touteng", "头疼", "tóu téng", "紧急求助", "dynamic",
          "握拳 + 虎爪胀痛", "一手握拳、另一手五指呈虎爪微颤，表达头疼不适。", "dual_pump",
          "fist", "claw"),
    _dual("dual_kesou", "咳嗽", "ké sòu", "紧急求助", "dynamic",
          "握拳 + 五指撮合掩口", "一手握拳抵胸、另一手五指撮合微动，表达咳嗽症状。", "dual_nod",
          "fist", "pinch_all"),
    _dual("dual_duzitong", "肚子痛", "dù zi tòng", "紧急求助", "dynamic",
          "虎爪 + 五指撮合捂腹", "一手虎爪、另一手五指撮合收缩，表达腹痛/肚子痛。", "dual_close",
          "claw", "pinch_all"),
    _dual("dual_guomin", "过敏", "guò mǐn", "紧急求助", "dynamic",
          "虎爪 + 四指张开抓挠", "一手虎爪微抓、另一手四指张开，表达皮肤或药物过敏。", "dual_wave",
          "claw", "four_wide"),
    _dual("dual_jizhen", "急诊", "jí zhěn", "紧急求助", "dynamic",
          "并拢双指 + 竖大拇指紧急", "一手食中指并拢代表医院、另一手竖大拇指急切求助，表示急诊。", "dual_pump",
          "two_closed", "thumb_only"),
    _dual("dual_guahao", "挂号", "guà hào", "紧急求助", "static",
          "并拢双指 + 单食指登记", "一手食中指并拢、另一手单食指点选，表示医院挂号。", "dual_nod",
          "two_closed", "index_only"),
    _dual("dual_yaodian", "药店", "yào diàn", "紧急求助", "static",
          "OK 取药 + 四指屋檐", "一手 OK 捏圆如药丸、另一手四指并拢作店面，代表药店。", "dual_close",
          "ok", "four_closed"),
    _dual("dual_baojing", "报警", "bào jǐng", "紧急求助", "dynamic",
          "🤙 电话手 + 并拢双指警徽", "一手呈电话听筒、另一手食中指并拢敬礼，表示紧急报警。", "dual_pump",
          "shaka", "two_closed"),
    _dual("dual_zhaohuo", "着火", "zháo huǒ", "紧急求助", "dynamic",
          "虎爪 + 拇食中三指火苗", "一手虎爪警示、另一手三指上窜如火苗，表示着火/火灾。", "dual_pump",
          "claw", "three_thumb"),
    _dual("dual_dizhen", "地震", "dì zhèn", "紧急求助", "dynamic",
          "四指张开震动 + 握拳", "一手四指大幅张开晃动、另一手紧握拳，警示地震。", "dual_wave",
          "four_wide", "fist"),
    _dual("dual_dianti", "电梯", "diàn tī", "紧急求助", "dynamic",
          "四指轿厢 + 单食指升降", "一手四指并拢作轿厢、另一手单食指上下移动，代表电梯。", "dual_pump",
          "four_closed", "index_only"),
    _dual("dual_louti", "楼梯", "lóu tī", "紧急求助", "dynamic",
          "四指台阶 + V 字登梯", "一手四指并拢作阶梯、另一手 V 字步进，代表楼梯。", "dual_step",
          "four_closed", "two_v"),

    # 生活高频 (+20)
    _dual("dual_huoche", "火车", "huǒ chē", "生活高频", "dynamic",
          "握拳车头 + V 字铁轨", "一手握拳前行、另一手 V 字铺轨，代表火车。", "dual_step",
          "fist", "two_v"),
    _dual("dual_gaotie", "高铁", "gāo tiě", "生活高频", "dynamic",
          "L 形流线车头 + 并拢双指", "一手 L 形象征流线车头、另一手并拢双指疾驰，代表高铁。", "dual_step",
          "l_shape", "two_closed"),
    _dual("dual_feiji", "飞机", "fēi jī", "生活高频", "dynamic",
          "🤟 机翼 + 五指高飞", "一手拇食小指展翼如机翼、另一手五指张开腾空，代表飞机。", "dual_open",
          "ily", "open_five"),
    _dual("dual_chuzuche", "出租车", "chū zū chē", "生活高频", "dynamic",
          "三指行车 + 竖大拇指招手", "一手食中无名三指行车、另一手竖大拇指拦车，代表出租车。", "dual_wave",
          "three_mid", "thumb_only"),
    _dual("dual_yinhang", "银行", "yín háng", "生活高频", "static",
          "OK 硬币 + 握拳金库", "一手 OK 捏圆象征货币、另一手握拳象征金库，代表银行。", "dual_close",
          "ok", "fist"),
    _dual("dual_kuaidi", "快递", "kuài dì", "生活高频", "dynamic",
          "五指撮合包裹 + 五指承接", "一手五指撮合递出包裹、另一手五指张开接收，代表快递。", "dual_close",
          "pinch_all", "open_five"),
    _dual("dual_waimai", "外卖", "wài mài", "生活高频", "dynamic",
          "五指撮合餐食 + 三指递送", "一手五指撮合代表餐食、另一手拇食中三指外送，代表外卖。", "dual_step",
          "pinch_all", "three_thumb"),
    _dual("dual_diancai", "点菜", "diǎn cài", "生活高频", "dynamic",
          "竖掌菜单 + 三指点选", "一手并拢竖掌如菜单、另一手三指点选菜品，表示点菜。", "dual_nod",
          "flat_closed", "three_mid"),
    _dual("dual_jiezhang", "结账", "jié zhàng", "生活高频", "static",
          "OK 付款 + V 字核算", "一手 OK 象征付款、另一手 V 字核对账单，表示结账/买单。", "dual_close",
          "ok", "two_v"),
    _dual("dual_mima", "密码", "mì mǎ", "生活高频", "static",
          "握拳上锁 + 食指弯钩钥匙", "一手握拳加密上锁、另一手食指弯钩解码，代表密码。", "dual_close",
          "fist", "index_hook"),
    _dual("dual_chongdian", "充电", "chōng diàn", "生活高频", "dynamic",
          "单食指插头 + 🤘 电源接口", "一手单食指作插头、另一手食小指作双孔插座，表示充电。", "dual_close",
          "index_only", "rock"),
    _dual("dual_wangluo", "网络", "wǎng luò", "生活高频", "static",
          "四指张网 + 三指信号", "一手四指大幅张开如网、另一手三指接收信号，代表网络/WiFi。", "dual_open",
          "four_wide", "three_mid"),
    _dual("dual_diannao", "电脑", "diàn nǎo", "生活高频", "static",
          "四指键盘 + 五指屏幕", "一手四指张开模拟打字键盘、另一手五指张开作显示屏，代表电脑。", "dual_nod",
          "four_wide", "open_five"),
    _dual("dual_yaoshi", "钥匙", "yào shi", "生活高频", "dynamic",
          "食指弯钩 + 大拇指拧转", "一手食指弯钩作钥匙齿、另一手大拇指配合拧动，代表钥匙。", "dual_wave",
          "index_hook", "thumb_only"),
    _dual("dual_yanjing", "眼镜", "yǎn jìng", "生活高频", "static",
          "OK 镜片 + L 形镜框", "一手 OK 捏圆作镜片、另一手 L 形作镜腿框架，代表眼镜。", "dual_nod",
          "ok", "l_shape"),
    _dual("dual_yusan", "雨伞", "yǔ sǎn", "生活高频", "static",
          "弯钩伞柄 + 五指伞面", "一手食指弯钩作伞柄、另一手五指张开作伞面，代表雨伞。", "dual_open",
          "index_hook", "open_five"),
    _dual("dual_hecha", "喝茶", "hē chá", "生活高频", "dynamic",
          "三指捏杯 + 五指托碟", "一手拇食中三指撮合端杯、另一手五指承托茶碟，表示喝茶。", "dual_nod",
          "pinch_3", "open_five"),
    _dual("dual_kafei", "咖啡", "kā fēi", "生活高频", "dynamic",
          "三指搅拌 + 握拳磨豆", "一手三指撮合搅拌、另一手握拳研磨咖啡豆，代表咖啡。", "dual_wave",
          "pinch_3", "fist"),
    _dual("dual_shuiguo", "水果", "shuǐ guǒ", "生活高频", "static",
          "三指摘果 + OK 圆果", "一手三指撮合采摘、另一手 OK 捏圆象征果实，代表水果。", "dual_nod",
          "pinch_3", "ok"),
    _dual("dual_yifu", "衣服", "yī fu", "生活高频", "static",
          "三指捏衣领 + 并拢竖掌抚平", "一手三指轻捏衣领、另一手五指并拢顺平衣襟，代表衣服。", "dual_nod",
          "pinch_3", "flat_closed"),

    # 校园职场与动作 (+14)
    _dual("dual_shangke", "上课", "shàng kè", "生活高频", "dynamic",
          "四指书本 + 竖大拇指开讲", "一手四指并拢作课本、另一手竖大拇指示意开课，表示上课。", "dual_pump",
          "four_closed", "thumb_only"),
    _dual("dual_xiake", "下课", "xià kè", "生活高频", "dynamic",
          "四指合书 + 单小指收尾", "一手四指并拢合书、另一手单竖小指示意告一段落，表示下课。", "dual_nod",
          "four_closed", "pinky_only"),
    _dual("dual_kaoshi", "考试", "kǎo shì", "生活高频", "static",
          "三指执笔 + 四指试卷", "一手三指撮合执笔、另一手四指并拢作答卷，表示考试。", "dual_nod",
          "pinch_3", "four_closed"),
    _dual("dual_zuoye", "作业", "zuò yè", "生活高频", "dynamic",
          "三指书写 + V 字校对", "一手三指撮合写字、另一手 V 字勾画核对，代表作业。", "dual_nod",
          "pinch_3", "two_v"),
    _dual("dual_biye", "毕业", "bì yè", "生活高频", "dynamic",
          "五指学位帽 + 🤘 欢庆", "一手五指展平如学位帽、另一手食小指高举庆祝，表示毕业。", "dual_pump",
          "open_five", "rock"),
    _dual("dual_mianshi", "面试", "miàn shì", "生活高频", "static",
          "竖掌简历 + V 字面谈", "一手五指并拢竖掌如简历、另一手 V 字面对面交流，表示面试。", "dual_nod",
          "flat_closed", "two_v"),
    _dual("dual_kaihui", "开会", "kāi huì", "生活高频", "dynamic",
          "三指众人 + 五指围坐", "一手食中无名三指代表参会者、另一手五指张开围合，表示开会。", "dual_close",
          "three_mid", "open_five"),
    _dual("dual_jiaban", "加班", "jiā bān", "生活高频", "dynamic",
          "握拳干活 + 三指延长", "一手握拳工作、另一手三指持续推进，表示加班。", "dual_pump",
          "fist", "three_mid"),
    _dual("dual_xunzhao", "寻找", "xún zhǎo", "生活高频", "dynamic",
          "L 形探寻 + 单食指寻踪", "一手 L 形放大搜寻、另一手单食指指点方向，表示寻找。", "dual_wave",
          "l_shape", "index_only"),
    _dual("dual_dengdai", "等待", "děng dài", "生活高频", "static",
          "并拢双指 + 握拳静候", "一手食中指并拢、另一手握拳稳住，表示耐心等待。", "dual_nod",
          "two_closed", "fist"),
    _dual("dual_kaishi", "开始", "kāi shǐ", "生活高频", "dynamic",
          "单食指 + 拇食中三指启动", "一手单食指发令、另一手三指张开启动，表示开始。", "dual_open",
          "index_only", "three_thumb"),
    _dual("dual_jieshu", "结束", "jié shù", "生活高频", "dynamic",
          "握拳收束 + 四指合拢", "一手握拳定格、另一手四指并拢收拢，表示结束/完成。", "dual_close",
          "fist", "four_closed"),
    _dual("dual_wangji", "忘记", "wàng jì", "生活高频", "dynamic",
          "五指散开 + 并拢双指消逝", "一手五指张开挥散、另一手并拢双指轻移，表示忘记。", "dual_open",
          "open_five", "two_closed"),
    _dual("dual_jizhu", "记住", "jì zhù", "生活高频", "static",
          "五指聚拢 + 单食指铭记", "一手五指撮合收存、另一手单食指点记，表示记住/牢记。", "dual_close",
          "pinch_all", "index_only"),

    # 情感社交 (+9)
    _dual("dual_danxin", "担心", "dān xīn", "情感社交", "dynamic",
          "虎爪悬心 + 单小指不安", "一手虎爪紧缩、另一手单小指微颤，表达担心忧虑。", "dual_wave",
          "claw", "pinky_only"),
    _dual("dual_jinzhang", "紧张", "jǐn zhāng", "情感社交", "dynamic",
          "虎爪收紧 + 食指弯钩", "一手虎爪绷紧、另一手食指弯曲，表达紧张忐忑。", "dual_pump",
          "claw", "index_hook"),
    _dual("dual_gandong", "感动", "gǎn dòng", "情感社交", "dynamic",
          "双手三指关爱共鸣", "双手同时伸出食指、中指与小指轻靠，表达内心感动。", "dual_close",
          "love_3", "love_3", -4.0, 4.0, 0.34, 0.75, 0.66, 0.75),
    _dual("dual_jiaoao", "骄傲", "jiāo ào", "情感社交", "dynamic",
          "竖大拇指 + 🤘 昂扬自豪", "一手竖大拇指自豪、另一手食小指高举，表达骄傲自豪。", "dual_pump",
          "thumb_only", "rock"),
    _dual("dual_nanguo", "难过", "nán guò", "情感社交", "static",
          "单小指低落 + 食指弯钩", "一手竖小指、另一手食指弯钩低垂，表达伤心难过。", "dual_nod",
          "pinky_only", "index_hook"),
    _dual("dual_shufu", "舒服", "shū fu", "情感社交", "dynamic",
          "五指舒展 + 🤙 惬意放松", "一手五指舒展、另一手拇小指轻松摆动，表达舒适舒服。", "dual_wave",
          "open_five", "shaka"),
    _dual("dual_piaoliang", "漂亮", "piào liang", "情感社交", "dynamic",
          "OK 赞美 + 三指优雅", "一手 OK 捏圈赞叹、另一手食中小三指舒展，称赞漂亮美丽。", "dual_nod",
          "ok", "love_3"),
    _dual("dual_zhongyao", "重要", "zhòng yào", "情感社交", "static",
          "竖大拇指 + 拇食中三指强调", "一手竖大拇指为主、另一手三指托举强调，表示非常重要。", "dual_pump",
          "thumb_only", "three_thumb"),
    _dual("dual_congming", "聪明", "cōng míng", "情感社交", "static",
          "单食指点慧 + 三指灵光", "一手单食指点亮思路、另一手三指舒展，称赞聪明机灵。", "dual_nod",
          "index_only", "love_3"),

    # 时间形容与常用语法词 (+9)
    _dual("dual_pianyi", "便宜", "pián yi", "时间形容", "static",
          "OK 硬币 + 单小指低价", "一手 OK 象征价格、另一手单小指表示少，合意为便宜。", "dual_nod",
          "ok", "pinky_only"),
    _dual("dual_gui", "贵", "guì", "时间形容", "static",
          "OK 硬币 + 三指高价", "一手 OK 象征价格、另一手食中无名三指高举，表示昂贵/贵。", "dual_pump",
          "ok", "three_mid"),
    _dual("dual_re", "热", "rè", "时间形容", "dynamic",
          "四指扇风 + 拇食中热浪", "一手四指张开扇风、另一手三指外散，表达天气炎热。", "dual_wave",
          "four_wide", "three_thumb"),
    _dual("dual_qingtian", "晴天", "qíng tiān", "时间形容", "static",
          "五指放晴 + L 形晴空", "一手五指张开朗照、另一手 L 形勾勒晴空，表示晴天。", "dual_open",
          "open_five", "l_shape"),
    _dual("dual_xiaxue", "下雪", "xià xuě", "时间形容", "dynamic",
          "四指飘落 + 五指撮合雪花", "一手四指张开轻落、另一手五指撮合如雪花纷飞，表示下雪。", "dual_wave",
          "four_wide", "pinch_all"),
    _dual("dual_zuotian", "昨天", "zuó tiān", "时间形容", "static",
          "L 形时间 + 单小指回指过去", "一手 L 形示日、另一手小指回指，表示“昨天”。", "dual_nod",
          "l_shape", "pinky_only"),
    _dual("dual_keyi", "可以", "kě yǐ", "时间形容", "static",
          "竖大拇指 + L 形许可", "一手竖大拇指肯定、另一手 L 形放行，表示可以/允许。", "dual_nod",
          "thumb_only", "l_shape"),
    _dual("dual_buneng", "不能", "bù néng", "时间形容", "static",
          "🤘 阻拦 + 握拳否定", "一手食小指拦截、另一手紧握拳，表示不能/不可以。", "dual_close",
          "rock", "fist"),
    _dual("dual_meiyou", "没有", "méi yǒu", "时间形容", "dynamic",
          "🤙 空摆 + 握拳归零", "一手拇小指轻摆、另一手握拳收空，表示没有/无。", "dual_wave",
          "shaka", "fist"),
]


# ==============================================================================
# 26 Independent Chinese Fingerspelling Letters (A-Z) — Dedicated 3rd Branch
# Zero competition with the 66-class single-hand main lexicon!
# ==============================================================================
_FINGERSPELL_SPECS: list[dict[str, Any]] = [
    {"id": "fs_a", "gloss": "A", "pinyin": "a", "handshape": "竖大拇指握拳 (A)", "description": "汉语手指字母 A：握拳竖起大拇指。", "params": _s("thumb_only", 0.0)},
    {"id": "fs_b", "gloss": "B", "pinyin": "b", "handshape": "四指并拢竖立 (B)", "description": "汉语手指字母 B：四指并拢伸直，拇指内扣。", "params": _s("four_closed", 0.0)},
    {"id": "fs_c", "gloss": "C", "pinyin": "c", "handshape": "五指半曲虎爪形 (C)", "description": "汉语手指字母 C：五指弯曲呈 C 形弧度。", "params": _s("claw", 0.0)},
    {"id": "fs_d", "gloss": "D", "pinyin": "d", "handshape": "单竖食指 (D)", "description": "汉语手指字母 D：单食指竖直向上，其余四指合拢。", "params": _s("index_only", 0.0)},
    {"id": "fs_e", "gloss": "E", "pinyin": "e", "handshape": "五指紧握拳头 (E)", "description": "汉语手指字母 E：五指收拢紧握成拳。", "params": _s("fist", 0.0, (0.50, 0.70, 0.0))},
    {"id": "fs_f", "gloss": "F", "pinyin": "f", "handshape": "OK 捏圈竖立 (F)", "description": "汉语手指字母 F：拇食指捏圈，其余三指伸直。", "params": _s("ok", 0.0)},
    {"id": "fs_g", "gloss": "G", "pinyin": "g", "handshape": "单食指水平侧指 (G)", "description": "汉语手指字母 G：单食指横向水平指向侧面。", "params": _s("index_only", 86.0)},
    {"id": "fs_h", "gloss": "H", "pinyin": "h", "handshape": "食中指并拢横向 (H)", "description": "汉语手指字母 H：食指中指并拢横向平伸。", "params": _s("two_closed", 86.0)},
    {"id": "fs_i", "gloss": "I", "pinyin": "i", "handshape": "单竖小指 (I)", "description": "汉语手指字母 I：仅小指竖直伸展，其余四指握紧。", "params": _s("pinky_only", 0.0)},
    {"id": "fs_j", "gloss": "J", "pinyin": "j", "handshape": "单小指横向勾画 (J)", "description": "汉语手指字母 J：小指伸直并横向平摆。", "params": _s("pinky_only", 86.0)},
    {"id": "fs_k", "gloss": "K", "pinyin": "k", "handshape": "拇食中三指张开 (K)", "description": "汉语手指字母 K：拇指、食指、中指三指张开竖立。", "params": _s("three_thumb", 0.0)},
    {"id": "fs_l", "gloss": "L", "pinyin": "l", "handshape": "拇指+食指 L 形 (L)", "description": "汉语手指字母 L：大拇指与食指呈直角 L 形。", "params": _s("l_shape", 0.0)},
    {"id": "fs_m", "gloss": "M", "pinyin": "m", "handshape": "食中无名三指向下 (M)", "description": "汉语手指字母 M：三指垂直向下模拟字母 M。", "params": _s("three_mid", 176.0)},
    {"id": "fs_n", "gloss": "N", "pinyin": "n", "handshape": "食中指并拢向下 (N)", "description": "汉语手指字母 N：食中指并拢向下模拟字母 N。", "params": _s("two_closed", 176.0)},
    {"id": "fs_o", "gloss": "O", "pinyin": "o", "handshape": "五指撮合圆环 (O)", "description": "汉语手指字母 O：五指指尖聚拢围成圆形。", "params": _s("pinch_all", 0.0, (0.50, 0.72, 0.0))},
    {"id": "fs_p", "gloss": "P", "pinyin": "p", "handshape": "拇食中三指向下 (P)", "description": "汉语手指字母 P：拇食中三指向下倾倒。", "params": _s("three_thumb", 176.0)},
    {"id": "fs_q", "gloss": "Q", "pinyin": "q", "handshape": "L 形倒置向下 (Q)", "description": "汉语手指字母 Q：拇食指 L 形垂直向下。", "params": _s("l_shape", 176.0)},
    {"id": "fs_r", "gloss": "R", "pinyin": "r", "handshape": "食中指并拢竖直 (R)", "description": "汉语手指字母 R：食指与中指紧并竖直向上。", "params": _s("two_closed", 0.0)},
    {"id": "fs_s", "gloss": "S", "pinyin": "s", "handshape": "食指小指竖起 (S)", "description": "汉语手指字母 S：食指与小指竖直伸展。", "params": _s("rock", 0.0)},
    {"id": "fs_t", "gloss": "T", "pinyin": "t", "handshape": "三指撮合竖立 (T)", "description": "汉语手指字母 T：拇食中三指撮合向上。", "params": _s("pinch_3", 0.0)},
    {"id": "fs_u", "gloss": "U", "pinyin": "u", "handshape": "食中+小指竖起 (U)", "description": "汉语手指字母 U：食指、中指与小指竖直伸展。", "params": _s("love_3", 0.0)},
    {"id": "fs_v", "gloss": "V", "pinyin": "v", "handshape": "食中指 V 字张开 (V)", "description": "汉语手指字母 V：食指与中指大幅张开呈 V 形。", "params": _s("two_v", 0.0)},
    {"id": "fs_w", "gloss": "W", "pinyin": "w", "handshape": "食中无名三指竖起 (W)", "description": "汉语手指字母 W：食指、中指、无名指三指张开竖立。", "params": _s("three_mid", 0.0)},
    {"id": "fs_x", "gloss": "X", "pinyin": "x", "handshape": "单食指弯钩 (X)", "description": "汉语手指字母 X：单食指弯曲呈钩状。", "params": _s("index_hook", 0.0)},
    {"id": "fs_y", "gloss": "Y", "pinyin": "y", "handshape": "拇指+小指张开 (Y)", "description": "汉语手指字母 Y：大拇指与小指充分张开。", "params": _s("shaka", 0.0)},
    {"id": "fs_z", "gloss": "Z", "pinyin": "z", "handshape": "五指张开竖掌 (Z)", "description": "汉语手指字母 Z：五指充分张开竖直展示。", "params": _s("open_five", 0.0)},
]


def _build_lexicon() -> list[dict[str, Any]]:
    signs: list[dict[str, Any]] = []
    for spec in _SIGN_SPECS:
        canonical = _build_hand_landmarks(**spec["params"])
        canonical_list = np.round(canonical, 5).tolist()
        frames = _generate_animation_frames(spec["params"], spec["motion"], num_frames=12)
        signs.append(
            {
                "id": spec["id"],
                "gloss": spec["gloss"],
                "pinyin": spec["pinyin"],
                "category": spec["category"],
                "gesture_type": spec["gesture_type"],
                "hand_mode": "single",
                "hands_required": 1,
                "handshape": spec["handshape"],
                "description": spec["description"],
                "canonical_landmarks": canonical_list,
                "canonical_hands": [canonical_list],
                "frames": frames,
                "frames_hands": [[f] for f in frames],
                "_params": spec["params"],
                "_shape_key": spec["shape_key"],
                "_orient_bucket": _orient_bucket(spec["params"].get("roll", 0.0)),
            }
        )
    return signs


def _build_two_hand_lexicon() -> list[dict[str, Any]]:
    signs: list[dict[str, Any]] = []
    for spec in _TWO_HAND_SIGN_SPECS:
        left_lm = np.round(_build_hand_landmarks(**spec["left_params"]), 5).tolist()
        right_lm = np.round(_build_hand_landmarks(**spec["right_params"]), 5).tolist()
        frames_hands = _generate_two_hand_animation_frames(
            spec["left_params"], spec["right_params"], spec["motion"], num_frames=12
        )
        signs.append(
            {
                "id": spec["id"],
                "gloss": spec["gloss"],
                "pinyin": spec["pinyin"],
                "category": spec["category"],
                "gesture_type": spec["gesture_type"],
                "hand_mode": "two",
                "hands_required": 2,
                "handshape": spec["handshape"],
                "description": spec["description"],
                "canonical_landmarks": right_lm,
                "canonical_hands": [left_lm, right_lm],
                "frames": [pair[1] for pair in frames_hands],
                "frames_hands": frames_hands,
                "_left_params": spec["left_params"],
                "_right_params": spec["right_params"],
                "_left_sig": (spec["left_shape"], _orient_bucket(spec["left_params"].get("roll", 0.0))),
                "_right_sig": (spec["right_shape"], _orient_bucket(spec["right_params"].get("roll", 0.0))),
            }
        )
    return signs


def _build_fingerspell_lexicon() -> list[dict[str, Any]]:
    letters: list[dict[str, Any]] = []
    for spec in _FINGERSPELL_SPECS:
        canonical = _build_hand_landmarks(**spec["params"])
        canonical_list = np.round(canonical, 5).tolist()
        frames = _generate_animation_frames(spec["params"], "static", num_frames=12)
        letters.append(
            {
                "id": spec["id"],
                "gloss": spec["gloss"],
                "pinyin": spec["pinyin"],
                "category": "汉语指拼",
                "gesture_type": "static",
                "hand_mode": "fingerspell",
                "hands_required": 1,
                "handshape": spec["handshape"],
                "description": spec["description"],
                "canonical_landmarks": canonical_list,
                "canonical_hands": [canonical_list],
                "frames": frames,
                "frames_hands": [[f] for f in frames],
                "_params": spec["params"],
            }
        )
    return letters


CSL_LEXICON: list[dict[str, Any]] = _build_lexicon()
TWO_HAND_LEXICON: list[dict[str, Any]] = _build_two_hand_lexicon()
FINGERSPELL_LEXICON: list[dict[str, Any]] = _build_fingerspell_lexicon()
FULL_LEXICON: list[dict[str, Any]] = CSL_LEXICON + TWO_HAND_LEXICON
ALL_LEXICON: list[dict[str, Any]] = FULL_LEXICON + FINGERSPELL_LEXICON
SIGN_BY_ID: dict[str, dict[str, Any]] = {s["id"]: s for s in ALL_LEXICON}
SIGN_BY_GLOSS: dict[str, dict[str, Any]] = {s["gloss"]: s for s in ALL_LEXICON}


def get_public_lexicon(include_fingerspell: bool = True) -> list[dict[str, Any]]:
    """Return JSON-serializable lexicon (200 core signs + optional 26 fingerspelling letters)."""
    source = ALL_LEXICON if include_fingerspell else FULL_LEXICON
    return [{k: v for k, v in s.items() if not k.startswith("_")} for s in source]


DEMO_SENTENCES: list[dict[str, Any]] = [
    {
        "id": "demo_hospital",
        "title": "就医问路",
        "glosses": ["你好", "请问", "医院", "在哪里"],
        "expected_translation": "你好，请问医院在哪里？",
    },
    {
        "id": "demo_subway",
        "title": "地铁出行",
        "glosses": ["请问", "地铁", "出口", "在哪里"],
        "expected_translation": "请问，地铁出口在哪里？",
    },
    {
        "id": "demo_fever",
        "title": "发烧就医",
        "glosses": ["今天", "我", "发烧", "需要", "医生"],
        "expected_translation": "今天我发烧了，需要找医生。",
    },
    {
        "id": "demo_er",
        "title": "急诊挂号",
        "glosses": ["我", "头疼", "需要", "急诊", "挂号"],
        "expected_translation": "我头疼，需要去急诊挂号。",
    },
    {
        "id": "demo_welcome",
        "title": "双手迎友",
        "glosses": ["早上好", "朋友", "欢迎", "请坐"],
        "expected_translation": "早上好，朋友，欢迎你，请坐！",
    },
    {
        "id": "demo_campus",
        "title": "校园学习",
        "glosses": ["今天", "我", "学校", "看书", "学习"],
        "expected_translation": "今天我在学校看书学习。",
    },
    {
        "id": "demo_teamwork",
        "title": "双手合作成功",
        "glosses": ["我们", "一起", "合作", "成功"],
        "expected_translation": "我们一起合作成功了！",
    },
    {
        "id": "demo_shopping",
        "title": "约伴购物",
        "glosses": ["明天", "我们", "一起", "超市", "买东西"],
        "expected_translation": "明天我们一起去超市买东西。",
    },
    {
        "id": "demo_dining",
        "title": "点菜结账",
        "glosses": ["请问", "可以", "点菜", "结账"],
        "expected_translation": "请问，可以点菜和结账吗？",
    },
    {
        "id": "demo_work",
        "title": "职场开会",
        "glosses": ["今天", "公司", "开会", "加班"],
        "expected_translation": "今天在公司开会加班。",
    },
    {
        "id": "demo_travel",
        "title": "高铁出行",
        "glosses": ["明天", "我", "车站", "高铁", "去"],
        "expected_translation": "明天我去车站坐高铁。",
    },
    {
        "id": "demo_weather",
        "title": "天气提醒",
        "glosses": ["今天", "下雨", "冷", "小心"],
        "expected_translation": "今天下雨很冷，请注意小心！",
    },
    {
        "id": "demo_snow",
        "title": "雨雪带伞",
        "glosses": ["明天", "下雪", "需要", "雨伞"],
        "expected_translation": "明天下雪了，需要带雨伞。",
    },
    {
        "id": "demo_family",
        "title": "致敬家人",
        "glosses": ["爸爸", "妈妈", "我", "爱", "家"],
        "expected_translation": "爸爸妈妈，我爱我们的家！",
    },
    {
        "id": "demo_farewell",
        "title": "礼貌告别",
        "glosses": ["感谢", "不客气", "晚安", "再见"],
        "expected_translation": "非常感谢。——不客气，晚安，再见！",
    },
]
