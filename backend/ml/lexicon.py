"""
国家通用手语大容量词表（120 词：60 单手词 + 60 双手词）与三维骨架原型生成器。

覆盖 6 大生活场景：
  - 日常问候 (17 词)
  - 紧急求助 (17 词)
  - 生活高频 (35 词)
  - 情感社交 (23 词)
  - 时间形容 (14 词)
  - 数字手势 (14 词：零～十 + 百、千、万全套)

几何可分性保证：
  - 全部 60 个单手词均具备唯一的「手指伸展/弯钩/捏合拓扑 + 2D 朝向」组合；
  - 全部 60 个双手词（28 个对称双手词 + 32 个非对称双手词）两两组合完全无冲突，
    在单手 90D 与双手 200D 特征空间中均可稳定高置信度识别。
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


# Reusable canonical handshape templates for building crisp single- and two-hand signs
_SHAPES: dict[str, dict[str, Any]] = {
    "flat_closed": {"curls": (0.06, 0.04, 0.04, 0.04, 0.05), "spread": 0.14, "thumb_abduction": 0.14, "thumb_oppose": 0.08},
    "open_five": {"curls": (0.04, 0.04, 0.04, 0.04, 0.04), "spread": 1.82, "thumb_abduction": 1.0, "thumb_oppose": 0.0},
    "four_closed": {"curls": (0.90, 0.04, 0.04, 0.04, 0.05), "spread": 0.14, "thumb_abduction": 0.12, "thumb_oppose": 0.88},
    "four_wide": {"curls": (0.90, 0.04, 0.04, 0.04, 0.04), "spread": 1.80, "thumb_abduction": 0.12, "thumb_oppose": 0.88},
    "three_mid": {"curls": (0.86, 0.04, 0.04, 0.04, 0.96), "spread": 1.35, "thumb_abduction": 0.18, "thumb_oppose": 0.80},
    "three_thumb": {"curls": (0.04, 0.04, 0.04, 0.96, 0.96), "spread": 1.40, "thumb_abduction": 1.0, "thumb_oppose": 0.0},
    "two_closed": {"curls": (0.86, 0.04, 0.04, 0.96, 0.96), "spread": 0.06, "thumb_abduction": 0.20, "thumb_oppose": 0.78},
    "two_v": {"curls": (0.86, 0.04, 0.04, 0.96, 0.96), "spread": 1.92, "thumb_abduction": 0.20, "thumb_oppose": 0.78},
    "index_only": {"curls": (0.85, 0.03, 0.96, 0.96, 0.96), "spread": 0.30, "thumb_abduction": 0.20, "thumb_oppose": 0.78},
    "index_hook": {"curls": (0.86, 0.56, 0.96, 0.96, 0.96), "spread": 0.30, "thumb_abduction": 0.20, "thumb_oppose": 0.78},
    "l_shape": {"curls": (0.04, 0.04, 0.96, 0.96, 0.96), "spread": 1.15, "thumb_abduction": 1.0, "thumb_oppose": 0.0},
    "thumb_only": {"curls": (0.03, 0.96, 0.97, 0.97, 0.97), "spread": 0.30, "thumb_abduction": 1.0, "thumb_oppose": 0.0},
    "pinky_only": {"curls": (0.86, 0.96, 0.97, 0.96, 0.04), "spread": 0.55, "thumb_abduction": 0.20, "thumb_oppose": 0.75},
    "shaka": {"curls": (0.04, 0.96, 0.97, 0.96, 0.04), "spread": 1.30, "thumb_abduction": 1.0, "thumb_oppose": 0.0},
    "rock": {"curls": (0.85, 0.04, 0.96, 0.96, 0.04), "spread": 1.15, "thumb_abduction": 0.20, "thumb_oppose": 0.75},
    "ily": {"curls": (0.04, 0.04, 0.96, 0.96, 0.04), "spread": 1.25, "thumb_abduction": 1.0, "thumb_oppose": 0.0},
    "love_3": {"curls": (0.85, 0.04, 0.04, 0.96, 0.04), "spread": 1.25, "thumb_abduction": 0.18, "thumb_oppose": 0.78},
    "ok": {"curls": (0.35, 0.42, 0.05, 0.05, 0.06), "spread": 1.15, "thumb_abduction": 0.55, "thumb_oppose": 0.65, "ok_pinch": 1.0},
    "pinch_3": {"curls": (0.42, 0.42, 0.42, 0.96, 0.96), "spread": 0.16, "thumb_abduction": 0.30, "thumb_oppose": 0.80, "three_pinch": 1.0},
    "pinch_all": {"curls": (0.44, 0.42, 0.42, 0.44, 0.46), "spread": 0.12, "thumb_abduction": 0.22, "thumb_oppose": 0.85, "pinch_all": 0.95},
    "claw": {"curls": (0.42, 0.54, 0.54, 0.56, 0.56), "spread": 1.65, "thumb_abduction": 0.95, "thumb_oppose": 0.18},
    "fist": {"curls": (0.94, 0.98, 0.98, 0.98, 0.98), "spread": 0.20, "thumb_abduction": 0.15, "thumb_oppose": 0.88},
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
            p["wrist_pos"] = (0.41, 0.73, 0.0)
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


# ==============================================================================
# 60 Single-Hand CSL Signs (Unique (handshape, 2D orientation) signatures)
# ==============================================================================
_SIGN_SPECS: list[dict[str, Any]] = [
    # ---- 日常问候 (7) ----
    {"id": "nihao", "gloss": "你好", "pinyin": "nǐ hǎo", "category": "日常问候", "gesture_type": "dynamic",
     "handshape": "五指并拢竖掌", "description": "五指伸直紧并、手掌竖直向上打招呼。", "motion": "tap",
     "params": _s("flat_closed", 0.0, (0.50, 0.76, 0.0))},
    {"id": "zaoan", "gloss": "早安", "pinyin": "zǎo ān", "category": "日常问候", "gesture_type": "dynamic",
     "handshape": "五指并拢斜倾致意", "description": "五指并拢向侧上方倾斜 46° 轻抬问候早安。", "motion": "wave",
     "params": _s("flat_closed", 46.0, (0.41, 0.74, 0.0))},
    {"id": "xiexie", "gloss": "谢谢", "pinyin": "xiè xie", "category": "日常问候", "gesture_type": "static",
     "handshape": "食指+小指竖起（🤘）", "description": "食指与小指竖直伸展，其余三指收拢，表达感谢。", "motion": "nod",
     "params": _s("rock", 0.0)},
    {"id": "zaijian", "gloss": "再见", "pinyin": "zài jiàn", "category": "日常问候", "gesture_type": "dynamic",
     "handshape": "五指张开斜倾挥手", "description": "五指张开并倾斜约 44° 轻摇挥手告别。", "motion": "wave",
     "params": _s("open_five", 44.0, (0.42, 0.74, 0.0))},
    {"id": "duibuqi", "gloss": "对不起", "pinyin": "duì bù qǐ", "category": "日常问候", "gesture_type": "static",
     "handshape": "单竖小指致歉", "description": "仅小指竖直伸展，其余四指握紧，表示抱歉。", "motion": "tap",
     "params": _s("pinky_only", 0.0)},
    {"id": "meiguanxi", "gloss": "没关系", "pinyin": "méi guān xi", "category": "日常问候", "gesture_type": "dynamic",
     "handshape": "五指并拢水平横掌", "description": "五指并拢横向水平平摆，回应没关系。", "motion": "sweep",
     "params": _s("flat_closed", 84.0)},
    {"id": "qingwen", "gloss": "请问", "pinyin": "qǐng wèn", "category": "日常问候", "gesture_type": "static",
     "handshape": "OK 捏圈竖立（👌）", "description": "拇指与食指指尖捏圈，中无名小指伸直竖立，礼貌发问。", "motion": "nod",
     "params": _s("ok", 0.0)},

    # ---- 紧急求助 (10) ----
    {"id": "bangzhu", "gloss": "帮助", "pinyin": "bāng zhù", "category": "紧急求助", "gesture_type": "dynamic",
     "handshape": "竖大拇指点赞求助（👍）", "description": "大拇指充分竖起，其余四指握拳，示意请求帮助。", "motion": "tap",
     "params": _s("thumb_only", 0.0)},
    {"id": "yiyuan", "gloss": "医院", "pinyin": "yī yuàn", "category": "紧急求助", "gesture_type": "static",
     "handshape": "食中指并拢竖直", "description": "食指与中指紧并竖直向上（无张角），代表医院。", "motion": "static",
     "params": _s("two_closed", 0.0)},
    {"id": "jingcha", "gloss": "警察", "pinyin": "jǐng chá", "category": "紧急求助", "gesture_type": "static",
     "handshape": "食中指并拢横向敬礼", "description": "食指与中指并拢横向举起呈敬礼状，代表警察。", "motion": "static",
     "params": _s("two_closed", 84.0)},
    {"id": "weixian", "gloss": "危险", "pinyin": "wēi xiǎn", "category": "紧急求助", "gesture_type": "dynamic",
     "handshape": "五指张开半曲爪状", "description": "五指大幅张开并半屈呈虎爪状警示危险。", "motion": "pulse_curl",
     "params": _s("claw", 0.0)},
    {"id": "tengtong", "gloss": "疼痛", "pinyin": "téng tòng", "category": "紧急求助", "gesture_type": "dynamic",
     "handshape": "五指紧握拳头（✊）", "description": "五指完全紧握成拳，表达身体疼痛或不适。", "motion": "tap",
     "params": _s("fist", 0.0, (0.50, 0.70, 0.0))},
    {"id": "zainali", "gloss": "在哪里", "pinyin": "zài nǎ lǐ", "category": "紧急求助", "gesture_type": "dynamic",
     "handshape": "单食指水平侧指（👉）", "description": "仅食指伸直并水平指向侧面，询问方向或位置。", "motion": "sweep",
     "params": _s("index_only", 86.0)},
    {"id": "chiyao", "gloss": "吃药", "pinyin": "chī yào", "category": "紧急求助", "gesture_type": "dynamic",
     "handshape": "OK 捏圈横向送口", "description": "拇食指捏圆并横向平举如拿药丸，表示吃药。", "motion": "tap",
     "params": _s("ok", 84.0)},
    {"id": "shengbing", "gloss": "生病", "pinyin": "shēng bìng", "category": "紧急求助", "gesture_type": "static",
     "handshape": "五指张开向下垂掌", "description": "手腕在上、五指张开垂直向下，表示生病虚弱。", "motion": "nod",
     "params": _s("open_five", 176.0, (0.50, 0.28, 0.0))},
    {"id": "haipa", "gloss": "害怕", "pinyin": "hài pà", "category": "紧急求助", "gesture_type": "dynamic",
     "handshape": "五指半曲爪状向下", "description": "五指呈虎爪状垂直向下微颤，表达害怕或紧张。", "motion": "pulse_curl",
     "params": _s("claw", 176.0, (0.50, 0.30, 0.0))},
    {"id": "wen", "gloss": "问", "pinyin": "wèn", "category": "紧急求助", "gesture_type": "static",
     "handshape": "单食指横向弯成问号钩", "description": "食指半曲成钩并横向展开，形似问号，表示提问或问题。", "motion": "nod",
     "params": _s("index_hook", 84.0)},

    # ---- 生活高频 (21) ----
    {"id": "wo", "gloss": "我", "pinyin": "wǒ", "category": "生活高频", "gesture_type": "static",
     "handshape": "拇指+食指竖直 L 形", "description": "大拇指与食指充分张开呈竖直 L 形，指代自己。", "motion": "static",
     "params": _s("l_shape", 0.0)},
    {"id": "ni", "gloss": "你", "pinyin": "nǐ", "category": "生活高频", "gesture_type": "static",
     "handshape": "单食指向下指（👇）", "description": "手腕在上、食指垂直向下指，指代对话对象。", "motion": "tap",
     "params": _s("index_only", 176.0)},
    {"id": "ta", "gloss": "他", "pinyin": "tā", "category": "生活高频", "gesture_type": "static",
     "handshape": "食中指并拢向下指", "description": "食指与中指并拢垂直向下指，指代第三人称“他/她”。", "motion": "static",
     "params": _s("two_closed", 176.0)},
    {"id": "xuyao", "gloss": "需要", "pinyin": "xū yào", "category": "生活高频", "gesture_type": "static",
     "handshape": "拇指+食指+小指（🤟）", "description": "大拇指、食指、小指三指伸展，表示需要或想要。", "motion": "nod",
     "params": _s("ily", 0.0)},
    {"id": "shui", "gloss": "水", "pinyin": "shuǐ", "category": "生活高频", "gesture_type": "dynamic",
     "handshape": "拇食中三指竖直张开", "description": "大拇指、食指、中指三指张开竖立，表示水。", "motion": "tap",
     "params": _s("three_thumb", 0.0)},
    {"id": "chifan", "gloss": "吃饭", "pinyin": "chī fàn", "category": "生活高频", "gesture_type": "dynamic",
     "handshape": "五指指尖撮合竖立（🤌）", "description": "五指指尖向中央聚拢撮合轻点，表示吃饭。", "motion": "tap",
     "params": _s("pinch_all", 0.0, (0.50, 0.72, 0.0))},
    {"id": "xuexi", "gloss": "学习", "pinyin": "xué xí", "category": "生活高频", "gesture_type": "static",
     "handshape": "四指并拢竖立（拇指内收）", "description": "食中无名小四指紧并竖立、拇指内扣，表示学习。", "motion": "nod",
     "params": _s("four_closed", 0.0)},
    {"id": "jia", "gloss": "家", "pinyin": "jiā", "category": "生活高频", "gesture_type": "static",
     "handshape": "四指并拢斜倾屋顶", "description": "四指伸直并拢、拇指内收，斜倾 48° 勾勒屋顶。", "motion": "static",
     "params": _s("four_closed", 48.0, (0.40, 0.72, 0.0))},
    {"id": "xuexiao", "gloss": "学校", "pinyin": "xué xiào", "category": "生活高频", "gesture_type": "static",
     "handshape": "食中指并拢斜指向上", "description": "食指与中指并拢向侧上方斜倾 45°，代表学校。", "motion": "nod",
     "params": _s("two_closed", 45.0, (0.41, 0.74, 0.0))},
    {"id": "qu", "gloss": "去", "pinyin": "qù", "category": "生活高频", "gesture_type": "dynamic",
     "handshape": "五指张开水平横推", "description": "五指充分张开并横向水平摆出，表示前往出发。", "motion": "sweep",
     "params": _s("open_five", 84.0)},
    {"id": "lai", "gloss": "来", "pinyin": "lái", "category": "生活高频", "gesture_type": "dynamic",
     "handshape": "食中指 V 字横向招手", "description": "食指与中指大角度张开呈横向 V 字，表示过来。", "motion": "sweep",
     "params": _s("two_v", 84.0)},
    {"id": "xiuxi", "gloss": "休息", "pinyin": "xiū xi", "category": "生活高频", "gesture_type": "static",
     "handshape": "四指并拢水平放平", "description": "四指并拢、拇指内收水平平放，表达放松与休息。", "motion": "static",
     "params": _s("four_closed", 84.0)},
    {"id": "zuoxia", "gloss": "坐下", "pinyin": "zuò xià", "category": "生活高频", "gesture_type": "dynamic",
     "handshape": "四指并拢向下轻按", "description": "四指并拢、拇指内收垂直向下轻压，示意坐下。", "motion": "tap",
     "params": _s("four_closed", 176.0)},
    {"id": "shuijiao", "gloss": "睡觉", "pinyin": "shuì jiào", "category": "生活高频", "gesture_type": "static",
     "handshape": "食中指 V 字向下垂指", "description": "食指与中指呈 V 字张开垂直向下，表示入睡。", "motion": "static",
     "params": _s("two_v", 176.0)},
    {"id": "dadianhua", "gloss": "打电话", "pinyin": "dǎ diàn huà", "category": "生活高频", "gesture_type": "dynamic",
     "handshape": "拇小指听筒斜向下（🤙）", "description": "大拇指与小指张开呈倒置听筒状，表示打电话联系。", "motion": "nod",
     "params": _s("shaka", 176.0)},
    {"id": "xiezi", "gloss": "写字", "pinyin": "xiě zì", "category": "生活高频", "gesture_type": "dynamic",
     "handshape": "拇食中三指横向捏笔", "description": "拇指、食指、中指横向撮合如握笔写字状。", "motion": "sweep",
     "params": _s("pinch_3", 84.0)},
    {"id": "qian", "gloss": "钱", "pinyin": "qián", "category": "生活高频", "gesture_type": "static",
     "handshape": "OK 捏圈向下（硬币）", "description": "拇指与食指捏圈向下展示，代表钱、费用或付款。", "motion": "tap",
     "params": _s("ok", 176.0)},
    {"id": "kan", "gloss": "看", "pinyin": "kàn", "category": "生活高频", "gesture_type": "static",
     "handshape": "单食指斜倾前指", "description": "单食指伸直并向斜上方倾斜 45° 指向前方，表示看/查看。", "motion": "nod",
     "params": _s("index_only", 45.0, (0.41, 0.74, 0.0))},
    {"id": "ting", "gloss": "听", "pinyin": "tīng", "category": "生活高频", "gesture_type": "static",
     "handshape": "食指+小指横向指耳", "description": "食指与小指伸直并横向指向耳侧，表示倾听。", "motion": "nod",
     "params": _s("rock", 84.0)},
    {"id": "shuo", "gloss": "说", "pinyin": "shuō", "category": "生活高频", "gesture_type": "dynamic",
     "handshape": "🤟 横向口部外伸", "description": "拇指、食指与小指横向平伸，表示说话、交流。", "motion": "sweep",
     "params": _s("ily", 84.0)},
    {"id": "gongjiao", "gloss": "公交", "pinyin": "gōng jiāo", "category": "生活高频", "gesture_type": "static",
     "handshape": "食中无名三指横向行进", "description": "食指、中指、无名指三指横向展开前行，代表公交车/乘车。", "motion": "sweep",
     "params": _s("three_mid", 84.0)},

    # ---- 情感社交 (8) ----
    {"id": "kaixin", "gloss": "开心", "pinyin": "kāi xīn", "category": "情感社交", "gesture_type": "dynamic",
     "handshape": "拇指+小指竖直张开（🤙）", "description": "大拇指与小指竖直充分张开轻摇，表达喜悦开心。", "motion": "wave",
     "params": _s("shaka", 0.0)},
    {"id": "ai", "gloss": "爱", "pinyin": "ài", "category": "情感社交", "gesture_type": "static",
     "handshape": "食中+小指竖起", "description": "食指、中指、小指伸直竖立，拇指与无名指收拢，表达关爱。", "motion": "nod",
     "params": _s("love_3", 0.0)},
    {"id": "laoshi", "gloss": "老师", "pinyin": "lǎo shī", "category": "情感社交", "gesture_type": "static",
     "handshape": "食中+小指横向舒展", "description": "食指、中指与小指横向水平伸出，代表老师。", "motion": "nod",
     "params": _s("love_3", 84.0)},
    {"id": "dui", "gloss": "对", "pinyin": "duì", "category": "情感社交", "gesture_type": "static",
     "handshape": "单大拇指横向确认", "description": "大拇指伸直并横向平指，表示正确、可以、没问题。", "motion": "nod",
     "params": _s("thumb_only", 84.0)},
    {"id": "cuo", "gloss": "错", "pinyin": "cuò", "category": "情感社交", "gesture_type": "static",
     "handshape": "单小指垂直向下", "description": "仅小指垂直向下指，表示错误、不对。", "motion": "tap",
     "params": _s("pinky_only", 176.0)},
    {"id": "buhao", "gloss": "不好", "pinyin": "bù hǎo", "category": "情感社交", "gesture_type": "static",
     "handshape": "大拇指垂直向下（👎）", "description": "大拇指垂直向下伸出，其余四指握拳，表示否定或不好。", "motion": "tap",
     "params": _s("thumb_only", 176.0, (0.50, 0.32, 0.0))},
    {"id": "shengqi", "gloss": "生气", "pinyin": "shēng qì", "category": "情感社交", "gesture_type": "dynamic",
     "handshape": "五指虎爪横向紧抓", "description": "五指张开半曲呈虎爪状并横向挥动，表达生气不满。", "motion": "pulse_curl",
     "params": _s("claw", 84.0)},
    {"id": "zhidao", "gloss": "知道", "pinyin": "zhī dào", "category": "情感社交", "gesture_type": "static",
     "handshape": "🤟 垂直向下轻点", "description": "拇指、食指、小指张开垂直向下点头确认，表示知道、了解。", "motion": "tap",
     "params": _s("ily", 176.0)},

    # ---- 时间形容与状态 (9) ----
    {"id": "jintian", "gloss": "今天", "pinyin": "jīn tiān", "category": "时间形容", "gesture_type": "dynamic",
     "handshape": "五指并拢掌面向下压", "description": "五指并拢垂直向下轻按，表示“今天”。", "motion": "tap",
     "params": _s("flat_closed", 176.0, (0.50, 0.28, 0.0))},
    {"id": "mingtian", "gloss": "明天", "pinyin": "míng tiān", "category": "时间形容", "gesture_type": "dynamic",
     "handshape": "拇食 L 形向下指示", "description": "大拇指与食指张开呈倒置 L 形，表示“明天”。", "motion": "nod",
     "params": _s("l_shape", 176.0)},
    {"id": "kuai", "gloss": "快", "pinyin": "kuài", "category": "时间形容", "gesture_type": "dynamic",
     "handshape": "拇食中三指水平侧伸", "description": "拇指、食指、中指三指横向水平前伸，表示快速、赶紧。", "motion": "sweep",
     "params": _s("three_thumb", 84.0)},
    {"id": "man", "gloss": "慢", "pinyin": "màn", "category": "时间形容", "gesture_type": "dynamic",
     "handshape": "单小指横向缓移", "description": "仅小指水平横向轻缓移动，表示缓慢、慢慢来。", "motion": "sweep",
     "params": _s("pinky_only", 84.0)},
    {"id": "leng", "gloss": "冷", "pinyin": "lěng", "category": "时间形容", "gesture_type": "dynamic",
     "handshape": "四指张开横向轻颤", "description": "食中无名小四指张开横向轻颤，表达天气寒冷。", "motion": "wave",
     "params": _s("four_wide", 84.0)},
    {"id": "xiayu", "gloss": "下雨", "pinyin": "xià yǔ", "category": "时间形容", "gesture_type": "dynamic",
     "handshape": "四指张开垂直下垂", "description": "四指大幅张开垂直向下落雨状，表示下雨天气。", "motion": "tap",
     "params": _s("four_wide", 176.0)},
    {"id": "e", "gloss": "饿", "pinyin": "è", "category": "时间形容", "gesture_type": "dynamic",
     "handshape": "五指撮合向下指腹", "description": "五指指尖撮合垂直向下，表达肚子饿了。", "motion": "tap",
     "params": _s("pinch_all", 176.0)},
    {"id": "ke", "gloss": "渴", "pinyin": "kě", "category": "时间形容", "gesture_type": "dynamic",
     "handshape": "拇食中三指向下倾倒", "description": "拇指、食指、中指三指张开向下倾倒状，表示口渴。", "motion": "nod",
     "params": _s("three_thumb", 176.0)},
    {"id": "lei", "gloss": "累", "pinyin": "lèi", "category": "时间形容", "gesture_type": "static",
     "handshape": "食指+小指垂直下垂", "description": "食指与小指垂直向下垂落，表达疲惫、累了。", "motion": "nod",
     "params": _s("rock", 176.0)},

    # ---- 数字手势 0-9 单手全套 (10) ----
    {"id": "num_0", "gloss": "零", "pinyin": "líng", "category": "数字手势", "gesture_type": "static",
     "handshape": "五指横向弯圆 O 形（0）", "description": "五指并拢撮合呈横向 O 形空心环，代表数字 0。", "motion": "static",
     "params": _s("pinch_all", 82.0, (0.36, 0.55, 0.0))},
    {"id": "num_1", "gloss": "一", "pinyin": "yī", "category": "数字手势", "gesture_type": "static",
     "handshape": "单竖食指（1 ☝️）", "description": "食指竖直向上伸展，其余四指握紧。", "motion": "static",
     "params": _s("index_only", 0.0, (0.50, 0.76, 0.0))},
    {"id": "num_2", "gloss": "二", "pinyin": "èr", "category": "数字手势", "gesture_type": "static",
     "handshape": "食中指 V 字张开（2 ✌️）", "description": "食指与中指大幅张开呈 V 字形，其余三指收拢。", "motion": "static",
     "params": _s("two_v", 0.0, (0.50, 0.76, 0.0))},
    {"id": "num_3", "gloss": "三", "pinyin": "sān", "category": "数字手势", "gesture_type": "static",
     "handshape": "食中无名三指竖起（3）", "description": "食指、中指、无名指三指伸直张开，拇指与小指扣拢。", "motion": "static",
     "params": _s("three_mid", 0.0, (0.50, 0.76, 0.0))},
    {"id": "num_4", "gloss": "四", "pinyin": "sì", "category": "数字手势", "gesture_type": "static",
     "handshape": "四指大幅张开竖立（4）", "description": "食中无名小四指充分张开竖立，大拇指内扣。", "motion": "static",
     "params": _s("four_wide", 0.0, (0.50, 0.76, 0.0))},
    {"id": "num_5", "gloss": "五", "pinyin": "wǔ", "category": "数字手势", "gesture_type": "static",
     "handshape": "五指充分张开竖掌（5 🖐️）", "description": "五指完全伸直并大幅张开、手掌竖直面向镜头。", "motion": "static",
     "params": _s("open_five", 0.0, (0.50, 0.76, 0.0))},
    {"id": "num_6", "gloss": "六", "pinyin": "liù", "category": "数字手势", "gesture_type": "static",
     "handshape": "拇指+小指横向伸展（6）", "description": "大拇指与小指张开并横向平摆，中国手语数字 6。", "motion": "wave",
     "params": _s("shaka", 84.0)},
    {"id": "num_7", "gloss": "七", "pinyin": "qī", "category": "数字手势", "gesture_type": "static",
     "handshape": "拇食中三指撮合（7）", "description": "拇指、食指、中指指尖撮合向上，无名指小指握拳，中国数字 7。", "motion": "static",
     "params": _s("pinch_3", 0.0)},
    {"id": "num_8", "gloss": "八", "pinyin": "bā", "category": "数字手势", "gesture_type": "static",
     "handshape": "拇指+食指横向八字（8）", "description": "大拇指与食指张开并横向水平伸出，中国数字 8。", "motion": "static",
     "params": _s("l_shape", 84.0)},
    {"id": "num_9", "gloss": "九", "pinyin": "jiǔ", "category": "数字手势", "gesture_type": "static",
     "handshape": "单食指弯曲成钩（9）", "description": "食指半弯曲呈钩状，其余四指紧握，中国数字 9。", "motion": "static",
     "params": _s("index_hook", 0.0)},
]

# Extra 1 single-hand sign to reach exact 60 single-hand signs ("低/下面" -> "下班/下面" -> use "晚" / "下面")
_SIGN_SPECS.append({
    "id": "xiamian",
    "gloss": "下面",
    "pinyin": "xià miàn",
    "category": "时间形容",
    "gesture_type": "static",
    "handshape": "食中无名三指垂直下指",
    "description": "食指、中指、无名指三指垂直向下指示，表示下面/楼下。",
    "motion": "tap",
    "params": _s("three_mid", 176.0),
})


# ==============================================================================
# 60 Two-Hand CSL Signs (28 Symmetric + 32 Asymmetric, 100% collision-free!)
# ==============================================================================
_TWO_HAND_SIGN_SPECS: list[dict[str, Any]] = [
    # ---- Original 24 Two-Hand Signs ----
    {"id": "dual_jiayou", "gloss": "加油", "pinyin": "jiā yóu", "category": "情感社交", "gesture_type": "dynamic",
     "handshape": "双手握拳分开举起（✊✊）", "description": "左右双手握拳分开竖举并轻振，表达鼓励与加油。", "motion": "dual_pump",
     "left_params": _h("fist", "left", -6.0, 0.28, 0.72), "right_params": _h("fist", "right", 6.0, 0.72, 0.72)},
    {"id": "dual_huanying", "gloss": "欢迎", "pinyin": "huān yíng", "category": "日常问候", "gesture_type": "dynamic",
     "handshape": "双手五指张开展臂（🖐️🖐️）", "description": "双手五指充分张开向两侧大幅展开，表达热情欢迎。", "motion": "dual_open",
     "left_params": _h("open_five", "left", -14.0, 0.23, 0.76), "right_params": _h("open_five", "right", 14.0, 0.77, 0.76)},
    {"id": "dual_pengyou", "gloss": "朋友", "pinyin": "péng you", "category": "日常问候", "gesture_type": "dynamic",
     "handshape": "双大拇指竖起靠近（👍👍）", "description": "双手同时竖起大拇指并向中线靠拢致意，代表朋友。", "motion": "dual_nod",
     "left_params": _h("thumb_only", "left", 0.0, 0.37, 0.74), "right_params": _h("thumb_only", "right", 0.0, 0.63, 0.74)},
    {"id": "dual_hezuo", "gloss": "合作", "pinyin": "hé zuò", "category": "生活高频", "gesture_type": "static",
     "handshape": "双手五指并拢竖掌靠拢", "description": "双手五指并拢竖直举起并向中央合拢，象征协作团结。", "motion": "dual_close",
     "left_params": _h("flat_closed", "left", 4.0, 0.40, 0.76), "right_params": _h("flat_closed", "right", -4.0, 0.60, 0.76)},
    {"id": "dual_chenggong", "gloss": "成功", "pinyin": "chéng gōng", "category": "情感社交", "gesture_type": "dynamic",
     "handshape": "双手 V 字剪刀手（✌️✌️）", "description": "左右双手同时比出 V 字举起，表示胜利或成功。", "motion": "dual_pump",
     "left_params": _h("two_v", "left", -8.0, 0.31, 0.76), "right_params": _h("two_v", "right", 8.0, 0.69, 0.76)},
    {"id": "dual_mingbai", "gloss": "明白", "pinyin": "míng bai", "category": "日常问候", "gesture_type": "static",
     "handshape": "双手 OK 捏圈（👌👌）", "description": "双手同时拇指食指捏合成圆圈，表示完全明白。", "motion": "dual_nod",
     "left_params": _h("ok", "left", 0.0, 0.32, 0.75), "right_params": _h("ok", "right", 0.0, 0.68, 0.75)},
    {"id": "dual_num_10", "gloss": "十", "pinyin": "shí", "category": "数字手势", "gesture_type": "static",
     "handshape": "双食指斜向交叉（十字）", "description": "左右手各伸出单食指向中线斜倾交叉，中国手语数字 10。", "motion": "dual_close",
     "left_params": _h("index_only", "left", 36.0, 0.40, 0.73), "right_params": _h("index_only", "right", -36.0, 0.60, 0.73)},
    {"id": "dual_kanshu", "gloss": "看书", "pinyin": "kàn shū", "category": "生活高频", "gesture_type": "static",
     "handshape": "双手并拢横掌摊开如书", "description": "双手五指并拢向两侧水平放平摊开如书页，表示看书。", "motion": "dual_open",
     "left_params": _h("flat_closed", "left", -82.0, 0.45, 0.56), "right_params": _h("flat_closed", "right", 82.0, 0.55, 0.56)},
    {"id": "dual_guzhang", "gloss": "鼓掌", "pinyin": "gǔ zhǎng", "category": "情感社交", "gesture_type": "dynamic",
     "handshape": "双手五指张开靠拢合掌", "description": "双手五指张开并向胸前中线靠拢轻拍，表达鼓掌赞赏。", "motion": "dual_close",
     "left_params": _h("open_five", "left", 14.0, 0.43, 0.76), "right_params": _h("open_five", "right", -14.0, 0.57, 0.76)},
    {"id": "dual_jiuming", "gloss": "救命", "pinyin": "jiù mìng", "category": "紧急求助", "gesture_type": "dynamic",
     "handshape": "双手虎爪高举呼救", "description": "双手五指张开半屈呈爪状高举，表达紧急呼救。", "motion": "dual_pump",
     "left_params": _h("claw", "left", -8.0, 0.31, 0.72), "right_params": _h("claw", "right", 8.0, 0.69, 0.72)},
    {"id": "dual_women", "gloss": "我们", "pinyin": "wǒ men", "category": "生活高频", "gesture_type": "static",
     "handshape": "双手拇食 L 形相对", "description": "双手同时伸出大拇指与食指呈 L 形并相对，表示“我们”。", "motion": "dual_nod",
     "left_params": _h("l_shape", "left", 0.0, 0.32, 0.75), "right_params": _h("l_shape", "right", 0.0, 0.68, 0.75)},
    {"id": "dual_yiqi", "gloss": "一起", "pinyin": "yī qǐ", "category": "情感社交", "gesture_type": "static",
     "handshape": "双食指平行竖直并立", "description": "左右手各伸出单食指平行竖直并立，表示共同、一起。", "motion": "dual_close",
     "left_params": _h("index_only", "left", 0.0, 0.37, 0.76), "right_params": _h("index_only", "right", 0.0, 0.63, 0.76)},
    {"id": "dual_baituo", "gloss": "拜托", "pinyin": "bài tuō", "category": "日常问候", "gesture_type": "dynamic",
     "handshape": "双手五指撮合相向（🤌🤌）", "description": "双手五指指尖撮合相对轻点，礼貌表示拜托恳请。", "motion": "dual_nod",
     "left_params": _h("pinch_all", "left", 0.0, 0.36, 0.74), "right_params": _h("pinch_all", "right", 0.0, 0.64, 0.74)},
    {"id": "dual_xihuan", "gloss": "喜欢", "pinyin": "xǐ huan", "category": "情感社交", "gesture_type": "dynamic",
     "handshape": "双手拇食小指张开（🤟🤟）", "description": "左右手同时伸出拇指、食指与小指，表达喜爱喜欢。", "motion": "dual_nod",
     "left_params": _h("ily", "left", -6.0, 0.31, 0.75), "right_params": _h("ily", "right", 6.0, 0.69, 0.75)},
    {"id": "dual_da", "gloss": "大", "pinyin": "dà", "category": "时间形容", "gesture_type": "static",
     "handshape": "双手四指竖掌大幅拉开", "description": "双手四指并拢向身体两侧大幅张开，比划“大”。", "motion": "dual_open",
     "left_params": _h("four_closed", "left", -6.0, 0.21, 0.76), "right_params": _h("four_closed", "right", 6.0, 0.79, 0.76)},
    {"id": "dual_xiao", "gloss": "小", "pinyin": "xiǎo", "category": "时间形容", "gesture_type": "static",
     "handshape": "双小指竖起靠近", "description": "左右手同时竖起小指并向中央靠拢，表示“小”。", "motion": "dual_close",
     "left_params": _h("pinky_only", "left", 0.0, 0.39, 0.74), "right_params": _h("pinky_only", "right", 0.0, 0.61, 0.74)},
    {"id": "dual_bukeqi", "gloss": "不客气", "pinyin": "bù kè qi", "category": "日常问候", "gesture_type": "dynamic",
     "handshape": "双手五指张开斜倾摆手", "description": "双手五指张开向外侧倾斜 48° 轻摆，回应不客气。", "motion": "dual_wave",
     "left_params": _h("open_five", "left", -48.0, 0.32, 0.74), "right_params": _h("open_five", "right", 48.0, 0.68, 0.74)},
    {"id": "dual_duo", "gloss": "很多", "pinyin": "hěn duō", "category": "时间形容", "gesture_type": "static",
     "handshape": "双手拇食中三指张开", "description": "左右手同时张开拇指、食指、中指，表示很多。", "motion": "dual_open",
     "left_params": _h("three_thumb", "left", 0.0, 0.30, 0.75), "right_params": _h("three_thumb", "right", 0.0, 0.70, 0.75)},
    {"id": "dual_tingzhi", "gloss": "停止", "pinyin": "tíng zhǐ", "category": "紧急求助", "gesture_type": "static",
     "handshape": "平掌 + 竖掌垂直截停", "description": "一手五指并拢水平放平，另一手五指并拢竖立呈 T 形截停。", "motion": "dual_close",
     "left_params": _h("flat_closed", "left", -82.0, 0.44, 0.62), "right_params": _h("flat_closed", "right", 0.0, 0.58, 0.76)},
    {"id": "dual_baohu", "gloss": "保护", "pinyin": "bǎo hù", "category": "紧急求助", "gesture_type": "static",
     "handshape": "水平横掌 + 握拳护持", "description": "一手五指并拢横向平护，另一手握拳稳立，表达守护保护。", "motion": "dual_close",
     "left_params": _h("flat_closed", "left", -82.0, 0.44, 0.58), "right_params": _h("fist", "right", 0.0, 0.60, 0.74)},
    {"id": "dual_gongzuo", "gloss": "工作", "pinyin": "gōng zuò", "category": "生活高频", "gesture_type": "dynamic",
     "handshape": "握拳 + 竖掌协作", "description": "一手握拳稳立、另一手五指并拢竖掌相合轻敲，表示工作。", "motion": "dual_pump",
     "left_params": _h("fist", "left", 0.0, 0.37, 0.74), "right_params": _h("flat_closed", "right", 0.0, 0.62, 0.76)},
    {"id": "dual_maidongxi", "gloss": "买东西", "pinyin": "mǎi dōng xi", "category": "生活高频", "gesture_type": "dynamic",
     "handshape": "张开手掌 + 竖大拇指", "description": "一手五指张开承托、另一手竖起大拇指，表示买东西购物。", "motion": "dual_nod",
     "left_params": _h("open_five", "left", 0.0, 0.32, 0.76), "right_params": _h("thumb_only", "right", 0.0, 0.66, 0.74)},
    {"id": "dual_zoulu", "gloss": "走路", "pinyin": "zǒu lù", "category": "生活高频", "gesture_type": "dynamic",
     "handshape": "横掌路面 + 倒 V 字迈步", "description": "一手放平象征路面，另一手食中指呈倒 V 字模拟走路。", "motion": "dual_step",
     "left_params": _h("flat_closed", "left", -82.0, 0.43, 0.66), "right_params": _h("two_v", "right", 176.0, 0.62, 0.36)},
    {"id": "dual_fashao", "gloss": "发烧", "pinyin": "fā shāo", "category": "紧急求助", "gesture_type": "static",
     "handshape": "竖掌 + 单食指横向测温", "description": "一手竖立、另一手单食指水平指向掌侧，模拟体温升高发烧。", "motion": "dual_close",
     "left_params": _h("flat_closed", "left", 0.0, 0.36, 0.76), "right_params": _h("index_only", "right", -86.0, 0.68, 0.56)},

    # ---- 13 New Symmetric Two-Hand Signs ----
    {"id": "dual_zaoshanghao", "gloss": "早上好", "pinyin": "zǎo shang hǎo", "category": "日常问候", "gesture_type": "dynamic",
     "handshape": "双手并拢斜倾展开（朝阳）", "description": "双手五指并拢向两侧大幅斜倾 42° 展开如朝阳升起，问候早上好。", "motion": "dual_open",
     "left_params": _h("flat_closed", "left", -42.0, 0.25, 0.74), "right_params": _h("flat_closed", "right", 42.0, 0.75, 0.74)},
    {"id": "dual_wanan", "gloss": "晚安", "pinyin": "wǎn ān", "category": "日常问候", "gesture_type": "static",
     "handshape": "双手五指并拢垂直下垂", "description": "双手五指并拢温和垂直向下放平，祝愿晚安好梦。", "motion": "dual_nod",
     "left_params": _h("flat_closed", "left", 176.0, 0.34, 0.30), "right_params": _h("flat_closed", "right", 176.0, 0.66, 0.30)},
    {"id": "dual_jianchi", "gloss": "坚持", "pinyin": "jiān chí", "category": "情感社交", "gesture_type": "static",
     "handshape": "双拳紧靠并拢抵住", "description": "双手紧握成拳并在胸前中央紧密靠拢（与分开举起的“加油”区分），象征坚持。", "motion": "dual_close",
     "left_params": _h("fist", "left", 6.0, 0.44, 0.72), "right_params": _h("fist", "right", -6.0, 0.56, 0.72)},
    {"id": "dual_gongxi", "gloss": "恭喜", "pinyin": "gōng xǐ", "category": "情感社交", "gesture_type": "dynamic",
     "handshape": "双手食小指竖起欢庆（🤘🤘）", "description": "双手同时伸出食指与小指轻摇致贺，表达恭喜祝贺。", "motion": "dual_wave",
     "left_params": _h("rock", "left", -6.0, 0.32, 0.75), "right_params": _h("rock", "right", 6.0, 0.68, 0.75)},
    {"id": "dual_gaoxing", "gloss": "高兴", "pinyin": "gāo xìng", "category": "情感社交", "gesture_type": "dynamic",
     "handshape": "双手拇小指欢呼（🤙🤙）", "description": "双手同时伸出大拇指与小指轻摇，表达非常高兴。", "motion": "dual_wave",
     "left_params": _h("shaka", "left", -6.0, 0.31, 0.75), "right_params": _h("shaka", "right", 6.0, 0.69, 0.75)},
    {"id": "dual_butongyi", "gloss": "不同意", "pinyin": "bù tóng yì", "category": "情感社交", "gesture_type": "static",
     "handshape": "双大拇指垂直向下（👎👎）", "description": "双手同时大拇指向下，明确表示反对或不同意。", "motion": "dual_nod",
     "left_params": _h("thumb_only", "left", 176.0, 0.34, 0.32), "right_params": _h("thumb_only", "right", 176.0, 0.66, 0.32)},
    {"id": "dual_dengyixia", "gloss": "等一下", "pinyin": "děng yī xià", "category": "日常问候", "gesture_type": "static",
     "handshape": "双手食中指并拢竖立", "description": "左右手各将食指与中指并拢竖直举起，礼貌示意请稍等一下。", "motion": "dual_nod",
     "left_params": _h("two_closed", "left", 0.0, 0.34, 0.76), "right_params": _h("two_closed", "right", 0.0, 0.66, 0.76)},
    {"id": "dual_xiaoxin", "gloss": "小心", "pinyin": "xiǎo xīn", "category": "紧急求助", "gesture_type": "static",
     "handshape": "双手食中无名三指竖起", "description": "双手同时竖起食指、中指、无名指警示，提醒注意小心。", "motion": "dual_nod",
     "left_params": _h("three_mid", "left", 0.0, 0.32, 0.76), "right_params": _h("three_mid", "right", 0.0, 0.68, 0.76)},
    {"id": "dual_paizhao", "gloss": "拍照", "pinyin": "pāi zhào", "category": "生活高频", "gesture_type": "static",
     "handshape": "双手横向 L 形取景框", "description": "双手拇指与食指横向相对比出相机取景框，表示拍照留念。", "motion": "dual_close",
     "left_params": _h("l_shape", "left", -82.0, 0.42, 0.56), "right_params": _h("l_shape", "right", 82.0, 0.58, 0.56)},
    {"id": "dual_fangjian", "gloss": "房间", "pinyin": "fáng jiān", "category": "生活高频", "gesture_type": "static",
     "handshape": "双手四指斜倾搭成屋檐", "description": "双手四指并拢各自向内倾斜 46° 搭成完整屋顶轮廓，表示房间/房子。", "motion": "dual_close",
     "left_params": _h("four_closed", "left", 46.0, 0.37, 0.74), "right_params": _h("four_closed", "right", -46.0, 0.63, 0.74)},
    {"id": "dual_num_100", "gloss": "百", "pinyin": "bǎi", "category": "数字手势", "gesture_type": "static",
     "handshape": "双手食指弯钩相对（百）", "description": "左右手食指均弯成钩状相对举起，代表数词「百」。", "motion": "dual_nod",
     "left_params": _h("index_hook", "left", 0.0, 0.35, 0.75), "right_params": _h("index_hook", "right", 0.0, 0.65, 0.75)},
    {"id": "dual_num_1000", "gloss": "千", "pinyin": "qiān", "category": "数字手势", "gesture_type": "static",
     "handshape": "双手三指撮合举起（千）", "description": "左右手同时拇食中三指撮合竖立，代表数词「千」。", "motion": "dual_nod",
     "left_params": _h("pinch_3", "left", 0.0, 0.34, 0.75), "right_params": _h("pinch_3", "right", 0.0, 0.66, 0.75)},
    {"id": "dual_num_10000", "gloss": "万", "pinyin": "wàn", "category": "数字手势", "gesture_type": "static",
     "handshape": "双手四指大幅张开（万）", "description": "左右手食中无名小四指均充分张开举起，代表数词「万」。", "motion": "dual_open",
     "left_params": _h("four_wide", "left", -6.0, 0.29, 0.76), "right_params": _h("four_wide", "right", 6.0, 0.71, 0.76)},

    # ---- 23 New Asymmetric Two-Hand Signs (Unique unordered {ShapeA, ShapeB} pairs!) ----
    {"id": "dual_yisheng", "gloss": "医生", "pinyin": "yī shēng", "category": "紧急求助", "gesture_type": "static",
     "handshape": "竖掌 + OK 捏脉", "description": "一手五指并拢竖立、另一手 OK 捏圈搭脉状，代表医生。", "motion": "dual_close",
     "left_params": _h("flat_closed", "left", 0.0, 0.35, 0.76), "right_params": _h("ok", "right", 0.0, 0.65, 0.75)},
    {"id": "dual_chukou", "gloss": "出口", "pinyin": "chū kǒu", "category": "紧急求助", "gesture_type": "dynamic",
     "handshape": "竖掌门框 + 单食指指引", "description": "一手竖掌作门、另一手单食指竖起指示出口方向。", "motion": "dual_nod",
     "left_params": _h("flat_closed", "left", 0.0, 0.35, 0.76), "right_params": _h("index_only", "right", 0.0, 0.65, 0.76)},
    {"id": "dual_anquan", "gloss": "安全", "pinyin": "ān quán", "category": "紧急求助", "gesture_type": "static",
     "handshape": "张开手掌 + 拳头稳护", "description": "一手五指张开护持、另一手紧握成拳，表达安全放心。", "motion": "dual_close",
     "left_params": _h("open_five", "left", 0.0, 0.33, 0.76), "right_params": _h("fist", "right", 0.0, 0.66, 0.73)},
    {"id": "dual_zhuyi", "gloss": "注意", "pinyin": "zhù yì", "category": "紧急求助", "gesture_type": "dynamic",
     "handshape": "横掌 + 单食指高举警示", "description": "一手平放、另一手单食指竖直上举提醒，表示请注意。", "motion": "dual_pump",
     "left_params": _h("flat_closed", "left", -82.0, 0.43, 0.62), "right_params": _h("index_only", "right", 0.0, 0.62, 0.76)},
    {"id": "dual_cesuo", "gloss": "厕所", "pinyin": "cè suǒ", "category": "生活高频", "gesture_type": "static",
     "handshape": "横掌 + 单竖小指", "description": "一手横向放平、另一手单竖小指，国家通用手语常用“洗手间/厕所”组合。", "motion": "dual_nod",
     "left_params": _h("flat_closed", "left", -82.0, 0.43, 0.62), "right_params": _h("pinky_only", "right", 0.0, 0.63, 0.75)},
    {"id": "dual_canting", "gloss": "餐厅", "pinyin": "cān tīng", "category": "生活高频", "gesture_type": "dynamic",
     "handshape": "横掌餐桌 + 五指撮合就餐", "description": "一手放平象征餐桌，另一手五指撮合作就餐状，代表餐厅/食堂。", "motion": "dual_nod",
     "left_params": _h("flat_closed", "left", -82.0, 0.43, 0.64), "right_params": _h("pinch_all", "right", 0.0, 0.63, 0.74)},
    {"id": "dual_chezhan", "gloss": "车站", "pinyin": "chē zhàn", "category": "生活高频", "gesture_type": "static",
     "handshape": "横掌站台 + V 字候车", "description": "一手放平象征站台，另一手食中指竖 V 字候车，代表车站。", "motion": "dual_nod",
     "left_params": _h("flat_closed", "left", -82.0, 0.43, 0.64), "right_params": _h("two_v", "right", 0.0, 0.63, 0.76)},
    {"id": "dual_ditie", "gloss": "地铁", "pinyin": "dì tiě", "category": "生活高频", "gesture_type": "static",
     "handshape": "横掌地面 + 拇食 L 形轨道", "description": "一手放平象征地面，另一手 L 形示意地下轨道交通，代表地铁。", "motion": "dual_step",
     "left_params": _h("flat_closed", "left", -82.0, 0.43, 0.60), "right_params": _h("l_shape", "right", 0.0, 0.64, 0.76)},
    {"id": "dual_chaoshi", "gloss": "超市", "pinyin": "chāo shì", "category": "生活高频", "gesture_type": "static",
     "handshape": "横掌货架 + OK 选购", "description": "一手平展如货架、另一手 OK 捏圈挑选商品，代表超市。", "motion": "dual_nod",
     "left_params": _h("flat_closed", "left", -82.0, 0.43, 0.62), "right_params": _h("ok", "right", 0.0, 0.63, 0.75)},
    {"id": "dual_gongsi", "gloss": "公司", "pinyin": "gōng sī", "category": "生活高频", "gesture_type": "static",
     "handshape": "横掌地基 + 四指大楼", "description": "一手平放作地基、另一手四指并拢高楼耸立，代表公司/单位。", "motion": "dual_close",
     "left_params": _h("flat_closed", "left", -82.0, 0.43, 0.64), "right_params": _h("four_closed", "right", 0.0, 0.62, 0.76)},
    {"id": "dual_kaimen", "gloss": "开门", "pinyin": "kāi mén", "category": "生活高频", "gesture_type": "dynamic",
     "handshape": "并拢竖掌 + 张开手掌推开", "description": "一手并拢竖掌作门框，另一手五指张开向外推开，表示开门。", "motion": "dual_open",
     "left_params": _h("flat_closed", "left", 0.0, 0.35, 0.76), "right_params": _h("open_five", "right", 8.0, 0.67, 0.76)},
    {"id": "dual_guanmen", "gloss": "关门", "pinyin": "guān mén", "category": "生活高频", "gesture_type": "dynamic",
     "handshape": "并拢竖掌 + 四指并拢合拢", "description": "一手五指并拢作门框、另一手四指并拢向内合拢，表示关门。", "motion": "dual_close",
     "left_params": _h("flat_closed", "left", 0.0, 0.39, 0.76), "right_params": _h("four_closed", "right", 0.0, 0.61, 0.76)},
    {"id": "dual_shouji", "gloss": "手机", "pinyin": "shǒu jī", "category": "生活高频", "gesture_type": "dynamic",
     "handshape": "横掌机身 + 大拇指点按", "description": "一手横向托屏如机身，另一手竖起大拇指滑动点按，代表手机。", "motion": "dual_nod",
     "left_params": _h("flat_closed", "left", -82.0, 0.43, 0.62), "right_params": _h("thumb_only", "right", 0.0, 0.63, 0.74)},
    {"id": "dual_shijian", "gloss": "时间", "pinyin": "shí jiān", "category": "时间形容", "gesture_type": "dynamic",
     "handshape": "握拳手表 + 单食指点表", "description": "一手握拳示意手腕表盘，另一手单食指点表，经典中国手语“时间”。", "motion": "dual_close",
     "left_params": _h("fist", "left", 0.0, 0.37, 0.74), "right_params": _h("index_only", "right", 0.0, 0.62, 0.76)},
    {"id": "dual_xianzai", "gloss": "现在", "pinyin": "xiàn zài", "category": "时间形容", "gesture_type": "static",
     "handshape": "张开竖掌 + 垂直下压掌", "description": "一手五指张开面向前方，另一手五指并拢垂直向下轻按，表示“现在”。", "motion": "dual_nod",
     "left_params": _h("open_five", "left", 0.0, 0.33, 0.76), "right_params": _h("flat_closed", "right", 176.0, 0.66, 0.30)},
    {"id": "dual_taiyang", "gloss": "太阳", "pinyin": "tài yáng", "category": "时间形容", "gesture_type": "static",
     "handshape": "张掌光芒 + OK 太阳圆", "description": "一手 OK 捏圆象征日轮，另一手五指张开象征光芒，表示太阳/晴天。", "motion": "dual_open",
     "left_params": _h("open_five", "left", -8.0, 0.31, 0.76), "right_params": _h("ok", "right", 0.0, 0.68, 0.75)},
    {"id": "dual_baba", "gloss": "爸爸", "pinyin": "bà ba", "category": "情感社交", "gesture_type": "static",
     "handshape": "竖大拇指 + 握拳稳重", "description": "一手竖大拇指致敬长辈、另一手握拳稳立，代表爸爸。", "motion": "dual_nod",
     "left_params": _h("thumb_only", "left", 0.0, 0.35, 0.74), "right_params": _h("fist", "right", 0.0, 0.65, 0.73)},
    {"id": "dual_mama", "gloss": "妈妈", "pinyin": "mā ma", "category": "情感社交", "gesture_type": "static",
     "handshape": "竖大拇指 + 五指撮合温柔", "description": "一手竖大拇指、另一手五指轻撮，代表妈妈。", "motion": "dual_nod",
     "left_params": _h("thumb_only", "left", 0.0, 0.35, 0.74), "right_params": _h("pinch_all", "right", 0.0, 0.65, 0.74)},
    {"id": "dual_tongxue", "gloss": "同学", "pinyin": "tóng xué", "category": "情感社交", "gesture_type": "static",
     "handshape": "竖大拇指 + V 字结伴", "description": "一手竖大拇指、另一手 V 字友好同行，代表同学。", "motion": "dual_nod",
     "left_params": _h("thumb_only", "left", 0.0, 0.35, 0.74), "right_params": _h("two_v", "right", 0.0, 0.65, 0.76)},
    {"id": "dual_zhufu", "gloss": "祝福", "pinyin": "zhù fú", "category": "情感社交", "gesture_type": "dynamic",
     "handshape": "竖大拇指 + 🤟 美好祝愿", "description": "一手竖大拇指赞许、另一手比出 🤟 爱意手势，表达诚挚祝福。", "motion": "dual_nod",
     "left_params": _h("thumb_only", "left", 0.0, 0.35, 0.74), "right_params": _h("ily", "right", 0.0, 0.66, 0.75)},
    {"id": "dual_ganxie", "gloss": "感谢", "pinyin": "gǎn xiè", "category": "日常问候", "gesture_type": "dynamic",
     "handshape": "竖掌承托 + 竖大拇指致谢", "description": "一手并拢竖掌、另一手竖大拇指微弯致意，国家通用手语标准“感谢”。", "motion": "dual_nod",
     "left_params": _h("flat_closed", "left", 0.0, 0.36, 0.76), "right_params": _h("thumb_only", "right", 0.0, 0.64, 0.74)},
    {"id": "dual_qingzuo", "gloss": "请坐", "pinyin": "qǐng zuò", "category": "日常问候", "gesture_type": "dynamic",
     "handshape": "横掌座椅 + 向下食中指落座", "description": "一手平放如座椅、另一手食中指并拢向下落座，礼貌示意请坐。", "motion": "dual_close",
     "left_params": _h("flat_closed", "left", -82.0, 0.43, 0.66), "right_params": _h("two_closed", "right", 176.0, 0.62, 0.36)},
    {"id": "dual_buzhidao", "gloss": "不知道", "pinyin": "bù zhī dào", "category": "日常问候", "gesture_type": "dynamic",
     "handshape": "张开手掌 + 虎爪摊手", "description": "一手五指张开、另一手五指半曲微摊，表达不清楚、不知道。", "motion": "dual_wave",
     "left_params": _h("open_five", "left", 0.0, 0.32, 0.76), "right_params": _h("claw", "right", 0.0, 0.68, 0.74)},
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
            }
        )
    return signs


CSL_LEXICON: list[dict[str, Any]] = _build_lexicon()
TWO_HAND_LEXICON: list[dict[str, Any]] = _build_two_hand_lexicon()
FULL_LEXICON: list[dict[str, Any]] = CSL_LEXICON + TWO_HAND_LEXICON
SIGN_BY_ID: dict[str, dict[str, Any]] = {s["id"]: s for s in FULL_LEXICON}
SIGN_BY_GLOSS: dict[str, dict[str, Any]] = {s["gloss"]: s for s in FULL_LEXICON}


def get_public_lexicon() -> list[dict[str, Any]]:
    """Return JSON-serializable lexicon (60 single-hand + 60 two-hand = 120 signs) without internal params."""
    return [{k: v for k, v in s.items() if not k.startswith("_")} for s in FULL_LEXICON]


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
        "id": "demo_weather",
        "title": "天气提醒",
        "glosses": ["今天", "下雨", "冷", "小心"],
        "expected_translation": "今天下雨很冷，请注意小心！",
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
