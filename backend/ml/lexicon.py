"""
国家通用手语丰富词表（60 词：36 单手词 + 24 双手词）与面向真实摄像头的三维骨架原型生成器。

设计原则：
1. 覆盖 5 大高频场景：日常问候、紧急求助、生活高频、情感社交、数字手势（0~10 全套）。
2. 全部 36 个单手词与 24 个双手词（含对称双手与非对称双手）均经过几何可分性设计：
   每个词条在单目 RGB 摄像头下具备清晰可辨的手指伸展/弯钩拓扑、指尖捏合关系、
   2D 朝向差异或双手相对位置/非对称组合特征。
3. 兼容 MediaPipe Hands 21 关键点拓扑（单手 21 点 / 双手 42 点）。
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
        (0.39, 0.25, 0.20),  # Index
        (0.44, 0.28, 0.22),  # Middle
        (0.40, 0.26, 0.20),  # Ring
        (0.32, 0.21, 0.17),  # Pinky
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

    # --- Four fingers (Index=5..8, Middle=9..12, Ring=13..16, Pinky=17..20) ---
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


# ==============================================================================
# 36 Single-Hand CSL Signs (Original 24 preserved + 12 new rich everyday & digit signs)
# ==============================================================================
_SIGN_SPECS: list[dict[str, Any]] = [
    # ==================== 日常问候 (6) ====================
    {
        "id": "nihao",
        "gloss": "你好",
        "pinyin": "nǐ hǎo",
        "category": "日常问候",
        "gesture_type": "dynamic",
        "handshape": "五指并拢竖掌",
        "description": "五指伸直紧并、手掌竖直向上打招呼（与“五”张开五指区分）。",
        "motion": "tap",
        "params": {
            "curls": (0.06, 0.04, 0.04, 0.04, 0.05),
            "spread": 0.14,
            "thumb_abduction": 0.12,
            "thumb_oppose": 0.08,
            "roll": 0.0,
            "wrist_pos": (0.50, 0.76, 0.0),
        },
    },
    {
        "id": "xiexie",
        "gloss": "谢谢",
        "pinyin": "xiè xie",
        "category": "日常问候",
        "gesture_type": "static",
        "handshape": "食指+小指竖起（🤘）",
        "description": "食指与小指竖直伸展，拇指、中指、无名指收拢握紧，清晰致谢手势。",
        "motion": "nod",
        "params": {
            "curls": (0.85, 0.04, 0.96, 0.96, 0.04),
            "spread": 1.15,
            "thumb_abduction": 0.20,
            "thumb_oppose": 0.75,
            "roll": 0.0,
            "wrist_pos": (0.50, 0.75, 0.0),
        },
    },
    {
        "id": "zaijian",
        "gloss": "再见",
        "pinyin": "zài jiàn",
        "category": "日常问候",
        "gesture_type": "dynamic",
        "handshape": "五指张开斜倾挥手",
        "description": "五指自然张开并向侧方倾斜约 45° 轻摇挥手告别。",
        "motion": "wave",
        "params": {
            "curls": (0.08, 0.08, 0.08, 0.08, 0.10),
            "spread": 1.35,
            "thumb_abduction": 0.90,
            "thumb_oppose": 0.02,
            "roll": 44.0,
            "wrist_pos": (0.42, 0.74, 0.0),
        },
    },
    {
        "id": "duibuqi",
        "gloss": "对不起",
        "pinyin": "duì bù qǐ",
        "category": "日常问候",
        "gesture_type": "static",
        "handshape": "单竖小指致歉",
        "description": "仅小指竖直向上伸展，其余四指握紧成拳，表示歉意。",
        "motion": "tap",
        "params": {
            "curls": (0.86, 0.96, 0.97, 0.96, 0.04),
            "spread": 0.55,
            "thumb_abduction": 0.20,
            "thumb_oppose": 0.75,
            "roll": 0.0,
            "wrist_pos": (0.50, 0.74, 0.0),
        },
    },
    {
        "id": "meiguanxi",
        "gloss": "没关系",
        "pinyin": "méi guān xi",
        "category": "日常问候",
        "gesture_type": "dynamic",
        "handshape": "五指并拢水平横掌",
        "description": "五指伸直并拢、手掌横向水平平摆（与竖掌“你好”呈 90°）。",
        "motion": "sweep",
        "params": {
            "curls": (0.08, 0.05, 0.05, 0.05, 0.06),
            "spread": 0.16,
            "thumb_abduction": 0.16,
            "thumb_oppose": 0.08,
            "roll": 84.0,
            "wrist_pos": (0.34, 0.54, 0.0),
        },
    },
    {
        "id": "qingwen",
        "gloss": "请问",
        "pinyin": "qǐng wèn",
        "category": "日常问候",
        "gesture_type": "static",
        "handshape": "OK 捏圈礼貌手势（👌）",
        "description": "拇指与食指指尖捏合成圆圈，中指、无名指、小指自然伸直竖立。",
        "motion": "nod",
        "params": {
            "curls": (0.35, 0.42, 0.05, 0.05, 0.06),
            "spread": 1.15,
            "thumb_abduction": 0.55,
            "thumb_oppose": 0.65,
            "ok_pinch": 1.0,
            "roll": 0.0,
            "wrist_pos": (0.50, 0.75, 0.0),
        },
    },
    # ==================== 紧急求助 (8) ====================
    {
        "id": "bangzhu",
        "gloss": "帮助",
        "pinyin": "bāng zhù",
        "category": "紧急求助",
        "gesture_type": "dynamic",
        "handshape": "竖大拇指点赞求助（👍）",
        "description": "大拇指充分伸直竖起，其余四指握拳，清晰示意请求帮助。",
        "motion": "tap",
        "params": {
            "curls": (0.03, 0.96, 0.97, 0.97, 0.97),
            "spread": 0.30,
            "thumb_abduction": 1.0,
            "thumb_oppose": 0.0,
            "roll": 0.0,
            "wrist_pos": (0.50, 0.74, 0.0),
        },
    },
    {
        "id": "yiyuan",
        "gloss": "医院",
        "pinyin": "yī yuàn",
        "category": "紧急求助",
        "gesture_type": "static",
        "handshape": "食中指并拢竖直",
        "description": "食指与中指紧并竖直向上（无张角，与 V 字“二”明确区分），其余三指握拢。",
        "motion": "static",
        "params": {
            "curls": (0.86, 0.04, 0.04, 0.96, 0.96),
            "spread": 0.05,
            "thumb_abduction": 0.20,
            "thumb_oppose": 0.78,
            "roll": 0.0,
            "wrist_pos": (0.50, 0.75, 0.0),
        },
    },
    {
        "id": "jingcha",
        "gloss": "警察",
        "pinyin": "jǐng chá",
        "category": "紧急求助",
        "gesture_type": "static",
        "handshape": "食中指并拢横向敬礼",
        "description": "食指与中指并拢伸直并横向水平举起呈敬礼状，代表警察。",
        "motion": "static",
        "params": {
            "curls": (0.84, 0.04, 0.04, 0.96, 0.96),
            "spread": 0.06,
            "thumb_abduction": 0.20,
            "thumb_oppose": 0.75,
            "roll": 84.0,
            "wrist_pos": (0.34, 0.56, 0.0),
        },
    },
    {
        "id": "weixian",
        "gloss": "危险",
        "pinyin": "wēi xiǎn",
        "category": "紧急求助",
        "gesture_type": "dynamic",
        "handshape": "五指张开半曲爪状",
        "description": "五指大幅张开并向内半屈呈虎爪状警示危险。",
        "motion": "pulse_curl",
        "params": {
            "curls": (0.42, 0.54, 0.54, 0.56, 0.56),
            "spread": 1.65,
            "thumb_abduction": 0.95,
            "thumb_oppose": 0.18,
            "roll": 0.0,
            "wrist_pos": (0.50, 0.74, 0.0),
        },
    },
    {
        "id": "tengtong",
        "gloss": "疼痛",
        "pinyin": "téng tòng",
        "category": "紧急求助",
        "gesture_type": "dynamic",
        "handshape": "五指紧握拳头（✊）",
        "description": "五指完全紧握成实心拳头，表达身体疼痛或不适。",
        "motion": "tap",
        "params": {
            "curls": (0.94, 0.98, 0.98, 0.98, 0.98),
            "spread": 0.20,
            "thumb_abduction": 0.15,
            "thumb_oppose": 0.88,
            "roll": 0.0,
            "wrist_pos": (0.50, 0.70, 0.0),
        },
    },
    {
        "id": "zainali",
        "gloss": "在哪里",
        "pinyin": "zài nǎ lǐ",
        "category": "紧急求助",
        "gesture_type": "dynamic",
        "handshape": "单食指水平侧指（👉）",
        "description": "仅食指伸直并水平指向左或右侧，询问方向或位置。",
        "motion": "sweep",
        "params": {
            "curls": (0.85, 0.04, 0.96, 0.96, 0.96),
            "spread": 0.30,
            "thumb_abduction": 0.22,
            "thumb_oppose": 0.75,
            "roll": 86.0,
            "wrist_pos": (0.34, 0.56, 0.0),
        },
    },
    {
        "id": "chiyao",
        "gloss": "吃药",
        "pinyin": "chī yào",
        "category": "紧急求助",
        "gesture_type": "dynamic",
        "handshape": "OK 捏药横向送口",
        "description": "拇指与食指捏圈呈拿药丸状、手掌横向水平倾斜，其余三指舒展。",
        "motion": "tap",
        "params": {
            "curls": (0.35, 0.42, 0.05, 0.05, 0.06),
            "spread": 1.15,
            "thumb_abduction": 0.55,
            "thumb_oppose": 0.65,
            "ok_pinch": 1.0,
            "roll": 84.0,
            "wrist_pos": (0.34, 0.55, 0.0),
        },
    },
    {
        "id": "shengbing",
        "gloss": "生病",
        "pinyin": "shēng bìng",
        "category": "紧急求助",
        "gesture_type": "static",
        "handshape": "五指张开向下垂掌",
        "description": "手腕在上、五指自然张开垂直向下，表达身体虚弱或生病。",
        "motion": "nod",
        "params": {
            "curls": (0.06, 0.06, 0.06, 0.06, 0.06),
            "spread": 1.75,
            "thumb_abduction": 0.95,
            "thumb_oppose": 0.0,
            "roll": 176.0,
            "wrist_pos": (0.50, 0.28, 0.0),
        },
    },
    # ==================== 生活高频 (14) ====================
    {
        "id": "wo",
        "gloss": "我",
        "pinyin": "wǒ",
        "category": "生活高频",
        "gesture_type": "static",
        "handshape": "拇指+食指竖直 L 形",
        "description": "大拇指与食指充分张开呈竖直直角 L 形，其余三指握紧。",
        "motion": "static",
        "params": {
            "curls": (0.04, 0.04, 0.96, 0.96, 0.96),
            "spread": 1.15,
            "thumb_abduction": 1.0,
            "thumb_oppose": 0.0,
            "roll": 0.0,
            "wrist_pos": (0.50, 0.75, 0.0),
        },
    },
    {
        "id": "ni",
        "gloss": "你",
        "pinyin": "nǐ",
        "category": "生活高频",
        "gesture_type": "static",
        "handshape": "单食指向下指（👇）",
        "description": "手腕在上、食指垂直向下指，清晰指代对话对象。",
        "motion": "tap",
        "params": {
            "curls": (0.85, 0.04, 0.96, 0.96, 0.96),
            "spread": 0.30,
            "thumb_abduction": 0.22,
            "thumb_oppose": 0.75,
            "roll": 176.0,
            "wrist_pos": (0.50, 0.30, 0.0),
        },
    },
    {
        "id": "ta",
        "gloss": "他",
        "pinyin": "tā",
        "category": "生活高频",
        "gesture_type": "static",
        "handshape": "食中指并拢向下指",
        "description": "食指与中指并拢向下指，代表第三人称“他/她”。",
        "motion": "static",
        "params": {
            "curls": (0.86, 0.04, 0.04, 0.96, 0.96),
            "spread": 0.06,
            "thumb_abduction": 0.20,
            "thumb_oppose": 0.78,
            "roll": 176.0,
            "wrist_pos": (0.50, 0.30, 0.0),
        },
    },
    {
        "id": "xuyao",
        "gloss": "需要",
        "pinyin": "xū yào",
        "category": "生活高频",
        "gesture_type": "static",
        "handshape": "拇指+食指+小指（🤟）",
        "description": "大拇指、食指、小指三指伸展张开，中指与无名指收拢，表示需要或想要。",
        "motion": "nod",
        "params": {
            "curls": (0.04, 0.04, 0.96, 0.96, 0.04),
            "spread": 1.25,
            "thumb_abduction": 1.0,
            "thumb_oppose": 0.0,
            "roll": 0.0,
            "wrist_pos": (0.50, 0.75, 0.0),
        },
    },
    {
        "id": "shui",
        "gloss": "水",
        "pinyin": "shuǐ",
        "category": "生活高频",
        "gesture_type": "dynamic",
        "handshape": "拇食中三指竖直张开",
        "description": "大拇指、食指、中指三指充分张开竖立，无名指与小指握拢。",
        "motion": "tap",
        "params": {
            "curls": (0.04, 0.04, 0.04, 0.96, 0.96),
            "spread": 1.40,
            "thumb_abduction": 1.0,
            "thumb_oppose": 0.0,
            "roll": 0.0,
            "wrist_pos": (0.50, 0.75, 0.0),
        },
    },
    {
        "id": "chifan",
        "gloss": "吃饭",
        "pinyin": "chī fàn",
        "category": "生活高频",
        "gesture_type": "dynamic",
        "handshape": "五指指尖撮合（🤌）",
        "description": "五指指尖向中央聚拢撮合，向口部方向轻点，表示吃饭。",
        "motion": "tap",
        "params": {
            "curls": (0.44, 0.42, 0.42, 0.44, 0.46),
            "spread": 0.12,
            "thumb_abduction": 0.22,
            "thumb_oppose": 0.85,
            "pinch_all": 0.95,
            "roll": 0.0,
            "wrist_pos": (0.50, 0.72, 0.0),
        },
    },
    {
        "id": "xuexi",
        "gloss": "学习",
        "pinyin": "xué xí",
        "category": "生活高频",
        "gesture_type": "static",
        "handshape": "四指并拢竖立（拇指内收）",
        "description": "食指、中指、无名指、小指四指紧并竖直，大拇指紧扣掌心（与张开四指的“四”区分）。",
        "motion": "nod",
        "params": {
            "curls": (0.90, 0.04, 0.04, 0.04, 0.05),
            "spread": 0.12,
            "thumb_abduction": 0.12,
            "thumb_oppose": 0.88,
            "roll": 0.0,
            "wrist_pos": (0.50, 0.75, 0.0),
        },
    },
    {
        "id": "jia",
        "gloss": "家",
        "pinyin": "jiā",
        "category": "生活高频",
        "gesture_type": "static",
        "handshape": "四指并拢斜倾屋顶",
        "description": "四指伸直并拢、拇指内收，手掌倾斜约 48° 勾勒屋顶轮廓。",
        "motion": "static",
        "params": {
            "curls": (0.88, 0.05, 0.05, 0.05, 0.06),
            "spread": 0.16,
            "thumb_abduction": 0.14,
            "thumb_oppose": 0.85,
            "roll": 48.0,
            "wrist_pos": (0.40, 0.72, 0.0),
        },
    },
    {
        "id": "qu",
        "gloss": "去",
        "pinyin": "qù",
        "category": "生活高频",
        "gesture_type": "dynamic",
        "handshape": "五指张开水平横推",
        "description": "五指充分张开并横向水平摆出，表示前往、出发。",
        "motion": "sweep",
        "params": {
            "curls": (0.04, 0.04, 0.04, 0.04, 0.04),
            "spread": 1.80,
            "thumb_abduction": 1.0,
            "thumb_oppose": 0.0,
            "roll": 84.0,
            "wrist_pos": (0.34, 0.54, 0.0),
        },
    },
    {
        "id": "lai",
        "gloss": "来",
        "pinyin": "lái",
        "category": "生活高频",
        "gesture_type": "dynamic",
        "handshape": "食中指 V 字横向招手",
        "description": "食指与中指大角度张开呈横向 V 字，表示过来、来到。",
        "motion": "sweep",
        "params": {
            "curls": (0.86, 0.04, 0.04, 0.96, 0.96),
            "spread": 1.95,
            "thumb_abduction": 0.20,
            "thumb_oppose": 0.78,
            "roll": 84.0,
            "wrist_pos": (0.34, 0.56, 0.0),
        },
    },
    {
        "id": "xiuxi",
        "gloss": "休息",
        "pinyin": "xiū xi",
        "category": "生活高频",
        "gesture_type": "static",
        "handshape": "四指并拢水平放平",
        "description": "食中无名小四指并拢、拇指内收，手掌水平平放，表达放松与休息。",
        "motion": "static",
        "params": {
            "curls": (0.90, 0.04, 0.04, 0.04, 0.05),
            "spread": 0.14,
            "thumb_abduction": 0.12,
            "thumb_oppose": 0.88,
            "roll": 84.0,
            "wrist_pos": (0.34, 0.54, 0.0),
        },
    },
    {
        "id": "shuijiao",
        "gloss": "睡觉",
        "pinyin": "shuì jiào",
        "category": "生活高频",
        "gesture_type": "static",
        "handshape": "食中指 V 字向下垂指",
        "description": "食指与中指呈 V 字张开垂直向下，表示休息入睡。",
        "motion": "static",
        "params": {
            "curls": (0.86, 0.04, 0.04, 0.96, 0.96),
            "spread": 1.90,
            "thumb_abduction": 0.20,
            "thumb_oppose": 0.78,
            "roll": 176.0,
            "wrist_pos": (0.50, 0.30, 0.0),
        },
    },
    {
        "id": "jintian",
        "gloss": "今天",
        "pinyin": "jīn tiān",
        "category": "生活高频",
        "gesture_type": "dynamic",
        "handshape": "五指并拢掌面向下压",
        "description": "五指并拢垂直向下轻按，国家通用手语表达“今天/现在”。",
        "motion": "tap",
        "params": {
            "curls": (0.06, 0.04, 0.04, 0.04, 0.05),
            "spread": 0.14,
            "thumb_abduction": 0.14,
            "thumb_oppose": 0.08,
            "roll": 176.0,
            "wrist_pos": (0.50, 0.28, 0.0),
        },
    },
    {
        "id": "mingtian",
        "gloss": "明天",
        "pinyin": "míng tiān",
        "category": "生活高频",
        "gesture_type": "dynamic",
        "handshape": "拇食 L 形向下指示",
        "description": "大拇指与食指张开呈倒置 L 形，表示时间词“明天”。",
        "motion": "nod",
        "params": {
            "curls": (0.04, 0.04, 0.96, 0.96, 0.96),
            "spread": 1.15,
            "thumb_abduction": 1.0,
            "thumb_oppose": 0.0,
            "roll": 176.0,
            "wrist_pos": (0.50, 0.30, 0.0),
        },
    },
    # ==================== 情感社交 (4) ====================
    {
        "id": "kaixin",
        "gloss": "开心",
        "pinyin": "kāi xīn",
        "category": "情感社交",
        "gesture_type": "dynamic",
        "handshape": "拇指+小指竖直张开（🤙）",
        "description": "大拇指与小指竖直充分张开、中间三指收拢轻摇，表达喜悦开心。",
        "motion": "wave",
        "params": {
            "curls": (0.04, 0.96, 0.97, 0.96, 0.04),
            "spread": 1.30,
            "thumb_abduction": 1.0,
            "thumb_oppose": 0.0,
            "roll": 0.0,
            "wrist_pos": (0.50, 0.74, 0.0),
        },
    },
    {
        "id": "ai",
        "gloss": "爱",
        "pinyin": "ài",
        "category": "情感社交",
        "gesture_type": "static",
        "handshape": "食中+小指竖起（无名指收拢）",
        "description": "食指、中指、小指伸直竖立，拇指与无名指收拢，表达关爱与喜爱。",
        "motion": "nod",
        "params": {
            "curls": (0.85, 0.04, 0.04, 0.96, 0.04),
            "spread": 1.25,
            "thumb_abduction": 0.18,
            "thumb_oppose": 0.78,
            "roll": 0.0,
            "wrist_pos": (0.50, 0.75, 0.0),
        },
    },
    {
        "id": "buhao",
        "gloss": "不好",
        "pinyin": "bù hǎo",
        "category": "情感社交",
        "gesture_type": "static",
        "handshape": "大拇指垂直向下（👎）",
        "description": "大拇指垂直向下伸出，其余四指握拳，表示否定、不好或不同意。",
        "motion": "tap",
        "params": {
            "curls": (0.03, 0.96, 0.97, 0.97, 0.97),
            "spread": 0.30,
            "thumb_abduction": 1.0,
            "thumb_oppose": 0.0,
            "roll": 176.0,
            "wrist_pos": (0.50, 0.32, 0.0),
        },
    },
    {
        "id": "kuai",
        "gloss": "快",
        "pinyin": "kuài",
        "category": "情感社交",
        "gesture_type": "dynamic",
        "handshape": "拇食中三指水平侧伸",
        "description": "大拇指、食指、中指三指张开并横向水平指向一侧，表示快速、赶紧。",
        "motion": "sweep",
        "params": {
            "curls": (0.04, 0.04, 0.04, 0.96, 0.96),
            "spread": 1.40,
            "thumb_abduction": 1.0,
            "thumb_oppose": 0.0,
            "roll": 84.0,
            "wrist_pos": (0.34, 0.56, 0.0),
        },
    },
    # ==================== 数字手势 0-9 单手全套 (10) ====================
    {
        "id": "num_0",
        "gloss": "零",
        "pinyin": "líng",
        "category": "数字手势",
        "gesture_type": "static",
        "handshape": "五指横向弯圆 O 形（数字 0）",
        "description": "五指并拢弯曲呈 O 形空心环并略横向展示，代表数字 0。",
        "motion": "static",
        "params": {
            "curls": (0.42, 0.58, 0.58, 0.58, 0.58),
            "spread": 0.14,
            "thumb_abduction": 0.30,
            "thumb_oppose": 0.80,
            "pinch_all": 0.90,
            "roll": 82.0,
            "wrist_pos": (0.36, 0.55, 0.0),
        },
    },
    {
        "id": "num_1",
        "gloss": "一",
        "pinyin": "yī",
        "category": "数字手势",
        "gesture_type": "static",
        "handshape": "单竖食指（数字 1 ☝️）",
        "description": "食指竖直向上伸展，其余四指握紧。",
        "motion": "static",
        "params": {
            "curls": (0.86, 0.03, 0.96, 0.96, 0.96),
            "spread": 0.30,
            "thumb_abduction": 0.20,
            "thumb_oppose": 0.78,
            "roll": 0.0,
            "wrist_pos": (0.50, 0.76, 0.0),
        },
    },
    {
        "id": "num_2",
        "gloss": "二",
        "pinyin": "èr",
        "category": "数字手势",
        "gesture_type": "static",
        "handshape": "食中指 V 字张开（数字 2 ✌️）",
        "description": "食指与中指大幅张开呈 V 字形，其余三指收拢。",
        "motion": "static",
        "params": {
            "curls": (0.86, 0.04, 0.04, 0.96, 0.96),
            "spread": 1.95,
            "thumb_abduction": 0.20,
            "thumb_oppose": 0.78,
            "roll": 0.0,
            "wrist_pos": (0.50, 0.76, 0.0),
        },
    },
    {
        "id": "num_3",
        "gloss": "三",
        "pinyin": "sān",
        "category": "数字手势",
        "gesture_type": "static",
        "handshape": "食中无名三指竖起（数字 3）",
        "description": "食指、中指、无名指三指伸直张开，拇指与小指扣拢。",
        "motion": "static",
        "params": {
            "curls": (0.86, 0.04, 0.04, 0.04, 0.96),
            "spread": 1.35,
            "thumb_abduction": 0.18,
            "thumb_oppose": 0.80,
            "roll": 0.0,
            "wrist_pos": (0.50, 0.76, 0.0),
        },
    },
    {
        "id": "num_4",
        "gloss": "四",
        "pinyin": "sì",
        "category": "数字手势",
        "gesture_type": "static",
        "handshape": "四指大幅张开竖立（数字 4）",
        "description": "食指、中指、无名指、小指四指伸直并大幅张开，大拇指紧扣掌心。",
        "motion": "static",
        "params": {
            "curls": (0.90, 0.04, 0.04, 0.04, 0.04),
            "spread": 1.80,
            "thumb_abduction": 0.12,
            "thumb_oppose": 0.88,
            "roll": 0.0,
            "wrist_pos": (0.50, 0.76, 0.0),
        },
    },
    {
        "id": "num_5",
        "gloss": "五",
        "pinyin": "wǔ",
        "category": "数字手势",
        "gesture_type": "static",
        "handshape": "五指充分张开竖掌（数字 5 🖐️）",
        "description": "五指完全伸直并大幅度张开、手掌竖直面向镜头。",
        "motion": "static",
        "params": {
            "curls": (0.03, 0.03, 0.03, 0.03, 0.03),
            "spread": 1.85,
            "thumb_abduction": 1.0,
            "thumb_oppose": 0.0,
            "roll": 0.0,
            "wrist_pos": (0.50, 0.76, 0.0),
        },
    },
    {
        "id": "num_6",
        "gloss": "六",
        "pinyin": "liù",
        "category": "数字手势",
        "gesture_type": "static",
        "handshape": "拇指+小指横向伸展（数字 6）",
        "description": "大拇指与小指张开并横向平摆，中间三指握拢，中国手语数字 6。",
        "motion": "wave",
        "params": {
            "curls": (0.04, 0.96, 0.97, 0.96, 0.04),
            "spread": 1.30,
            "thumb_abduction": 1.0,
            "thumb_oppose": 0.0,
            "roll": 84.0,
            "wrist_pos": (0.34, 0.56, 0.0),
        },
    },
    {
        "id": "num_7",
        "gloss": "七",
        "pinyin": "qī",
        "category": "数字手势",
        "gesture_type": "static",
        "handshape": "拇食中三指指尖撮合（数字 7）",
        "description": "大拇指、食指、中指三指指尖撮合向上，无名指与小指握拳，经典中国数字 7。",
        "motion": "static",
        "params": {
            "curls": (0.42, 0.42, 0.42, 0.96, 0.96),
            "spread": 0.16,
            "thumb_abduction": 0.30,
            "thumb_oppose": 0.80,
            "three_pinch": 1.0,
            "roll": 0.0,
            "wrist_pos": (0.50, 0.75, 0.0),
        },
    },
    {
        "id": "num_8",
        "gloss": "八",
        "pinyin": "bā",
        "category": "数字手势",
        "gesture_type": "static",
        "handshape": "拇指+食指横向八字（数字 8）",
        "description": "大拇指与食指张开并横向水平伸出，其余三指握紧，经典中国数字 8。",
        "motion": "static",
        "params": {
            "curls": (0.04, 0.04, 0.96, 0.96, 0.96),
            "spread": 1.15,
            "thumb_abduction": 1.0,
            "thumb_oppose": 0.0,
            "roll": 84.0,
            "wrist_pos": (0.34, 0.56, 0.0),
        },
    },
    {
        "id": "num_9",
        "gloss": "九",
        "pinyin": "jiǔ",
        "category": "数字手势",
        "gesture_type": "static",
        "handshape": "单食指弯曲成钩（数字 9）",
        "description": "食指半弯曲呈钩状，其余四指紧握，经典中国手语数字 9。",
        "motion": "static",
        "params": {
            "curls": (0.86, 0.56, 0.96, 0.96, 0.96),
            "spread": 0.30,
            "thumb_abduction": 0.20,
            "thumb_oppose": 0.78,
            "roll": 0.0,
            "wrist_pos": (0.50, 0.75, 0.0),
        },
    },
]

# ==============================================================================
# 24 Two-Hand CSL Signs (Original 8 preserved + 16 rich symmetric & asymmetric signs)
# ==============================================================================
_TWO_HAND_SIGN_SPECS: list[dict[str, Any]] = [
    # ---- Original 8 Two-Hand Signs ----
    {
        "id": "dual_jiayou",
        "gloss": "加油",
        "pinyin": "jiā yóu",
        "category": "情感社交",
        "gesture_type": "dynamic",
        "handshape": "双手握拳举起（✊✊）",
        "description": "左右双手同时紧握拳头竖直举起并轻振，表达鼓励与加油。",
        "motion": "dual_pump",
        "left_params": {
            "curls": (0.94, 0.98, 0.98, 0.98, 0.98), "spread": 0.20, "thumb_abduction": 0.15, "thumb_oppose": 0.88,
            "roll": -6.0, "wrist_pos": (0.31, 0.72, 0.0), "scale": 0.20, "mirror_x": True,
        },
        "right_params": {
            "curls": (0.94, 0.98, 0.98, 0.98, 0.98), "spread": 0.20, "thumb_abduction": 0.15, "thumb_oppose": 0.88,
            "roll": 6.0, "wrist_pos": (0.69, 0.72, 0.0), "scale": 0.20, "mirror_x": False,
        },
    },
    {
        "id": "dual_huanying",
        "gloss": "欢迎",
        "pinyin": "huān yíng",
        "category": "日常问候",
        "gesture_type": "dynamic",
        "handshape": "双手五指张开展臂（🖐️🖐️）",
        "description": "双手五指充分张开向两侧大幅展开，表达热情欢迎。",
        "motion": "dual_open",
        "left_params": {
            "curls": (0.04, 0.04, 0.04, 0.04, 0.04), "spread": 1.80, "thumb_abduction": 1.0, "thumb_oppose": 0.0,
            "roll": -14.0, "wrist_pos": (0.24, 0.76, 0.0), "scale": 0.20, "mirror_x": True,
        },
        "right_params": {
            "curls": (0.04, 0.04, 0.04, 0.04, 0.04), "spread": 1.80, "thumb_abduction": 1.0, "thumb_oppose": 0.0,
            "roll": 14.0, "wrist_pos": (0.76, 0.76, 0.0), "scale": 0.20, "mirror_x": False,
        },
    },
    {
        "id": "dual_pengyou",
        "gloss": "朋友",
        "pinyin": "péng you",
        "category": "日常问候",
        "gesture_type": "dynamic",
        "handshape": "双大拇指竖起靠近（👍👍）",
        "description": "双手同时竖起大拇指并向中线靠拢致意，代表朋友与友好。",
        "motion": "dual_nod",
        "left_params": {
            "curls": (0.03, 0.96, 0.97, 0.97, 0.97), "spread": 0.30, "thumb_abduction": 1.0, "thumb_oppose": 0.0,
            "roll": 0.0, "wrist_pos": (0.37, 0.74, 0.0), "scale": 0.20, "mirror_x": True,
        },
        "right_params": {
            "curls": (0.03, 0.96, 0.97, 0.97, 0.97), "spread": 0.30, "thumb_abduction": 1.0, "thumb_oppose": 0.0,
            "roll": 0.0, "wrist_pos": (0.63, 0.74, 0.0), "scale": 0.20, "mirror_x": False,
        },
    },
    {
        "id": "dual_hezuo",
        "gloss": "合作",
        "pinyin": "hé zuò",
        "category": "生活高频",
        "gesture_type": "static",
        "handshape": "双手五指并拢竖掌靠拢",
        "description": "双手五指并拢竖直举起并向中央合拢，象征协作与团结。",
        "motion": "dual_close",
        "left_params": {
            "curls": (0.06, 0.04, 0.04, 0.04, 0.05), "spread": 0.14, "thumb_abduction": 0.12, "thumb_oppose": 0.08,
            "roll": 4.0, "wrist_pos": (0.40, 0.76, 0.0), "scale": 0.20, "mirror_x": True,
        },
        "right_params": {
            "curls": (0.06, 0.04, 0.04, 0.04, 0.05), "spread": 0.14, "thumb_abduction": 0.12, "thumb_oppose": 0.08,
            "roll": -4.0, "wrist_pos": (0.60, 0.76, 0.0), "scale": 0.20, "mirror_x": False,
        },
    },
    {
        "id": "dual_chenggong",
        "gloss": "成功",
        "pinyin": "chéng gōng",
        "category": "情感社交",
        "gesture_type": "dynamic",
        "handshape": "双手 V 字剪刀手（✌️✌️）",
        "description": "左右双手同时伸出食指与中指呈 V 字张开举起，表示胜利或成功。",
        "motion": "dual_pump",
        "left_params": {
            "curls": (0.86, 0.04, 0.04, 0.96, 0.96), "spread": 1.95, "thumb_abduction": 0.20, "thumb_oppose": 0.78,
            "roll": -8.0, "wrist_pos": (0.31, 0.76, 0.0), "scale": 0.20, "mirror_x": True,
        },
        "right_params": {
            "curls": (0.86, 0.04, 0.04, 0.96, 0.96), "spread": 1.95, "thumb_abduction": 0.20, "thumb_oppose": 0.78,
            "roll": 8.0, "wrist_pos": (0.69, 0.76, 0.0), "scale": 0.20, "mirror_x": False,
        },
    },
    {
        "id": "dual_mingbai",
        "gloss": "明白",
        "pinyin": "míng bai",
        "category": "日常问候",
        "gesture_type": "static",
        "handshape": "双手 OK 捏圈（👌👌）",
        "description": "双手同时拇指食指捏合成圆圈、其余三指舒展，表示完全明白。",
        "motion": "dual_nod",
        "left_params": {
            "curls": (0.35, 0.42, 0.05, 0.05, 0.06), "spread": 1.15, "thumb_abduction": 0.55, "thumb_oppose": 0.65,
            "ok_pinch": 1.0, "roll": 0.0, "wrist_pos": (0.32, 0.75, 0.0), "scale": 0.20, "mirror_x": True,
        },
        "right_params": {
            "curls": (0.35, 0.42, 0.05, 0.05, 0.06), "spread": 1.15, "thumb_abduction": 0.55, "thumb_oppose": 0.65,
            "ok_pinch": 1.0, "roll": 0.0, "wrist_pos": (0.68, 0.75, 0.0), "scale": 0.20, "mirror_x": False,
        },
    },
    {
        "id": "dual_num_10",
        "gloss": "十",
        "pinyin": "shí",
        "category": "数字手势",
        "gesture_type": "static",
        "handshape": "双食指斜向交叉（十字）",
        "description": "左右手各伸出单食指向中线斜倾交叉或轻触，构成中国手语数字「十」。",
        "motion": "dual_close",
        "left_params": {
            "curls": (0.86, 0.03, 0.96, 0.96, 0.96), "spread": 0.30, "thumb_abduction": 0.20, "thumb_oppose": 0.78,
            "roll": 36.0, "wrist_pos": (0.40, 0.73, 0.0), "scale": 0.20, "mirror_x": True,
        },
        "right_params": {
            "curls": (0.86, 0.03, 0.96, 0.96, 0.96), "spread": 0.30, "thumb_abduction": 0.20, "thumb_oppose": 0.78,
            "roll": -36.0, "wrist_pos": (0.60, 0.73, 0.0), "scale": 0.20, "mirror_x": False,
        },
    },
    {
        "id": "dual_kanshu",
        "gloss": "看书",
        "pinyin": "kàn shū",
        "category": "生活高频",
        "gesture_type": "static",
        "handshape": "双手并拢横掌摊开如书",
        "description": "双手五指并拢向左右两侧水平放平摊开，如打开的书页，表示看书阅读。",
        "motion": "dual_open",
        "left_params": {
            "curls": (0.08, 0.05, 0.05, 0.05, 0.06), "spread": 0.20, "thumb_abduction": 0.20, "thumb_oppose": 0.08,
            "roll": -82.0, "wrist_pos": (0.45, 0.56, 0.0), "scale": 0.20, "mirror_x": True,
        },
        "right_params": {
            "curls": (0.08, 0.05, 0.05, 0.05, 0.06), "spread": 0.20, "thumb_abduction": 0.20, "thumb_oppose": 0.08,
            "roll": 82.0, "wrist_pos": (0.55, 0.56, 0.0), "scale": 0.20, "mirror_x": False,
        },
    },
    # ---- 16 New Rich Symmetric & Asymmetric Two-Hand CSL Signs ----
    {
        "id": "dual_guzhang",
        "gloss": "鼓掌",
        "pinyin": "gǔ zhǎng",
        "category": "情感社交",
        "gesture_type": "dynamic",
        "handshape": "双手五指张开靠拢合掌",
        "description": "双手五指张开并向胸前中线靠拢轻拍，表达赞赏与鼓掌（与大幅展开的“欢迎”区分）。",
        "motion": "dual_close",
        "left_params": {
            "curls": (0.04, 0.04, 0.04, 0.04, 0.04), "spread": 1.65, "thumb_abduction": 0.95, "thumb_oppose": 0.0,
            "roll": 14.0, "wrist_pos": (0.43, 0.76, 0.0), "scale": 0.20, "mirror_x": True,
        },
        "right_params": {
            "curls": (0.04, 0.04, 0.04, 0.04, 0.04), "spread": 1.65, "thumb_abduction": 0.95, "thumb_oppose": 0.0,
            "roll": -14.0, "wrist_pos": (0.57, 0.76, 0.0), "scale": 0.20, "mirror_x": False,
        },
    },
    {
        "id": "dual_jiuming",
        "gloss": "救命",
        "pinyin": "jiù mìng",
        "category": "紧急求助",
        "gesture_type": "dynamic",
        "handshape": "双手虎爪高举呼救",
        "description": "双手五指张开半屈呈爪状高举，表达紧急呼救。",
        "motion": "dual_pump",
        "left_params": {
            "curls": (0.42, 0.54, 0.54, 0.56, 0.56), "spread": 1.65, "thumb_abduction": 0.95, "thumb_oppose": 0.18,
            "roll": -8.0, "wrist_pos": (0.31, 0.72, 0.0), "scale": 0.20, "mirror_x": True,
        },
        "right_params": {
            "curls": (0.42, 0.54, 0.54, 0.56, 0.56), "spread": 1.65, "thumb_abduction": 0.95, "thumb_oppose": 0.18,
            "roll": 8.0, "wrist_pos": (0.69, 0.72, 0.0), "scale": 0.20, "mirror_x": False,
        },
    },
    {
        "id": "dual_women",
        "gloss": "我们",
        "pinyin": "wǒ men",
        "category": "生活高频",
        "gesture_type": "static",
        "handshape": "双手拇食 L 形相对",
        "description": "双手同时伸出大拇指与食指呈 L 形并相对，表示“我们”。",
        "motion": "dual_nod",
        "left_params": {
            "curls": (0.04, 0.04, 0.96, 0.96, 0.96), "spread": 1.15, "thumb_abduction": 1.0, "thumb_oppose": 0.0,
            "roll": 0.0, "wrist_pos": (0.32, 0.75, 0.0), "scale": 0.20, "mirror_x": True,
        },
        "right_params": {
            "curls": (0.04, 0.04, 0.96, 0.96, 0.96), "spread": 1.15, "thumb_abduction": 1.0, "thumb_oppose": 0.0,
            "roll": 0.0, "wrist_pos": (0.68, 0.75, 0.0), "scale": 0.20, "mirror_x": False,
        },
    },
    {
        "id": "dual_yiqi",
        "gloss": "一起",
        "pinyin": "yī qǐ",
        "category": "情感社交",
        "gesture_type": "static",
        "handshape": "双食指平行竖直并立",
        "description": "左右手各伸出单食指平行竖直靠拢（与斜交叉的“十”区分），表示共同、一起。",
        "motion": "dual_close",
        "left_params": {
            "curls": (0.86, 0.03, 0.96, 0.96, 0.96), "spread": 0.30, "thumb_abduction": 0.20, "thumb_oppose": 0.78,
            "roll": 0.0, "wrist_pos": (0.37, 0.76, 0.0), "scale": 0.20, "mirror_x": True,
        },
        "right_params": {
            "curls": (0.86, 0.03, 0.96, 0.96, 0.96), "spread": 0.30, "thumb_abduction": 0.20, "thumb_oppose": 0.78,
            "roll": 0.0, "wrist_pos": (0.63, 0.76, 0.0), "scale": 0.20, "mirror_x": False,
        },
    },
    {
        "id": "dual_baituo",
        "gloss": "拜托",
        "pinyin": "bài tuō",
        "category": "日常问候",
        "gesture_type": "dynamic",
        "handshape": "双手五指撮合相向（🤌🤌）",
        "description": "双手五指指尖分别撮合相对轻点，礼貌表示拜托、恳请。",
        "motion": "dual_nod",
        "left_params": {
            "curls": (0.44, 0.42, 0.42, 0.44, 0.46), "spread": 0.12, "thumb_abduction": 0.22, "thumb_oppose": 0.85,
            "pinch_all": 0.95, "roll": 0.0, "wrist_pos": (0.36, 0.74, 0.0), "scale": 0.20, "mirror_x": True,
        },
        "right_params": {
            "curls": (0.44, 0.42, 0.42, 0.44, 0.46), "spread": 0.12, "thumb_abduction": 0.22, "thumb_oppose": 0.85,
            "pinch_all": 0.95, "roll": 0.0, "wrist_pos": (0.64, 0.74, 0.0), "scale": 0.20, "mirror_x": False,
        },
    },
    {
        "id": "dual_xihuan",
        "gloss": "喜欢",
        "pinyin": "xǐ huan",
        "category": "情感社交",
        "gesture_type": "dynamic",
        "handshape": "双手拇食小指张开（🤟🤟）",
        "description": "左右手同时伸出拇指、食指与小指（国际爱意手势），表达喜爱与喜欢。",
        "motion": "dual_nod",
        "left_params": {
            "curls": (0.04, 0.04, 0.96, 0.96, 0.04), "spread": 1.25, "thumb_abduction": 1.0, "thumb_oppose": 0.0,
            "roll": -6.0, "wrist_pos": (0.31, 0.75, 0.0), "scale": 0.20, "mirror_x": True,
        },
        "right_params": {
            "curls": (0.04, 0.04, 0.96, 0.96, 0.04), "spread": 1.25, "thumb_abduction": 1.0, "thumb_oppose": 0.0,
            "roll": 6.0, "wrist_pos": (0.69, 0.75, 0.0), "scale": 0.20, "mirror_x": False,
        },
    },
    {
        "id": "dual_da",
        "gloss": "大",
        "pinyin": "dà",
        "category": "生活高频",
        "gesture_type": "static",
        "handshape": "双手四指竖掌大幅拉开",
        "description": "双手四指并拢（拇指内收）向身体两侧大幅张开，直观比划“大”。",
        "motion": "dual_open",
        "left_params": {
            "curls": (0.90, 0.04, 0.04, 0.04, 0.05), "spread": 0.25, "thumb_abduction": 0.12, "thumb_oppose": 0.88,
            "roll": -6.0, "wrist_pos": (0.21, 0.76, 0.0), "scale": 0.20, "mirror_x": True,
        },
        "right_params": {
            "curls": (0.90, 0.04, 0.04, 0.04, 0.05), "spread": 0.25, "thumb_abduction": 0.12, "thumb_oppose": 0.88,
            "roll": 6.0, "wrist_pos": (0.79, 0.76, 0.0), "scale": 0.20, "mirror_x": False,
        },
    },
    {
        "id": "dual_xiao",
        "gloss": "小",
        "pinyin": "xiǎo",
        "category": "生活高频",
        "gesture_type": "static",
        "handshape": "双小指竖起靠近",
        "description": "左右手同时竖起小指并向中央靠拢，直观表示“小/一点点”。",
        "motion": "dual_close",
        "left_params": {
            "curls": (0.86, 0.96, 0.97, 0.96, 0.04), "spread": 0.55, "thumb_abduction": 0.20, "thumb_oppose": 0.75,
            "roll": 0.0, "wrist_pos": (0.39, 0.74, 0.0), "scale": 0.20, "mirror_x": True,
        },
        "right_params": {
            "curls": (0.86, 0.96, 0.97, 0.96, 0.04), "spread": 0.55, "thumb_abduction": 0.20, "thumb_oppose": 0.75,
            "roll": 0.0, "wrist_pos": (0.61, 0.74, 0.0), "scale": 0.20, "mirror_x": False,
        },
    },
    {
        "id": "dual_bukeqi",
        "gloss": "不客气",
        "pinyin": "bù kè qi",
        "category": "日常问候",
        "gesture_type": "dynamic",
        "handshape": "双手五指张开斜倾摆手",
        "description": "双手五指张开各向外侧倾斜约 48° 轻摆，礼貌回应“不客气”。",
        "motion": "dual_wave",
        "left_params": {
            "curls": (0.06, 0.06, 0.06, 0.06, 0.08), "spread": 1.40, "thumb_abduction": 0.90, "thumb_oppose": 0.02,
            "roll": -48.0, "wrist_pos": (0.32, 0.74, 0.0), "scale": 0.20, "mirror_x": True,
        },
        "right_params": {
            "curls": (0.06, 0.06, 0.06, 0.06, 0.08), "spread": 1.40, "thumb_abduction": 0.90, "thumb_oppose": 0.02,
            "roll": 48.0, "wrist_pos": (0.68, 0.74, 0.0), "scale": 0.20, "mirror_x": False,
        },
    },
    {
        "id": "dual_duo",
        "gloss": "很多",
        "pinyin": "hěn duō",
        "category": "生活高频",
        "gesture_type": "static",
        "handshape": "双手拇食中三指张开",
        "description": "左右手同时张开拇指、食指、中指，表示数量众多、很多。",
        "motion": "dual_open",
        "left_params": {
            "curls": (0.04, 0.04, 0.04, 0.96, 0.96), "spread": 1.40, "thumb_abduction": 1.0, "thumb_oppose": 0.0,
            "roll": 0.0, "wrist_pos": (0.30, 0.75, 0.0), "scale": 0.20, "mirror_x": True,
        },
        "right_params": {
            "curls": (0.04, 0.04, 0.04, 0.96, 0.96), "spread": 1.40, "thumb_abduction": 1.0, "thumb_oppose": 0.0,
            "roll": 0.0, "wrist_pos": (0.70, 0.75, 0.0), "scale": 0.20, "mirror_x": False,
        },
    },
    # ---- 6 Authentic Asymmetric Two-Hand CSL Signs (Left Hand ≠ Right Hand!) ----
    {
        "id": "dual_tingzhi",
        "gloss": "停止",
        "pinyin": "tíng zhǐ",
        "category": "紧急求助",
        "gesture_type": "static",
        "handshape": "平掌 + 竖掌垂直截停",
        "description": "一手五指并拢水平放平，另一手五指并拢竖直立起呈 T 形截停，国家通用手语“停止”。",
        "motion": "dual_close",
        "left_params": {
            "curls": (0.06, 0.04, 0.04, 0.04, 0.05), "spread": 0.16, "thumb_abduction": 0.15, "thumb_oppose": 0.08,
            "roll": -82.0, "wrist_pos": (0.44, 0.62, 0.0), "scale": 0.20, "mirror_x": True,
        },
        "right_params": {
            "curls": (0.06, 0.04, 0.04, 0.04, 0.05), "spread": 0.16, "thumb_abduction": 0.15, "thumb_oppose": 0.08,
            "roll": 0.0, "wrist_pos": (0.58, 0.76, 0.0), "scale": 0.20, "mirror_x": False,
        },
    },
    {
        "id": "dual_baohu",
        "gloss": "保护",
        "pinyin": "bǎo hù",
        "category": "紧急求助",
        "gesture_type": "static",
        "handshape": "水平横掌 + 握拳护持",
        "description": "一手五指并拢横向平护，另一手握拳稳立其旁，表达守护与保护。",
        "motion": "dual_close",
        "left_params": {
            "curls": (0.06, 0.04, 0.04, 0.04, 0.05), "spread": 0.16, "thumb_abduction": 0.15, "thumb_oppose": 0.08,
            "roll": -82.0, "wrist_pos": (0.44, 0.58, 0.0), "scale": 0.20, "mirror_x": True,
        },
        "right_params": {
            "curls": (0.94, 0.98, 0.98, 0.98, 0.98), "spread": 0.20, "thumb_abduction": 0.15, "thumb_oppose": 0.88,
            "roll": 0.0, "wrist_pos": (0.60, 0.74, 0.0), "scale": 0.20, "mirror_x": False,
        },
    },
    {
        "id": "dual_gongzuo",
        "gloss": "工作",
        "pinyin": "gōng zuò",
        "category": "生活高频",
        "gesture_type": "dynamic",
        "handshape": "竖掌 + 握拳协作",
        "description": "一手握拳稳立、另一手五指并拢竖掌相合轻敲，表示工作与劳动。",
        "motion": "dual_pump",
        "left_params": {
            "curls": (0.94, 0.98, 0.98, 0.98, 0.98), "spread": 0.20, "thumb_abduction": 0.15, "thumb_oppose": 0.88,
            "roll": 0.0, "wrist_pos": (0.37, 0.74, 0.0), "scale": 0.20, "mirror_x": True,
        },
        "right_params": {
            "curls": (0.06, 0.04, 0.04, 0.04, 0.05), "spread": 0.14, "thumb_abduction": 0.12, "thumb_oppose": 0.08,
            "roll": 0.0, "wrist_pos": (0.62, 0.76, 0.0), "scale": 0.20, "mirror_x": False,
        },
    },
    {
        "id": "dual_maidongxi",
        "gloss": "买东西",
        "pinyin": "mǎi dōng xi",
        "category": "生活高频",
        "gesture_type": "dynamic",
        "handshape": "张开手掌 + 竖大拇指",
        "description": "一手五指张开承托、另一手竖起大拇指示意挑选付款，表示买东西/购物。",
        "motion": "dual_nod",
        "left_params": {
            "curls": (0.04, 0.04, 0.04, 0.04, 0.04), "spread": 1.80, "thumb_abduction": 1.0, "thumb_oppose": 0.0,
            "roll": 0.0, "wrist_pos": (0.32, 0.76, 0.0), "scale": 0.20, "mirror_x": True,
        },
        "right_params": {
            "curls": (0.03, 0.96, 0.97, 0.97, 0.97), "spread": 0.30, "thumb_abduction": 1.0, "thumb_oppose": 0.0,
            "roll": 0.0, "wrist_pos": (0.66, 0.74, 0.0), "scale": 0.20, "mirror_x": False,
        },
    },
    {
        "id": "dual_zoulu",
        "gloss": "走路",
        "pinyin": "zǒu lù",
        "category": "生活高频",
        "gesture_type": "dynamic",
        "handshape": "横掌路面 + 倒 V 字迈步",
        "description": "一手五指并拢放平象征路面，另一手食中指呈倒 V 字模拟双腿走路。",
        "motion": "dual_step",
        "left_params": {
            "curls": (0.06, 0.04, 0.04, 0.04, 0.05), "spread": 0.16, "thumb_abduction": 0.15, "thumb_oppose": 0.08,
            "roll": -82.0, "wrist_pos": (0.43, 0.66, 0.0), "scale": 0.20, "mirror_x": True,
        },
        "right_params": {
            "curls": (0.86, 0.04, 0.04, 0.96, 0.96), "spread": 1.90, "thumb_abduction": 0.20, "thumb_oppose": 0.78,
            "roll": 176.0, "wrist_pos": (0.62, 0.36, 0.0), "scale": 0.20, "mirror_x": False,
        },
    },
    {
        "id": "dual_fashao",
        "gloss": "发烧",
        "pinyin": "fā shāo",
        "category": "紧急求助",
        "gesture_type": "static",
        "handshape": "竖掌 + 单食指横向测温",
        "description": "一手五指并拢竖立、另一手单食指水平指向掌侧，模拟体温升高/发烧。",
        "motion": "dual_close",
        "left_params": {
            "curls": (0.06, 0.04, 0.04, 0.04, 0.05), "spread": 0.14, "thumb_abduction": 0.14, "thumb_oppose": 0.08,
            "roll": 0.0, "wrist_pos": (0.36, 0.76, 0.0), "scale": 0.20, "mirror_x": True,
        },
        "right_params": {
            "curls": (0.85, 0.04, 0.96, 0.96, 0.96), "spread": 0.30, "thumb_abduction": 0.22, "thumb_oppose": 0.75,
            "roll": -86.0, "wrist_pos": (0.68, 0.56, 0.0), "scale": 0.20, "mirror_x": False,
        },
    },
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
    """Return JSON-serializable lexicon (36 single-hand + 24 two-hand = 60 signs) without internal params."""
    return [{k: v for k, v in s.items() if not k.startswith("_")} for s in FULL_LEXICON]


DEMO_SENTENCES: list[dict[str, Any]] = [
    {
        "id": "demo_hospital",
        "title": "就医问路",
        "glosses": ["你好", "请问", "医院", "在哪里"],
        "expected_translation": "你好，请问医院在哪里？",
    },
    {
        "id": "demo_help",
        "title": "紧急求助",
        "glosses": ["我", "需要", "帮助"],
        "expected_translation": "您好，我需要帮助。",
    },
    {
        "id": "demo_fever",
        "title": "发烧就医",
        "glosses": ["今天", "我", "发烧", "需要", "吃药"],
        "expected_translation": "今天我发烧了，需要吃药。",
    },
    {
        "id": "demo_welcome",
        "title": "双手迎友",
        "glosses": ["你好", "朋友", "欢迎"],
        "expected_translation": "你好，朋友，欢迎你！",
    },
    {
        "id": "demo_reading",
        "title": "双手学习加油",
        "glosses": ["我", "看书", "学习", "加油"],
        "expected_translation": "我正在看书学习，加油！",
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
        "glosses": ["明天", "我们", "一起", "买东西"],
        "expected_translation": "明天我们一起去买东西。",
    },
    {
        "id": "demo_farewell",
        "title": "礼貌告别",
        "glosses": ["谢谢", "你", "不客气", "再见"],
        "expected_translation": "谢谢你。——不客气，再见！",
    },
]
