"""
PyTorch CUDA GPU 加速三分支手语识别模型联合训练与评估脚本（含 Sim-to-Real 域随机化增强）。

三分支架构：
  1. 单手分支 (90D -> 66 类): Conv1D + BatchNorm + SE Attention + Residual MLP
  2. 双手分支 (200D -> 134 类 + "__other__" 独立双姿 = 135 输出): 动态无碰撞负样本构造
  3. 汉语指拼分支 (90D -> 26 字母 A-Z): 独立指拼分类器，彻底破解人名/地名/生僻词 OOV 难题

运行方式（在项目根目录 e:\\xjl\\sign_language_system 下）：
    python -m backend.ml.train
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import train_test_split

from backend.ml.cnn_model import CSLConvNet, get_compute_device_info
from backend.ml.features import extract_hand_features, extract_two_hand_features
from backend.ml.lexicon import (
    CSL_LEXICON,
    FINGERSPELL_LEXICON,
    TWO_HAND_LEXICON,
    _build_hand_landmarks,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = PROJECT_ROOT / "models"
WEIGHTS_PATH = MODELS_DIR / "csl_cnn_weights.pt"
DUAL_WEIGHTS_PATH = MODELS_DIR / "csl_dual_cnn_weights.pt"
FINGERSPELL_WEIGHTS_PATH = MODELS_DIR / "csl_fingerspell_weights.pt"
METRICS_PATH = MODELS_DIR / "eval_metrics.json"


def _top_confusion_pairs(cm: list[list[int]], classes: list[str], top_k: int = 10) -> list[dict[str, Any]]:
    """Extract top-K off-diagonal misclassified pairs for intuitive diagnostics."""
    pairs: list[tuple[int, str, str]] = []
    n = len(cm)
    for r in range(n):
        for c in range(n):
            if r != c and cm[r][c] > 0:
                pairs.append((int(cm[r][c]), classes[r], classes[c]))
    pairs.sort(key=lambda item: item[0], reverse=True)
    return [
        {"true_gloss": t_g, "pred_gloss": p_g, "count": cnt}
        for cnt, t_g, p_g in pairs[:top_k]
    ]


def _augment_landmarks(lm: np.ndarray, rng: np.random.Generator, mirror_prob: float = 0.5) -> np.ndarray:
    """Apply realistic MediaPipe webcam Sim-to-Real perturbations to a 21x3 hand skeleton."""
    pts = lm.copy().astype(np.float32)

    if float(rng.random()) < mirror_prob:
        pts[:, 0] = 1.0 - pts[:, 0]

    wrist = pts[0].copy()
    rel = pts - wrist

    # Real MediaPipe webcam curled-finger geometry shift (curled fingertips sit closer to palm/MCP with -Z)
    if float(rng.random()) < 0.35:
        for f_idx in range(4):
            mcp_i = 5 + f_idx * 4
            pip_i = mcp_i + 1
            dip_i = mcp_i + 2
            tip_i = mcp_i + 3
            d_mcp = float(np.linalg.norm(rel[mcp_i, :2])) + 1e-5
            d_tip = float(np.linalg.norm(rel[tip_i, :2]))
            if d_tip / d_mcp < 1.25:
                # Simulate real webcam fist/curled finger where PIP bulges toward camera (-Z) & tip tucks below MCP
                pull_y = float(rng.uniform(0.0, 0.22)) * d_mcp
                rel[dip_i, 1] += pull_y * 0.45
                rel[tip_i, 1] += pull_y * 0.75
                rel[pip_i, 2] -= float(rng.uniform(0.02, 0.08)) * d_mcp
                rel[dip_i, 2] -= float(rng.uniform(0.01, 0.05)) * d_mcp

    rx = math.radians(float(rng.normal(0.0, 19.0)))
    ry = math.radians(float(rng.normal(0.0, 23.0)))
    rz = math.radians(float(rng.normal(0.0, 13.0)))

    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)

    R = (
        np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
        @ np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float32)
        @ np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], dtype=np.float32)
    )
    rel = rel @ R.T

    scale = float(rng.uniform(0.74, 1.30))
    aniso = np.array(
        [float(rng.uniform(0.88, 1.15)), float(rng.uniform(0.88, 1.15)), float(rng.uniform(0.20, 1.40))],
        dtype=np.float32,
    )
    rel = rel * scale * aniso

    z_mode = float(rng.random())
    if z_mode < 0.48:
        rel[:, 2] *= -float(rng.uniform(0.7, 1.8))  # Real MediaPipe Z points toward camera (-Z)
    elif z_mode < 0.70:
        rel[:, 2] *= 0.15

    shift = np.array(
        [float(rng.uniform(-0.16, 0.16)), float(rng.uniform(-0.16, 0.16)), float(rng.uniform(-0.05, 0.05))],
        dtype=np.float32,
    )
    out = rel + wrist + shift
    noise = rng.normal(0.0, 0.013, size=out.shape).astype(np.float32)
    return out + noise


def _sample_anatomical_variant(params: dict[str, Any], rng: np.random.Generator) -> np.ndarray:
    """Synthesize a fresh hand with randomized human anatomy."""
    p = dict(params)
    p["finger_length_scale"] = tuple(float(rng.uniform(0.84, 1.16)) for _ in range(5))
    base_curls = p["curls"]
    p["curls"] = tuple(
        float(np.clip(c + rng.normal(0.0, 0.09), 0.0, 1.0))
        for c in base_curls
    )
    p["spread"] = float(np.clip(p.get("spread", 1.0) * rng.uniform(0.80, 1.22), 0.03, 2.30))
    p["thumb_abduction"] = float(np.clip(p.get("thumb_abduction", 0.7) + rng.normal(0.0, 0.11), 0.0, 1.0))
    p["pitch"] = p.get("pitch", 0.0) + float(rng.normal(0.0, 11.0))
    p["yaw"] = p.get("yaw", 0.0) + float(rng.normal(0.0, 15.0))
    p["roll"] = p.get("roll", 0.0) + float(rng.normal(0.0, 8.5))
    return _build_hand_landmarks(**p)


def build_single_hand_dataset(
    lexicon: list[dict[str, Any]],
    samples_per_class: int = 160,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate (len(lexicon) * samples_per_class, 90) Sim-to-Real augmented feature dataset."""
    rng = np.random.default_rng(seed)
    X_list: list[np.ndarray] = []
    y_list: list[int] = []

    for cls_idx, sign in enumerate(lexicon):
        canonical = np.asarray(sign["canonical_landmarks"], dtype=np.float32)
        frames = [np.asarray(f, dtype=np.float32) for f in sign["frames"]]
        source_pool = [canonical] + frames
        base_params = sign.get("_params")

        for s_i in range(samples_per_class):
            if s_i == 0:
                lm = canonical
            elif s_i == 1:
                lm = canonical.copy()
                lm[:, 0] = 1.0 - lm[:, 0]
            elif base_params is not None and s_i % 2 == 0:
                anat_lm = _sample_anatomical_variant(base_params, rng)
                lm = _augment_landmarks(anat_lm, rng, mirror_prob=0.5)
            else:
                base_lm = source_pool[int(rng.integers(0, len(source_pool)))]
                lm = _augment_landmarks(base_lm, rng, mirror_prob=0.5)
            feat, _ = extract_hand_features(lm)
            X_list.append(feat)
            y_list.append(cls_idx)

    return np.stack(X_list, axis=0).astype(np.float32), np.asarray(y_list, dtype=np.int64)


def _augment_two_hands(
    pair_lm: np.ndarray,
    rng: np.random.Generator,
    mirror_prob: float = 0.5,
) -> np.ndarray:
    """Apply paired Sim-to-Real webcam perturbations to two hands (2, 21, 3)."""
    h0 = pair_lm[0].copy().astype(np.float32)
    h1 = pair_lm[1].copy().astype(np.float32)

    if float(rng.random()) < mirror_prob:
        h0[:, 0] = 1.0 - h0[:, 0]
        h1[:, 0] = 1.0 - h1[:, 0]

    global_dx = float(rng.uniform(-0.10, 0.10))
    global_dy = float(rng.uniform(-0.10, 0.10))
    spacing_scale = float(rng.uniform(0.78, 1.28))
    mid_x = 0.5 * (float(h0[0, 0]) + float(h1[0, 0]))
    mid_y = 0.5 * (float(h0[0, 1]) + float(h1[0, 1]))

    def _jitter_one(pts: np.ndarray) -> np.ndarray:
        wrist = pts[0].copy()
        rel = pts - wrist
        rx = math.radians(float(rng.normal(0.0, 11.5)))
        ry = math.radians(float(rng.normal(0.0, 14.5)))
        rz = math.radians(float(rng.normal(0.0, 8.5)))
        cx, sx = math.cos(rx), math.sin(rx)
        cy, sy = math.cos(ry), math.sin(ry)
        cz, sz = math.cos(rz), math.sin(rz)
        R = (
            np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
            @ np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float32)
            @ np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], dtype=np.float32)
        )
        rel = rel @ R.T
        scale = float(rng.uniform(0.84, 1.18))
        rel = rel * scale
        z_mode = float(rng.random())
        if z_mode < 0.35:
            rel[:, 2] *= -1.0
        elif z_mode < 0.60:
            rel[:, 2] *= 0.15

        new_wx = mid_x + (float(wrist[0]) - mid_x) * spacing_scale + global_dx + float(rng.normal(0.0, 0.022))
        new_wy = mid_y + (float(wrist[1]) - mid_y) * spacing_scale + global_dy + float(rng.normal(0.0, 0.022))
        new_wrist = np.array([new_wx, new_wy, float(wrist[2])], dtype=np.float32)
        return rel + new_wrist + rng.normal(0.0, 0.0095, size=rel.shape).astype(np.float32)

    ah0 = _jitter_one(h0)
    ah1 = _jitter_one(h1)
    if float(rng.random()) < 0.5:
        return np.stack([ah1, ah0], axis=0)
    return np.stack([ah0, ah1], axis=0)


def build_two_hand_dataset(samples_per_class: int = 120, seed: int = 108) -> tuple[np.ndarray, np.ndarray]:
    """
    Generate Sim-to-Real augmented 200D dual-hand feature dataset:
      - Classes 0..133: 134 dedicated two-hand CSL signs
      - Class 134 ("__other__"): dynamically derived collision-free random pairs of single-hand signs
    """
    rng = np.random.default_rng(seed)
    X_list: list[np.ndarray] = []
    y_list: list[int] = []

    # Dynamically collect ALL used unordered {(shape, orient), (shape, orient)} signatures!
    used_pair_sigs: set[frozenset[tuple[str, str]]] = set()
    used_sym_sigs: set[tuple[str, str]] = set()

    for cls_idx, sign in enumerate(TWO_HAND_LEXICON):
        lsig = sign["_left_sig"]
        rsig = sign["_right_sig"]
        used_pair_sigs.add(frozenset({lsig, rsig}))
        if lsig == rsig:
            used_sym_sigs.add(lsig)

        canon_pair = np.asarray(sign["canonical_hands"], dtype=np.float32)
        frame_pairs = [np.asarray(fp, dtype=np.float32) for fp in sign["frames_hands"]]
        pool = [canon_pair] + frame_pairs
        lp = sign.get("_left_params")
        rp = sign.get("_right_params")

        for s_i in range(samples_per_class):
            if s_i == 0:
                pair = canon_pair
            elif s_i == 1:
                pair = canon_pair.copy()
                pair[:, :, 0] = 1.0 - pair[:, :, 0]
            elif lp is not None and rp is not None and s_i % 2 == 0:
                hl = _sample_anatomical_variant(lp, rng)
                hr = _sample_anatomical_variant(rp, rng)
                pair = _augment_two_hands(np.stack([hl, hr], axis=0), rng, mirror_prob=0.5)
            else:
                base_pair = pool[int(rng.integers(0, len(pool)))]
                pair = _augment_two_hands(base_pair, rng, mirror_prob=0.5)
            feat, _ = extract_two_hand_features(pair)
            X_list.append(feat)
            y_list.append(cls_idx)

    # Dynamic collision-free "__other__" class (independent two-hand poses)
    other_cls = len(TWO_HAND_LEXICON)
    non_sym_pool = [
        s for s in CSL_LEXICON
        if (s["_shape_key"], s["_orient_bucket"]) not in used_sym_sigs
    ]

    n_other = int(samples_per_class * 4.0)
    for s_i in range(n_other):
        if s_i % 6 == 0 and non_sym_pool:
            s_a = non_sym_pool[int(rng.integers(0, len(non_sym_pool)))]
            s_b = s_a
        else:
            s_a = CSL_LEXICON[0]
            s_b = CSL_LEXICON[1]
            for _ in range(30):
                i_a = int(rng.integers(0, len(CSL_LEXICON)))
                i_b = int(rng.integers(0, len(CSL_LEXICON) - 1))
                if i_b >= i_a:
                    i_b += 1
                cand_a = CSL_LEXICON[i_a]
                cand_b = CSL_LEXICON[i_b]
                sig_a = (cand_a["_shape_key"], cand_a["_orient_bucket"])
                sig_b = (cand_b["_shape_key"], cand_b["_orient_bucket"])
                if frozenset({sig_a, sig_b}) not in used_pair_sigs:
                    s_a, s_b = cand_a, cand_b
                    break

        lm_a = _augment_landmarks(np.asarray(s_a["canonical_landmarks"], dtype=np.float32), rng, mirror_prob=0.5)
        lm_b = _augment_landmarks(np.asarray(s_b["canonical_landmarks"], dtype=np.float32), rng, mirror_prob=0.5)
        lm_a = lm_a.copy()
        lm_b = lm_b.copy()
        lm_a[:, 0] = lm_a[:, 0] - lm_a[0, 0] + float(rng.uniform(0.18, 0.38))
        lm_b[:, 0] = lm_b[:, 0] - lm_b[0, 0] + float(rng.uniform(0.62, 0.82))
        lm_a[:, 1] = lm_a[:, 1] - lm_a[0, 1] + float(rng.uniform(0.45, 0.82))
        lm_b[:, 1] = lm_b[:, 1] - lm_b[0, 1] + float(rng.uniform(0.45, 0.82))
        pair = np.stack([lm_a, lm_b], axis=0)
        feat, _ = extract_two_hand_features(pair)
        X_list.append(feat)
        y_list.append(other_cls)

    return np.stack(X_list, axis=0).astype(np.float32), np.asarray(y_list, dtype=np.int64)


def train_dual_hand_model(
    samples_per_class: int = 120,
    epochs: int = 52,
    batch_size: int = 128,
    lr: float = 0.0025,
    seed: int = 108,
    dual_weights_path: Path = DUAL_WEIGHTS_PATH,
) -> tuple[CSLConvNet, dict[str, Any]]:
    """Train the 200D dual-hand PyTorch GPU 1D-CNN model (134 signs + __other__)."""
    t0 = time.perf_counter()
    X, y = build_two_hand_dataset(samples_per_class=samples_per_class, seed=seed)
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=seed, stratify=y
    )

    num_dual_classes = len(TWO_HAND_LEXICON) + 1
    dual_model = CSLConvNet(
        input_dim=200,
        seq_len=25,
        in_channels=8,
        c1=96,
        c2=192,
        num_classes=num_dual_classes,
        seed=seed,
    )
    dual_model.class_ids = [s["id"] for s in TWO_HAND_LEXICON] + ["__other__"]
    dual_model.class_glosses = [s["gloss"] for s in TWO_HAND_LEXICON] + ["独立双姿"]
    dual_model.class_categories = [s["category"] for s in TWO_HAND_LEXICON] + ["非组合双手"]

    history = dual_model.fit(
        X_train, y_train, X_val, y_val,
        epochs=epochs, batch_size=batch_size, lr=lr, seed=seed,
    )

    X_val_std = dual_model.standardize(X_val)
    _, val_probs = dual_model.forward(X_val_std)
    val_preds = np.argmax(val_probs, axis=1)

    accuracy = float(np.mean(val_preds == y_val))
    macro_f1 = float(f1_score(y_val, val_preds, average="macro"))
    cm = confusion_matrix(y_val, val_preds, labels=list(range(num_dual_classes))).tolist()

    # Warmup + measure end-to-end inference latency
    sample_pairs = [np.asarray(s["canonical_hands"], dtype=np.float32) for s in TWO_HAND_LEXICON[:40]]
    dual_model.predict_two_hands(sample_pairs[0])
    t_lat0 = time.perf_counter()
    for pair in sample_pairs:
        dual_model.predict_two_hands(pair)
    avg_latency_ms = round(((time.perf_counter() - t_lat0) * 1000.0) / len(sample_pairs), 3)

    dual_weights_path.parent.mkdir(parents=True, exist_ok=True)
    dual_model.save(dual_weights_path)

    dual_metrics = {
        "accuracy": round(accuracy, 4),
        "macro_f1": round(macro_f1, 4),
        "avg_latency_ms": avg_latency_ms,
        "train_duration_s": round(time.perf_counter() - t0, 2),
        "num_sign_classes": len(TWO_HAND_LEXICON),
        "num_total_outputs": num_dual_classes,
        "total_samples": int(len(X)),
        "classes": dual_model.class_glosses,
        "train_history": history,
        "confusion_matrix": cm,
        "top_confusions": _top_confusion_pairs(cm, dual_model.class_glosses, top_k=10),
        "architecture": {
            "name": "CSLDualConvNet (PyTorch 200D Dual-Hand 1D-CNN + SE + Residual MLP)",
            "input_dim": 200,
            "reshaped_input": "25 x 8",
            "parameter_count": dual_model.parameter_count,
        },
    }
    return dual_model, dual_metrics


def train_fingerspell_model(
    samples_per_class: int = 140,
    epochs: int = 44,
    batch_size: int = 128,
    lr: float = 0.0028,
    seed: int = 202,
    fs_weights_path: Path = FINGERSPELL_WEIGHTS_PATH,
) -> tuple[CSLConvNet, dict[str, Any]]:
    """Train the 90D independent 26-letter Chinese fingerspelling (A-Z) PyTorch GPU model."""
    t0 = time.perf_counter()
    X, y = build_single_hand_dataset(FINGERSPELL_LEXICON, samples_per_class=samples_per_class, seed=seed)
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=seed, stratify=y
    )

    fs_model = CSLConvNet(
        input_dim=90,
        seq_len=15,
        in_channels=6,
        c1=48,
        c2=96,
        num_classes=len(FINGERSPELL_LEXICON),
        seed=seed,
    )
    fs_model.class_ids = [s["id"] for s in FINGERSPELL_LEXICON]
    fs_model.class_glosses = [s["gloss"] for s in FINGERSPELL_LEXICON]
    fs_model.class_categories = [s["category"] for s in FINGERSPELL_LEXICON]

    history = fs_model.fit(
        X_train, y_train, X_val, y_val,
        epochs=epochs, batch_size=batch_size, lr=lr, seed=seed,
    )

    X_val_std = fs_model.standardize(X_val)
    _, val_probs = fs_model.forward(X_val_std)
    val_preds = np.argmax(val_probs, axis=1)

    accuracy = float(np.mean(val_preds == y_val))
    macro_f1 = float(f1_score(y_val, val_preds, average="macro"))
    cm = confusion_matrix(y_val, val_preds, labels=list(range(len(FINGERSPELL_LEXICON)))).tolist()

    sample_lms = [np.asarray(s["canonical_landmarks"], dtype=np.float32) for s in FINGERSPELL_LEXICON]
    fs_model.predict_landmarks(sample_lms[0])
    t_lat0 = time.perf_counter()
    for lm in sample_lms:
        fs_model.predict_landmarks(lm)
    avg_latency_ms = round(((time.perf_counter() - t_lat0) * 1000.0) / len(sample_lms), 3)

    fs_weights_path.parent.mkdir(parents=True, exist_ok=True)
    fs_model.save(fs_weights_path)

    fs_metrics = {
        "accuracy": round(accuracy, 4),
        "macro_f1": round(macro_f1, 4),
        "avg_latency_ms": avg_latency_ms,
        "train_duration_s": round(time.perf_counter() - t0, 2),
        "num_classes": len(FINGERSPELL_LEXICON),
        "total_samples": int(len(X)),
        "classes": fs_model.class_glosses,
        "train_history": history,
        "confusion_matrix": cm,
        "top_confusions": _top_confusion_pairs(cm, fs_model.class_glosses, top_k=10),
        "architecture": {
            "name": "CSLFingerspellNet (PyTorch 90D 26-Letter 1D-CNN + SE + Residual MLP)",
            "input_dim": 90,
            "reshaped_input": "15 x 6",
            "parameter_count": fs_model.parameter_count,
        },
    }
    return fs_model, fs_metrics


def train_and_save(
    samples_per_class: int = 160,
    epochs: int = 50,
    batch_size: int = 128,
    lr: float = 0.0025,
    seed: int = 42,
    weights_path: Path = WEIGHTS_PATH,
    dual_weights_path: Path = DUAL_WEIGHTS_PATH,
    fs_weights_path: Path = FINGERSPELL_WEIGHTS_PATH,
    metrics_path: Path = METRICS_PATH,
) -> tuple[CSLConvNet, dict[str, Any]]:
    """Train all 3 branches (66 single + 134 dual + 26 fingerspelling) on CUDA GPU and save artifacts."""
    t_start = time.perf_counter()
    device_info = get_compute_device_info()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    # 1. Single-Hand 66-class branch
    X, y = build_single_hand_dataset(CSL_LEXICON, samples_per_class=samples_per_class, seed=seed)
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=seed, stratify=y
    )

    model = CSLConvNet(
        input_dim=90,
        seq_len=15,
        in_channels=6,
        c1=64,
        c2=128,
        num_classes=len(CSL_LEXICON),
        seed=seed,
    )
    model.class_ids = [s["id"] for s in CSL_LEXICON]
    model.class_glosses = [s["gloss"] for s in CSL_LEXICON]
    model.class_categories = [s["category"] for s in CSL_LEXICON]

    history = model.fit(
        X_train, y_train, X_val, y_val,
        epochs=epochs, batch_size=batch_size, lr=lr, seed=seed,
    )

    X_val_std = model.standardize(X_val)
    _, val_probs = model.forward(X_val_std)
    val_preds = np.argmax(val_probs, axis=1)

    accuracy = float(np.mean(val_preds == y_val))
    macro_f1 = float(f1_score(y_val, val_preds, average="macro"))
    cm = confusion_matrix(y_val, val_preds, labels=list(range(len(CSL_LEXICON)))).tolist()

    sample_lms = [np.asarray(s["canonical_landmarks"], dtype=np.float32) for s in CSL_LEXICON[:40]]
    model.predict_landmarks(sample_lms[0])
    t_lat0 = time.perf_counter()
    for lm in sample_lms:
        model.predict_landmarks(lm)
    avg_latency_ms = round(((time.perf_counter() - t_lat0) * 1000.0) / len(sample_lms), 3)

    # 2. Dual-Hand 134+1 branch
    _, dual_metrics = train_dual_hand_model(
        samples_per_class=120,
        epochs=52,
        batch_size=batch_size,
        lr=lr,
        seed=seed + 66,
        dual_weights_path=dual_weights_path,
    )

    # 3. Independent 26-letter Chinese Fingerspelling branch
    _, fs_metrics = train_fingerspell_model(
        samples_per_class=140,
        epochs=44,
        batch_size=batch_size,
        lr=0.0028,
        seed=seed + 160,
        fs_weights_path=fs_weights_path,
    )

    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2)
        if torch.cuda.is_available()
        else 0.0
    )
    train_duration_s = round(time.perf_counter() - t_start, 2)

    total_params = (
        model.parameter_count
        + int(dual_metrics["architecture"]["parameter_count"])
        + int(fs_metrics["architecture"]["parameter_count"])
    )

    metrics: dict[str, Any] = {
        "accuracy": round(accuracy, 4),
        "macro_f1": round(macro_f1, 4),
        "avg_latency_ms": avg_latency_ms,
        "train_duration_s": train_duration_s,
        "num_classes": len(CSL_LEXICON),
        "num_dual_classes": len(TWO_HAND_LEXICON),
        "num_fingerspell_classes": len(FINGERSPELL_LEXICON),
        "core_lexicon_classes": len(CSL_LEXICON) + len(TWO_HAND_LEXICON),
        "total_lexicon_classes": len(CSL_LEXICON) + len(TWO_HAND_LEXICON) + len(FINGERSPELL_LEXICON),
        "total_samples": int(len(X)),
        "train_samples": int(len(X_train)),
        "val_samples": int(len(X_val)),
        "classes": [s["gloss"] for s in CSL_LEXICON],
        "train_history": history,
        "confusion_matrix": cm,
        "top_confusions": _top_confusion_pairs(cm, model.class_glosses, top_k=10),
        "dual_hand": dual_metrics,
        "fingerspell": fs_metrics,
        "compute": {
            **device_info,
            "peak_vram_mb": peak_vram_mb,
        },
        "architecture": {
            "name": "CSLConvNet Tri-Branch (PyTorch CUDA 1D-CNN + SE Attention + Residual MLP)",
            "input_dim": 90,
            "dual_input_dim": 200,
            "reshaped_input": "15 x 6 (单手/指拼) / 25 x 8 (双手)",
            "layers": [
                f"Single-Hand: 90D -> Conv1D(6->64->128)+BN+SE + ResidualMLP -> {len(CSL_LEXICON)} Classes",
                f"Dual-Hand: 200D -> Conv1D(8->96->192)+BN+SE + ResidualMLP -> {len(TWO_HAND_LEXICON)}+1 Classes",
                f"Fingerspelling: 90D -> Conv1D(6->48->96)+BN+SE + ResidualMLP -> {len(FINGERSPELL_LEXICON)} Letters (A-Z)",
                "Cosine Prototype Fusion for Few-Shot Single & Dual-Hand Enrollment",
            ],
            "parameter_count": total_params,
            "optimizer": "AdamW (lr=0.0025, weight_decay=3e-4, label_smoothing=0.04, CosineAnnealingLR)",
            "augmentation": "Left/Right Mirror + Hand-Order Swap + Per-Finger Anatomy + Monocular Z-Damping + 3D Jitter",
        },
    }

    weights_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(weights_path)
    metrics_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    return model, metrics


if __name__ == "__main__":
    _, eval_metrics = train_and_save()
    dm = eval_metrics["dual_hand"]
    fm = eval_metrics["fingerspell"]
    comp = eval_metrics["compute"]
    print(
        f"[CSLConvNet | {comp['device_name']}] 三分支联合训练完成 (耗时 {eval_metrics['train_duration_s']}s, Peak VRAM={comp['peak_vram_mb']}MB):\n"
        f"  单手 {eval_metrics['num_classes']} 词: Acc={eval_metrics['accuracy']*100:.2f}%, F1={eval_metrics['macro_f1']*100:.2f}%, {eval_metrics['avg_latency_ms']:.3f}ms\n"
        f"  双手 {dm['num_sign_classes']} 词+独立双姿: Acc={dm['accuracy']*100:.2f}%, F1={dm['macro_f1']*100:.2f}%, {dm['avg_latency_ms']:.3f}ms\n"
        f"  汉语指拼 {fm['num_classes']} 字母(A-Z): Acc={fm['accuracy']*100:.2f}%, F1={fm['macro_f1']*100:.2f}%, {fm['avg_latency_ms']:.3f}ms"
    )
