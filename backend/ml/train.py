"""
1D-CNN 孤立词手语识别模型训练与评估脚本（含 Sim-to-Real 域随机化增强）。

针对真实摄像头（MediaPipe Hands）实拍场景的域随机化策略：
  1. 左右手与镜像随机翻转（50% 概率水平镜像 X -> 1 - X）
  2. 个体手部解剖学比例随机化（5 指指节长度独立抖动 ±16%，适配不同手型）
  3. 手指弯曲度与张角微扰（模拟真人做手势时的自然误差）
  4. 单目 Z 轴压缩与噪声扰动（模拟 MediaPipe 单目深度估计误差）
  5. 三维视角旋转（pitch/yaw/roll）、缩放、透视拉伸与关键点高斯抖动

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
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import train_test_split

from backend.ml.cnn_model import CSLConvNet
from backend.ml.features import extract_hand_features, extract_two_hand_features
from backend.ml.lexicon import CSL_LEXICON, TWO_HAND_LEXICON, _build_hand_landmarks

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = PROJECT_ROOT / "models"
WEIGHTS_PATH = MODELS_DIR / "csl_cnn_weights.npz"
DUAL_WEIGHTS_PATH = MODELS_DIR / "csl_dual_cnn_weights.npz"
METRICS_PATH = MODELS_DIR / "eval_metrics.json"


def _augment_landmarks(lm: np.ndarray, rng: np.random.Generator, mirror_prob: float = 0.5) -> np.ndarray:
    """
    Apply realistic webcam Sim-to-Real perturbations to a 21x3 hand skeleton:
      - 50% horizontal mirror (left-hand / right-hand / selfie flip invariance)
      - Random 3D rotation (pitch/yaw/roll)
      - Random isotropic & anisotropic scale (simulating slight aspect distortion)
      - Monocular Z compression & Z-sign flip / noise (real MediaPipe Z is shallow & noisy)
      - Random 2D translation + MediaPipe keypoint localization noise
    """
    pts = lm.copy().astype(np.float32)

    # 1. Left/Right hand & selfie mirror augmentation
    if float(rng.random()) < mirror_prob:
        pts[:, 0] = 1.0 - pts[:, 0]

    wrist = pts[0].copy()
    rel = pts - wrist

    # 2. Random 3D rotation (degrees) simulating real webcam posture & camera angle variation
    rx = math.radians(float(rng.normal(0.0, 18.0)))
    ry = math.radians(float(rng.normal(0.0, 22.0)))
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

    # 3. Scale + slight aspect anisotropy
    scale = float(rng.uniform(0.76, 1.26))
    aniso = np.array(
        [float(rng.uniform(0.90, 1.12)), float(rng.uniform(0.90, 1.12)), float(rng.uniform(0.25, 1.10))],
        dtype=np.float32,
    )
    rel = rel * scale * aniso

    # 4. Simulate MediaPipe monocular Z inversion or flatness
    z_mode = float(rng.random())
    if z_mode < 0.35:
        rel[:, 2] *= -1.0  # MediaPipe Z points toward camera (-Z)
    elif z_mode < 0.60:
        rel[:, 2] *= 0.15  # Very flat monocular depth estimate

    # 5. Random translation in camera frame
    shift = np.array(
        [float(rng.uniform(-0.14, 0.14)), float(rng.uniform(-0.14, 0.14)), float(rng.uniform(-0.04, 0.04))],
        dtype=np.float32,
    )
    out = rel + wrist + shift

    # 6. Realistic MediaPipe keypoint jitter
    noise = rng.normal(0.0, 0.012, size=out.shape).astype(np.float32)
    out = out + noise
    return out


def _sample_anatomical_variant(params: dict[str, Any], rng: np.random.Generator) -> np.ndarray:
    """Synthesize a fresh hand with randomized human anatomy (finger lengths, curls, spread)."""
    p = dict(params)
    # Randomize per-finger anatomical length (±15%)
    p["finger_length_scale"] = tuple(float(rng.uniform(0.85, 1.15)) for _ in range(5))
    # Natural human finger-curl imperfection
    base_curls = p["curls"]
    p["curls"] = tuple(
        float(np.clip(c + rng.normal(0.0, 0.085), 0.0, 1.0))
        for c in base_curls
    )
    # Spread & thumb abduction variation
    p["spread"] = float(np.clip(p.get("spread", 1.0) * rng.uniform(0.82, 1.18), 0.03, 2.2))
    p["thumb_abduction"] = float(np.clip(p.get("thumb_abduction", 0.7) + rng.normal(0.0, 0.10), 0.0, 1.0))
    # Moderate pitch/yaw variation (front/slightly turned palm)
    p["pitch"] = p.get("pitch", 0.0) + float(rng.normal(0.0, 10.0))
    p["yaw"] = p.get("yaw", 0.0) + float(rng.normal(0.0, 14.0))
    p["roll"] = p.get("roll", 0.0) + float(rng.normal(0.0, 8.0))
    return _build_hand_landmarks(**p)


def build_augmented_dataset(samples_per_class: int = 180, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """Generate (24 * samples_per_class, 90) Sim-to-Real augmented feature dataset."""
    rng = np.random.default_rng(seed)
    X_list: list[np.ndarray] = []
    y_list: list[int] = []

    for cls_idx, sign in enumerate(CSL_LEXICON):
        canonical = np.asarray(sign["canonical_landmarks"], dtype=np.float32)
        frames = [np.asarray(f, dtype=np.float32) for f in sign["frames"]]
        source_pool = [canonical] + frames
        base_params = sign.get("_params")

        for s_i in range(samples_per_class):
            if s_i == 0:
                lm = canonical
            elif s_i == 1:
                # Mirrored canonical
                lm = canonical.copy()
                lm[:, 0] = 1.0 - lm[:, 0]
            elif base_params is not None and s_i % 2 == 0:
                # Full anatomical domain randomization + webcam perturbation
                anat_lm = _sample_anatomical_variant(base_params, rng)
                lm = _augment_landmarks(anat_lm, rng, mirror_prob=0.5)
            else:
                base_lm = source_pool[int(rng.integers(0, len(source_pool)))]
                lm = _augment_landmarks(base_lm, rng, mirror_prob=0.5)
            feat, _ = extract_hand_features(lm)
            X_list.append(feat)
            y_list.append(cls_idx)

    X = np.stack(X_list, axis=0).astype(np.float32)
    y = np.asarray(y_list, dtype=np.int64)
    return X, y


def _augment_two_hands(
    pair_lm: np.ndarray,
    rng: np.random.Generator,
    mirror_prob: float = 0.5,
) -> np.ndarray:
    """
    Apply realistic paired Sim-to-Real webcam perturbations to two hands (2, 21, 3):
      - Joint horizontal mirror (swaps left/right screen placement coherently)
      - Joint global scale & translation + independent subtle per-hand jitter/rotation
      - Independent spacing perturbation (hands slightly closer or farther apart)
    """
    h0 = pair_lm[0].copy().astype(np.float32)
    h1 = pair_lm[1].copy().astype(np.float32)

    if float(rng.random()) < mirror_prob:
        h0[:, 0] = 1.0 - h0[:, 0]
        h1[:, 0] = 1.0 - h1[:, 0]

    # Joint camera shift & spacing jitter
    global_dx = float(rng.uniform(-0.10, 0.10))
    global_dy = float(rng.uniform(-0.10, 0.10))
    spacing_scale = float(rng.uniform(0.75, 1.32))
    mid_x = 0.5 * (float(h0[0, 0]) + float(h1[0, 0]))
    mid_y = 0.5 * (float(h0[0, 1]) + float(h1[0, 1]))

    def _jitter_one(pts: np.ndarray) -> np.ndarray:
        wrist = pts[0].copy()
        rel = pts - wrist
        rx = math.radians(float(rng.normal(0.0, 12.0)))
        ry = math.radians(float(rng.normal(0.0, 15.0)))
        rz = math.radians(float(rng.normal(0.0, 9.5)))
        cx, sx = math.cos(rx), math.sin(rx)
        cy, sy = math.cos(ry), math.sin(ry)
        cz, sz = math.cos(rz), math.sin(rz)
        R = (
            np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
            @ np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float32)
            @ np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], dtype=np.float32)
        )
        rel = rel @ R.T
        scale = float(rng.uniform(0.82, 1.20))
        rel = rel * scale
        z_mode = float(rng.random())
        if z_mode < 0.35:
            rel[:, 2] *= -1.0
        elif z_mode < 0.60:
            rel[:, 2] *= 0.15

        new_wx = mid_x + (float(wrist[0]) - mid_x) * spacing_scale + global_dx + float(rng.normal(0.0, 0.025))
        new_wy = mid_y + (float(wrist[1]) - mid_y) * spacing_scale + global_dy + float(rng.normal(0.0, 0.025))
        new_wrist = np.array([new_wx, new_wy, float(wrist[2])], dtype=np.float32)
        out = rel + new_wrist + rng.normal(0.0, 0.010, size=rel.shape).astype(np.float32)
        return out

    ah0 = _jitter_one(h0)
    ah1 = _jitter_one(h1)
    # Randomly swap order in array to verify/enforce order invariance
    if float(rng.random()) < 0.5:
        return np.stack([ah1, ah0], axis=0)
    return np.stack([ah0, ah1], axis=0)


def build_two_hand_dataset(samples_per_class: int = 160, seed: int = 108) -> tuple[np.ndarray, np.ndarray]:
    """
    Generate (9 * samples_per_class, 200) Sim-to-Real augmented dual-hand feature dataset:
      - Classes 0..7: 8 dedicated two-hand CSL signs
      - Class 8 ("__other__"): non-bimanual random pairs of single-hand signs (so independent
        single-hand gestures performed with 2 hands in frame fall back cleanly to per-hand recognition).
    """
    rng = np.random.default_rng(seed)
    X_list: list[np.ndarray] = []
    y_list: list[int] = []

    for cls_idx, sign in enumerate(TWO_HAND_LEXICON):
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

    # Class len(TWO_HAND_LEXICON): "__other__" (non-bimanual independent single-hand pairs)
    # Dynamically exclude all symmetric & asymmetric single-hand pairs that match any of the 60 two-hand signs!
    other_cls = len(TWO_HAND_LEXICON)
    # Single-hand IDs that are NOT symmetric two-hand signs (e.g. horizontal/downward/diagonal variants not doubled)
    used_symmetric_ids = {
        "tengtong", "num_5", "bangzhu", "nihao", "num_2", "qingwen", "num_1", "meiguanxi",
        "weixian", "wo", "chifan", "xuyao", "xuexi", "duibuqi", "zaijian", "shui",
        "zaoan", "jintian", "xiexie", "kaixin", "buhao", "yiyuan", "num_3", "num_8",
        "jia", "num_9", "num_7", "num_4",
    }
    # Asymmetric single-hand ID pairs used by our 32 asymmetric two-hand signs
    used_asym_pairs = {
        frozenset({"meiguanxi", "nihao"}),
        frozenset({"meiguanxi", "tengtong"}),
        frozenset({"tengtong", "nihao"}),
        frozenset({"num_5", "bangzhu"}),
        frozenset({"meiguanxi", "shuijiao"}),
        frozenset({"nihao", "zainali"}),
        frozenset({"nihao", "qingwen"}),
        frozenset({"nihao", "num_1"}),
        frozenset({"num_5", "tengtong"}),
        frozenset({"meiguanxi", "num_1"}),
        frozenset({"meiguanxi", "duibuqi"}),
        frozenset({"meiguanxi", "chifan"}),
        frozenset({"meiguanxi", "num_2"}),
        frozenset({"meiguanxi", "wo"}),
        frozenset({"meiguanxi", "qingwen"}),
        frozenset({"meiguanxi", "xuexi"}),
        frozenset({"nihao", "num_5"}),
        frozenset({"nihao", "xuexi"}),
        frozenset({"meiguanxi", "bangzhu"}),
        frozenset({"tengtong", "num_1"}),
        frozenset({"num_5", "jintian"}),
        frozenset({"num_5", "qingwen"}),
        frozenset({"bangzhu", "tengtong"}),
        frozenset({"bangzhu", "chifan"}),
        frozenset({"bangzhu", "num_2"}),
        frozenset({"bangzhu", "xuyao"}),
        frozenset({"nihao", "bangzhu"}),
        frozenset({"meiguanxi", "ta"}),
        frozenset({"num_5", "weixian"}),
    }
    non_bi_pool = [s for s in CSL_LEXICON if s["id"] not in used_symmetric_ids]

    n_other = int(samples_per_class * 2.5)
    for s_i in range(n_other):
        if s_i % 6 == 0 and non_bi_pool:
            s_a = non_bi_pool[int(rng.integers(0, len(non_bi_pool)))]
            s_b = s_a
        else:
            for _ in range(12):
                i_a = int(rng.integers(0, len(CSL_LEXICON)))
                i_b = int(rng.integers(0, len(CSL_LEXICON) - 1))
                if i_b >= i_a:
                    i_b += 1
                s_a = CSL_LEXICON[i_a]
                s_b = CSL_LEXICON[i_b]
                if frozenset({s_a["id"], s_b["id"]}) not in used_asym_pairs:
                    break

        lm_a = _augment_landmarks(np.asarray(s_a["canonical_landmarks"], dtype=np.float32), rng, mirror_prob=0.5)
        lm_b = _augment_landmarks(np.asarray(s_b["canonical_landmarks"], dtype=np.float32), rng, mirror_prob=0.5)
        lm_a = lm_a.copy()
        lm_b = lm_b.copy()
        lm_a[:, 0] = lm_a[:, 0] - lm_a[0, 0] + float(rng.uniform(0.18, 0.40))
        lm_b[:, 0] = lm_b[:, 0] - lm_b[0, 0] + float(rng.uniform(0.60, 0.82))
        lm_a[:, 1] = lm_a[:, 1] - lm_a[0, 1] + float(rng.uniform(0.50, 0.82))
        lm_b[:, 1] = lm_b[:, 1] - lm_b[0, 1] + float(rng.uniform(0.50, 0.82))
        pair = np.stack([lm_a, lm_b], axis=0)
        feat, _ = extract_two_hand_features(pair)
        X_list.append(feat)
        y_list.append(other_cls)

    X = np.stack(X_list, axis=0).astype(np.float32)
    y = np.asarray(y_list, dtype=np.int64)
    return X, y


def train_dual_hand_model(
    samples_per_class: int = 120,
    epochs: int = 48,
    batch_size: int = 64,
    lr: float = 0.004,
    seed: int = 108,
    dual_weights_path: Path = DUAL_WEIGHTS_PATH,
) -> tuple[CSLConvNet, dict[str, Any]]:
    """Train the 200D dual-hand 1D-CNN model and return (model, dual_metrics)."""
    t0 = time.perf_counter()
    X, y = build_two_hand_dataset(samples_per_class=samples_per_class, seed=seed)
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=seed, stratify=y
    )

    num_dual_classes = len(TWO_HAND_LEXICON) + 1  # 60 two-hand signs + 1 "__other__"
    dual_model = CSLConvNet(
        input_dim=200,
        seq_len=25,
        in_channels=8,
        c1=48,
        c2=96,
        num_classes=num_dual_classes,
        seed=seed,
    )
    dual_model.class_ids = [s["id"] for s in TWO_HAND_LEXICON] + ["__other__"]
    dual_model.class_glosses = [s["gloss"] for s in TWO_HAND_LEXICON] + ["独立双姿"]
    dual_model.class_categories = [s["category"] for s in TWO_HAND_LEXICON] + ["非组合双手"]

    history = dual_model.fit(
        X_train,
        y_train,
        X_val,
        y_val,
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        seed=seed,
    )

    X_val_std = dual_model.standardize(X_val)
    _, val_probs = dual_model.forward(X_val_std, return_cache=False)
    val_preds = np.argmax(val_probs, axis=1)

    accuracy = float(np.mean(val_preds == y_val))
    macro_f1 = float(f1_score(y_val, val_preds, average="macro"))
    cm = confusion_matrix(y_val, val_preds, labels=list(range(num_dual_classes))).tolist()

    sample_pairs = [np.asarray(s["canonical_hands"], dtype=np.float32) for s in TWO_HAND_LEXICON]
    t_lat0 = time.perf_counter()
    repeats = 3
    for _ in range(repeats):
        for pair in sample_pairs:
            dual_model.predict_two_hands(pair)
    avg_latency_ms = round(((time.perf_counter() - t_lat0) * 1000.0) / (repeats * len(sample_pairs)), 3)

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
        "architecture": {
            "name": "CSLDualConvNet (200D Order-Invariant Dual-Hand 1D-CNN + Residual MLP)",
            "input_dim": 200,
            "reshaped_input": "25 x 8",
            "parameter_count": int(sum(int(v.size) for v in dual_model.params.values())),
        },
    }
    return dual_model, dual_metrics


def train_and_save(
    samples_per_class: int = 140,
    epochs: int = 48,
    batch_size: int = 64,
    lr: float = 0.004,
    seed: int = 42,
    weights_path: Path = WEIGHTS_PATH,
    dual_weights_path: Path = DUAL_WEIGHTS_PATH,
    metrics_path: Path = METRICS_PATH,
) -> tuple[CSLConvNet, dict[str, Any]]:
    """Train both single-hand (90D) and dual-hand (200D) CSLConvNet models and save artifacts."""
    t_start = time.perf_counter()
    X, y = build_augmented_dataset(samples_per_class=samples_per_class, seed=seed)

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=seed, stratify=y
    )

    model = CSLConvNet(
        input_dim=90,
        seq_len=15,
        in_channels=6,
        c1=48,
        c2=96,
        num_classes=len(CSL_LEXICON),
        seed=seed,
    )
    model.class_ids = [s["id"] for s in CSL_LEXICON]
    model.class_glosses = [s["gloss"] for s in CSL_LEXICON]
    model.class_categories = [s["category"] for s in CSL_LEXICON]

    history = model.fit(
        X_train,
        y_train,
        X_val,
        y_val,
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        seed=seed,
    )

    # Validation metrics
    X_val_std = model.standardize(X_val)
    _, val_probs = model.forward(X_val_std, return_cache=False)
    val_preds = np.argmax(val_probs, axis=1)

    accuracy = float(np.mean(val_preds == y_val))
    macro_f1 = float(f1_score(y_val, val_preds, average="macro"))
    cm = confusion_matrix(y_val, val_preds, labels=list(range(len(CSL_LEXICON)))).tolist()

    # Measure real single-sample end-to-end inference latency (feature extraction + CNN)
    sample_lms = [np.asarray(s["canonical_landmarks"], dtype=np.float32) for s in CSL_LEXICON]
    t_lat0 = time.perf_counter()
    repeats = 3
    for _ in range(repeats):
        for lm in sample_lms:
            model.predict_landmarks(lm)
    avg_latency_ms = round(((time.perf_counter() - t_lat0) * 1000.0) / (repeats * len(sample_lms)), 3)

    # Train companion dual-hand 200D 1D-CNN model
    _, dual_metrics = train_dual_hand_model(
        samples_per_class=120,
        epochs=48,
        batch_size=batch_size,
        lr=lr,
        seed=seed + 66,
        dual_weights_path=dual_weights_path,
    )

    train_duration_s = round(time.perf_counter() - t_start, 2)

    metrics: dict[str, Any] = {
        "accuracy": round(accuracy, 4),
        "macro_f1": round(macro_f1, 4),
        "avg_latency_ms": avg_latency_ms,
        "train_duration_s": train_duration_s,
        "num_classes": len(CSL_LEXICON),
        "num_dual_classes": len(TWO_HAND_LEXICON),
        "total_lexicon_classes": len(CSL_LEXICON) + len(TWO_HAND_LEXICON),
        "total_samples": int(len(X)),
        "train_samples": int(len(X_train)),
        "val_samples": int(len(X_val)),
        "classes": [s["gloss"] for s in CSL_LEXICON],
        "train_history": history,
        "confusion_matrix": cm,
        "dual_hand": dual_metrics,
        "architecture": {
            "name": "CSLConvNet (单手 90D + 双手 200D 双分支 1D-CNN + Residual MLP)",
            "input_dim": 90,
            "dual_input_dim": 200,
            "reshaped_input": "15 x 6 (单手) / 25 x 8 (双手)",
            "layers": [
                f"Single-Hand: 90D -> Conv1D(6->48->96) + ResidualMLP -> {len(CSL_LEXICON)} Classes",
                f"Dual-Hand: 200D (Mean+Diff+Inter-Hand 20D) -> Conv1D(8->48->96) + ResidualMLP -> {len(TWO_HAND_LEXICON)}+1 Classes",
                "Cosine Prototype Fusion for Few-Shot Single & Dual-Hand Enrollment",
            ],
            "parameter_count": int(sum(int(v.size) for v in model.params.values()))
            + int(dual_metrics["architecture"]["parameter_count"]),
            "optimizer": "Adam (lr=0.004, weight_decay=2e-4)",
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
    print(
        f"[CSLConvNet] 单双手联合训练完成: "
        f"单手={eval_metrics['num_classes']}类 (Acc={eval_metrics['accuracy']*100:.2f}%, F1={eval_metrics['macro_f1']*100:.2f}%, {eval_metrics['avg_latency_ms']:.3f}ms) | "
        f"双手={dm['num_sign_classes']}类+独立双姿 (Acc={dm['accuracy']*100:.2f}%, F1={dm['macro_f1']*100:.2f}%, {dm['avg_latency_ms']:.3f}ms) | "
        f"总耗时={eval_metrics['train_duration_s']}s"
    )
