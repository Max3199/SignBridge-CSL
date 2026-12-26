"""
纯 NumPy 1D-CNN + Residual MLP 手语孤立词识别模型（ISLR）与少样本原型融合分类器。

参考依据：
- 周飞燕 (2017): 卷积神经网络局部连接、权值共享、池化降维与全连接分类机制。
- 关忠 (2026): ISLR 孤立词手语识别与可扩展手语词表。

网络架构 (输入 90D 几何特征 -> 重排为 15x6 空间-关节序列):
  Conv1D(6 -> 24, k=3, pad=1) + ReLU
  -> MaxPool1D(pool=2) [15 -> 7]
  -> Conv1D(24 -> 48, k=3, pad=1) + ReLU
  -> GlobalAvgPool1D [7 -> 1] (48D)
  + 0.5 * ResidualMLP(90 -> 48, ReLU)
  -> Dense(48 -> num_classes) -> Softmax
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from backend.ml.features import extract_hand_features, extract_two_hand_features


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exps = np.exp(shifted)
    return exps / (np.sum(exps, axis=-1, keepdims=True) + 1e-12)


class CSLConvNet:
    """Fast pure-NumPy 1D-CNN + Residual MLP with prototype-fusion few-shot enrollment."""

    def __init__(
        self,
        input_dim: int = 90,
        seq_len: int = 15,
        in_channels: int = 6,
        c1: int = 24,
        c2: int = 48,
        num_classes: int = 24,
        seed: int = 42,
    ) -> None:
        assert seq_len * in_channels == input_dim, "seq_len * in_channels must equal input_dim"
        self.input_dim = input_dim
        self.seq_len = seq_len
        self.in_channels = in_channels
        self.c1 = c1
        self.c2 = c2
        self.num_classes = num_classes

        rng = np.random.default_rng(seed)

        # Feature standardization stats
        self.feat_mean = np.zeros(input_dim, dtype=np.float32)
        self.feat_std = np.ones(input_dim, dtype=np.float32)

        # He initialization for ReLU layers
        self.params: dict[str, np.ndarray] = {
            "W_conv1": (rng.standard_normal((3 * in_channels, c1)) * np.sqrt(2.0 / (3 * in_channels))).astype(np.float32),
            "b_conv1": np.zeros(c1, dtype=np.float32),
            "W_conv2": (rng.standard_normal((3 * c1, c2)) * np.sqrt(2.0 / (3 * c1))).astype(np.float32),
            "b_conv2": np.zeros(c2, dtype=np.float32),
            "W_res": (rng.standard_normal((input_dim, c2)) * np.sqrt(2.0 / input_dim)).astype(np.float32),
            "b_res": np.zeros(c2, dtype=np.float32),
            "W_fc": (rng.standard_normal((c2, num_classes)) * np.sqrt(1.0 / c2)).astype(np.float32),
            "b_fc": np.zeros(num_classes, dtype=np.float32),
        }

        # Metadata for base classes
        self.class_ids: list[str] = []
        self.class_glosses: list[str] = []
        self.class_categories: list[str] = []

        # Unit-normalized class prototypes in standardized 90D space: shape (num_base, 90)
        self.base_prototypes: np.ndarray = np.zeros((num_classes, input_dim), dtype=np.float32)

        # Custom few-shot enrolled signs (instant inference without retraining)
        self.custom_signs: list[dict[str, Any]] = []

    @property
    def total_classes(self) -> int:
        return len(self.class_glosses) + len(self.custom_signs)

    def fit_standardizer(self, X: np.ndarray) -> None:
        self.feat_mean = X.mean(axis=0).astype(np.float32)
        std = X.std(axis=0).astype(np.float32)
        self.feat_std = np.where(std < 1e-5, 1.0, std).astype(np.float32)

    def standardize(self, X: np.ndarray) -> np.ndarray:
        return ((X - self.feat_mean) / self.feat_std).astype(np.float32)

    def compute_base_prototypes(self, X_std: np.ndarray, y: np.ndarray) -> None:
        protos = np.zeros((self.num_classes, self.input_dim), dtype=np.float32)
        for cls_idx in range(self.num_classes):
            mask = y == cls_idx
            if np.any(mask):
                vec = X_std[mask].mean(axis=0)
                norm = float(np.linalg.norm(vec))
                protos[cls_idx] = vec / (norm + 1e-8)
        self.base_prototypes = protos

    @staticmethod
    def _conv1d_forward(x: np.ndarray, W: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """x: (N, L, C_in), W: (3*C_in, C_out), b: (C_out,) -> out: (N, L, C_out)."""
        N, L, _ = x.shape
        x_pad = np.pad(x, ((0, 0), (1, 1), (0, 0)), mode="constant")
        col = np.concatenate([x_pad[:, 0:L, :], x_pad[:, 1 : L + 1, :], x_pad[:, 2 : L + 2, :]], axis=2)
        out = col @ W + b
        return out, col

    @staticmethod
    def _conv1d_backward(
        dout: np.ndarray, col: np.ndarray, W: np.ndarray, c_in: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        N, L, _ = dout.shape
        col_2d = col.reshape(-1, 3 * c_in)
        dout_2d = dout.reshape(-1, dout.shape[-1])
        dW = col_2d.T @ dout_2d
        db = dout_2d.sum(axis=0)

        dcol = (dout_2d @ W.T).reshape(N, L, 3 * c_in)
        dx_pad = np.zeros((N, L + 2, c_in), dtype=np.float32)
        dx_pad[:, 0:L, :] += dcol[:, :, 0:c_in]
        dx_pad[:, 1 : L + 1, :] += dcol[:, :, c_in : 2 * c_in]
        dx_pad[:, 2 : L + 2, :] += dcol[:, :, 2 * c_in : 3 * c_in]
        dx = dx_pad[:, 1 : L + 1, :]
        return dx, dW, db

    def forward(self, X_std: np.ndarray, return_cache: bool = False) -> Any:
        """Forward pass on standardized features X_std of shape (N, 90)."""
        N = X_std.shape[0]
        x_seq = X_std.reshape(N, self.seq_len, self.in_channels)

        # Conv1 + ReLU
        z1, col1 = self._conv1d_forward(x_seq, self.params["W_conv1"], self.params["b_conv1"])
        a1 = np.maximum(z1, 0.0)

        # MaxPool1D(2): take first 14 steps -> 7 pairs
        L_even = (self.seq_len // 2) * 2
        a1_pairs = a1[:, :L_even, :].reshape(N, L_even // 2, 2, self.c1)
        pool1 = np.max(a1_pairs, axis=2)  # (N, 7, c1)
        pool1_argmax = np.argmax(a1_pairs, axis=2)  # (N, 7, c1)

        # Conv2 + ReLU
        z2, col2 = self._conv1d_forward(pool1, self.params["W_conv2"], self.params["b_conv2"])
        a2 = np.maximum(z2, 0.0)

        # GlobalAvgPool1D
        gap = a2.mean(axis=1)  # (N, c2)

        # Residual MLP skip branch
        z_res = X_std @ self.params["W_res"] + self.params["b_res"]
        a_res = np.maximum(z_res, 0.0)

        # Fuse
        h = gap + 0.5 * a_res  # (N, c2)

        # Classifier head
        logits = h @ self.params["W_fc"] + self.params["b_fc"]
        probs = _softmax(logits)

        if not return_cache:
            return logits, probs

        cache = {
            "X_std": X_std,
            "col1": col1,
            "z1": z1,
            "pool1_argmax": pool1_argmax,
            "L_even": L_even,
            "col2": col2,
            "z2": z2,
            "z_res": z_res,
            "h": h,
        }
        return logits, probs, cache

    def backward(self, probs: np.ndarray, y: np.ndarray, cache: dict[str, Any], weight_decay: float = 1e-4) -> dict[str, np.ndarray]:
        N = probs.shape[0]
        dlogits = probs.copy()
        dlogits[np.arange(N), y] -= 1.0
        dlogits /= float(N)

        # FC head
        dW_fc = cache["h"].T @ dlogits + weight_decay * self.params["W_fc"]
        db_fc = dlogits.sum(axis=0)
        dh = dlogits @ self.params["W_fc"].T

        # Residual branch
        da_res = 0.5 * dh
        dz_res = da_res * (cache["z_res"] > 0.0)
        dW_res = cache["X_std"].T @ dz_res + weight_decay * self.params["W_res"]
        db_res = dz_res.sum(axis=0)

        # GlobalAvgPool1D backward
        L2 = cache["z2"].shape[1]
        da2 = np.repeat(dh[:, None, :], L2, axis=1) / float(L2)
        dz2 = da2 * (cache["z2"] > 0.0)

        # Conv2 backward
        dpool1, dW_conv2, db_conv2 = self._conv1d_backward(dz2, cache["col2"], self.params["W_conv2"], self.c1)
        dW_conv2 += weight_decay * self.params["W_conv2"]

        # MaxPool1D backward
        L_even = cache["L_even"]
        da1 = np.zeros((N, self.seq_len, self.c1), dtype=np.float32)
        da1_pairs = np.zeros((N, L_even // 2, 2, self.c1), dtype=np.float32)
        n_idx = np.arange(N)[:, None, None]
        l_idx = np.arange(L_even // 2)[None, :, None]
        c_idx = np.arange(self.c1)[None, None, :]
        da1_pairs[n_idx, l_idx, cache["pool1_argmax"], c_idx] = dpool1
        da1[:, :L_even, :] = da1_pairs.reshape(N, L_even, self.c1)

        dz1 = da1 * (cache["z1"] > 0.0)
        _, dW_conv1, db_conv1 = self._conv1d_backward(dz1, cache["col1"], self.params["W_conv1"], self.in_channels)
        dW_conv1 += weight_decay * self.params["W_conv1"]

        return {
            "W_conv1": dW_conv1.astype(np.float32),
            "b_conv1": db_conv1.astype(np.float32),
            "W_conv2": dW_conv2.astype(np.float32),
            "b_conv2": db_conv2.astype(np.float32),
            "W_res": dW_res.astype(np.float32),
            "b_res": db_res.astype(np.float32),
            "W_fc": dW_fc.astype(np.float32),
            "b_fc": db_fc.astype(np.float32),
        }

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        epochs: int = 35,
        batch_size: int = 64,
        lr: float = 0.004,
        weight_decay: float = 2e-4,
        seed: int = 42,
    ) -> dict[str, list[float]]:
        """Train 1D-CNN + Residual MLP with Adam optimizer."""
        self.fit_standardizer(X_train)
        X_tr = self.standardize(X_train)
        X_va = self.standardize(X_val)

        rng = np.random.default_rng(seed)
        m = {k: np.zeros_like(v) for k, v in self.params.items()}
        v = {k: np.zeros_like(val) for k, val in self.params.items()}
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        step = 0

        history: dict[str, list[float]] = {"epochs": [], "train_loss": [], "val_acc": []}
        N = X_tr.shape[0]

        for epoch in range(1, epochs + 1):
            perm = rng.permutation(N)
            epoch_loss = 0.0
            num_batches = 0

            # Cosine LR decay
            cur_lr = lr * (0.2 + 0.8 * 0.5 * (1.0 + np.cos(np.pi * (epoch - 1) / max(epochs, 1))))

            for start in range(0, N, batch_size):
                idx = perm[start : start + batch_size]
                xb, yb = X_tr[idx], y_train[idx]

                _, probs, cache = self.forward(xb, return_cache=True)
                loss = -float(np.mean(np.log(probs[np.arange(len(yb)), yb] + 1e-12)))
                epoch_loss += loss
                num_batches += 1

                grads = self.backward(probs, yb, cache, weight_decay=weight_decay)
                step += 1
                bc1 = 1.0 - beta1**step
                bc2 = 1.0 - beta2**step
                for k in self.params:
                    m[k] = beta1 * m[k] + (1.0 - beta1) * grads[k]
                    v[k] = beta2 * v[k] + (1.0 - beta2) * (grads[k] ** 2)
                    m_hat = m[k] / bc1
                    v_hat = v[k] / bc2
                    self.params[k] -= cur_lr * m_hat / (np.sqrt(v_hat) + eps)

            # Validation accuracy
            _, val_probs = self.forward(X_va, return_cache=False)
            val_preds = np.argmax(val_probs, axis=1)
            val_acc = float(np.mean(val_preds == y_val))

            history["epochs"].append(epoch)
            history["train_loss"].append(round(epoch_loss / max(num_batches, 1), 4))
            history["val_acc"].append(round(val_acc, 4))

        # Compute base prototypes in standardized feature space
        self.compute_base_prototypes(X_tr, y_train)
        return history

    def enroll_custom_sign(
        self,
        gloss: str,
        category: str,
        landmarks_samples: list[list[list[float]]],
        sign_id: str | None = None,
    ) -> dict[str, Any]:
        """Instant few-shot enrollment (single-hand 90D) using standardized prototype averaging."""
        if not landmarks_samples:
            raise ValueError("landmarks_samples must not be empty")
        feats = []
        for lm in landmarks_samples:
            f_vec, _ = extract_hand_features(lm)
            feats.append(self.standardize(f_vec[None, :])[0])
        return self._register_custom_prototype(gloss, category, feats, sign_id=sign_id, hand_mode="single")

    def enroll_custom_two_hand_sign(
        self,
        gloss: str,
        category: str,
        hands_samples: list[list[list[list[float]]]],
        sign_id: str | None = None,
    ) -> dict[str, Any]:
        """Instant few-shot enrollment (two-hand 200D) using standardized prototype averaging."""
        if not hands_samples:
            raise ValueError("hands_samples must not be empty")
        feats = []
        for pair in hands_samples:
            f_vec, _ = extract_two_hand_features(pair)
            feats.append(self.standardize(f_vec[None, :])[0])
        return self._register_custom_prototype(gloss, category, feats, sign_id=sign_id, hand_mode="two")

    def _register_custom_prototype(
        self,
        gloss: str,
        category: str,
        feats: list[np.ndarray],
        sign_id: str | None = None,
        hand_mode: str = "single",
    ) -> dict[str, Any]:
        proto = np.mean(np.stack(feats, axis=0), axis=0).astype(np.float32)
        proto /= float(np.linalg.norm(proto)) + 1e-8

        cid = sign_id or f"custom_{hand_mode}_{len(self.custom_signs) + 1}_{abs(hash(gloss)) % 10000}"
        for entry in self.custom_signs:
            if entry["gloss"] == gloss:
                entry["category"] = category
                entry["prototype"] = proto
                entry["hand_mode"] = hand_mode
                return entry

        entry = {
            "id": cid,
            "gloss": gloss,
            "category": category or "自定义手势",
            "hand_mode": hand_mode,
            "prototype": proto,
        }
        self.custom_signs.append(entry)
        return entry

    def _predict_from_features(
        self,
        feat_vec: np.ndarray,
        summary: dict[str, Any],
        t0: float,
        top_k: int = 3,
    ) -> dict[str, Any]:
        x_std = self.standardize(feat_vec[None, :])

        # 1D-CNN probabilities over base classes
        _, probs_cnn = self.forward(x_std, return_cache=False)
        p_cnn = probs_cnn[0]  # (num_base,)

        # Cosine-similarity prototype matching
        x_unit = x_std[0] / (float(np.linalg.norm(x_std[0])) + 1e-8)
        base_sims = self.base_prototypes @ x_unit  # (num_base,)

        # Fuse CNN + base prototype probabilities
        p_proto_base = _softmax(base_sims * 8.0)
        fused_base = 0.85 * p_cnn + 0.15 * p_proto_base

        candidates: list[dict[str, Any]] = []
        if self.custom_signs:
            custom_protos = np.stack([c["prototype"] for c in self.custom_signs], axis=0)
            custom_sims = custom_protos @ x_unit  # (num_custom,)

            # Exclude background class ("__other__") when checking if a custom sign dominates
            non_bg_mask = [cid != "__other__" for cid in self.class_ids]
            valid_base_sims = base_sims[non_bg_mask] if any(non_bg_mask) else base_sims

            all_sims = np.concatenate([base_sims, custom_sims])
            all_proto_probs = _softmax(all_sims * 10.0)
            max_custom_sim = float(np.max(custom_sims))
            max_base_sim = float(np.max(valid_base_sims))

            if max_custom_sim > max_base_sim - 0.02 and max_custom_sim > 0.76:
                scores_base = 0.30 * fused_base + 0.70 * all_proto_probs[: len(fused_base)]
                scores_custom = all_proto_probs[len(fused_base) :] * 1.45
            else:
                scores_base = 0.85 * fused_base + 0.15 * all_proto_probs[: len(fused_base)]
                scores_custom = all_proto_probs[len(fused_base) :] * 0.55

            combined = np.concatenate([scores_base, scores_custom])
            combined = combined / (float(np.sum(combined)) + 1e-12)

            for i in range(len(self.class_glosses)):
                candidates.append({
                    "id": self.class_ids[i],
                    "gloss": self.class_glosses[i],
                    "category": self.class_categories[i],
                    "confidence": float(combined[i]),
                })
            offset = len(self.class_glosses)
            for j, cs in enumerate(self.custom_signs):
                candidates.append({
                    "id": cs["id"],
                    "gloss": cs["gloss"],
                    "category": cs["category"],
                    "confidence": float(combined[offset + j]),
                })
        else:
            for i in range(len(self.class_glosses)):
                candidates.append({
                    "id": self.class_ids[i],
                    "gloss": self.class_glosses[i],
                    "category": self.class_categories[i],
                    "confidence": float(fused_base[i]),
                })

        candidates.sort(key=lambda item: item["confidence"], reverse=True)
        top_items = [
            {
                "id": c["id"],
                "gloss": c["gloss"],
                "confidence": round(c["confidence"], 4),
                "category": c["category"],
            }
            for c in candidates[:top_k]
        ]
        best = {
            "id": top_items[0]["id"],
            "gloss": top_items[0]["gloss"],
            "confidence": top_items[0]["confidence"],
        }
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return {
            "top_k": top_items,
            "best": best,
            "latency_ms": latency_ms,
            "feature_summary": summary,
        }

    def predict_landmarks(self, landmarks: np.ndarray | list[list[float]], top_k: int = 3) -> dict[str, Any]:
        """Run end-to-end 90D single-hand feature extraction + 1D-CNN & prototype fusion inference."""
        t0 = time.perf_counter()
        feat_vec, summary = extract_hand_features(landmarks)
        return self._predict_from_features(feat_vec, summary, t0=t0, top_k=top_k)

    def predict_two_hands(self, hands_landmarks: np.ndarray | list[list[list[float]]], top_k: int = 3) -> dict[str, Any]:
        """Run end-to-end 200D dual-hand feature extraction + 1D-CNN & prototype fusion inference."""
        t0 = time.perf_counter()
        feat_vec, summary = extract_two_hand_features(hands_landmarks)
        return self._predict_from_features(feat_vec, summary, t0=t0, top_k=top_k)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        meta = json.dumps(
            {
                "input_dim": self.input_dim,
                "seq_len": self.seq_len,
                "in_channels": self.in_channels,
                "c1": self.c1,
                "c2": self.c2,
                "num_classes": self.num_classes,
                "class_ids": self.class_ids,
                "class_glosses": self.class_glosses,
                "class_categories": self.class_categories,
            },
            ensure_ascii=False,
        )
        np.savez_compressed(
            path,
            meta=np.array(meta),
            feat_mean=self.feat_mean,
            feat_std=self.feat_std,
            base_prototypes=self.base_prototypes,
            **self.params,
        )

    @classmethod
    def load(cls, path: str | Path) -> "CSLConvNet":
        data = np.load(path, allow_pickle=False)
        meta = json.loads(str(data["meta"]))
        model = cls(
            input_dim=meta["input_dim"],
            seq_len=meta["seq_len"],
            in_channels=meta["in_channels"],
            c1=meta["c1"],
            c2=meta["c2"],
            num_classes=meta["num_classes"],
        )
        model.class_ids = list(meta["class_ids"])
        model.class_glosses = list(meta["class_glosses"])
        model.class_categories = list(meta["class_categories"])
        model.feat_mean = data["feat_mean"].astype(np.float32)
        model.feat_std = data["feat_std"].astype(np.float32)
        model.base_prototypes = data["base_prototypes"].astype(np.float32)
        for k in list(model.params.keys()):
            model.params[k] = data[k].astype(np.float32)
        return model
