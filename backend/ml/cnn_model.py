"""
PyTorch CUDA GPU 加速 1D-CNN + SE 通道注意力 + Residual MLP 手语孤立词识别模型（ISLR）
与余弦原型融合少样本分类器（自动检测 NVIDIA CUDA GPU，无独显时无缝回退 CPU）。

参考依据：
- 周飞燕 (2017): 卷积神经网络局部连接、权值共享、池化降维与全连接分类机制。
- 关忠 (2026): ISLR 孤立词手语识别与可扩展手语词表。

网络架构（PyTorch GPU 加速）：
  1. 空间-关节卷积分支:
       Input (B, C_in, L)
       -> Conv1d(C_in -> c1, k=3, pad=1) + BatchNorm1d + GELU
       -> Conv1d(c1 -> c2, k=3, pad=1) + BatchNorm1d + GELU
       -> Squeeze-and-Excitation (SE) 通道注意力加权
       -> DualPool (GlobalAvgPool + GlobalMaxPool) -> Linear(2*c2 -> c2) + GELU
  2. 全局几何残差分支 (Residual MLP):
       Input (B, input_dim)
       -> Linear(input_dim -> c2) + LayerNorm + GELU + Dropout(0.12)
       -> Linear(c2 -> c2) + GELU
  3. 特征融合与分类头:
       h = conv_feat + 0.65 * res_feat
       -> Dropout(0.10) -> Linear(c2 -> num_classes) -> Softmax
  4. 余弦原型少样本增量分支:
       支持 5 帧即时注册单手 / 双手 / 指拼自定义手势，无需重新训练。
"""

from __future__ import annotations

import copy
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from backend.ml.features import compute_motion_energy, extract_hand_features, extract_two_hand_features


def get_compute_device_info() -> dict[str, Any]:
    """Return runtime PyTorch compute device details (CUDA GPU or CPU fallback)."""
    cuda_ok = bool(torch.cuda.is_available())
    if cuda_ok:
        idx = torch.cuda.current_device()
        props = torch.cuda.get_device_properties(idx)
        return {
            "device": f"cuda:{idx}",
            "device_type": "cuda",
            "device_name": torch.cuda.get_device_name(idx),
            "total_vram_mb": round(props.total_memory / (1024 * 1024), 1),
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda or "unknown",
        }
    return {
        "device": "cpu",
        "device_type": "cpu",
        "device_name": "CPU (PyTorch Fallback)",
        "total_vram_mb": 0.0,
        "torch_version": torch.__version__,
        "cuda_version": None,
    }


def _softmax_np(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exps = np.exp(shifted)
    return exps / (np.sum(exps, axis=-1, keepdims=True) + 1e-12)


class _CSLBackbone(nn.Module):
    """PyTorch 1D-CNN + BatchNorm + SE Channel Attention + Residual MLP backbone."""

    def __init__(
        self,
        input_dim: int,
        seq_len: int,
        in_channels: int,
        c1: int,
        c2: int,
        num_classes: int,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.seq_len = seq_len
        self.in_channels = in_channels
        self.c1 = c1
        self.c2 = c2
        self.num_classes = num_classes

        # Conv1D spatial-joint branch (GroupNorm avoids BatchNorm Sim-to-Real OOD drift on real webcams!)
        self.conv1 = nn.Conv1d(in_channels, c1, kernel_size=3, padding=1)
        self.bn1 = nn.GroupNorm(num_groups=8, num_channels=c1)
        self.conv2 = nn.Conv1d(c1, c2, kernel_size=3, padding=1)
        self.bn2 = nn.GroupNorm(num_groups=8, num_channels=c2)

        # Squeeze-and-Excitation channel attention
        se_hidden = max(16, c2 // 4)
        self.se = nn.Sequential(
            nn.Linear(c2, se_hidden),
            nn.GELU(),
            nn.Linear(se_hidden, c2),
            nn.Sigmoid(),
        )
        self.conv_proj = nn.Sequential(
            nn.Linear(c2 * 2, c2),
            nn.LayerNorm(c2),
            nn.GELU(),
        )

        # Residual global geometry MLP branch
        self.res_mlp = nn.Sequential(
            nn.Linear(input_dim, c2),
            nn.LayerNorm(c2),
            nn.GELU(),
            nn.Dropout(0.12),
            nn.Linear(c2, c2),
            nn.LayerNorm(c2),
            nn.GELU(),
        )

        self.head_drop = nn.Dropout(0.10)
        self.fc = nn.Linear(c2, num_classes)

    def forward(self, x_std: torch.Tensor) -> torch.Tensor:
        # x_std: (B, input_dim) -> (B, L, C_in) -> (B, C_in, L)
        b = x_std.shape[0]
        x_seq = x_std.view(b, self.seq_len, self.in_channels).transpose(1, 2)

        h1 = F.gelu(self.bn1(self.conv1(x_seq)))
        h2 = F.gelu(self.bn2(self.conv2(h1)))

        # SE channel weighting
        gap = h2.mean(dim=-1)
        gmp = h2.amax(dim=-1)
        se_w = self.se(gap).unsqueeze(-1)
        h2_att = h2 * se_w

        gap_att = h2_att.mean(dim=-1)
        gmp_att = h2_att.amax(dim=-1)
        conv_feat = self.conv_proj(torch.cat([gap_att, gmp_att], dim=-1))

        res_feat = self.res_mlp(x_std)
        fused = conv_feat + 0.65 * res_feat
        return self.fc(self.head_drop(fused))


class CSLConvNet:
    """GPU-accelerated PyTorch 1D-CNN + SE + Residual MLP with prototype-fusion few-shot enrollment."""

    def __init__(
        self,
        input_dim: int = 90,
        seq_len: int = 15,
        in_channels: int = 6,
        c1: int = 64,
        c2: int = 128,
        num_classes: int = 66,
        seed: int = 42,
        device: str | None = None,
    ) -> None:
        assert seq_len * in_channels == input_dim, "seq_len * in_channels must equal input_dim"
        self.input_dim = input_dim
        self.seq_len = seq_len
        self.in_channels = in_channels
        self.c1 = c1
        self.c2 = c2
        self.num_classes = num_classes

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.net = _CSLBackbone(
            input_dim=input_dim,
            seq_len=seq_len,
            in_channels=in_channels,
            c1=c1,
            c2=c2,
            num_classes=num_classes,
        ).to(self.device)
        self.net.eval()

        # Feature standardization stats (kept in float32 numpy for fast preprocessing)
        self.feat_mean = np.zeros(input_dim, dtype=np.float32)
        self.feat_std = np.ones(input_dim, dtype=np.float32)

        # Metadata for base classes
        self.class_ids: list[str] = []
        self.class_glosses: list[str] = []
        self.class_categories: list[str] = []

        # Unit-normalized class prototypes in standardized feature space
        self.base_prototypes: np.ndarray = np.zeros((num_classes, input_dim), dtype=np.float32)

        # Custom few-shot enrolled signs (instant inference without retraining)
        self.custom_signs: list[dict[str, Any]] = []

    @property
    def total_classes(self) -> int:
        return len(self.class_glosses) + len(self.custom_signs)

    @property
    def parameter_count(self) -> int:
        return int(sum(p.numel() for p in self.net.parameters()))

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

    def forward(self, X_std: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Run batched inference on standardized numpy array (N, input_dim) -> (logits, probs)."""
        self.net.eval()
        with torch.inference_mode():
            t_in = torch.from_numpy(np.ascontiguousarray(X_std, dtype=np.float32)).to(self.device)
            logits_t = self.net(t_in)
            probs_t = F.softmax(logits_t, dim=-1)
            return logits_t.detach().cpu().numpy(), probs_t.detach().cpu().numpy()

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        epochs: int = 45,
        batch_size: int = 128,
        lr: float = 0.0025,
        weight_decay: float = 3e-4,
        label_smoothing: float = 0.02,
        seed: int = 42,
    ) -> dict[str, Any]:
        """Train PyTorch 1D-CNN + SE + Residual MLP on CUDA GPU (or CPU fallback)."""
        torch.manual_seed(seed)
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(seed)
            torch.cuda.reset_peak_memory_stats(self.device)

        self.fit_standardizer(X_train)
        X_tr = self.standardize(X_train)
        X_va = self.standardize(X_val)

        # Keep full tensor datasets resident on GPU for zero host-to-device bottleneck!
        x_tr_t = torch.from_numpy(X_tr).to(self.device)
        y_tr_t = torch.from_numpy(y_train.astype(np.int64)).to(self.device)
        x_va_t = torch.from_numpy(X_va).to(self.device)
        y_va_t = torch.from_numpy(y_val.astype(np.int64)).to(self.device)

        optimizer = torch.optim.AdamW(self.net.parameters(), lr=lr, weight_decay=weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1), eta_min=lr * 0.06)
        criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)

        history: dict[str, list[float]] = {"epochs": [], "train_loss": [], "val_acc": []}
        n_samples = x_tr_t.shape[0]
        best_val_acc = -1.0
        best_state = copy.deepcopy(self.net.state_dict())

        gen = torch.Generator(device=self.device)
        gen.manual_seed(seed)

        for epoch in range(1, epochs + 1):
            self.net.train()
            perm = torch.randperm(n_samples, generator=gen, device=self.device)
            epoch_loss = 0.0
            num_batches = 0

            for start in range(0, n_samples, batch_size):
                idx = perm[start : start + batch_size]
                xb = x_tr_t[idx]
                yb = y_tr_t[idx]

                optimizer.zero_grad(set_to_none=True)
                logits = self.net(xb)
                loss = criterion(logits, yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), 2.5)
                optimizer.step()

                epoch_loss += float(loss.item())
                num_batches += 1

            scheduler.step()

            # Validation pass
            self.net.eval()
            with torch.inference_mode():
                val_logits = self.net(x_va_t)
                val_preds = torch.argmax(val_logits, dim=-1)
                val_acc = float((val_preds == y_va_t).float().mean().item())

            if val_acc >= best_val_acc:
                best_val_acc = val_acc
                best_state = copy.deepcopy(self.net.state_dict())

            history["epochs"].append(epoch)
            history["train_loss"].append(round(epoch_loss / max(num_batches, 1), 4))
            history["val_acc"].append(round(val_acc, 4))

        # Restore best checkpoint & compute cosine prototypes
        self.net.load_state_dict(best_state)
        self.net.eval()
        self.compute_base_prototypes(X_tr, y_train)
        return history

    # -------------------- Few-Shot Custom Sign Enrollment --------------------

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

    def remove_custom_sign(self, sign_id_or_gloss: str) -> bool:
        """Remove a custom enrolled sign from memory by sign_id or gloss."""
        before = len(self.custom_signs)
        self.custom_signs = [
            cs for cs in self.custom_signs
            if cs["id"] != sign_id_or_gloss and cs["gloss"] != sign_id_or_gloss
        ]
        return len(self.custom_signs) < before

    # -------------------- Inference --------------------

    def _score_features(self, feat_vec: np.ndarray) -> tuple[np.ndarray, list[dict[str, Any]]]:
        x_std = self.standardize(feat_vec[None, :])
        _, probs_cnn = self.forward(x_std)
        p_cnn = probs_cnn[0]

        x_unit = x_std[0] / (float(np.linalg.norm(x_std[0])) + 1e-8)
        base_sims = self.base_prototypes @ x_unit
        p_proto_base = _softmax_np(base_sims * 8.0)
        fused_base = 0.86 * p_cnn + 0.14 * p_proto_base

        candidates: list[dict[str, Any]] = []

        def _calibrate_conf(raw_prob: float, cos_sim: float) -> float:
            # Dampen closed-set softmax overconfidence on out-of-distribution / random hand poses
            sim_clamped = max(0.0, min(1.0, float(cos_sim)))
            if sim_clamped >= 0.48:
                return float(raw_prob)
            # Smoothly scale down when feature vector is far from the matched class prototype
            factor = max(0.15, (sim_clamped / 0.48) ** 1.35)
            return float(raw_prob) * factor

        if self.custom_signs:
            custom_protos = np.stack([c["prototype"] for c in self.custom_signs], axis=0)
            custom_sims = custom_protos @ x_unit

            non_bg_mask = [cid != "__other__" for cid in self.class_ids]
            valid_base_sims = base_sims[non_bg_mask] if any(non_bg_mask) else base_sims

            all_sims = np.concatenate([base_sims, custom_sims])
            all_proto_probs = _softmax_np(all_sims * 10.0)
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
                sim_i = max(0.0, min(1.0, float(base_sims[i])))
                candidates.append({
                    "id": self.class_ids[i],
                    "gloss": self.class_glosses[i],
                    "category": self.class_categories[i],
                    "confidence": _calibrate_conf(float(combined[i]), sim_i),
                    "similarity": sim_i,
                })
            offset = len(self.class_glosses)
            for j, cs in enumerate(self.custom_signs):
                sim_j = max(0.0, min(1.0, float(custom_sims[j])))
                candidates.append({
                    "id": cs["id"],
                    "gloss": cs["gloss"],
                    "category": cs["category"],
                    "confidence": _calibrate_conf(float(combined[offset + j]), sim_j),
                    "similarity": sim_j,
                })
            return combined, candidates

        for i in range(len(self.class_glosses)):
            sim_i = max(0.0, min(1.0, float(base_sims[i])))
            candidates.append({
                "id": self.class_ids[i],
                "gloss": self.class_glosses[i],
                "category": self.class_categories[i],
                "confidence": _calibrate_conf(float(fused_base[i]), sim_i),
                "similarity": sim_i,
            })
        return fused_base, candidates

    def _predict_from_features(
        self,
        feat_vec: np.ndarray,
        summary: dict[str, Any],
        t0: float,
        top_k: int = 3,
    ) -> dict[str, Any]:
        _, candidates = self._score_features(feat_vec)
        candidates.sort(key=lambda item: item["confidence"], reverse=True)
        top_items = [
            {
                "id": c["id"],
                "gloss": c["gloss"],
                "confidence": round(c["confidence"], 4),
                "similarity": round(float(c.get("similarity", c["confidence"])), 4),
                "category": c["category"],
            }
            for c in candidates[:top_k]
        ]
        best = {
            "id": top_items[0]["id"],
            "gloss": top_items[0]["gloss"],
            "confidence": top_items[0]["confidence"],
            "similarity": top_items[0]["similarity"],
        }
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return {
            "top_k": top_items,
            "best": best,
            "latency_ms": latency_ms,
            "feature_summary": summary,
        }

    def predict_landmarks(self, landmarks: np.ndarray | list[list[float]], top_k: int = 3) -> dict[str, Any]:
        """Run end-to-end 90D single-hand feature extraction + PyTorch GPU 1D-CNN & prototype fusion."""
        t0 = time.perf_counter()
        feat_vec, summary = extract_hand_features(landmarks)
        return self._predict_from_features(feat_vec, summary, t0=t0, top_k=top_k)

    def predict_two_hands(self, hands_landmarks: np.ndarray | list[list[list[float]]], top_k: int = 3) -> dict[str, Any]:
        """Run end-to-end 200D dual-hand feature extraction + PyTorch GPU 1D-CNN & prototype fusion."""
        t0 = time.perf_counter()
        feat_vec, summary = extract_two_hand_features(hands_landmarks)
        return self._predict_from_features(feat_vec, summary, t0=t0, top_k=top_k)

    def predict_sequence(
        self,
        sequence: list[list[list[float]]] | np.ndarray,
        top_k: int = 3,
    ) -> dict[str, Any]:
        """True multi-frame sequence inference with motion-weighted temporal probability pooling."""
        t0 = time.perf_counter()
        arr = np.asarray(sequence, dtype=np.float32)
        if arr.ndim != 3 or arr.shape[0] == 0 or arr.shape[1:] != (21, 3):
            raise ValueError(f"Expected sequence shape (T, 21, 3), got {arr.shape}")

        feats = []
        summaries = []
        motions = []
        for idx in range(arr.shape[0]):
            fv, sm = extract_hand_features(arr[idx])
            feats.append(fv)
            summaries.append(sm)
            if idx > 0:
                motions.append(compute_motion_energy([arr[idx - 1]], [arr[idx]]))

        feats_np = np.stack(feats, axis=0)
        x_std = self.standardize(feats_np)
        _, probs_batch = self.forward(x_std)  # (T, num_base)

        # Weight frames by center-stability (down-weight noisy start/end transition frames)
        t_len = arr.shape[0]
        if t_len == 1:
            weights = np.array([1.0], dtype=np.float32)
        else:
            pos = np.linspace(-1.0, 1.0, t_len, dtype=np.float32)
            weights = np.exp(-1.5 * (pos ** 2))
            weights /= np.sum(weights)

        avg_probs = np.sum(probs_batch * weights[:, None], axis=0)
        avg_feat = np.sum(feats_np * weights[:, None], axis=0)

        # Blend temporal probability average with prototype score on mean feature
        _, candidates = self._score_features(avg_feat)
        base_n = len(self.class_glosses)
        for i in range(base_n):
            candidates[i]["confidence"] = 0.65 * float(avg_probs[i]) + 0.35 * candidates[i]["confidence"]

        total_c = sum(c["confidence"] for c in candidates) + 1e-12
        for c in candidates:
            c["confidence"] /= total_c

        candidates.sort(key=lambda item: item["confidence"], reverse=True)
        top_items = [
            {
                "id": c["id"],
                "gloss": c["gloss"],
                "confidence": round(c["confidence"], 4),
                "similarity": round(float(c.get("similarity", c["confidence"])), 4),
                "category": c["category"],
            }
            for c in candidates[:top_k]
        ]
        mid_summary = dict(summaries[t_len // 2])
        mid_summary["sequence_frames"] = int(t_len)
        mid_summary["motion_energy"] = round(float(np.mean(motions)) if motions else 0.0, 4)

        return {
            "top_k": top_items,
            "best": {
                "id": top_items[0]["id"],
                "gloss": top_items[0]["gloss"],
                "confidence": top_items[0]["confidence"],
                "similarity": top_items[0]["similarity"],
            },
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            "feature_summary": mid_summary,
        }

    # -------------------- Save / Load --------------------

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "meta": {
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
            "feat_mean": torch.from_numpy(self.feat_mean.copy()),
            "feat_std": torch.from_numpy(self.feat_std.copy()),
            "base_prototypes": torch.from_numpy(self.base_prototypes.copy()),
            "state_dict": {k: v.detach().cpu() for k, v in self.net.state_dict().items()},
        }
        torch.save(payload, path)

    @classmethod
    def load(cls, path: str | Path, device: str | None = None) -> "CSLConvNet":
        payload = torch.load(path, map_location="cpu", weights_only=True)
        meta = payload["meta"]
        model = cls(
            input_dim=meta["input_dim"],
            seq_len=meta["seq_len"],
            in_channels=meta["in_channels"],
            c1=meta["c1"],
            c2=meta["c2"],
            num_classes=meta["num_classes"],
            device=device,
        )
        model.class_ids = list(meta["class_ids"])
        model.class_glosses = list(meta["class_glosses"])
        model.class_categories = list(meta["class_categories"])
        model.feat_mean = payload["feat_mean"].numpy().astype(np.float32)
        model.feat_std = payload["feat_std"].numpy().astype(np.float32)
        model.base_prototypes = payload["base_prototypes"].numpy().astype(np.float32)
        model.net.load_state_dict(payload["state_dict"])
        model.net.to(model.device)
        model.net.eval()
        return model
