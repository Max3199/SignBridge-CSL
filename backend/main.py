"""
基于手势识别技术的手语翻译系统（SignBridge CSL）FastAPI 后端主服务（PyTorch CUDA GPU 加速版）。

提供：
- REST API: 健康检查（含 GPU 设备状态）、200 核心词 + 26 汉语指拼字母词典、ISLR 单帧/多帧序列/指拼识别、
  CSLR 运动门控滑动窗口会话管理（含撤销）、SLT 词性驱动自然汉语翻译、三模型评测指标、GPU 一键重训、
  少样本自定义手势完整增删查与骨架回显、历史记录管理与导出。
- WebSocket `/ws/stream`: 实时摄像头/虚拟手骨架流式识别与连续翻译。
- 静态前端托管: `/` 与 `/static/*`（含本地离线 MediaPipe Hands WASM/TFLite 资产）。
"""

from __future__ import annotations

import json
import mimetypes
import os
import threading
import webbrowser
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Ensure Windows Python serves local MediaPipe Hands .wasm / .js / .data with exact MIME types
mimetypes.add_type("application/wasm", ".wasm")
mimetypes.add_type("application/javascript", ".js")
mimetypes.add_type("application/octet-stream", ".data")
mimetypes.add_type("application/octet-stream", ".tflite")
mimetypes.add_type("application/octet-stream", ".binarypb")

from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from backend.database import SignBridgeDB
from backend.ml.cnn_model import CSLConvNet, get_compute_device_info
from backend.ml.cslr import CSLRSessionManager
from backend.ml.features import compute_motion_energy
from backend.ml.lexicon import DEMO_SENTENCES, get_public_lexicon
from backend.ml.reverse_translator import ChineseTextToSignTranslator
from backend.ml.train import (
    DUAL_WEIGHTS_PATH,
    FINGERSPELL_WEIGHTS_PATH,
    METRICS_PATH,
    WEIGHTS_PATH,
    train_and_save,
)
from backend.ml.translator import SignLanguageTranslator

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FRONTEND_DIR = PROJECT_ROOT / "frontend"


class SystemState:
    def __init__(self) -> None:
        self.model: CSLConvNet | None = None
        self.dual_model: CSLConvNet | None = None
        self.fs_model: CSLConvNet | None = None
        self.metrics: dict[str, Any] = {}
        self.db = SignBridgeDB()
        self.cslr = CSLRSessionManager(
            max_sessions=128,
            sensitivity="standard",
        )
        self.translator = SignLanguageTranslator()
        self.reverse_translator = ChineseTextToSignTranslator()

    def load_or_train(self) -> None:
        if (
            WEIGHTS_PATH.exists()
            and DUAL_WEIGHTS_PATH.exists()
            and FINGERSPELL_WEIGHTS_PATH.exists()
            and METRICS_PATH.exists()
        ):
            self.model = CSLConvNet.load(WEIGHTS_PATH)
            self.dual_model = CSLConvNet.load(DUAL_WEIGHTS_PATH)
            self.fs_model = CSLConvNet.load(FINGERSPELL_WEIGHTS_PATH)
            self.metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
        else:
            self.model, self.metrics = train_and_save()
            self.dual_model = CSLConvNet.load(DUAL_WEIGHTS_PATH)
            self.fs_model = CSLConvNet.load(FINGERSPELL_WEIGHTS_PATH)
        self._restore_custom_signs()

    def _restore_custom_signs(self) -> None:
        if self.model is None or self.dual_model is None:
            return
        self.model.custom_signs.clear()
        self.dual_model.custom_signs.clear()
        for cs in self.db.list_custom_signs():
            try:
                if cs.get("hand_mode") == "two":
                    self.dual_model.enroll_custom_two_hand_sign(
                        gloss=cs["gloss"],
                        category=cs["category"],
                        hands_samples=cs["landmarks_samples"],
                        sign_id=cs["sign_id"],
                    )
                else:
                    self.model.enroll_custom_sign(
                        gloss=cs["gloss"],
                        category=cs["category"],
                        landmarks_samples=cs["landmarks_samples"],
                        sign_id=cs["sign_id"],
                    )
            except Exception:
                continue


state = SystemState()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    state.load_or_train()
    if os.environ.get("SIGNBRIDGE_OPEN_BROWSER") == "1":
        threading.Timer(0.7, webbrowser.open, args=("http://127.0.0.1:8000",)).start()
    yield


app = FastAPI(
    title="基于手势识别技术的手语翻译系统 (SignBridge CSL · PyTorch GPU)",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def _no_cache_frontend_assets(request: Request, call_next):
    response = await call_next(request)
    path = request.url.path
    if path == "/" or path.endswith((".js", ".css", ".html")):
        response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
        response.headers["Pragma"] = "no-cache"
    return response


# -------------------- Request Models --------------------


class RecognizeRequest(BaseModel):
    landmarks: list[list[float]] | None = None
    hands: list[list[list[float]]] | None = None
    handedness: list[str] | None = None
    sequence: list[list[list[float]]] | None = None
    session_id: str = "default"
    append_to_cslr: bool = True
    recognition_mode: str = "auto"  # "auto" | "two_hands" | "single" | "fingerspell"
    sensitivity: str | None = None  # "strict" | "standard" | "sensitive" | "sim"


class CSLRResetRequest(BaseModel):
    session_id: str = "default"


class CSLRRemoveRequest(BaseModel):
    session_id: str = "default"
    index: int


class TranslateRequest(BaseModel):
    glosses: list[str] = Field(default_factory=list)
    save_history: bool = True


class TextToSignRequest(BaseModel):
    text: str = ""


class EnrollRequest(BaseModel):
    gloss: str
    category: str = "自定义手势"
    hand_mode: str = "single"  # "single" | "two"
    landmarks_samples: list[list[list[float]]] | None = None
    hands_samples: list[list[list[list[float]]]] | None = None


# -------------------- Helpers --------------------


def _ensure_models() -> tuple[CSLConvNet, CSLConvNet, CSLConvNet]:
    if state.model is None or state.dual_model is None or state.fs_model is None:
        state.load_or_train()
    assert state.model is not None and state.dual_model is not None and state.fs_model is not None
    return state.model, state.dual_model, state.fs_model


def _core_vocab_size(single_model: CSLConvNet, dual_model: CSLConvNet) -> int:
    dual_sign_count = sum(1 for cid in dual_model.class_ids if cid != "__other__") + len(dual_model.custom_signs)
    return single_model.total_classes + dual_sign_count


def _format_handedness(raw: str | None, fallback_idx: int) -> str:
    if raw:
        low = str(raw).strip().lower()
        if "left" in low or "左" in low:
            return "左手"
        if "right" in low or "右" in low:
            return "右手"
        return str(raw)
    return "左手" if fallback_idx == 0 else "右手"


def _compute_confidence_margin(best: dict[str, Any], candidates: list[dict[str, Any]] | None) -> float:
    best_conf = float(best.get("confidence", 0.0)) if best else 0.0
    if not candidates:
        return best_conf
    best_id = best.get("id")
    best_gloss = best.get("gloss")
    runner_up = 0.0
    for item in candidates:
        if best_id is not None and item.get("id") == best_id:
            continue
        if best_id is None and item.get("gloss") == best_gloss:
            continue
        runner_up = max(runner_up, float(item.get("confidence", 0.0)))
    return max(0.0, best_conf - runner_up)


def _run_recognition(
    landmarks: list[list[float]] | None,
    sequence: list[list[list[float]]] | None,
    session_id: str,
    append_to_cslr: bool,
    hands: list[list[list[float]]] | None = None,
    handedness: list[str] | None = None,
    recognition_mode: str = "auto",
    sensitivity: str | None = None,
) -> dict[str, Any]:
    single_model, dual_model, fs_model = _ensure_models()
    mode = (recognition_mode or "auto").strip().lower()
    decoder = state.cslr.get(session_id)
    if sensitivity:
        decoder.apply_preset(sensitivity)
    raw_margin_candidates: list[dict[str, Any]] = []

    # True multi-frame sequence inference (replaces middle-frame truncation)
    if sequence and len(sequence) > 0 and not hands and landmarks is None:
        try:
            target_model = fs_model if mode == "fingerspell" else single_model
            seq_res = target_model.predict_sequence(sequence, top_k=3)
            hand_mode = "fingerspell" if mode == "fingerspell" else "single"
            best = seq_res["best"]
            top_k = seq_res["top_k"]
            raw_margin_candidates = top_k
            feature_summary = {
                **seq_res["feature_summary"],
                "hand_count": 1,
                "per_hand_summary": [seq_res["feature_summary"]],
            }
            per_hand_results = [{
                "index": 0,
                "handedness": _format_handedness(handedness[0] if handedness else None, 1),
                "best": best,
                "top_k": top_k,
                "feature_summary": seq_res["feature_summary"],
            }]
            latency_ms = float(seq_res["latency_ms"])
            motion_energy = float(seq_res["feature_summary"].get("motion_energy", 0.0))
            hand_count = 1
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
    else:
        hand_list: list[list[list[float]]] = []
        if hands and len(hands) > 0:
            hand_list = hands[:1] if mode in {"single", "fingerspell"} else hands[:2]
        elif landmarks is not None:
            hand_list = [landmarks]
        else:
            raise HTTPException(
                status_code=422,
                detail="Either 'hands' (1-2 x 21x3), 'landmarks' (21x3), or non-empty 'sequence' is required.",
            )

        hand_labels = [
            _format_handedness(handedness[i] if handedness and i < len(handedness) else None, i)
            for i in range(len(hand_list))
        ]
        if append_to_cslr:
            decoder.check_gap_reset(gap_seconds=0.8)
            motion_energy = compute_motion_energy(decoder.prev_hands, hand_list)
            decoder.prev_hands = hand_list
        else:
            motion_energy = 0.0
        hand_count = len(hand_list)

        try:
            if mode == "fingerspell":
                fs_res = fs_model.predict_landmarks(hand_list[0], top_k=3)
                hand_mode = "fingerspell"
                best = fs_res["best"]
                top_k = fs_res["top_k"]
                raw_margin_candidates = top_k
                per_hand_results = [{
                    "index": 0,
                    "handedness": hand_labels[0],
                    "best": best,
                    "top_k": top_k,
                    "feature_summary": fs_res["feature_summary"],
                }]
                feature_summary = {
                    **fs_res["feature_summary"],
                    "hand_count": 1,
                    "motion_energy": motion_energy,
                    "per_hand_summary": [fs_res["feature_summary"]],
                }
                latency_ms = round(float(fs_res["latency_ms"]), 3)
            else:
                per_hand_results = []
                single_latencies: list[float] = []
                for idx, h_lm in enumerate(hand_list):
                    res_h = single_model.predict_landmarks(h_lm, top_k=3)
                    single_latencies.append(float(res_h["latency_ms"]))
                    per_hand_results.append({
                        "index": idx,
                        "handedness": hand_labels[idx],
                        "best": res_h["best"],
                        "top_k": res_h["top_k"],
                        "feature_summary": res_h["feature_summary"],
                    })

                if len(hand_list) >= 2 and mode != "single":
                    dual_res = dual_model.predict_two_hands(hand_list[:2], top_k=4)
                    valid_dual_topk = [item for item in dual_res["top_k"] if item["id"] != "__other__"][:3]
                    dual_best = dual_res["best"]
                    is_bimanual = (
                        dual_best["id"] != "__other__"
                        and (
                            (mode == "two_hands" and dual_best["confidence"] >= 0.34)
                            or (mode != "two_hands" and dual_best["confidence"] >= 0.44)
                        )
                    )
                    if not is_bimanual and mode == "two_hands" and valid_dual_topk and valid_dual_topk[0]["confidence"] >= 0.28:
                        dual_best = {
                            "id": valid_dual_topk[0]["id"],
                            "gloss": valid_dual_topk[0]["gloss"],
                            "confidence": valid_dual_topk[0]["confidence"],
                            "similarity": valid_dual_topk[0].get("similarity", valid_dual_topk[0]["confidence"]),
                        }
                        is_bimanual = True

                    if is_bimanual:
                        hand_mode = "two_hands"
                        best = dual_best
                        top_k = valid_dual_topk or [
                            {
                                "id": best["id"],
                                "gloss": best["gloss"],
                                "confidence": best["confidence"],
                                "category": "双手手语",
                            }
                        ]
                        raw_margin_candidates = dual_res["top_k"]
                        feature_summary = {**dual_res["feature_summary"], "motion_energy": motion_energy}
                        latency_ms = round(float(dual_res["latency_ms"]), 3)
                    else:
                        hand_mode = "two_hands_independent"
                        dominant = max(per_hand_results, key=lambda item: item["best"]["confidence"])
                        best = dominant["best"]
                        top_k = dominant["top_k"]
                        raw_margin_candidates = top_k
                        feature_summary = {**dual_res["feature_summary"], "motion_energy": motion_energy}
                        latency_ms = round(float(dual_res["latency_ms"]), 3)
                else:
                    hand_mode = "single"
                    best = per_hand_results[0]["best"]
                    top_k = per_hand_results[0]["top_k"]
                    raw_margin_candidates = top_k
                    feature_summary = {
                        **per_hand_results[0]["feature_summary"],
                        "hand_count": 1,
                        "motion_energy": motion_energy,
                        "per_hand_summary": [per_hand_results[0]["feature_summary"]],
                    }
                    latency_ms = round(single_latencies[0], 3)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    conf_margin = _compute_confidence_margin(best, raw_margin_candidates or top_k)
    best_conf = float(best.get("confidence", 0.0)) if best else 0.0
    best_sim = float(best.get("similarity", best_conf)) if best else 0.0
    # 200D dual-hand features have a slightly lower natural cosine baseline than 90D single-hand
    eff_min_sim = max(0.30, decoder.min_similarity - 0.05) if hand_mode == "two_hands" else decoder.min_similarity
    is_confident = (
        best_conf >= decoder.min_confidence
        and best_sim >= eff_min_sim
        and conf_margin >= decoder.min_margin
    )

    if append_to_cslr:
        cslr_state = decoder.update(
            best["gloss"],
            best_conf,
            motion_energy=motion_energy,
            margin=conf_margin,
            similarity=best_sim,
            min_similarity_override=eff_min_sim,
        )
    else:
        cslr_state = {
            "gloss_sequence": decoder.get_sequence(),
            "emitted_new": False,
            "emitted_gloss": None,
            "started_new_sentence": False,
            "stability": 0.0,
            "hold_progress": 0.0,
            "is_transition": False,
            "motion_energy": motion_energy,
            "margin": round(conf_margin, 4),
            "similarity": round(best_sim, 4),
            "gate_status": "idle" if is_confident else "low_confidence",
            "sensitivity": decoder.sensitivity,
        }

    seq = cslr_state["gloss_sequence"]
    if seq:
        slt = state.translator.translate(seq)
        live_translation = slt["translation"]
    else:
        slt = None
        live_translation = ""

    # Strictly suppress translation preview when recognition confidence/similarity is too low
    live_preview = ""
    if is_confident and not cslr_state.get("is_transition") and best and best.get("gloss"):
        prev_slt = state.translator.translate([best["gloss"]])
        live_preview = prev_slt.get("translation", "")

    return {
        "hand_count": hand_count,
        "hand_mode": hand_mode,
        "per_hand": per_hand_results,
        "top_k": top_k,
        "best": best,
        "is_confident": is_confident,
        "min_confidence_threshold": round(decoder.min_confidence, 3),
        "min_similarity_threshold": round(eff_min_sim, 3),
        "latency_ms": latency_ms,
        "feature_summary": feature_summary,
        "cslr": cslr_state,
        "translation": live_translation,
        "live_preview": live_preview,
        "slt": slt,
    }


# -------------------- REST Endpoints --------------------


@app.get("/api/health")
def get_health() -> dict[str, Any]:
    single_model, dual_model, fs_model = _ensure_models()
    dual_metrics = state.metrics.get("dual_hand", {})
    fs_metrics = state.metrics.get("fingerspell", {})
    compute_info = state.metrics.get("compute") or get_compute_device_info()
    core_classes = _core_vocab_size(single_model, dual_model)
    dual_classes = sum(1 for cid in dual_model.class_ids if cid != "__other__") + len(dual_model.custom_signs)
    fs_classes = len(fs_model.class_glosses)
    return {
        "status": "ok",
        "model_loaded": True,
        "dual_hand_supported": True,
        "fingerspell_supported": True,
        "num_classes": core_classes,
        "total_symbols": core_classes + fs_classes,
        "single_classes": single_model.total_classes,
        "dual_classes": dual_classes,
        "fingerspell_classes": fs_classes,
        "avg_latency_ms": state.metrics.get("avg_latency_ms", 0.0),
        "accuracy": state.metrics.get("accuracy", 0.0),
        "dual_accuracy": dual_metrics.get("accuracy", 0.0),
        "fingerspell_accuracy": fs_metrics.get("accuracy", 0.0),
        "compute": compute_info,
    }


@app.get("/api/lexicon")
def get_lexicon() -> dict[str, Any]:
    _ensure_models()
    signs = get_public_lexicon(include_fingerspell=True)
    existing_glosses = {s["gloss"] for s in signs}

    # Include real stored skeleton samples for custom signs so thumbnails & "▶ 试演" work seamlessly
    for cs in state.db.list_custom_signs():
        if cs["gloss"] in existing_glosses:
            continue
        samples = cs.get("landmarks_samples") or []
        is_two = cs.get("hand_mode") == "two"
        if is_two and samples:
            first_pair = samples[0]
            canonical_hands = first_pair if len(first_pair) == 2 else []
            canonical_lm = first_pair[1] if len(first_pair) == 2 else []
            frames_hands = samples
            frames = [p[1] for p in samples if len(p) == 2]
        elif not is_two and samples:
            canonical_lm = samples[0]
            canonical_hands = [samples[0]]
            frames = samples
            frames_hands = [[f] for f in samples]
        else:
            canonical_lm, canonical_hands, frames, frames_hands = [], [], [], []

        signs.append({
            "id": cs["sign_id"],
            "gloss": cs["gloss"],
            "pinyin": "",
            "category": cs["category"],
            "gesture_type": "custom",
            "is_custom": True,
            "hand_mode": "two" if is_two else "single",
            "hands_required": 2 if is_two else 1,
            "handshape": "用户自定义双手手势" if is_two else "用户自定义单手手势",
            "description": "通过少样本原型注册新增的自定义手语词汇，支持即时识别与试演。",
            "canonical_landmarks": canonical_lm,
            "canonical_hands": canonical_hands,
            "frames": frames,
            "frames_hands": frames_hands,
        })
        existing_glosses.add(cs["gloss"])

    return {
        "signs": signs,
        "demo_sentences": DEMO_SENTENCES,
    }


@app.post("/api/recognize")
def post_recognize(req: RecognizeRequest) -> dict[str, Any]:
    return _run_recognition(
        landmarks=req.landmarks,
        hands=req.hands,
        handedness=req.handedness,
        sequence=req.sequence,
        session_id=req.session_id,
        append_to_cslr=req.append_to_cslr,
        recognition_mode=req.recognition_mode,
        sensitivity=req.sensitivity,
    )


@app.post("/api/cslr/reset")
def post_cslr_reset(req: CSLRResetRequest) -> dict[str, Any]:
    seq = state.cslr.reset(req.session_id)
    return {"gloss_sequence": seq}


@app.post("/api/cslr/undo")
def post_cslr_undo(req: CSLRResetRequest) -> dict[str, Any]:
    seq = state.cslr.pop_last(req.session_id)
    slt = state.translator.translate(seq) if seq else None
    return {
        "gloss_sequence": seq,
        "translation": slt["translation"] if slt else "",
        "slt": slt,
    }


@app.post("/api/cslr/remove")
def post_cslr_remove(req: CSLRRemoveRequest) -> dict[str, Any]:
    seq = state.cslr.remove_at(req.session_id, req.index)
    slt = state.translator.translate(seq) if seq else None
    return {
        "gloss_sequence": seq,
        "translation": slt["translation"] if slt else "",
        "slt": slt,
    }


@app.post("/api/translate")
def post_translate(req: TranslateRequest) -> dict[str, Any]:
    res = state.translator.translate(req.glosses)
    history_id: int | None = None
    if req.save_history and res["translation"]:
        history_id = state.db.add_history(
            glosses=res["glosses"],
            translation=res["translation"],
            grammar_notes=res["grammar_notes"],
            confidence=res["confidence"],
        )
    return {
        "glosses": res["glosses"],
        "translation": res["translation"],
        "grammar_notes": res["grammar_notes"],
        "confidence": res["confidence"],
        "mode": res["mode"],
        "history_id": history_id,
    }


@app.post("/api/text-to-sign")
def post_text_to_sign(req: TextToSignRequest) -> dict[str, Any]:
    _ensure_models()
    custom_entries = [
        {
            "gloss": cs["gloss"],
            "hand_mode": cs.get("hand_mode", "single"),
            "category": cs.get("category", "自定义手势"),
            "pinyin": "",
            "handshape": "用户自定义手势",
            "description": "用户自定义录入的手语手势。",
        }
        for cs in state.db.list_custom_signs()
    ]
    return state.reverse_translator.translate_text(req.text, extra_custom_signs=custom_entries)


@app.get("/api/metrics")
def get_metrics() -> dict[str, Any]:
    _ensure_models()
    return state.metrics


@app.post("/api/train")
def post_train() -> dict[str, Any]:
    model, metrics = train_and_save()
    state.model = model
    state.dual_model = CSLConvNet.load(DUAL_WEIGHTS_PATH)
    state.fs_model = CSLConvNet.load(FINGERSPELL_WEIGHTS_PATH)
    state.metrics = metrics
    state._restore_custom_signs()
    return metrics


@app.post("/api/enroll")
def post_enroll(req: EnrollRequest) -> dict[str, Any]:
    gloss = req.gloss.strip()
    if not gloss:
        raise HTTPException(status_code=422, detail="gloss must not be empty")

    single_model, dual_model, fs_model = _ensure_models()
    hand_mode = "two" if (req.hand_mode == "two" or req.hands_samples) else "single"

    try:
        if hand_mode == "two":
            if not req.hands_samples:
                raise HTTPException(status_code=422, detail="hands_samples must contain at least 1 two-hand sample")
            entry = dual_model.enroll_custom_two_hand_sign(
                gloss=gloss,
                category=req.category.strip() or "自定义手势",
                hands_samples=req.hands_samples,
            )
            stored_samples: list[Any] = req.hands_samples
        else:
            if not req.landmarks_samples:
                raise HTTPException(status_code=422, detail="landmarks_samples must contain at least 1 sample")
            entry = single_model.enroll_custom_sign(
                gloss=gloss,
                category=req.category.strip() or "自定义手势",
                landmarks_samples=req.landmarks_samples,
            )
            stored_samples = req.landmarks_samples
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    state.db.upsert_custom_sign(
        sign_id=entry["id"],
        gloss=entry["gloss"],
        category=entry["category"],
        landmarks_samples=stored_samples,
        hand_mode=hand_mode,
    )
    core_total = _core_vocab_size(single_model, dual_model)
    return {
        "status": "enrolled",
        "sign_id": entry["id"],
        "gloss": entry["gloss"],
        "hand_mode": hand_mode,
        "total_classes": core_total,
        "total_symbols": core_total + len(fs_model.class_glosses),
    }


@app.delete("/api/custom-signs/{sign_key}")
def delete_custom_sign(sign_key: str) -> dict[str, Any]:
    single_model, dual_model, fs_model = _ensure_models()
    deleted = state.db.delete_custom_sign(sign_key)
    if deleted is None:
        raise HTTPException(status_code=404, detail=f"Custom sign '{sign_key}' not found")
    single_model.remove_custom_sign(deleted["sign_id"])
    single_model.remove_custom_sign(deleted["gloss"])
    dual_model.remove_custom_sign(deleted["sign_id"])
    dual_model.remove_custom_sign(deleted["gloss"])
    core_total = _core_vocab_size(single_model, dual_model)
    return {
        "status": "deleted",
        "sign_id": deleted["sign_id"],
        "gloss": deleted["gloss"],
        "total_classes": core_total,
        "total_symbols": core_total + len(fs_model.class_glosses),
    }


@app.get("/api/history")
def get_history() -> dict[str, Any]:
    return {"items": state.db.list_history(limit=50)}


@app.get("/api/history/export")
def export_history() -> dict[str, Any]:
    items = state.db.list_history(limit=500)
    return {
        "exported_at": datetime.now(timezone.utc).astimezone().strftime("%Y-%m-%d %H:%M:%S"),
        "count": len(items),
        "items": items,
    }


@app.delete("/api/history")
def delete_history() -> dict[str, Any]:
    state.db.clear_history()
    return {"status": "cleared"}


# -------------------- WebSocket Streaming --------------------


@app.websocket("/ws/stream")
async def ws_stream(websocket: WebSocket) -> None:
    await websocket.accept()
    try:
        while True:
            payload = await websocket.receive_json()
            action = str(payload.get("action") or "").strip().lower()
            session_id = str(payload.get("session_id") or "ws_default")
            sensitivity = payload.get("sensitivity")

            if action == "no_hand":
                decoder = state.cslr.get(session_id)
                if sensitivity:
                    decoder.apply_preset(str(sensitivity))
                cslr_state = decoder.on_no_hand()
                await websocket.send_json({"event": "no_hand", "cslr": cslr_state})
                continue

            landmarks = payload.get("landmarks")
            hands = payload.get("hands")
            handedness = payload.get("handedness")
            sequence = payload.get("sequence")
            append_to_cslr = bool(payload.get("append_to_cslr", True))
            recognition_mode = str(payload.get("recognition_mode") or "auto")

            if landmarks is None and not hands and not sequence:
                await websocket.send_json({"error": "missing landmarks or hands"})
                continue

            try:
                rec = _run_recognition(
                    landmarks=landmarks,
                    hands=hands,
                    handedness=handedness,
                    sequence=sequence,
                    session_id=session_id,
                    append_to_cslr=append_to_cslr,
                    recognition_mode=recognition_mode,
                    sensitivity=str(sensitivity) if sensitivity else None,
                )
                await websocket.send_json(rec)
            except Exception as exc:
                await websocket.send_json({"error": str(exc)})
    except WebSocketDisconnect:
        return


# -------------------- Static Frontend Hosting --------------------


if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


@app.get("/")
def serve_index() -> Any:
    index_file = FRONTEND_DIR / "index.html"
    if index_file.exists():
        return FileResponse(str(index_file))
    return {
        "service": "SignBridge CSL Backend",
        "docs": "/docs",
        "health": "/api/health",
    }
