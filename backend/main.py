"""
基于手势识别技术的手语翻译系统（SignBridge CSL）FastAPI 后端主服务。

提供：
- REST API: 健康检查、24 词手语词典、ISLR 单帧/序列识别、CSLR 滑动窗口会话管理、SLT 自然汉语翻译、
  模型评估指标、在线重训、少样本自定义手势注册、历史记录 CRUD。
- WebSocket `/ws/stream`: 实时摄像头/虚拟手骨架流式识别与连续翻译。
- 静态前端托管: `/` 与 `/static/*`（若 `frontend/` 存在）。
"""

from __future__ import annotations

import json
import mimetypes
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

# Ensure Windows Python serves local MediaPipe Hands .wasm / .js / .data with exact MIME types
mimetypes.add_type("application/wasm", ".wasm")
mimetypes.add_type("application/javascript", ".js")
mimetypes.add_type("application/octet-stream", ".data")
mimetypes.add_type("application/octet-stream", ".tflite")
mimetypes.add_type("application/octet-stream", ".binarypb")

import numpy as np
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from backend.database import SignBridgeDB
from backend.ml.cnn_model import CSLConvNet
from backend.ml.cslr import CSLRSessionManager
from backend.ml.lexicon import CSL_LEXICON, DEMO_SENTENCES, TWO_HAND_LEXICON, get_public_lexicon
from backend.ml.train import DUAL_WEIGHTS_PATH, METRICS_PATH, WEIGHTS_PATH, train_and_save
from backend.ml.translator import SignLanguageTranslator

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FRONTEND_DIR = PROJECT_ROOT / "frontend"


class SystemState:
    def __init__(self) -> None:
        self.model: CSLConvNet | None = None
        self.dual_model: CSLConvNet | None = None
        self.metrics: dict[str, Any] = {}
        self.db = SignBridgeDB()
        self.cslr = CSLRSessionManager(
            window_size=5,
            min_confidence=0.45,
            min_consensus=3,
            cooldown_frames=3,
        )
        self.translator = SignLanguageTranslator()

    def load_or_train(self) -> None:
        if WEIGHTS_PATH.exists() and DUAL_WEIGHTS_PATH.exists() and METRICS_PATH.exists():
            self.model = CSLConvNet.load(WEIGHTS_PATH)
            self.dual_model = CSLConvNet.load(DUAL_WEIGHTS_PATH)
            self.metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
        else:
            self.model, self.metrics = train_and_save()
            self.dual_model = CSLConvNet.load(DUAL_WEIGHTS_PATH)
        self._restore_custom_signs()

    def _restore_custom_signs(self) -> None:
        if self.model is None or self.dual_model is None:
            return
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
    yield


app = FastAPI(
    title="基于手势识别技术的手语翻译系统 (SignBridge CSL)",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# -------------------- Request Models --------------------


class RecognizeRequest(BaseModel):
    landmarks: list[list[float]] | None = None
    hands: list[list[list[float]]] | None = None
    handedness: list[str] | None = None
    sequence: list[list[list[float]]] | None = None
    session_id: str = "default"
    append_to_cslr: bool = True
    recognition_mode: str = "auto"  # "auto" | "two_hands" | "single"


class CSLRResetRequest(BaseModel):
    session_id: str = "default"


class CSLRRemoveRequest(BaseModel):
    session_id: str = "default"
    index: int


class TranslateRequest(BaseModel):
    glosses: list[str] = Field(default_factory=list)
    save_history: bool = True


class EnrollRequest(BaseModel):
    gloss: str
    category: str = "自定义手势"
    hand_mode: str = "single"  # "single" | "two"
    landmarks_samples: list[list[list[float]]] | None = None
    hands_samples: list[list[list[list[float]]]] | None = None


# -------------------- Helper --------------------


def _ensure_models() -> tuple[CSLConvNet, CSLConvNet]:
    if state.model is None or state.dual_model is None:
        state.load_or_train()
    assert state.model is not None and state.dual_model is not None
    return state.model, state.dual_model


def _total_vocab_size(single_model: CSLConvNet, dual_model: CSLConvNet) -> int:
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


def _run_recognition(
    landmarks: list[list[float]] | None,
    sequence: list[list[list[float]]] | None,
    session_id: str,
    append_to_cslr: bool,
    hands: list[list[list[float]]] | None = None,
    handedness: list[str] | None = None,
    recognition_mode: str = "auto",
) -> dict[str, Any]:
    single_model, dual_model = _ensure_models()
    mode = (recognition_mode or "auto").strip().lower()

    hand_list: list[list[list[float]]] = []
    if hands and len(hands) > 0:
        hand_list = hands[:1] if mode == "single" else hands[:2]
    elif landmarks is not None:
        hand_list = [landmarks]
    elif sequence and len(sequence) > 0:
        arr = np.asarray(sequence, dtype=np.float32)
        hand_list = [arr[len(arr) // 2].tolist()]
    else:
        raise HTTPException(
            status_code=422,
            detail="Either 'hands' (1-2 x 21x3), 'landmarks' (21x3), or non-empty 'sequence' is required.",
        )

    hand_labels = [
        _format_handedness(handedness[i] if handedness and i < len(handedness) else None, i)
        for i in range(len(hand_list))
    ]

    try:
        per_hand_results: list[dict[str, Any]] = []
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
            # Filter out background "__other__" when presenting top_k signs
            valid_dual_topk = [item for item in dual_res["top_k"] if item["id"] != "__other__"][:3]
            dual_best = dual_res["best"]
            is_bimanual = (
                dual_best["id"] != "__other__"
                and (
                    (mode == "two_hands" and dual_best["confidence"] >= 0.40)
                    or (mode != "two_hands" and dual_best["confidence"] >= 0.56)
                )
            )
            if not is_bimanual and mode == "two_hands" and valid_dual_topk and valid_dual_topk[0]["confidence"] >= 0.35:
                dual_best = {
                    "id": valid_dual_topk[0]["id"],
                    "gloss": valid_dual_topk[0]["gloss"],
                    "confidence": valid_dual_topk[0]["confidence"],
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
                feature_summary = dual_res["feature_summary"]
                latency_ms = round(dual_res["latency_ms"], 3)
            else:
                # Two hands visible, not a dedicated bimanual sign -> independent dual-hand recognition
                hand_mode = "two_hands_independent"
                dominant = max(per_hand_results, key=lambda item: item["best"]["confidence"])
                best = dominant["best"]
                top_k = dominant["top_k"]
                feature_summary = dual_res["feature_summary"]
                latency_ms = round(dual_res["latency_ms"], 3)
        else:
            hand_mode = "single"
            best = per_hand_results[0]["best"]
            top_k = per_hand_results[0]["top_k"]
            feature_summary = {
                **per_hand_results[0]["feature_summary"],
                "hand_count": 1,
                "per_hand_summary": [per_hand_results[0]["feature_summary"]],
            }
            latency_ms = round(single_latencies[0], 3)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    decoder = state.cslr.get(session_id)
    if append_to_cslr:
        cslr_state = decoder.update(best["gloss"], best["confidence"])
    else:
        cslr_state = {
            "gloss_sequence": decoder.get_sequence(),
            "emitted_new": False,
            "stability": 0.0,
        }

    seq = cslr_state["gloss_sequence"]
    if seq:
        slt = state.translator.translate(seq)
        live_translation = slt["translation"]
    else:
        slt = None
        live_translation = ""

    return {
        "hand_count": len(hand_list),
        "hand_mode": hand_mode,
        "per_hand": per_hand_results,
        "top_k": top_k,
        "best": best,
        "latency_ms": latency_ms,
        "feature_summary": feature_summary,
        "cslr": cslr_state,
        "translation": live_translation,
        "slt": slt,
    }


# -------------------- REST Endpoints --------------------


@app.get("/api/health")
def get_health() -> dict[str, Any]:
    single_model, dual_model = _ensure_models()
    dual_metrics = state.metrics.get("dual_hand", {})
    return {
        "status": "ok",
        "model_loaded": True,
        "dual_hand_supported": True,
        "num_classes": _total_vocab_size(single_model, dual_model),
        "single_classes": single_model.total_classes,
        "dual_classes": sum(1 for cid in dual_model.class_ids if cid != "__other__") + len(dual_model.custom_signs),
        "avg_latency_ms": state.metrics.get("avg_latency_ms", 0.0),
        "accuracy": state.metrics.get("accuracy", 0.0),
        "dual_accuracy": dual_metrics.get("accuracy", 0.0),
    }


@app.get("/api/lexicon")
def get_lexicon() -> dict[str, Any]:
    single_model, dual_model = _ensure_models()
    signs = get_public_lexicon()
    for cs in single_model.custom_signs:
        if not any(s["gloss"] == cs["gloss"] for s in signs):
            signs.append({
                "id": cs["id"],
                "gloss": cs["gloss"],
                "pinyin": "",
                "category": cs["category"],
                "gesture_type": "custom",
                "hand_mode": "single",
                "hands_required": 1,
                "handshape": "用户自定义单手手势",
                "description": "通过少样本原型注册新增的单手手语词汇。",
                "canonical_landmarks": [],
                "canonical_hands": [],
                "frames": [],
                "frames_hands": [],
            })
    for cs in dual_model.custom_signs:
        if not any(s["gloss"] == cs["gloss"] for s in signs):
            signs.append({
                "id": cs["id"],
                "gloss": cs["gloss"],
                "pinyin": "",
                "category": cs["category"],
                "gesture_type": "custom",
                "hand_mode": "two",
                "hands_required": 2,
                "handshape": "用户自定义双手手势",
                "description": "通过少样本原型注册新增的双手手语词汇。",
                "canonical_landmarks": [],
                "canonical_hands": [],
                "frames": [],
                "frames_hands": [],
            })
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
    )


@app.post("/api/cslr/reset")
def post_cslr_reset(req: CSLRResetRequest) -> dict[str, Any]:
    seq = state.cslr.reset(req.session_id)
    return {"gloss_sequence": seq}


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


@app.get("/api/metrics")
def get_metrics() -> dict[str, Any]:
    _ensure_models()
    return state.metrics


@app.post("/api/train")
def post_train() -> dict[str, Any]:
    model, metrics = train_and_save()
    state.model = model
    state.dual_model = CSLConvNet.load(DUAL_WEIGHTS_PATH)
    state.metrics = metrics
    state._restore_custom_signs()
    return metrics


@app.post("/api/enroll")
def post_enroll(req: EnrollRequest) -> dict[str, Any]:
    gloss = req.gloss.strip()
    if not gloss:
        raise HTTPException(status_code=422, detail="gloss must not be empty")

    single_model, dual_model = _ensure_models()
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
    return {
        "status": "enrolled",
        "gloss": entry["gloss"],
        "hand_mode": hand_mode,
        "total_classes": _total_vocab_size(single_model, dual_model),
    }


@app.get("/api/history")
def get_history() -> dict[str, Any]:
    return {"items": state.db.list_history(limit=50)}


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
            landmarks = payload.get("landmarks")
            hands = payload.get("hands")
            handedness = payload.get("handedness")
            sequence = payload.get("sequence")
            session_id = str(payload.get("session_id") or "ws_default")
            append_to_cslr = bool(payload.get("append_to_cslr", True))
            recognition_mode = str(payload.get("recognition_mode") or "auto")

            if landmarks is None and not hands and not sequence:
                await websocket.send_json({"error": "missing landmarks or hands"})
                continue

            rec = _run_recognition(
                landmarks=landmarks,
                hands=hands,
                handedness=handedness,
                sequence=sequence,
                session_id=session_id,
                append_to_cslr=append_to_cslr,
                recognition_mode=recognition_mode,
            )
            seq = rec["cslr"]["gloss_sequence"]
            if seq:
                slt = state.translator.translate(seq)
                rec["translation"] = slt["translation"]
                rec["slt"] = slt
            else:
                rec["translation"] = ""
                rec["slt"] = None

            await websocket.send_json(rec)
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
