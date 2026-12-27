"""
连续手语识别（CSLR）流式滑动窗口解码器（含运动过渡门控、置信度 Margin 校验、驻留确认、防抖动连发锁、撤销与会话 LRU 管理）。

参考依据：
- 关忠 (2026): 连续手语识别（CSLR）通过时序平滑、过渡帧抑制与类 CTC 重复折叠输出干净的 Gloss 词序。
"""

from __future__ import annotations

from collections import Counter, OrderedDict, deque
import time
from typing import Any


CSLR_PRESETS: dict[str, dict[str, float | int]] = {
    "strict": {
        "window_size": 8,
        "min_confidence": 0.78,
        "min_similarity": 0.56,
        "min_margin": 0.28,
        "min_consensus": 6,
        "min_hold_sec": 0.85,
        "cooldown_frames": 9,
        "cooldown_sec": 1.40,
        "max_transition_motion": 0.22,
        "unlock_blank_frames": 7,
        "unlock_blank_sec": 1.00,
        "pingpong_guard_sec": 1.60,
        "auto_split_sec": 5.50,
    },
    "standard": {
        "window_size": 7,
        "min_confidence": 0.70,
        "min_similarity": 0.48,
        "min_margin": 0.22,
        "min_consensus": 5,
        "min_hold_sec": 0.70,
        "cooldown_frames": 7,
        "cooldown_sec": 1.15,
        "max_transition_motion": 0.26,
        "unlock_blank_frames": 6,
        "unlock_blank_sec": 0.90,
        "pingpong_guard_sec": 1.40,
        "auto_split_sec": 5.50,
    },
    "sensitive": {
        "window_size": 5,
        "min_confidence": 0.58,
        "min_similarity": 0.40,
        "min_margin": 0.14,
        "min_consensus": 3,
        "min_hold_sec": 0.40,
        "cooldown_frames": 5,
        "cooldown_sec": 0.70,
        "max_transition_motion": 0.34,
        "unlock_blank_frames": 4,
        "unlock_blank_sec": 0.60,
        "pingpong_guard_sec": 0.90,
        "auto_split_sec": 5.50,
    },
    "sim": {
        "window_size": 4,
        "min_confidence": 0.42,
        "min_similarity": 0.30,
        "min_margin": 0.08,
        "min_consensus": 3,
        "min_hold_sec": 0.0,
        "cooldown_frames": 3,
        "cooldown_sec": 0.0,
        "max_transition_motion": 0.75,
        "unlock_blank_frames": 2,
        "unlock_blank_sec": 0.0,
        "pingpong_guard_sec": 0.0,
        "auto_split_sec": 0.0,
    },
}


def normalize_sensitivity(name: str | None) -> str:
    key = (name or "standard").strip().lower()
    if key in CSLR_PRESETS:
        return key
    aliases = {
        "balanced": "standard",
        "default": "standard",
        "normal": "standard",
        "high": "strict",
        "fast": "sensitive",
        "simulation": "sim",
    }
    return aliases.get(key, "standard")


class CSLRStreamDecoder:
    """
    Per-session sliding-window decoder with:
    - Confidence & Top-1/Top-2 margin gating
    - Motion transition gating (suppresses raising/lowering/switching hand motion)
    - Hold-duration + consensus dual confirmation
    - Post-emit window flush & time/frame cooldown
    - Repetition lock & A->B->A ping-pong guard
    - Optional auto-split for starting a fresh sentence after long silence
    """

    def __init__(
        self,
        window_size: int | None = None,
        min_confidence: float | None = None,
        min_consensus: int | None = None,
        cooldown_frames: int | None = None,
        max_transition_motion: float | None = None,
        *,
        sensitivity: str = "standard",
        min_similarity: float | None = None,
        min_margin: float | None = None,
        min_hold_sec: float | None = None,
        cooldown_sec: float | None = None,
        unlock_blank_frames: int | None = None,
        unlock_blank_sec: float | None = None,
        pingpong_guard_sec: float | None = None,
        auto_split_sec: float | None = None,
    ) -> None:
        self.sensitivity = normalize_sensitivity(sensitivity)
        preset = CSLR_PRESETS[self.sensitivity]

        self.window_size = int(preset["window_size"] if window_size is None else window_size)
        self.min_confidence = float(preset["min_confidence"] if min_confidence is None else min_confidence)
        self.min_similarity = float(preset["min_similarity"] if min_similarity is None else min_similarity)
        self.min_margin = float(preset["min_margin"] if min_margin is None else min_margin)
        self.min_consensus = int(preset["min_consensus"] if min_consensus is None else min_consensus)
        self.min_hold_sec = float(preset["min_hold_sec"] if min_hold_sec is None else min_hold_sec)
        self.cooldown_frames = int(preset["cooldown_frames"] if cooldown_frames is None else cooldown_frames)
        self.cooldown_sec = float(preset["cooldown_sec"] if cooldown_sec is None else cooldown_sec)
        self.max_transition_motion = float(
            preset["max_transition_motion"] if max_transition_motion is None else max_transition_motion
        )
        self.unlock_blank_frames = int(
            preset["unlock_blank_frames"] if unlock_blank_frames is None else unlock_blank_frames
        )
        self.unlock_blank_sec = float(
            preset["unlock_blank_sec"] if unlock_blank_sec is None else unlock_blank_sec
        )
        self.pingpong_guard_sec = float(
            preset["pingpong_guard_sec"] if pingpong_guard_sec is None else pingpong_guard_sec
        )
        self.auto_split_sec = float(preset["auto_split_sec"] if auto_split_sec is None else auto_split_sec)

        self._window: deque[tuple[str, float, float]] = deque(maxlen=self.window_size)
        self._gloss_sequence: list[str] = []
        self._last_emitted_gloss: str | None = None
        self._prev_emitted_gloss: str | None = None
        self._frames_since_emit: int = self.cooldown_frames
        self._last_emit_ts: float = 0.0

        self._candidate_gloss: str | None = None
        self._candidate_start_ts: float = 0.0

        self._blank_streak: int = 0
        self._blank_start_ts: float = 0.0
        self._no_hand_since_ts: float = 0.0
        self._last_frame_ts: float = 0.0

        self.prev_hands: list[list[list[float]]] | None = None
        self.last_update_ts: float = 0.0

    def apply_preset(self, sensitivity: str) -> None:
        """Switch sensitivity preset in-place while preserving the current gloss sequence."""
        target = normalize_sensitivity(sensitivity)
        if target == self.sensitivity:
            return
        self.sensitivity = target
        preset = CSLR_PRESETS[target]
        self.window_size = int(preset["window_size"])
        self.min_confidence = float(preset["min_confidence"])
        self.min_similarity = float(preset["min_similarity"])
        self.min_margin = float(preset["min_margin"])
        self.min_consensus = int(preset["min_consensus"])
        self.min_hold_sec = float(preset["min_hold_sec"])
        self.cooldown_frames = int(preset["cooldown_frames"])
        self.cooldown_sec = float(preset["cooldown_sec"])
        self.max_transition_motion = float(preset["max_transition_motion"])
        self.unlock_blank_frames = int(preset["unlock_blank_frames"])
        self.unlock_blank_sec = float(preset["unlock_blank_sec"])
        self.pingpong_guard_sec = float(preset["pingpong_guard_sec"])
        self.auto_split_sec = float(preset["auto_split_sec"])

        old_items = list(self._window)[-self.window_size :]
        self._window = deque(old_items, maxlen=self.window_size)

    def check_gap_reset(self, gap_seconds: float = 0.8, now: float | None = None) -> None:
        """Clear stale prev_hands and transient voting window after a tracking gap."""
        ts = time.monotonic() if now is None else float(now)
        if self.last_update_ts > 0.0 and (ts - self.last_update_ts) > gap_seconds:
            gap = ts - self.last_update_ts
            self.prev_hands = None
            self._window.clear()
            self._candidate_gloss = None
            self._candidate_start_ts = 0.0
            if gap >= self.unlock_blank_sec:
                self._last_emitted_gloss = None
        self.last_update_ts = ts

    def on_no_hand(self, now: float | None = None) -> dict[str, Any]:
        """Called when webcam detects 0 hands: flush transient window & handle clean repeat unlock."""
        ts = time.monotonic() if now is None else float(now)
        self.prev_hands = None
        self._window.clear()
        self._candidate_gloss = None
        self._candidate_start_ts = 0.0
        if self._no_hand_since_ts <= 0.0:
            self._no_hand_since_ts = ts
        if (ts - self._no_hand_since_ts) >= self.unlock_blank_sec:
            self._last_emitted_gloss = None
        return {
            "gloss_sequence": list(self._gloss_sequence),
            "emitted_new": False,
            "emitted_gloss": None,
            "started_new_sentence": False,
            "stability": 0.0,
            "hold_progress": 0.0,
            "is_transition": False,
            "motion_energy": 0.0,
            "margin": 0.0,
            "gate_status": "idle",
            "sensitivity": self.sensitivity,
        }

    def _record_blank(self, ts: float, confidence: float, is_transition: bool) -> None:
        if is_transition:
            # Hand moved sharply: flush pre-movement frames & cancel hold timer cleanly
            self._window.clear()
            self._candidate_gloss = None
            self._candidate_start_ts = 0.0
        self._window.append(("<BLANK>", float(confidence), ts))
        self._blank_streak += 1
        if self._blank_start_ts <= 0.0:
            self._blank_start_ts = ts

        blank_elapsed = ts - self._blank_start_ts
        if self._blank_streak >= self.unlock_blank_frames and blank_elapsed >= self.unlock_blank_sec:
            self._last_emitted_gloss = None

    def update(
        self,
        gloss: str,
        confidence: float,
        motion_energy: float = 0.0,
        margin: float | None = None,
        similarity: float | None = None,
        min_similarity_override: float | None = None,
        now: float | None = None,
    ) -> dict[str, Any]:
        """Push a frame-level ISLR prediction and return updated CSLR sequence state."""
        ts = time.monotonic() if now is None else float(now)
        # Flush stale pre-pause voting window if a long gap occurred between frames
        if self._last_frame_ts > 0.0 and (ts - self._last_frame_ts) > 0.8:
            gap = ts - self._last_frame_ts
            self._window.clear()
            self._candidate_gloss = None
            self._candidate_start_ts = 0.0
            if gap >= self.unlock_blank_sec:
                self._last_emitted_gloss = None
        self._last_frame_ts = ts
        self._no_hand_since_ts = 0.0
        self._frames_since_emit += 1

        conf = float(confidence)
        motion = float(motion_energy)
        eff_margin = conf if margin is None else float(margin)
        eff_sim = conf if similarity is None else float(similarity)
        req_sim = self.min_similarity if min_similarity_override is None else float(min_similarity_override)

        emitted_new = False
        emitted_gloss: str | None = None
        started_new_sentence = False

        is_transition = motion > self.max_transition_motion
        low_conf = conf < self.min_confidence
        low_sim = eff_sim < req_sim
        low_margin = eff_margin < self.min_margin

        if not is_transition and not low_conf and not low_sim and not low_margin:
            self._window.append((gloss, conf, ts))
            self._blank_streak = 0
            self._blank_start_ts = 0.0
        else:
            self._record_blank(ts, conf, is_transition=is_transition)

        valid_entries = [(g, c, et) for g, c, et in self._window if g != "<BLANK>"]
        if not valid_entries:
            gate_status = (
                "transition"
                if is_transition
                else ("low_similarity" if low_sim else ("low_confidence" if low_conf else "low_margin"))
            )
            return {
                "gloss_sequence": list(self._gloss_sequence),
                "emitted_new": False,
                "emitted_gloss": None,
                "started_new_sentence": False,
                "stability": 0.0,
                "hold_progress": 0.0,
                "is_transition": is_transition,
                "motion_energy": round(motion, 4),
                "margin": round(eff_margin, 4),
                "similarity": round(eff_sim, 4),
                "gate_status": gate_status,
                "sensitivity": self.sensitivity,
            }

        counts = Counter(g for g, _, _ in valid_entries)
        top_gloss, top_count = counts.most_common(1)[0]
        stability = round(top_count / float(self.window_size), 3)

        # Anchor candidate hold start to the earliest frame of top_gloss in the current window
        if top_gloss != self._candidate_gloss:
            self._candidate_gloss = top_gloss
            self._candidate_start_ts = min(et for g, _, et in valid_entries if g == top_gloss)
        hold_elapsed = max(0.0, ts - self._candidate_start_ts)

        count_ratio = min(1.0, top_count / float(max(1, self.min_consensus)))
        time_ratio = 1.0 if self.min_hold_sec <= 0.0 else min(1.0, hold_elapsed / self.min_hold_sec)
        hold_progress = round(min(count_ratio, time_ratio), 3)

        is_duplicate = (
            self._last_emitted_gloss == top_gloss
            and (not self._gloss_sequence or self._gloss_sequence[-1] == top_gloss)
        )
        time_since_emit = (ts - self._last_emit_ts) if self._last_emit_ts > 0.0 else 1e9
        in_cooldown = (
            self._frames_since_emit < self.cooldown_frames
            or (self.cooldown_sec > 0.0 and time_since_emit < self.cooldown_sec)
        )
        is_pingpong = (
            self.pingpong_guard_sec > 0.0
            and self._prev_emitted_gloss is not None
            and top_gloss == self._prev_emitted_gloss
            and self._last_emitted_gloss != top_gloss
            and time_since_emit < self.pingpong_guard_sec
        )

        if is_transition:
            gate_status = "transition"
        elif low_sim:
            gate_status = "low_similarity"
        elif low_conf:
            gate_status = "low_confidence"
        elif low_margin:
            gate_status = "low_margin"
        elif is_duplicate:
            gate_status = "locked_duplicate"
        elif is_pingpong:
            gate_status = "pingpong_blocked"
        elif in_cooldown:
            gate_status = "cooldown"
        else:
            gate_status = "holding"

        consensus_met = top_count >= self.min_consensus and hold_elapsed >= self.min_hold_sec

        if (
            consensus_met
            and not is_duplicate
            and not in_cooldown
            and not is_pingpong
            and not is_transition
            and not low_conf
            and not low_sim
            and not low_margin
        ):
            # Start a fresh sentence cleanly after long silence since the last emitted sign
            if (
                self.auto_split_sec > 0.0
                and self._gloss_sequence
                and self._last_emit_ts > 0.0
                and time_since_emit >= self.auto_split_sec
            ):
                self._gloss_sequence.clear()
                self._prev_emitted_gloss = None
                started_new_sentence = True

            self._prev_emitted_gloss = self._last_emitted_gloss
            self._gloss_sequence.append(top_gloss)
            self._last_emitted_gloss = top_gloss
            self._last_emit_ts = ts
            self._frames_since_emit = 0
            self._blank_streak = 0
            self._blank_start_ts = 0.0
            self._window.clear()
            self._candidate_gloss = None
            self._candidate_start_ts = 0.0
            emitted_new = True
            emitted_gloss = top_gloss
            hold_progress = 1.0
            gate_status = "emitted"

        return {
            "gloss_sequence": list(self._gloss_sequence),
            "emitted_new": emitted_new,
            "emitted_gloss": emitted_gloss,
            "started_new_sentence": started_new_sentence,
            "stability": stability,
            "hold_progress": hold_progress,
            "is_transition": is_transition,
            "motion_energy": round(motion, 4),
            "margin": round(eff_margin, 4),
            "similarity": round(eff_sim, 4),
            "gate_status": gate_status,
            "sensitivity": self.sensitivity,
        }

    def reset(self) -> list[str]:
        self._window.clear()
        self._gloss_sequence.clear()
        self._last_emitted_gloss = None
        self._prev_emitted_gloss = None
        self._frames_since_emit = self.cooldown_frames
        self._last_emit_ts = 0.0
        self._candidate_gloss = None
        self._candidate_start_ts = 0.0
        self._blank_streak = 0
        self._blank_start_ts = 0.0
        self._no_hand_since_ts = 0.0
        self._last_frame_ts = 0.0
        self.prev_hands = None
        self.last_update_ts = 0.0
        return []

    def remove_at(self, index: int) -> list[str]:
        if 0 <= index < len(self._gloss_sequence):
            self._gloss_sequence.pop(index)
            self._last_emitted_gloss = self._gloss_sequence[-1] if self._gloss_sequence else None
            self._prev_emitted_gloss = self._gloss_sequence[-2] if len(self._gloss_sequence) >= 2 else None
        return list(self._gloss_sequence)

    def pop_last(self) -> list[str]:
        if self._gloss_sequence:
            self._gloss_sequence.pop()
            self._last_emitted_gloss = self._gloss_sequence[-1] if self._gloss_sequence else None
            self._prev_emitted_gloss = self._gloss_sequence[-2] if len(self._gloss_sequence) >= 2 else None
        return list(self._gloss_sequence)

    def get_sequence(self) -> list[str]:
        return list(self._gloss_sequence)


class CSLRSessionManager:
    """Manages isolated CSLRStreamDecoder instances per session_id with LRU eviction cap."""

    def __init__(self, max_sessions: int = 128, **decoder_kwargs: Any) -> None:
        self._max_sessions = max(8, int(max_sessions))
        self._decoder_kwargs = decoder_kwargs
        self._sessions: OrderedDict[str, CSLRStreamDecoder] = OrderedDict()

    def get(self, session_id: str = "default") -> CSLRStreamDecoder:
        sid = session_id or "default"
        if sid in self._sessions:
            self._sessions.move_to_end(sid)
            return self._sessions[sid]
        if len(self._sessions) >= self._max_sessions:
            self._sessions.popitem(last=False)
        decoder = CSLRStreamDecoder(**self._decoder_kwargs)
        self._sessions[sid] = decoder
        return decoder

    def reset(self, session_id: str = "default") -> list[str]:
        return self.get(session_id).reset()

    def remove_at(self, session_id: str, index: int) -> list[str]:
        return self.get(session_id).remove_at(index)

    def pop_last(self, session_id: str = "default") -> list[str]:
        return self.get(session_id).pop_last()
