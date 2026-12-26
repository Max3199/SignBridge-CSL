"""
连续手语识别（CSLR）流式滑动窗口解码器。

参考依据：
- 关忠 (2026): 连续手语识别（CSLR）通过时序平滑与类 CTC 重复折叠输出干净的 Gloss 词序。
"""

from __future__ import annotations

from collections import Counter, deque
from typing import Any


class CSLRStreamDecoder:
    """Per-session sliding-window decoder with confidence gating, stability scoring, and CTC-style duplicate collapse."""

    def __init__(
        self,
        window_size: int = 5,
        min_confidence: float = 0.55,
        min_consensus: int = 3,
        cooldown_frames: int = 4,
    ) -> None:
        self.window_size = window_size
        self.min_confidence = min_confidence
        self.min_consensus = min_consensus
        self.cooldown_frames = cooldown_frames

        self._window: deque[tuple[str, float]] = deque(maxlen=window_size)
        self._gloss_sequence: list[str] = []
        self._last_emitted_gloss: str | None = None
        self._frames_since_emit: int = cooldown_frames
        self._different_streak: int = 0

    def update(self, gloss: str, confidence: float) -> dict[str, Any]:
        """Push a frame-level ISLR prediction and return updated CSLR sequence state."""
        self._frames_since_emit += 1
        emitted_new = False

        if confidence >= self.min_confidence:
            self._window.append((gloss, float(confidence)))
        else:
            # Blank/uncertain frame resets repetition lock cleanly (CTC blank semantics)
            self._window.append(("<BLANK>", float(confidence)))
            self._different_streak += 1
            if self._different_streak >= 2:
                self._last_emitted_gloss = None

        # Compute majority vote & stability over non-blank tokens in window
        valid_tokens = [g for g, _ in self._window if g != "<BLANK>"]
        if not valid_tokens:
            return {
                "gloss_sequence": list(self._gloss_sequence),
                "emitted_new": False,
                "stability": 0.0,
            }

        counts = Counter(valid_tokens)
        top_gloss, top_count = counts.most_common(1)[0]
        stability = round(top_count / float(self.window_size), 3)

        if top_gloss != self._last_emitted_gloss:
            self._different_streak += 1
        else:
            self._different_streak = 0

        # Emit when consensus is reached and not a duplicate of the active sustained sign
        if top_count >= self.min_consensus:
            is_duplicate = (
                self._last_emitted_gloss == top_gloss
                and (not self._gloss_sequence or self._gloss_sequence[-1] == top_gloss)
            )
            if not is_duplicate and self._frames_since_emit >= self.cooldown_frames:
                self._gloss_sequence.append(top_gloss)
                self._last_emitted_gloss = top_gloss
                self._frames_since_emit = 0
                self._different_streak = 0
                emitted_new = True

        return {
            "gloss_sequence": list(self._gloss_sequence),
            "emitted_new": emitted_new,
            "stability": stability,
        }

    def reset(self) -> list[str]:
        self._window.clear()
        self._gloss_sequence.clear()
        self._last_emitted_gloss = None
        self._frames_since_emit = self.cooldown_frames
        self._different_streak = 0
        return []

    def remove_at(self, index: int) -> list[str]:
        if 0 <= index < len(self._gloss_sequence):
            self._gloss_sequence.pop(index)
            self._last_emitted_gloss = self._gloss_sequence[-1] if self._gloss_sequence else None
        return list(self._gloss_sequence)

    def get_sequence(self) -> list[str]:
        return list(self._gloss_sequence)


class CSLRSessionManager:
    """Manages isolated CSLRStreamDecoder instances per session_id."""

    def __init__(self, **decoder_kwargs: Any) -> None:
        self._decoder_kwargs = decoder_kwargs
        self._sessions: dict[str, CSLRStreamDecoder] = {}

    def get(self, session_id: str = "default") -> CSLRStreamDecoder:
        sid = session_id or "default"
        if sid not in self._sessions:
            self._sessions[sid] = CSLRStreamDecoder(**self._decoder_kwargs)
        return self._sessions[sid]

    def reset(self, session_id: str = "default") -> list[str]:
        return self.get(session_id).reset()

    def remove_at(self, session_id: str, index: int) -> list[str]:
        return self.get(session_id).remove_at(index)
