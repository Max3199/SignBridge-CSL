"""
SignBridge CSL 端到端单元测试与接口验收套件（覆盖 66 词单双手全链路、本地 MediaPipe 资源与 CSL 语法翻译）。
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from backend.database import SignBridgeDB
from backend.main import app, state
from backend.ml.cslr import CSLRStreamDecoder
from backend.ml.features import extract_hand_features, extract_two_hand_features
from backend.ml.lexicon import CSL_LEXICON, DEMO_SENTENCES, FULL_LEXICON, SIGN_BY_GLOSS, TWO_HAND_LEXICON
from backend.ml.train import DUAL_WEIGHTS_PATH, METRICS_PATH, WEIGHTS_PATH, train_and_save
from backend.ml.translator import SignLanguageTranslator


class TestSignLanguageSystem(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not WEIGHTS_PATH.exists() or not DUAL_WEIGHTS_PATH.exists() or not METRICS_PATH.exists():
            train_and_save()
        cls._tmp_dir = tempfile.TemporaryDirectory()
        state.db = SignBridgeDB(Path(cls._tmp_dir.name) / "test_signbridge.db")
        state.load_or_train()
        cls.client = TestClient(app)

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp_dir.cleanup()

    def test_01_lexicon_integrity_66_signs(self) -> None:
        self.assertEqual(len(CSL_LEXICON), 42)
        self.assertEqual(len(TWO_HAND_LEXICON), 24)
        self.assertEqual(len(FULL_LEXICON), 66)

        # Verify full 0-10 Chinese digits are present
        for d in ["零", "一", "二", "三", "四", "五", "六", "七", "八", "九", "十"]:
            self.assertIn(d, SIGN_BY_GLOSS)

        for sign in CSL_LEXICON:
            self.assertEqual(sign["hand_mode"], "single")
            self.assertEqual(np.asarray(sign["canonical_landmarks"], dtype=np.float32).shape, (21, 3))
            self.assertEqual(np.asarray(sign["frames"], dtype=np.float32).shape, (12, 21, 3))
        for sign in TWO_HAND_LEXICON:
            self.assertEqual(sign["hand_mode"], "two")
            self.assertEqual(np.asarray(sign["canonical_hands"], dtype=np.float32).shape, (2, 21, 3))
            self.assertEqual(np.asarray(sign["frames_hands"], dtype=np.float32).shape, (12, 2, 21, 3))
        for demo in DEMO_SENTENCES:
            for g in demo["glosses"]:
                self.assertIn(g, SIGN_BY_GLOSS)

    def test_02_feature_extraction_single_and_dual(self) -> None:
        lm = np.asarray(SIGN_BY_GLOSS["五"]["canonical_landmarks"], dtype=np.float32)
        feat, summary = extract_hand_features(lm)
        self.assertEqual(feat.shape, (90,))
        self.assertFalse(np.any(np.isnan(feat)))
        self.assertGreater(summary["hand_openness"], 0.6)

        pair = np.asarray(SIGN_BY_GLOSS["停止"]["canonical_hands"], dtype=np.float32)
        feat_lr, sum_dual = extract_two_hand_features(pair)
        feat_rl, _ = extract_two_hand_features(pair[::-1])
        pair_mirror = pair.copy()
        pair_mirror[:, :, 0] = 1.0 - pair_mirror[:, :, 0]
        feat_mirror, _ = extract_two_hand_features(pair_mirror)

        self.assertEqual(feat_lr.shape, (200,))
        self.assertEqual(sum_dual["hand_count"], 2)
        self.assertTrue(np.allclose(feat_lr, feat_rl, atol=1e-5))
        self.assertTrue(np.allclose(feat_lr, feat_mirror, atol=1e-4))

    def test_03_cnn_metrics_and_accuracy(self) -> None:
        resp = self.client.get("/api/metrics")
        self.assertEqual(resp.status_code, 200)
        metrics = resp.json()
        self.assertGreaterEqual(metrics["accuracy"], 0.94)
        self.assertGreaterEqual(metrics["macro_f1"], 0.94)
        self.assertEqual(metrics["num_classes"], 42)
        self.assertEqual(len(metrics["confusion_matrix"]), 42)

        dual = metrics["dual_hand"]
        self.assertGreaterEqual(dual["accuracy"], 0.94)
        self.assertGreaterEqual(dual["macro_f1"], 0.94)
        self.assertEqual(dual["num_sign_classes"], 24)
        self.assertEqual(len(dual["confusion_matrix"]), 25)

    def test_04_recognition_all_66_signs(self) -> None:
        single_correct = 0
        for sign in CSL_LEXICON:
            resp = self.client.post(
                "/api/recognize",
                json={"landmarks": sign["canonical_landmarks"], "session_id": "test_s66", "append_to_cslr": False},
            )
            self.assertEqual(resp.status_code, 200)
            data = resp.json()
            if data["best"]["gloss"] == sign["gloss"]:
                single_correct += 1
        self.assertGreaterEqual(single_correct / len(CSL_LEXICON), 0.95)

        dual_correct = 0
        for sign in TWO_HAND_LEXICON:
            resp = self.client.post(
                "/api/recognize",
                json={
                    "hands": sign["canonical_hands"],
                    "handedness": ["左手", "右手"],
                    "session_id": "test_d66",
                    "append_to_cslr": False,
                },
            )
            self.assertEqual(resp.status_code, 200)
            data = resp.json()
            self.assertEqual(data["hand_mode"], "two_hands")
            if data["best"]["gloss"] == sign["gloss"]:
                dual_correct += 1
        self.assertGreaterEqual(dual_correct / len(TWO_HAND_LEXICON), 0.95)

    def test_04b_two_hands_independent_fallback(self) -> None:
        lm_l = np.asarray(SIGN_BY_GLOSS["七"]["canonical_landmarks"], dtype=np.float32).copy()
        lm_r = np.asarray(SIGN_BY_GLOSS["爱"]["canonical_landmarks"], dtype=np.float32).copy()
        lm_l[:, 0] = lm_l[:, 0] - lm_l[0, 0] + 0.25
        lm_r[:, 0] = lm_r[:, 0] - lm_r[0, 0] + 0.75
        resp = self.client.post(
            "/api/recognize",
            json={
                "hands": [lm_l.tolist(), lm_r.tolist()],
                "handedness": ["左手", "右手"],
                "session_id": "test_indep66",
                "append_to_cslr": False,
                "recognition_mode": "auto",
            },
        )
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["hand_mode"], "two_hands_independent")
        detected = {h["best"]["gloss"] for h in data["per_hand"]}
        self.assertIn("七", detected)
        self.assertIn("爱", detected)

    def test_05_cslr_and_live_rest_translation_sync(self) -> None:
        # REST /api/recognize must immediately return live translation when CSLR emits a token!
        self.client.post("/api/cslr/reset", json={"session_id": "sync_s1"})
        pair_jiayou = SIGN_BY_GLOSS["加油"]["canonical_hands"]
        last = {}
        for _ in range(4):
            last = self.client.post(
                "/api/recognize",
                json={"hands": pair_jiayou, "session_id": "sync_s1", "append_to_cslr": True},
            ).json()
        self.assertIn("加油", last["cslr"]["gloss_sequence"])
        self.assertTrue(len(last["translation"]) > 0)
        self.assertIsNotNone(last["slt"])

        # Removing token updates translation cleanly
        rem = self.client.post("/api/cslr/remove", json={"session_id": "sync_s1", "index": 0}).json()
        self.assertEqual(rem["gloss_sequence"], [])
        self.assertEqual(rem["translation"], "")

    def test_06_slt_csl_grammar_reordering(self) -> None:
        translator = SignLanguageTranslator()
        for demo in DEMO_SENTENCES:
            res = translator.translate(demo["glosses"])
            self.assertEqual(res["translation"], demo["expected_translation"])

        # Topic-comment (OSV) reordering: "水 我 需要" -> "我需要喝水。"
        r1 = translator.translate(["水", "我", "需要"])
        self.assertEqual(r1["translation"], "我需要喝水。")

        # Misplaced "请问" at end of question: "医院 在哪里 请问" -> "请问，医院在哪里？"
        r2 = translator.translate(["医院", "在哪里", "请问"])
        self.assertEqual(r2["translation"], "请问，医院在哪里？")

        # Measure words & digits: "三 朋友 一起 吃饭"
        r3 = translator.translate(["三", "朋友", "一起", "吃饭"])
        self.assertIn("三位朋友", r3["translation"])
        self.assertIn("一起去吃饭", r3["translation"])

        # Pure digit sequence
        r4 = translator.translate(["一", "三", "五", "八", "十"])
        self.assertIn("一三五八十", r4["translation"])

    def test_07_local_mediapipe_assets_served_with_wasm_mime(self) -> None:
        r_js = self.client.get("/static/vendor/mediapipe/hands/hands.js")
        self.assertEqual(r_js.status_code, 200)
        self.assertGreater(len(r_js.content), 10000)

        r_wasm = self.client.get("/static/vendor/mediapipe/hands/hands_solution_simd_wasm_bin.wasm")
        self.assertEqual(r_wasm.status_code, 200)
        self.assertIn("wasm", r_wasm.headers.get("content-type", "").lower())

    def test_08_custom_enrollment_and_websocket(self) -> None:
        base = np.asarray(SIGN_BY_GLOSS["五"]["canonical_landmarks"], dtype=np.float32)
        custom_lm = base.copy()
        wrist = custom_lm[0].copy()
        rel = custom_lm - wrist
        # Create unique twisted gesture
        rel[:, 0] = -rel[:, 0]
        rel[:, 1] = -rel[:, 1] * 0.7
        custom_lm = np.clip(rel + np.array([0.5, 0.35, 0.0], dtype=np.float32), 0.05, 0.95)

        resp = self.client.post(
            "/api/enroll",
            json={
                "gloss": "自定义新词",
                "category": "自定义手势",
                "hand_mode": "single",
                "landmarks_samples": [custom_lm.tolist(), (custom_lm + 0.002).tolist()],
            },
        )
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.json()["total_classes"], 67)

        # WebSocket /ws/stream with asymmetric two-hand sign "停止"
        pair_stop = SIGN_BY_GLOSS["停止"]["canonical_hands"]
        with self.client.websocket_connect("/ws/stream") as ws:
            last_msg = {}
            for _ in range(4):
                ws.send_json({"hands": pair_stop, "handedness": ["左手", "右手"], "session_id": "ws_stop"})
                last_msg = ws.receive_json()
            self.assertEqual(last_msg["best"]["gloss"], "停止")
            self.assertEqual(last_msg["hand_mode"], "two_hands")
            self.assertIn("停止", last_msg["translation"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
