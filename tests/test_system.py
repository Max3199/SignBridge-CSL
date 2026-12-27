"""
SignBridge CSL 端到端单元测试与接口验收套件（覆盖 126 词单双手全链路、本地 MediaPipe 资源与 CSL 语法翻译）。
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from backend.database import SignBridgeDB
from backend.main import app, state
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

    def test_01_lexicon_integrity_126_signs(self) -> None:
        self.assertEqual(len(CSL_LEXICON), 66)
        self.assertEqual(len(TWO_HAND_LEXICON), 60)
        self.assertEqual(len(FULL_LEXICON), 126)
        self.assertEqual(len({s["id"] for s in FULL_LEXICON}), 126)
        self.assertEqual(len({s["gloss"] for s in FULL_LEXICON}), 126)

        # Full 0-10 + 百/千/万 Chinese digits
        for d in ["零", "一", "二", "三", "四", "五", "六", "七", "八", "九", "十", "百", "千", "万"]:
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

        pair = np.asarray(SIGN_BY_GLOSS["地铁"]["canonical_hands"], dtype=np.float32)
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
        self.assertEqual(metrics["num_classes"], 66)
        self.assertEqual(len(metrics["confusion_matrix"]), 66)

        dual = metrics["dual_hand"]
        self.assertGreaterEqual(dual["accuracy"], 0.94)
        self.assertGreaterEqual(dual["macro_f1"], 0.94)
        self.assertEqual(dual["num_sign_classes"], 60)
        self.assertEqual(len(dual["confusion_matrix"]), 61)

    def test_04_recognition_all_126_signs(self) -> None:
        single_correct = 0
        for sign in CSL_LEXICON:
            resp = self.client.post(
                "/api/recognize",
                json={"landmarks": sign["canonical_landmarks"], "session_id": "test_s126", "append_to_cslr": False},
            )
            self.assertEqual(resp.status_code, 200)
            if resp.json()["best"]["gloss"] == sign["gloss"]:
                single_correct += 1
        self.assertGreaterEqual(single_correct / len(CSL_LEXICON), 0.95)

        dual_correct = 0
        for sign in TWO_HAND_LEXICON:
            resp = self.client.post(
                "/api/recognize",
                json={
                    "hands": sign["canonical_hands"],
                    "handedness": ["左手", "右手"],
                    "session_id": "test_d126",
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
        lm_l = np.asarray(SIGN_BY_GLOSS["写字"]["canonical_landmarks"], dtype=np.float32).copy()
        lm_r = np.asarray(SIGN_BY_GLOSS["害怕"]["canonical_landmarks"], dtype=np.float32).copy()
        lm_l[:, 0] = lm_l[:, 0] - lm_l[0, 0] + 0.25
        lm_r[:, 0] = lm_r[:, 0] - lm_r[0, 0] + 0.75
        resp = self.client.post(
            "/api/recognize",
            json={
                "hands": [lm_l.tolist(), lm_r.tolist()],
                "handedness": ["左手", "右手"],
                "session_id": "test_indep126",
                "append_to_cslr": False,
                "recognition_mode": "auto",
            },
        )
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["hand_mode"], "two_hands_independent")
        detected = {h["best"]["gloss"] for h in data["per_hand"]}
        self.assertIn("写字", detected)
        self.assertIn("害怕", detected)

    def test_05_cslr_and_live_rest_translation_sync(self) -> None:
        self.client.post("/api/cslr/reset", json={"session_id": "sync_126"})
        pair = SIGN_BY_GLOSS["医生"]["canonical_hands"]
        last = {}
        for _ in range(4):
            last = self.client.post(
                "/api/recognize",
                json={"hands": pair, "session_id": "sync_126", "append_to_cslr": True},
            ).json()
        self.assertIn("医生", last["cslr"]["gloss_sequence"])
        self.assertIn("医生", last["translation"])

        rem = self.client.post("/api/cslr/remove", json={"session_id": "sync_126", "index": 0}).json()
        self.assertEqual(rem["gloss_sequence"], [])
        self.assertEqual(rem["translation"], "")

    def test_06_slt_csl_grammar_reordering(self) -> None:
        translator = SignLanguageTranslator()
        for demo in DEMO_SENTENCES:
            res = translator.translate(demo["glosses"])
            self.assertEqual(res["translation"], demo["expected_translation"])

        self.assertEqual(translator.translate(["水", "我", "需要"])["translation"], "我需要喝水。")
        self.assertEqual(translator.translate(["地铁", "在哪里", "请问"])["translation"], "请问，地铁在哪里？")
        self.assertIn("二百五十", translator.translate(["二", "百", "五", "十"])["translation"])
        self.assertIn("三位同学", translator.translate(["三", "同学", "一起", "拍照"])["translation"])

    def test_07_local_mediapipe_assets_served_with_wasm_mime(self) -> None:
        r_js = self.client.get("/static/vendor/mediapipe/hands/hands.js")
        self.assertEqual(r_js.status_code, 200)
        r_wasm = self.client.get("/static/vendor/mediapipe/hands/hands_solution_simd_wasm_bin.wasm")
        self.assertEqual(r_wasm.status_code, 200)
        self.assertIn("wasm", r_wasm.headers.get("content-type", "").lower())

    def test_08_custom_enrollment_and_websocket(self) -> None:
        base = np.asarray(SIGN_BY_GLOSS["五"]["canonical_landmarks"], dtype=np.float32)
        custom_lm = base.copy()
        wrist = custom_lm[0].copy()
        rel = custom_lm - wrist
        rel[:, 0] = -rel[:, 0] * 0.6
        rel[:, 1] = -rel[:, 1] * 0.65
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
        self.assertEqual(resp.json()["total_classes"], 127)

        pair_cam = SIGN_BY_GLOSS["拍照"]["canonical_hands"]
        with self.client.websocket_connect("/ws/stream") as ws:
            last_msg = {}
            for _ in range(4):
                ws.send_json({"hands": pair_cam, "handedness": ["左手", "右手"], "session_id": "ws_cam"})
                last_msg = ws.receive_json()
            self.assertEqual(last_msg["best"]["gloss"], "拍照")
            self.assertEqual(last_msg["hand_mode"], "two_hands")
            self.assertIn("拍", last_msg["translation"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
