"""
SignBridge CSL 端到端单元测试与接口验收套件（覆盖 PyTorch GPU 三分支 200 核心词 + 26 汉语指拼字母、
多帧序列识别、运动门控、自定义手势完整增删查与骨架回显、本地 MediaPipe 资产与词性驱动 SLT 翻译）。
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
from backend.ml.features import compute_motion_energy, extract_hand_features, extract_two_hand_features
from backend.ml.lexicon import (
    ALL_LEXICON,
    CSL_LEXICON,
    DEMO_SENTENCES,
    FINGERSPELL_LEXICON,
    FULL_LEXICON,
    SIGN_BY_GLOSS,
    TWO_HAND_LEXICON,
)
from backend.ml.train import (
    DUAL_WEIGHTS_PATH,
    FINGERSPELL_WEIGHTS_PATH,
    METRICS_PATH,
    WEIGHTS_PATH,
    train_and_save,
)
from backend.ml.translator import SignLanguageTranslator


class TestSignLanguageSystem(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if (
            not WEIGHTS_PATH.exists()
            or not DUAL_WEIGHTS_PATH.exists()
            or not FINGERSPELL_WEIGHTS_PATH.exists()
            or not METRICS_PATH.exists()
        ):
            train_and_save()
        cls._tmp_dir = tempfile.TemporaryDirectory()
        state.db = SignBridgeDB(Path(cls._tmp_dir.name) / "test_signbridge.db")
        state.load_or_train()
        cls.client = TestClient(app)

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp_dir.cleanup()

    def test_01_lexicon_integrity_226_symbols(self) -> None:
        self.assertEqual(len(CSL_LEXICON), 66)
        self.assertEqual(len(TWO_HAND_LEXICON), 134)
        self.assertEqual(len(FULL_LEXICON), 200)
        self.assertEqual(len(FINGERSPELL_LEXICON), 26)
        self.assertEqual(len(ALL_LEXICON), 226)
        self.assertEqual(len({s["id"] for s in ALL_LEXICON}), 226)
        self.assertEqual(len({s["gloss"] for s in ALL_LEXICON}), 226)

        for d in ["零", "一", "二", "三", "四", "五", "六", "七", "八", "九", "十", "百", "千", "万"]:
            self.assertIn(d, SIGN_BY_GLOSS)
        for ch in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
            self.assertIn(ch, SIGN_BY_GLOSS)

        for sign in CSL_LEXICON + FINGERSPELL_LEXICON:
            self.assertEqual(np.asarray(sign["canonical_landmarks"], dtype=np.float32).shape, (21, 3))
            self.assertEqual(np.asarray(sign["frames"], dtype=np.float32).shape, (12, 21, 3))
        for sign in TWO_HAND_LEXICON:
            self.assertEqual(sign["hand_mode"], "two")
            self.assertEqual(np.asarray(sign["canonical_hands"], dtype=np.float32).shape, (2, 21, 3))
            self.assertEqual(np.asarray(sign["frames_hands"], dtype=np.float32).shape, (12, 2, 21, 3))
        self.assertEqual(len(DEMO_SENTENCES), 15)
        for demo in DEMO_SENTENCES:
            for g in demo["glosses"]:
                self.assertIn(g, SIGN_BY_GLOSS)

    def test_02_feature_extraction_and_motion_energy(self) -> None:
        lm = np.asarray(SIGN_BY_GLOSS["五"]["canonical_landmarks"], dtype=np.float32)
        feat, summary = extract_hand_features(lm)
        self.assertEqual(feat.shape, (90,))
        self.assertFalse(np.any(np.isnan(feat)))
        self.assertGreater(summary["hand_openness"], 0.6)

        pair = np.asarray(SIGN_BY_GLOSS["高铁"]["canonical_hands"], dtype=np.float32)
        feat_lr, sum_dual = extract_two_hand_features(pair)
        feat_rl, _ = extract_two_hand_features(pair[::-1])
        pair_mirror = pair.copy()
        pair_mirror[:, :, 0] = 1.0 - pair_mirror[:, :, 0]
        feat_mirror, _ = extract_two_hand_features(pair_mirror)

        self.assertEqual(feat_lr.shape, (200,))
        self.assertEqual(sum_dual["hand_count"], 2)
        self.assertTrue(np.allclose(feat_lr, feat_rl, atol=1e-5))
        self.assertTrue(np.allclose(feat_lr, feat_mirror, atol=1e-4))

        # Motion energy checks
        self.assertEqual(compute_motion_energy([lm], [lm]), 0.0)
        lm_shifted = lm.copy()
        lm_shifted[:, 0] += 0.25
        self.assertGreater(compute_motion_energy([lm], [lm_shifted]), 0.55)

    def test_03_gpu_tri_branch_metrics_and_accuracy(self) -> None:
        health = self.client.get("/api/health").json()
        self.assertEqual(health["status"], "ok")
        self.assertEqual(health["num_classes"], 200)
        self.assertEqual(health["fingerspell_classes"], 26)
        self.assertEqual(health["total_symbols"], 226)
        self.assertIn("compute", health)

        resp = self.client.get("/api/metrics")
        self.assertEqual(resp.status_code, 200)
        metrics = resp.json()
        self.assertGreaterEqual(metrics["accuracy"], 0.95)
        self.assertGreaterEqual(metrics["macro_f1"], 0.95)
        self.assertEqual(metrics["num_classes"], 66)
        self.assertEqual(len(metrics["confusion_matrix"]), 66)
        self.assertIn("top_confusions", metrics)

        dual = metrics["dual_hand"]
        self.assertGreaterEqual(dual["accuracy"], 0.95)
        self.assertGreaterEqual(dual["macro_f1"], 0.95)
        self.assertEqual(dual["num_sign_classes"], 134)
        self.assertEqual(len(dual["confusion_matrix"]), 135)
        self.assertIn("top_confusions", dual)

        fs = metrics["fingerspell"]
        self.assertGreaterEqual(fs["accuracy"], 0.96)
        self.assertGreaterEqual(fs["macro_f1"], 0.96)
        self.assertEqual(fs["num_classes"], 26)
        self.assertEqual(len(fs["confusion_matrix"]), 26)

    def test_04_recognition_all_226_symbols(self) -> None:
        single_correct = 0
        for sign in CSL_LEXICON:
            resp = self.client.post(
                "/api/recognize",
                json={"landmarks": sign["canonical_landmarks"], "session_id": "test_s200", "append_to_cslr": False},
            )
            self.assertEqual(resp.status_code, 200)
            if resp.json()["best"]["gloss"] == sign["gloss"]:
                single_correct += 1
        self.assertGreaterEqual(single_correct / len(CSL_LEXICON), 0.96)

        dual_correct = 0
        for sign in TWO_HAND_LEXICON:
            resp = self.client.post(
                "/api/recognize",
                json={
                    "hands": sign["canonical_hands"],
                    "handedness": ["左手", "右手"],
                    "session_id": "test_d200",
                    "append_to_cslr": False,
                },
            )
            self.assertEqual(resp.status_code, 200)
            data = resp.json()
            self.assertEqual(data["hand_mode"], "two_hands")
            if data["best"]["gloss"] == sign["gloss"]:
                dual_correct += 1
        self.assertGreaterEqual(dual_correct / len(TWO_HAND_LEXICON), 0.96)

        fs_correct = 0
        for letter in FINGERSPELL_LEXICON:
            resp = self.client.post(
                "/api/recognize",
                json={
                    "landmarks": letter["canonical_landmarks"],
                    "session_id": "test_fs26",
                    "append_to_cslr": False,
                    "recognition_mode": "fingerspell",
                },
            )
            self.assertEqual(resp.status_code, 200)
            data = resp.json()
            self.assertEqual(data["hand_mode"], "fingerspell")
            if data["best"]["gloss"] == letter["gloss"]:
                fs_correct += 1
        self.assertGreaterEqual(fs_correct / len(FINGERSPELL_LEXICON), 0.96)

    def test_04b_two_hands_independent_and_multiframe_sequence(self) -> None:
        lm_l = np.asarray(SIGN_BY_GLOSS["写字"]["canonical_landmarks"], dtype=np.float32).copy()
        lm_r = np.asarray(SIGN_BY_GLOSS["害怕"]["canonical_landmarks"], dtype=np.float32).copy()
        lm_l[:, 0] = lm_l[:, 0] - lm_l[0, 0] + 0.25
        lm_r[:, 0] = lm_r[:, 0] - lm_r[0, 0] + 0.75
        resp = self.client.post(
            "/api/recognize",
            json={
                "hands": [lm_l.tolist(), lm_r.tolist()],
                "handedness": ["左手", "右手"],
                "session_id": "test_indep200",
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

        # True multi-frame sequence inference
        seq_resp = self.client.post(
            "/api/recognize",
            json={
                "sequence": SIGN_BY_GLOSS["你好"]["frames"],
                "session_id": "test_seq",
                "append_to_cslr": False,
            },
        )
        self.assertEqual(seq_resp.status_code, 200)
        seq_data = seq_resp.json()
        self.assertEqual(seq_data["best"]["gloss"], "你好")
        self.assertEqual(seq_data["feature_summary"]["sequence_frames"], 12)

    def test_05_cslr_motion_gating_undo_and_sync(self) -> None:
        # 1. Motion transition gating
        dec = CSLRStreamDecoder(window_size=5, min_confidence=0.45, min_consensus=3, max_transition_motion=0.50)
        for i in range(4):
            st = dec.update("你好", 0.95, motion_energy=0.80, now=1.0 + i * 0.15)  # rapid transition -> gated!
            self.assertTrue(st["is_transition"])
            self.assertEqual(st["gate_status"], "transition")
        self.assertEqual(dec.get_sequence(), [])

        # 2. Realistic webcam two-action anti-false-trigger scenario (standard preset)
        cam = CSLRStreamDecoder(sensitivity="standard")
        t = 10.0
        # Brief ambiguous hand-raise frames (low conf / low margin) -> must not trigger
        for _ in range(5):
            st = cam.update("五", 0.52, motion_energy=0.05, margin=0.09, now=t)
            self.assertFalse(st["emitted_new"])
            t += 0.12
        # Moving transition frames -> must not trigger
        for _ in range(4):
            st = cam.update("你好", 0.88, motion_energy=0.42, margin=0.70, now=t)
            self.assertFalse(st["emitted_new"])
            self.assertTrue(st["is_transition"])
            t += 0.12
        # Hold Gesture 1 ("你好") steadily for ~0.84s -> emits ONCE
        emits_g1 = 0
        for _ in range(8):
            st = cam.update("你好", 0.91, motion_energy=0.06, margin=0.78, now=t)
            if st["emitted_new"]:
                emits_g1 += 1
            t += 0.12
        self.assertEqual(emits_g1, 1)
        # Continue holding Gesture 1 with brief 2-frame flicker -> must NOT re-trigger
        for idx in range(10):
            conf = 0.40 if idx in (2, 3) else 0.90
            st = cam.update("你好", conf, motion_energy=0.05, margin=0.75, now=t)
            self.assertFalse(st["emitted_new"])
            t += 0.12
        # Transition movement + random 2-frame glitch pose -> must NOT trigger
        for _ in range(3):
            cam.update("水", 0.85, motion_energy=0.38, margin=0.60, now=t)
            t += 0.12
        for _ in range(2):
            st = cam.update("水", 0.82, motion_energy=0.08, margin=0.55, now=t)
            self.assertFalse(st["emitted_new"])
            t += 0.12
        # Hold Gesture 2 ("谢谢") steadily -> emits ONCE
        emits_g2 = 0
        for _ in range(8):
            st = cam.update("谢谢", 0.92, motion_energy=0.05, margin=0.80, now=t)
            if st["emitted_new"]:
                emits_g2 += 1
            t += 0.12
        self.assertEqual(emits_g2, 1)
        # Immediate brief bounce back to "你好" within pingpong guard -> blocked
        for _ in range(6):
            st = cam.update("你好", 0.90, motion_energy=0.04, margin=0.72, now=t)
            self.assertFalse(st["emitted_new"])
            t += 0.10
        self.assertEqual(cam.get_sequence(), ["你好", "谢谢"])

        # 3. Long silence auto-split starts a clean new sentence on next steady sign
        t += 6.0
        for _ in range(8):
            st = cam.update("再见", 0.93, motion_energy=0.04, margin=0.82, now=t)
            t += 0.12
        self.assertEqual(cam.get_sequence(), ["再见"])

        # 3b. Low-similarity OOD hand pose must NOT translate, while preserving similarity percentage
        rng = np.random.default_rng(42)
        ood_lm = np.asarray(SIGN_BY_GLOSS["五"]["canonical_landmarks"], dtype=np.float32) + rng.normal(
            0, 0.09, (21, 3)
        ).astype(np.float32)
        self.client.post("/api/cslr/reset", json={"session_id": "ood_test"})
        ood_resp = self.client.post(
            "/api/recognize",
            json={
                "landmarks": ood_lm.tolist(),
                "session_id": "ood_test",
                "append_to_cslr": True,
                "sensitivity": "standard",
            },
        ).json()
        self.assertFalse(ood_resp["is_confident"])
        self.assertEqual(ood_resp["live_preview"], "")
        self.assertEqual(ood_resp["translation"], "")
        self.assertIn("similarity", ood_resp["best"])
        self.assertGreaterEqual(ood_resp["best"]["confidence"], 0.0)
        self.assertEqual(ood_resp["cslr"]["gloss_sequence"], [])

        # 4. REST CSLR (simulation preset) + undo + remove sync
        self.client.post("/api/cslr/reset", json={"session_id": "sync_200"})
        pair_a = SIGN_BY_GLOSS["急诊"]["canonical_hands"]
        pair_b = SIGN_BY_GLOSS["挂号"]["canonical_hands"]
        for _ in range(4):
            self.client.post(
                "/api/recognize",
                json={"hands": pair_a, "session_id": "sync_200", "append_to_cslr": True, "sensitivity": "sim"},
            )
        for _ in range(4):
            last = self.client.post(
                "/api/recognize",
                json={"hands": pair_b, "session_id": "sync_200", "append_to_cslr": True, "sensitivity": "sim"},
            ).json()
        self.assertIn("急诊", last["cslr"]["gloss_sequence"])
        self.assertIn("挂号", last["cslr"]["gloss_sequence"])

        undo_res = self.client.post("/api/cslr/undo", json={"session_id": "sync_200"}).json()
        self.assertEqual(undo_res["gloss_sequence"], ["急诊"])

        rem_res = self.client.post("/api/cslr/remove", json={"session_id": "sync_200", "index": 0}).json()
        self.assertEqual(rem_res["gloss_sequence"], [])
        self.assertEqual(rem_res["translation"], "")

    def test_06_slt_pos_grammar_and_fingerspell_merge(self) -> None:
        translator = SignLanguageTranslator()
        for demo in DEMO_SENTENCES:
            res = translator.translate(demo["glosses"])
            self.assertEqual(res["translation"], demo["expected_translation"])

        self.assertEqual(translator.translate(["水", "我", "需要"])["translation"], "我需要喝水。")
        self.assertEqual(translator.translate(["地铁", "在哪里", "请问"])["translation"], "请问，地铁在哪里？")
        self.assertIn("二百五十", translator.translate(["二", "百", "五", "十"])["translation"])
        self.assertIn("三位同学", translator.translate(["三", "同学", "一起", "拍照"])["translation"])
        self.assertEqual(translator.translate(["B", "J"])["translation"], "指拼拼写：BJ")
        self.assertIn("LI", translator.translate(["我", "名字", "L", "I"])["translation"])

    def test_07_local_mediapipe_assets_served_with_wasm_mime(self) -> None:
        r_js = self.client.get("/static/vendor/mediapipe/hands/hands.js")
        self.assertEqual(r_js.status_code, 200)
        r_wasm = self.client.get("/static/vendor/mediapipe/hands/hands_solution_simd_wasm_bin.wasm")
        self.assertEqual(r_wasm.status_code, 200)
        self.assertIn("wasm", r_wasm.headers.get("content-type", "").lower())

    def test_08_custom_sign_crud_export_and_websocket(self) -> None:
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
        enrolled = resp.json()
        self.assertEqual(enrolled["total_classes"], 201)

        # Verify custom sign appears in /api/lexicon with real stored landmarks (non-empty)
        lex = self.client.get("/api/lexicon").json()["signs"]
        custom_entry = next((s for s in lex if s["gloss"] == "自定义新词"), None)
        self.assertIsNotNone(custom_entry)
        self.assertTrue(custom_entry["is_custom"])
        self.assertEqual(len(custom_entry["canonical_landmarks"]), 21)

        # Delete custom sign
        del_resp = self.client.delete(f"/api/custom-signs/{enrolled['sign_id']}")
        self.assertEqual(del_resp.status_code, 200)
        self.assertEqual(del_resp.json()["total_classes"], 200)

        # History translate + export
        tr = self.client.post("/api/translate", json={"glosses": ["你好", "谢谢"], "save_history": True})
        self.assertEqual(tr.status_code, 200)
        exp = self.client.get("/api/history/export").json()
        self.assertGreaterEqual(exp["count"], 1)

        # WebSocket streaming (dual-hand + no_hand + fingerspelling)
        pair_cam = SIGN_BY_GLOSS["高铁"]["canonical_hands"]
        with self.client.websocket_connect("/ws/stream") as ws:
            last_msg = {}
            for _ in range(4):
                ws.send_json({
                    "hands": pair_cam,
                    "handedness": ["左手", "右手"],
                    "session_id": "ws_cam200",
                    "sensitivity": "sim",
                })
                last_msg = ws.receive_json()
            self.assertEqual(last_msg["best"]["gloss"], "高铁")
            self.assertEqual(last_msg["hand_mode"], "two_hands")
            self.assertIn("高铁", last_msg["translation"])
            self.assertIn("hold_progress", last_msg["cslr"])
            self.assertIn("gate_status", last_msg["cslr"])

            ws.send_json({"action": "no_hand", "session_id": "ws_cam200", "sensitivity": "standard"})
            nh_msg = ws.receive_json()
            self.assertEqual(nh_msg.get("event"), "no_hand")
            self.assertEqual(nh_msg["cslr"]["gate_status"], "idle")

            ws.send_json({
                "landmarks": SIGN_BY_GLOSS["K"]["canonical_landmarks"],
                "session_id": "ws_fs",
                "recognition_mode": "fingerspell",
                "append_to_cslr": False,
            })
            fs_msg = ws.receive_json()
            self.assertEqual(fs_msg["best"]["gloss"], "K")
            self.assertEqual(fs_msg["hand_mode"], "fingerspell")

    def test_09_bidirectional_text_to_sign(self) -> None:
        resp = self.client.post(
            "/api/text-to-sign",
            json={"text": "你好，请问洗手间在哪里？明天我去车站坐高铁，名字叫BJ！"},
        )
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        glosses = data["glosses"]
        for expected in ["你好", "请问", "厕所", "在哪里", "明天", "我", "车站", "高铁", "名字", "B", "J"]:
            self.assertIn(expected, glosses)
        self.assertGreaterEqual(data["coverage"], 0.85)
        fs_items = [it for it in data["matched_items"] if it["hand_mode"] == "fingerspell"]
        self.assertEqual([it["gloss"] for it in fs_items], ["B", "J"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
