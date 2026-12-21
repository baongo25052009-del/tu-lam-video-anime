"""Regression tests for Akame Studio 5-6 min target, ep02+ intro fix, scene rescue, YouTube auth fallback, and Self-Heal Agent."""
from __future__ import annotations

import json
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import recap_agent
import scene_editor
import self_heal
from vendor import recap_builder, yt_uploader


class RecapCalibrationTests(unittest.TestCase):
    def _sample_beats(self, count: int = 26, words_each: int = 50, ep_num: int = 1):
        beats = []
        t = 100.0
        for i in range(count):
            text = " ".join(f"tu{i}_{j}" for j in range(words_each))
            beats.append({
                "text": text,
                "clips": [{"start": round(t, 2), "end": round(t + 16.0, 2)}],
                "is_intro": True if (i == 0) else False,
                "flashback": True if (i == 0) else False,
            })
            t += 20.0
        return beats

    def test_ep2_strips_is_intro_automatically(self):
        raw = {"title": "Test Ep 2", "beats": self._sample_beats(26, 50, ep_num=2)}
        norm = recap_agent._normalize_storyboard(raw, require_intro=False)
        self.assertTrue(all(not b.get("is_intro") for b in norm["beats"]))
        self.assertTrue(all(not b.get("flashback") for b in norm["beats"]))
        errs = recap_agent.validate_storyboard(norm, duration=1400.0, blackouts=[(0.0, 90.0)], require_intro=False)
        self.assertEqual(errs, [], f"Expected clean validation for 5-6m ep2+, got: {errs}")

    def test_ep1_keeps_intro_and_passes_5_6_min_target(self):
        raw = {"title": "Test Ep 1", "beats": self._sample_beats(28, 48, ep_num=1)}
        norm = recap_agent._normalize_storyboard(raw, require_intro=True)
        self.assertTrue(norm["beats"][0].get("is_intro"))
        self.assertFalse(norm["beats"][5].get("is_intro"))
        errs = recap_agent.validate_storyboard(norm, duration=1400.0, blackouts=[(0.0, 90.0)], require_intro=True)
        self.assertEqual(errs, [], f"Expected clean validation for 5-6m ep1, got: {errs}")

    def test_narrow_clip_auto_expands_without_touching_blackouts_or_neighbors(self):
        sb = {
            "source_duration": 1400.0,
            "blackouts": [(0.0, 90.0), (1300.0, 1400.0)],
            "beats": [
                {"text": " ".join(["mot"] * 42), "clips": [{"start": 100.0, "end": 120.0}], "is_intro": False, "flashback": False},
                # Narrow 1.7s clip (reproduces run 50092966206 Beat 33 crash!)
                {"text": " ".join(["hai"] * 42), "clips": [{"start": 150.0, "end": 151.7}], "is_intro": False, "flashback": False},
                {"text": " ".join(["ba"] * 42), "clips": [{"start": 190.0, "end": 215.0}], "is_intro": False, "flashback": False},
            ],
        }
        recap_agent._sanitize_storyboard_clips(sb, duration=1400.0, blackouts=sb["blackouts"], require_intro=False)
        mid = sb["beats"][1]["clips"]
        span = sum(c["end"] - c["start"] for c in mid)
        self.assertGreaterEqual(span, 8.0)
        self.assertGreaterEqual(mid[0]["start"], 120.0)
        self.assertLessEqual(mid[-1]["end"], 190.0)


class ErrorClassificationTests(unittest.TestCase):
    def test_private_copyright_precheck_not_misclassified_as_copyright(self):
        err = (
            "Command '['python3', 'vendor/yt_uploader.py', 'upload', '--description', "
            "'Private copyright pre-check.']' returned non-zero exit status 1."
        )
        msg = recap_agent.humanize_error_vi(err, "Ghép đầy đủ & đăng YouTube")
        self.assertNotIn("dính bản quyền", msg.lower())

    def test_youtube_auth_and_quota_classified_cleanly(self):
        auth_msg = recap_agent.humanize_error_vi("YouTube upload failed: HTTP 400 invalid_grant token expired", "đăng YouTube")
        self.assertIn("kết nối youtube", auth_msg.lower())
        quota_msg = recap_agent.humanize_error_vi("YouTube upload failed: uploadLimitExceeded", "đăng YouTube")
        self.assertIn("giới hạn đăng video", quota_msg.lower())
        cr_msg = recap_agent.humanize_error_vi("CopyrightBlockedError: blocked_vn", "đăng YouTube")
        self.assertIn("bản quyền", cr_msg.lower())


class SceneRescueTests(unittest.TestCase):
    def test_tight_beat_rescues_from_unused_non_blackout_gap(self):
        # Beat 2 only has 1.2s of its own clips for 4.0s of audio, but gap [120, 190] is free and outside blackouts.
        sb = {
            "source_video": "dummy.mp4",
            "source_duration": 300.0,
            "blackouts": [(0.0, 20.0), (140.0, 145.0)],
            "beats": [
                {"text": "Mở cảnh đầu tiên.", "clips": [{"start": 30.0, "end": 45.0}]},
                {"text": "Đoạn cao trào rất nhanh.", "clips": [{"start": 100.0, "end": 101.2}]},
                {"text": "Cảnh kết thúc ngay sau đó.", "clips": [{"start": 200.0, "end": 220.0}]},
            ],
        }
        entries = [
            (2, sb["beats"][1], ["Đoạn cao trào rất nhanh."], [(100.0, 101.2)]),
        ]
        timed = {"2.1": {"audio_dur": 4.0, "audio_start": 0.0, "audio_end": 4.0}}
        model = Mock()
        model.generate_json.return_value = ({"edits": []}, "fixture")
        with patch("scene_editor.evidence_sheet", return_value="sheet.jpg"):
            chosen, _ = scene_editor._choose_batch(model, entries, None, None, None, [], timed, "", sb=sb, min_lo=45.05)
        self.assertEqual(len(chosen), 1)
        clips = chosen[0]["clips"]
        self.assertGreaterEqual(sum(c["end"] - c["start"] for c in clips), 3.0)
        for c in clips:
            self.assertGreaterEqual(c["start"], 45.0)
            self.assertLessEqual(c["end"], 200.0)
            # Must NOT enter blackout [140, 145]
            self.assertFalse(c["start"] < 145.0 and c["end"] > 140.0, f"Clip entered blackout: {c}")
        # Must build a valid zero-repeat shot plan!
        timed_sb = {
            "source_video": "dummy.mp4",
            "audio_duration": 4.08,
            "beats": [{**timed["2.1"], **chosen[0]}],
        }
        shots = recap_builder._build_shot_plan(timed_sb)
        self.assertTrue(len(shots) >= 1)


class YtUploaderFallbackTests(unittest.TestCase):
    def test_env_fallback_recovers_from_corrupt_json_secret(self):
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            with patch.object(yt_uploader, "CLIENT_SECRET_FILE", tdp / "client_secret.json"), \
                 patch.object(yt_uploader, "TOKEN_FILE", tdp / "token.json"), \
                 patch.dict(os.environ, {
                     "YOUTUBE_CLIENT_SECRET_JSON": "NOT_JSON{{{",
                     "YOUTUBE_TOKEN_JSON": "CORRUPT",
                     "YOUTUBE_CLIENT_ID": "",
                     "YOUTUBE_CLIENT_SECRET": "",
                     "YOUTUBE_REFRESH_TOKEN": "",
                     "YT_CLIENT_ID": "cid_test",
                     "YT_CLIENT_SECRET": "csec_test",
                     "YT_REFRESH_TOKEN": "rtok_test",
                 }, clear=False):
                yt_uploader._bootstrap_env_files()
                cid, csec, redir = yt_uploader._require_client_creds()
                self.assertEqual((cid, csec), ("cid_test", "csec_test"))
                self.assertTrue(redir.startswith("http"))
                tok = json.loads((tdp / "token.json").read_text(encoding="utf-8"))
                self.assertEqual(tok.get("refresh_token"), "rtok_test")


class SelfHealTests(unittest.TestCase):
    def test_repair_json_files_fixes_corrupt_and_missing(self):
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            (tdp / "done_history.json").write_text("{broken json", encoding="utf-8")
            (tdp / "tracked_series.json").write_text("[]\n", encoding="utf-8")
            repaired = self_heal.repair_json_files(tdp)
            self.assertIn("done_history.json", repaired)
            self.assertNotIn("tracked_series.json", repaired)
            self.assertEqual(json.loads((tdp / "done_history.json").read_text(encoding="utf-8")), [])
            self.assertIsInstance(json.loads((tdp / "studio_config.json").read_text(encoding="utf-8")), dict)

    def test_cron_circuit_breaker_and_retry_cap(self):
        now = time.time()
        heal_state = {"failure_events": {"firefly wedding": [now - 100, now - 200, now - 300]}}
        skip, reason = self_heal.should_skip_cron_anime(heal_state, "Firefly Wedding", now_ts=now)
        self.assertTrue(skip)
        self.assertIn("3 lần", reason)

        old_state = {"failure_events": {"firefly wedding": [now - 90000, now - 95000, now - 100000]}}
        skip_old, _ = self_heal.should_skip_cron_anime(old_state, "Firefly Wedding", now_ts=now)
        self.assertFalse(skip_old)

        ledger = [
            {"server": "s2", "anime": "Dandadan", "ts": now - 1000},
            {"server": "s2", "anime": "Dandadan", "ts": now - 2000},
        ]
        allowed, used = self_heal.can_auto_retry(ledger, "s2", "Dandadan", now_ts=now)
        self.assertFalse(allowed)
        self.assertEqual(used, 2)
        allowed_other, _ = self_heal.can_auto_retry(ledger, "s1", "Dandadan", now_ts=now)
        self.assertTrue(allowed_other)

    def test_zero_subtitles_enforced_in_renderer(self):
        src_ra = Path(recap_agent.__file__).read_text(encoding="utf-8")
        self.assertNotIn("--sub-bar", src_ra)
        src_rb = Path(recap_builder.__file__).read_text(encoding="utf-8")
        self.assertIn('"-sn"', src_rb)

    def test_multiline_json_parsing_for_yt_upload_and_status(self):
        pretty_upload = json.dumps({"video_id": "abc123", "url": "https://youtu.be/abc123", "privacyStatus": "private"}, indent=2)
        parsed = recap_agent._parse_json_output(pretty_upload)
        self.assertEqual(parsed, {"video_id": "abc123", "url": "https://youtu.be/abc123", "privacyStatus": "private"})

        pretty_status = json.dumps({
            "status": "connected",
            "channel": {"id": "UC123", "title": "akame review", "longUploadsStatus": "allowed"},
        }, indent=2)
        fake_cp = Mock(returncode=0, stdout=pretty_status, stderr="")
        with patch("self_heal.subprocess.run", return_value=fake_cp):
            res = self_heal.check_youtube_health()
        self.assertTrue(res["ok"])
        self.assertEqual(res["channel"], "akame review")


if __name__ == "__main__":
    unittest.main()
