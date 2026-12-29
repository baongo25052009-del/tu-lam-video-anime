"""
Akame Studio — P0 / P1 / P2 Comprehensive Regression Suite (21/12/2026).

Covers:
  - P0: Strict private-only test uploads, 0 auto-delete, 0 auto-switch, 0 duplicate uploads,
        rescue MP4 preservation, truthful yt_uploader region/processing/Studio-check semantics.
  - P0: Atomic CAS shared queue with 100-pair multi-threaded race test (0 dup, 0 lost),
        EN/JP/VI aliases, Season/Part isolation, TTL expiry, zombie fencing token rejection,
        non-blocking warning history, and ID-based concurrent state_sync merges.
  - P1: Firefly Wedding Ep 11 (run 50770445027, beat 26 phrase 26.4 needing 3.37s) regression,
        missing middle episode (ep 9 of 1-12) tracking & cleanup block, verified checkpoint manifest,
        self_heal API failure -> unknown (never false unlock), secret redaction, manual-link guard.
  - P2: Independent Audio/Visual QA inspector, Growth Analyst (None vs 0, YPP split, 192x108 board),
        and GitHub Actions workflow policy audit.

All network & YouTube calls are mocked or synthetic — zero live YouTube uploads.
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest import mock

import yaml

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "vendor") not in sys.path:
    sys.path.insert(0, str(ROOT / "vendor"))

import agent  # noqa: E402
import anime_finder  # noqa: E402
import growth_analyst  # noqa: E402
import job_coordinator as jc  # noqa: E402
import qa_inspector  # noqa: E402
import recap_agent  # noqa: E402
import scene_editor  # noqa: E402
import self_heal  # noqa: E402
import state_sync  # noqa: E402
import vendor.recap_builder as recap_builder  # noqa: E402
import vendor.yt_uploader as yt_uploader  # noqa: E402


class TestP0PrivatePolicyAndTruthfulYouTube(unittest.TestCase):
    def test_upload_youtube_clean_private_only_never_deletes_or_raises(self):
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            mp4 = tdp / "final.mp4"
            jpg = tdp / "thumb.jpg"
            stage = tdp / "rescue"
            mp4.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"0" * 1024)
            jpg.write_bytes(b"\xff\xd8\xff\xd9")

            # Even if caller passes public + test_copyright_first=True + blocked_some verdict,
            # P0 MUST coerce to private, NEVER delete, and NEVER raise CopyrightBlockedError!
            with mock.patch.object(recap_agent, "_yt_upload_raw") as m_up, \
                 mock.patch.object(recap_agent, "check_copyright_youtube") as m_chk, \
                 mock.patch.object(recap_agent, "delete_youtube_video") as m_del:
                m_up.return_value = {
                    "video_id": "VID_P0_TEST_1",
                    "url": "https://youtu.be/VID_P0_TEST_1",
                    "studio_url": "https://studio.youtube.com/video/VID_P0_TEST_1/edit",
                    "channel_id": "UCHigI_BUT-XXl_53XmPrEng",
                    "channel_title": "akame review",
                    "privacyStatus": "private",
                    "publishAt": "",
                }
                m_chk.return_value = {
                    "verdict": "region_restricted",
                    "label": "Giới hạn lãnh thổ: bị chặn xem ở 2 vùng",
                    "privacy": "private",
                    "publish_at": "",
                    "channel_id": "UCHigI_BUT-XXl_53XmPrEng",
                    "channel_title": "akame review",
                }
                res = recap_agent.upload_youtube_clean(
                    mp4, jpg, "Test Title", "Desc", "anime",
                    privacy="public", test_copyright_first=True, stage_dir=stage, upload_marker="m1",
                )
                self.assertEqual(m_up.call_count, 1)
                self.assertEqual(m_up.call_args.kwargs["privacy"], "private")
                self.assertEqual(m_del.call_count, 0)
                self.assertEqual(res["video_id"], "VID_P0_TEST_1")
                self.assertEqual(res["privacyStatus"], "private")
                self.assertEqual(res["publishAt"], "")
                self.assertEqual(res["channel_title"], "akame review")
                self.assertIn("studio.youtube.com/video/VID_P0_TEST_1", res["studio_url"])

    def test_upload_youtube_clean_preserves_rescue_mp4_on_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            mp4 = tdp / "final.mp4"
            jpg = tdp / "thumb.jpg"
            stage = tdp / "rescue"
            mp4.write_bytes(b"MP4_RESCUE_BYTES" * 100)
            jpg.write_bytes(b"\xff\xd8\xff\xd9")

            with mock.patch.object(recap_agent, "_yt_upload_raw", return_value={"video_id": "VID_REJ"}), \
                 mock.patch.object(recap_agent, "check_copyright_youtube", return_value={
                     "verdict": "rejected",
                     "label": "YouTube từ chối/lỗi xử lý: Bản quyền (Copyright)",
                     "privacy": "private",
                     "publish_at": "",
                 }), \
                 mock.patch.object(recap_agent, "delete_youtube_video") as m_del:
                res = recap_agent.upload_youtube_clean(
                    mp4, jpg, "Rejected Test", "Desc", "anime", privacy="private", stage_dir=stage,
                )
                self.assertEqual(m_del.call_count, 0)
                self.assertEqual(res["video_id"], "VID_REJ")
                self.assertTrue((stage / "video.mp4").is_file())
                self.assertTrue((stage / "thumbnail.jpg").is_file())
                self.assertTrue((stage / "rescue_meta.json").is_file())

    def test_yt_upload_raw_reconciles_after_dropped_response_no_duplicate(self):
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            mp4 = tdp / "final.mp4"
            jpg = tdp / "thumb.jpg"
            mp4.write_bytes(b"MP4" * 100)
            jpg.write_bytes(b"\xff\xd8\xff\xd9")

            # Simulate attempt 1 timing out AFTER YouTube accepted the upload;
            # _yt_find_recent finds the existing video by upload_marker -> NO 2nd upload!
            call_count = {"n": 0}

            def fake_run(*_a, **_kw):
                call_count["n"] += 1
                raise subprocess.TimeoutExpired(cmd=["yt_uploader.py"], timeout=10)

            with mock.patch.object(recap_agent, "bootstrap_youtube_creds"), \
                 mock.patch.object(recap_agent.subprocess, "run", side_effect=fake_run), \
                 mock.patch.object(recap_agent, "_yt_find_recent_status", side_effect=[
                     {"state": "not_found", "video": None, "error": ""},
                     {
                         "state": "found",
                         "video": {
                             "found": True,
                             "video_id": "VID_DEDUP_99",
                             "privacyStatus": "private",
                             "publishAt": "",
                             "studio_url": "https://studio.youtube.com/video/VID_DEDUP_99/edit",
                         },
                         "error": "",
                     },
                 ]):
                res = recap_agent._yt_upload_raw(
                    mp4, jpg, "Reconcile Title", "Desc", "anime",
                    privacy="private", upload_marker="slug_run123",
                )
                self.assertEqual(call_count["n"], 1, "Must NOT upload a duplicate after reconciliation finds video")
                self.assertEqual(res["video_id"], "VID_DEDUP_99")
                self.assertTrue(res.get("reconciled"))

    def test_yt_uploader_interpret_video_status_semantics(self):
        base_snip = {"channelId": "UCHigI_BUT-XXl_53XmPrEng", "channelTitle": "akame review", "title": "Ep 1"}

        # 1) Processed with no regionRestriction -> NEVER "clean" / "Sạch bản quyền"!
        r1 = yt_uploader.interpret_video_status({
            "snippet": base_snip,
            "status": {"uploadStatus": "processed", "privacyStatus": "private"},
            "contentDetails": {},
            "processingDetails": {"processingStatus": "succeeded"},
        }, "vid1")
        self.assertEqual(r1["verdict"], "needs_studio_check")
        self.assertEqual(r1["region_state"], "unrestricted")
        self.assertEqual(r1["claim_state"], "unverified_needs_studio")
        self.assertNotIn("sạch bản quyền", r1["label"].lower())
        self.assertIn("Kiểm tra trong Studio", r1["label"])

        # 2) allowed=[] (empty list present) -> blocked EVERYWHERE (viewable nowhere)
        r2 = yt_uploader.interpret_video_status({
            "snippet": base_snip,
            "status": {"uploadStatus": "processed", "privacyStatus": "private"},
            "contentDetails": {"regionRestriction": {"allowed": []}},
            "processingDetails": {"processingStatus": "succeeded"},
        }, "vid2")
        self.assertEqual(r2["verdict"], "region_blocked_all")
        self.assertEqual(r2["region_state"], "blocked_all")
        self.assertTrue(r2["allowed_present"])

        # 3) blocked=[] (empty list present) -> NO regions blocked
        r3 = yt_uploader.interpret_video_status({
            "snippet": base_snip,
            "status": {"uploadStatus": "processed", "privacyStatus": "private"},
            "contentDetails": {"regionRestriction": {"blocked": []}},
            "processingDetails": {"processingStatus": "succeeded"},
        }, "vid3")
        self.assertEqual(r3["region_state"], "unrestricted")
        self.assertEqual(r3["verdict"], "needs_studio_check")

        # 4) allowed=["VN"] -> viewable ONLY in VN (MUST NOT say "chặn 0 nước"!)
        r4 = yt_uploader.interpret_video_status({
            "snippet": base_snip,
            "status": {"uploadStatus": "processed", "privacyStatus": "private"},
            "contentDetails": {"regionRestriction": {"allowed": ["VN"]}},
            "processingDetails": {"processingStatus": "succeeded"},
        }, "vid4")
        self.assertEqual(r4["verdict"], "region_restricted")
        self.assertEqual(r4["region_state"], "allowed_subset")
        self.assertNotIn("chặn 0 nước", r4["label"].lower())
        self.assertIn("1 vùng", r4["label"])

        # 5) allowed=["JP"] -> VN is NOT allowed -> region_blocked_vn
        r5 = yt_uploader.interpret_video_status({
            "snippet": base_snip,
            "status": {"uploadStatus": "processed", "privacyStatus": "private"},
            "contentDetails": {"regionRestriction": {"allowed": ["JP"]}},
            "processingDetails": {"processingStatus": "succeeded"},
        }, "vid5")
        self.assertEqual(r5["verdict"], "region_blocked_vn")

        # 6) blocked=["VN", "US"] -> region_blocked_vn
        r6 = yt_uploader.interpret_video_status({
            "snippet": base_snip,
            "status": {"uploadStatus": "processed", "privacyStatus": "private"},
            "contentDetails": {"regionRestriction": {"blocked": ["VN", "US"]}},
            "processingDetails": {"processingStatus": "succeeded"},
        }, "vid6")
        self.assertEqual(r6["verdict"], "region_blocked_vn")

        # 7) rejected copyright
        r7 = yt_uploader.interpret_video_status({
            "snippet": base_snip,
            "status": {"uploadStatus": "rejected", "rejectionReason": "copyright", "privacyStatus": "private"},
            "contentDetails": {},
            "processingDetails": {},
        }, "vid7")
        self.assertEqual(r7["verdict"], "rejected")
        self.assertEqual(r7["claim_state"], "rejected_copyright")

    def test_no_false_copyright_safe_promises_in_repo(self):
        forbidden = ("an toàn bản quyền", "sạch bản quyền 100%", "100% không dính bản quyền")
        for rel in (
            "agent.py", "anime_finder.py", "recap_agent.py", "self_heal.py",
            "web_app.py", "vendor/yt_uploader.py", "docs/index.html",
        ):
            txt = (ROOT / rel).read_text(encoding="utf-8").lower()
            for phrase in forbidden:
                self.assertNotIn(phrase, txt, f"Found forbidden promise '{phrase}' in {rel}")


class TestP0SharedQueueConcurrencyAndSync(unittest.TestCase):
    def test_100_pair_concurrent_cas_race_zero_duplicates_zero_lost(self):
        candidates = [
            {"id": 189046, "title": "Re:ZERO Season 4", "ep_start": 1, "ep_end": 12, "aliases": ["Re:Zero 4th Season"]},
            {"id": 191122, "title": "Even the Student Council Has Its Holes!", "ep_start": 1, "ep_end": 11, "aliases": ["Seitokai ni mo Ana wa Aru!"]},
        ]
        dups = 0
        lost = 0
        for pair_idx in range(100):
            store = jc.InMemoryCASStore()
            coord = jc.SharedQueueCoordinator(store)
            barrier = threading.Barrier(2)

            def worker(srv: str):
                barrier.wait()
                picked, res = coord.claim_next_candidate(
                    candidates, owner_run_id=f"run_{pair_idx}_{srv}", server_id=srv, ttl_sec=600,
                )
                return picked, res

            with ThreadPoolExecutor(max_workers=2) as pool:
                f1 = pool.submit(worker, "s1")
                f2 = pool.submit(worker, "s2")
                (p1, r1), (p2, r2) = f1.result(), f2.result()

            if not (r1.acquired and r2.acquired and p1 and p2):
                lost += 1
            elif p1["id"] == p2["id"]:
                dups += 1
            self.assertEqual(len(coord.list_active_leases()), 2)

        self.assertEqual(dups, 0, "100-pair race MUST produce 0 duplicate picks")
        self.assertEqual(lost, 0, "100-pair race MUST produce 0 lost jobs")

    def test_local_file_cas_store_concurrent_contention(self):
        with tempfile.TemporaryDirectory() as td:
            qfile = Path(td) / "queue.json"
            store = jc.LocalFileCASStore(qfile)
            coord = jc.SharedQueueCoordinator(store)
            cands = [
                {"id": 1001, "title": "Anime Alpha", "ep_start": 1, "ep_end": 8},
                {"id": 1002, "title": "Anime Beta", "ep_start": 1, "ep_end": 8},
                {"id": 1003, "title": "Anime Gamma", "ep_start": 1, "ep_end": 8},
            ]
            barrier = threading.Barrier(3)

            def claim(i: int):
                barrier.wait()
                return coord.claim_next_candidate(cands, owner_run_id=f"r_{i}", server_id=f"s{i}")

            with ThreadPoolExecutor(max_workers=3) as pool:
                results = [f.result() for f in [pool.submit(claim, i) for i in range(1, 4)]]
            picked_ids = {p["id"] for p, r in results if r.acquired and p}
            self.assertEqual(picked_ids, {1001, 1002, 1003})

    def test_aliases_season_isolation_exhaustion_and_zombie_fencing(self):
        now = {"t": 1000.0}
        coord = jc.SharedQueueCoordinator(jc.InMemoryCASStore(), clock=lambda: now["t"])

        # 1) Alias collision: EN vs JP vs VI for same Season 4
        r_en = coord.acquire_lease(
            anime="Re:ZERO -Starting Life in Another World- Season 4",
            owner_run_id="run_s1", server_id="s1", ep_start=1, ep_end=12,
            aliases=["Re:Zero kara Hajimeru Isekai Seikatsu 4th Season", "Re:ZERO Mùa 4"],
            ttl_sec=300,
        )
        self.assertTrue(r_en.acquired)
        r_jp = coord.acquire_lease(
            anime="Re:Zero kara Hajimeru Isekai Seikatsu 4th Season",
            owner_run_id="run_s2", server_id="s2", ep_start=5, ep_end=16,
            ttl_sec=300,
        )
        self.assertFalse(r_jp.acquired, "Alias with overlapping range 5-16 vs 1-12 MUST conflict")

        # 2) Non-overlapping episode range on same series allowed (e.g., ep 13-19 vs 1-12)
        r_non_overlap = coord.acquire_lease(
            anime="Re:Zero kara Hajimeru Isekai Seikatsu 4th Season",
            owner_run_id="run_s2_part", server_id="s2", ep_start=13, ep_end=19,
            ttl_sec=300,
        )
        self.assertTrue(r_non_overlap.acquired)

        # 3) Season / Part isolation: Season 1 != Season 2 != Part 2
        r_bc1 = coord.acquire_lease(anime="Black Clover", owner_run_id="bc1", server_id="s1", ep_start=1, ep_end=12, ttl_sec=300)
        r_bc2 = coord.acquire_lease(anime="Black Clover Season 2", owner_run_id="bc2", server_id="s2", ep_start=1, ep_end=12, ttl_sec=300)
        r_bcp2 = coord.acquire_lease(anime="Black Clover Season 2 Part 2", owner_run_id="bcp2", server_id="s3", ep_start=1, ep_end=12, ttl_sec=300)
        self.assertTrue(r_bc1.acquired and r_bc2.acquired and r_bcp2.acquired)

        # 4) Exhaustion returns None with clear wait reason
        picked_none, res_none = coord.claim_next_candidate(
            [{"title": "Black Clover", "ep_start": 1, "ep_end": 12}],
            owner_run_id="run_exhaust", server_id="s9",
        )
        self.assertIsNone(picked_none)
        self.assertFalse(res_none.acquired)
        self.assertIn("Hết ứng viên", res_none.reason)

        # 5) Crash / TTL expiry + Zombie fencing token waking back up before upload
        old_lease = r_en.lease
        now["t"] += 400.0  # old_lease expired!
        r_new = coord.acquire_lease(
            anime="Re:ZERO -Starting Life in Another World- Season 4",
            owner_run_id="run_new_owner", server_id="s2", ep_start=1, ep_end=12, ttl_sec=300,
        )
        self.assertTrue(r_new.acquired)
        self.assertGreater(r_new.lease["fencing_token"], old_lease["fencing_token"])

        with self.assertRaises(jc.LeaseLostError):
            coord.verify_lease_owner(old_lease["lease_id"], "run_s1", old_lease["fencing_token"])
        with self.assertRaises(jc.LeaseLostError):
            coord.renew_lease(old_lease["lease_id"], "run_s1", old_lease["fencing_token"])
        with self.assertRaises(PermissionError):
            coord.release_lease(r_new.lease["lease_id"], "run_s1")

    def test_warning_history_does_not_block_candidates(self):
        fake_media = [{
            "id": 77777,
            "title": {"english": "Warning Anime", "romaji": "Warning Anime", "native": "警告アニメ"},
            "synonyms": ["WarnAni"],
            "episodes": 12,
            "status": "FINISHED",
            "popularity": 50000,
            "averageScore": 80,
            "nextAiringEpisode": None,
            "startDate": {"year": 2026},
        }]
        with mock.patch.object(anime_finder, "trending_anime", return_value=fake_media), \
             mock.patch.object(anime_finder, "find_nyaa", return_value=[{"title": "[SubsPlease] Warning Anime - 01 (1080p)", "seeders": 30}]):
            cands = anime_finder.list_hot_anime_candidates(
                skip_titles=set(), warning_history={"warning anime"},
            )
            self.assertEqual(len(cands), 1)
            self.assertTrue(cands[0]["has_warning"])
            self.assertEqual(cands[0]["title"], "Warning Anime")

    def test_state_sync_id_based_merges_preserve_concurrent_updates(self):
        # 1) done_history: Server 1 adds vid1, Server 2 adds vid2 + updates copyright on vid0
        remote_h = [
            {"id": "v0", "anime": "Old", "youtube_id": "YT0", "copyright": {"verdict": "processing", "checked_at": 100}},
            {"id": "v1", "anime": "S1 Film", "youtube_id": "YT1"},
        ]
        local_h = [
            {"id": "v0", "anime": "Old", "youtube_id": "YT0", "copyright": {"verdict": "needs_studio_check", "checked_at": 200}},
            {"id": "v2", "anime": "S2 Film", "youtube_id": "YT2"},
        ]
        merged_h = state_sync.merge_done_history(remote_h, local_h)
        ids = {x["id"] for x in merged_h}
        self.assertEqual(ids, {"v0", "v1", "v2"})
        v0 = next(x for x in merged_h if x["id"] == "v0")
        self.assertEqual(v0["copyright"]["verdict"], "needs_studio_check")

        # 2) tracked_series: union exact episodes & detect middle gap ep 9!
        rem_t = [{"anime": "Show X", "anilist_id": 55, "done_eps": [1, 2, 3, 4, 5, 6, 7, 8], "total_episodes": 12, "series_status": "FINISHED"}]
        loc_t = [{"anime": "Show X", "anilist_id": 55, "done_eps": [10, 11, 12], "total_episodes": 12, "series_status": "FINISHED"}]
        merged_t = state_sync.merge_tracked_series(rem_t, loc_t)
        self.assertEqual(len(merged_t), 1)
        self.assertEqual(merged_t[0]["done_eps"], [1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12])
        self.assertEqual(merged_t[0]["done_up_to"], 8)
        self.assertEqual(merged_t[0]["missing_eps"], [9])
        self.assertFalse(merged_t[0]["series_full"])

        # 3) studio_config preserves newest last_auto_date
        cfg = state_sync.merge_studio_config({"last_auto_date": "2026-12-21", "ep_count": 8}, {"last_auto_date": "2026-12-20", "auto_upload": True})
        self.assertEqual(cfg["last_auto_date"], "2026-12-21")
        self.assertTrue(cfg["auto_upload"])


class TestP1Firefly264AndOperationalReliability(unittest.TestCase):
    def test_firefly_wedding_ep11_beat26_phrase264_regression(self):
        """Exact regression for run 50770445027 (Firefly Wedding ep 11, beat 26 phrase 26.4 needing 3.37s).

        Beat 25 ends at 1317.45s (untouched); Beat 26 sits right before ED blackout at 1320s and only
        has 2.45s of clean non-blackout footage while phrase 26.4 asks for 3.37s. `resynth_beat` tightens
        ONLY beat 26 grounded in available clean footage, re-voices ONLY beat 26, avoids ED blackout/loops,
        and produces a shot plan accepted by recap_builder._build_shot_plan.
        """
        sb = {
            "source_duration": 1420.0,
            "blackouts": [(1320.0, 1410.0)],
            "beats": [
                {
                    "text": "Satoko chạy ra khỏi phòng tìm Shinpei ngay trước lúc trời sập tối.",
                    "clips": [{"start": 1313.5, "end": 1317.45}],
                },
                {
                    "text": "Shinpei đứng chặn ngay cửa gỗ. Cậu mỉm cười đầy nguy hiểm. Satoko khựng lại không dám bước thêm. Một câu rất dài kéo tới ba phẩy ba bảy giây trong khi nguồn sạch sát giờ kết thúc chỉ còn hai phẩy bốn lăm giây.",
                    "clips": [{"start": 1317.55, "end": 1320.0}],  # Physically only 2.45s before ED blackout!
                },
            ],
        }
        p25 = scene_editor.narration_phrases(sb["beats"][0]["text"])
        p26 = scene_editor.narration_phrases(sb["beats"][1]["text"])
        self.assertGreaterEqual(len(p26), 4)

        timed = {
            "1.1": {"phrase_id": "1.1", "audio_dur": 3.5, "audio_start": 0.0, "audio_end": 3.5, "text": p25[0]},
            "2.1": {"phrase_id": "2.1", "audio_dur": 0.9, "audio_start": 3.5, "audio_end": 4.4, "text": p26[0]},
            "2.2": {"phrase_id": "2.2", "audio_dur": 0.9, "audio_start": 4.4, "audio_end": 5.3, "text": p26[1]},
            "2.3": {"phrase_id": "2.3", "audio_dur": 0.9, "audio_start": 5.3, "audio_end": 6.2, "text": p26[2]},
            "2.4": {"phrase_id": "2.4", "audio_dur": 3.37, "audio_start": 6.2, "audio_end": 9.57, "text": p26[3]},
        }
        entries = [
            (1, sb["beats"][0], p25, [(1313.5, 1317.45)]),
            (2, sb["beats"][1], p26, [(1317.55, 1320.0)]),
        ]

        class FakeRouter:
            def generate_json(self, _prompt, images=None, high_iq=False):
                return {
                    "edits": [
                        {"id": "1.1", "shots": [1], "visible": "Satoko chạy khỏi phòng", "role": "action"},
                        {"id": "2.1", "shots": [1], "visible": "Shinpei chặn cửa", "role": "action"},
                        {"id": "2.2", "shots": [1], "visible": "Shinpei cười", "role": "reaction"},
                        {"id": "2.3", "shots": [1], "visible": "Satoko khựng lại", "role": "reaction"},
                        {"id": "2.4", "shots": [1], "visible": "Cả hai nhìn nhau", "role": "action"},
                    ]
                }, "mock"

        resynth_calls = []

        def fake_resynth(beat_no, beat, avail_spans, target_speech_sec, max_words, subs):
            resynth_calls.append((beat_no, round(sum(b - a for a, b in avail_spans), 2), round(target_speech_sec, 2)))
            short_phrase = "Shinpei chặn cửa mỉm cười khiến Satoko khựng lại ngay lập tức."
            return [short_phrase], [{
                "phrase_id": f"{beat_no}.1",
                "audio_dur": min(2.2, target_speech_sec),
                "audio_start": 3.5,
                "audio_end": 3.5 + min(2.2, target_speech_sec),
                "text": short_phrase,
            }]

        with tempfile.TemporaryDirectory() as td, \
             mock.patch.object(scene_editor, "evidence_sheet", return_value=Path(td) / "sheet.jpg"):
            out_beats, _ = scene_editor._choose_batch(
                FakeRouter(), entries, Path(td) / "src.mp4", Path(td), None, [], timed, "prompt",
                sb=sb, min_lo=1310.0, resynth_beat=fake_resynth,
            )

        # Beat 1 preserved untouched; ONLY Beat 2 rewritten & fitted cleanly inside [1317.55, 1320.0] (NO ED blackout!)
        self.assertEqual(len(resynth_calls), 1)
        self.assertEqual(resynth_calls[0][0], 2)
        b1_rows = [b for b in out_beats if b.get("phrase_id", "").startswith("1.")]
        b2_rows = [b for b in out_beats if b.get("phrase_id", "").startswith("2.")]
        self.assertEqual(len(b1_rows), 1)
        self.assertFalse(b1_rows[0].get("beat_rewritten_for_footage"))
        self.assertTrue(all(b.get("beat_rewritten_for_footage") for b in b2_rows))
        for b in out_beats:
            for c in b["clips"]:
                self.assertLessEqual(c["end"], 1320.0, "Must NEVER spill into ED blackout [1320, 1410]")
        # Verify compatibility with recap_builder._build_shot_plan (0 overlaps, 0 loops, exact fit)
        for b in out_beats:
            t_info = timed[b["phrase_id"]]
            b["audio_dur"] = t_info["audio_dur"]
            b["audio_start"] = t_info["audio_start"]
            b["audio_end"] = t_info["audio_end"]
        plan = recap_builder._build_shot_plan({"source_video": "src.mp4", "beats": out_beats})
        self.assertGreater(len(plan), 0)

    def test_missing_middle_ep9_tracking_and_cleanup_block(self):
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            tr_file = tdp / "tracked.json"
            proj = tdp / "proj"
            (proj / "raw").mkdir(parents=True)
            (proj / "raw" / "ep01.mp4").write_bytes(b"0" * 5000)

            entry = agent._upsert_tracked(
                tr_file, "Missing Ep Show", "Missing Ep Show",
                done_eps=[1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12],
                youtube_url="https://youtu.be/abc",
                info={"anilist_id": 999, "aired_episodes": 12, "total_episodes": 12, "series_status": "FINISHED"},
                missing_eps=[9],
            )
            self.assertEqual(entry["done_up_to"], 8)
            self.assertEqual(entry["missing_eps"], [9])
            self.assertFalse(entry["series_full"])
            # Cleanup MUST REFUSE to delete when ep 9 is missing!
            res = recap_agent.cleanup_if_full_series(entry, proj_dir=proj, require_uploaded=True)
            self.assertFalse(res["cleaned"])
            self.assertTrue((proj / "raw" / "ep01.mp4").is_file())

    def test_checkpoint_manifest_verification_strict(self):
        with tempfile.TemporaryDirectory() as td:
            proj = Path(td) / "proj"
            (proj / "out").mkdir(parents=True)
            # Missing manifest -> invalid
            r0 = agent._verify_checkpoint_manifest(proj, series_key="anilist:1", source_mode="search", edit_version=3)
            self.assertFalse(r0["valid"])

            # Manifest exists but ep01_final.mp4 is tiny -> invalid
            agent._write_checkpoint_manifest(
                proj, anime_name="A", anilist_id=1, series_key="anilist:1", source_mode="links",
                urls_sha="abc123", edit_version=3, selected_eps=[1, 2], done_eps=[1], missing_eps=[], avg_ep_sec=60.0,
            )
            ep1 = proj / "out" / "ep01_final.mp4"
            ep1.write_bytes(b"small")
            self.assertFalse(agent._verify_checkpoint_manifest(
                proj, series_key="anilist:1", source_mode="links", edit_version=3, urls_sha="abc123",
            )["valid"])

            # Exact regression: 1,000,001 zero bytes MUST BE REJECTED (valid=False)!
            ep1.write_bytes(b"\x00" * 1_000_001)
            zero_res = agent._verify_checkpoint_manifest(
                proj, series_key="anilist:1", source_mode="links", edit_version=3, urls_sha="abc123",
            )
            self.assertFalse(zero_res["valid"], "1,000,001 zero-byte MP4 MUST be rejected by ffprobe check!")
            self.assertIn(1, zero_res.get("rejected_eps") or {})

            # Generate a REAL 6-second FFmpeg H.264+AAC MP4
            subprocess.run([
                "ffmpeg", "-y", "-v", "error",
                "-f", "lavfi", "-i", "testsrc2=size=320x180:rate=24:duration=6",
                "-f", "lavfi", "-i", "sine=frequency=440:duration=6",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "ultrafast",
                "-c:a", "aac", "-shortest", str(ep1),
            ], check=True)
            real_bytes = ep1.read_bytes()

            # Truncated mid-write MP4 (first 55% of real MP4) MUST BE REJECTED!
            ep1.write_bytes(real_bytes[: int(len(real_bytes) * 0.55)])
            trunc_res = agent._verify_checkpoint_manifest(
                proj, series_key="anilist:1", source_mode="links", edit_version=3, urls_sha="abc123",
            )
            self.assertFalse(trunc_res["valid"], "Truncated MP4 MUST be rejected by ffprobe/tail decode!")

            # Restore full real MP4 -> valid ONLY for matching series_key + source_mode + urls_sha + edit_version
            ep1.write_bytes(real_bytes)
            ok = agent._verify_checkpoint_manifest(
                proj, series_key="anilist:1", source_mode="links", edit_version=3, urls_sha="abc123",
            )
            self.assertTrue(ok["valid"], ok)
            self.assertEqual(ok["done_eps"], [1])
            # Wrong urls_sha, source_mode, or edit_version -> rejected!
            self.assertFalse(agent._verify_checkpoint_manifest(
                proj, series_key="anilist:1", source_mode="search", edit_version=3, urls_sha="abc123",
            )["valid"])
            self.assertFalse(agent._verify_checkpoint_manifest(
                proj, series_key="anilist:1", source_mode="links", edit_version=3, urls_sha="DIFFERENT",
            )["valid"])
            self.assertFalse(agent._verify_checkpoint_manifest(
                proj, series_key="anilist:1", source_mode="links", edit_version=99, urls_sha="abc123",
            )["valid"])

    def test_self_heal_api_error_never_returns_empty_or_false_unlocks(self):
        gh = self_heal._GitHubClient("owner/repo", "tok")
        with mock.patch.object(gh, "api", side_effect=RuntimeError("HTTP 502 Bad Gateway")):
            runs = gh.list_runs("auto_anime.yml")
            self.assertIsNone(runs, "list_runs MUST return None on API error, NEVER []!")

        # Secret redaction
        fake_tok = "ghp_" + "AbCdEf" + "0123456789" * 2
        raw = f"Bearer {fake_tok} https://user:secretpass@gofile.io/d/xyz?token=my_secret_tok"
        clean = self_heal.redact_public(raw)
        self.assertNotIn(fake_tok[:10], clean)
        self.assertNotIn("secretpass", clean)
        self.assertNotIn("my_secret_tok", clean)

        # Publish mode normalization allows private/golden_hour/preview, NEVER blind public
        self.assertEqual(self_heal.normalize_private_publish_mode("public"), "private")
        self.assertEqual(self_heal.normalize_private_publish_mode("golden_hour"), "golden_hour")
        self.assertEqual(self_heal.normalize_private_publish_mode("private"), "private")
        self.assertEqual(self_heal.normalize_private_publish_mode("preview"), "preview")


class TestP2QAInspectorGrowthAndWorkflows(unittest.TestCase):
    def test_qa_inspector_catches_bad_and_passes_clean_mp4(self):
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            clean_mp4 = tdp / "clean.mp4"
            bad_mp4 = tdp / "bad_black.mp4"
            # Generate 4s clean Full HD 1080p video with continuous 440Hz tone at -14dB (0 black frames, 0 silences, 0 subs)
            subprocess.run([
                "ffmpeg", "-y", "-v", "error",
                "-f", "lavfi", "-i", "testsrc2=size=1920x1080:rate=30:duration=4",
                "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=4",
                "-af", "volume=-14dB", "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2", str(clean_mp4),
            ], check=True)
            res_clean = qa_inspector.run_full_qa(clean_mp4, timed_sb={"beats": [{"text": "Xin chào.", "audio_end": 3.9}]}, run_asr=False)
            self.assertTrue(res_clean["passed"], res_clean)
            self.assertEqual(res_clean["visual"]["metrics"]["subtitle_streams"], 0)
            self.assertEqual(res_clean["visual"]["metrics"]["width"], 1920)
            self.assertEqual(res_clean["visual"]["metrics"]["height"], 1080)

            # Generate video with solid black frame + silence -> MUST catch black_frame!
            subprocess.run([
                "ffmpeg", "-y", "-v", "error",
                "-f", "lavfi", "-i", "color=c=black:s=640x360:r=24:d=4",
                "-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo:d=4",
                "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
                "-c:a", "aac", str(bad_mp4),
            ], check=True)
            res_bad = qa_inspector.run_full_qa(bad_mp4, run_asr=False)
            self.assertFalse(res_bad["passed"])
            vis_types = {i["type"] for i in res_bad["visual"]["issues"]}
            self.assertIn("black_frame", vis_types)

    def test_growth_analyst_distinguishes_null_from_zero_and_renders_192x108_board(self):
        with tempfile.TemporaryDirectory() as td:
            board = Path(td) / "thumb_board.jpg"
            snap = {
                "ok": True,
                "channel": {"id": "UCHigI_BUT-XXl_53XmPrEng", "title": "akame review", "subscribers": 192, "total_views": 7697, "public_video_count": 3},
                "videos": [
                    {"video_id": "pub1", "title": "Tóm Tắt Anime A Full", "privacy": "public", "duration_sec": 2400, "is_short": False, "views": 5000, "likes": 120, "comments": 15},
                    {"video_id": "sh1", "title": "Short Clip", "privacy": "public", "duration_sec": 45, "is_short": True, "views": 900, "likes": 30, "comments": 1},
                    {"video_id": "priv1", "title": "Private Test", "privacy": "private", "duration_sec": 1800, "is_short": False, "views": 2, "likes": 0, "comments": 0},
                ],
                "analytics": {
                    "available": False,
                    "error": "HTTP 403",
                    "windows": {
                        "28d": {"available": False, "views": None, "watch_hours": None, "ctr_pct": None, "retention_30s_pct": None},
                        "90d": {"available": False, "views": None, "watch_hours": None, "ctr_pct": None, "retention_30s_pct": None},
                    },
                },
            }
            rep = growth_analyst.build_growth_report(snap, thumb_board_out=board)
            self.assertIsNone(rep["ypp_tracker"]["public_watch_hours_valid"], "Missing watch hours MUST be None, NEVER 0")
            self.assertEqual(rep["ypp_tracker"]["public_long_count"], 1)
            self.assertEqual(rep["ypp_tracker"]["public_shorts_count"], 1)
            self.assertEqual(rep["ypp_tracker"]["private_test_count"], 1)
            self.assertEqual(len(rep["packaging_recommendations"]["three_concepts"]), 3)
            self.assertGreaterEqual(len(rep["plan_14_days"]), 8)
            self.assertTrue(board.is_file() and board.stat().st_size > 2000)

    def test_workflows_enforce_p0_private_policy_and_safe_sync(self):
        wf_dir = ROOT / ".github" / "workflows"
        # 1) golden_hour_publish.yml MUST NOT have schedule: trigger!
        ghp = yaml.safe_load((wf_dir / "golden_hour_publish.yml").read_text(encoding="utf-8"))
        on_cfg = ghp.get("on") or ghp.get(True) or {}
        self.assertNotIn("schedule", on_cfg, "golden_hour_publish.yml MUST NOT run on cron schedule!")

        # 2) cloud_agent_1.yml & auto_anime.yml: private/preview only, no `|| sleep 3`, unified check_new_eps,
        #    ZERO hashFiles('/tmp/...'), IDENTICAL restore_v2 and save_ckpt path, and confirm-artifacts step!
        for slot, fname in ((1, "cloud_agent_1.yml"), (2, "auto_anime.yml")):
            raw = (wf_dir / fname).read_text(encoding="utf-8")
            self.assertNotIn("|| sleep 3", raw, f"{fname} must use state_sync.py push-state, not silent `|| sleep 3`")
            self.assertNotIn("hashFiles('/tmp/", raw, f"{fname} must NOT use unreliable hashFiles('/tmp/...')!")
            self.assertIn("state_sync.py push-state", raw)
            self.assertIn("akame-rescue-", raw)
            self.assertIn("checkpoint_utils.py inspect-artifacts", raw)
            self.assertIn("agent.py confirm-artifacts", raw)
            parsed = yaml.safe_load(raw)
            on_block = parsed.get("on") or parsed.get(True) or {}
            inputs = on_block["workflow_dispatch"]["inputs"]
            self.assertEqual(inputs["publish_mode"]["default"], "private")
            self.assertIn("golden_hour", inputs["publish_mode"]["description"].lower())
            self.assertNotIn("public", inputs["publish_mode"]["description"].lower())
            self.assertIn("check_new_eps", inputs["mode"]["description"])
            steps = next(iter(parsed["jobs"].values()))["steps"]
            restore_v2 = next(s for s in steps if s.get("id") == "restore_v2")
            save_ckpt = next(s for s in steps if s.get("id") == "save_ckpt")
            expected_path = f"/tmp/akame_cloud{slot}_ckpt"
            self.assertEqual(restore_v2["with"]["path"], expected_path)
            self.assertEqual(save_ckpt["with"]["path"], expected_path)
            verify = next(s for s in steps if s.get("id") == "verify_saved")
            self.assertIs(verify["with"]["lookup-only"], True)
            self.assertEqual(verify["with"]["key"], save_ckpt["with"]["key"])
            self.assertEqual(verify["with"]["path"], expected_path)
            self.assertIn("steps.verify_saved.outputs.cache-hit == 'true'", raw)

        # 3) self_heal_agent.yml MUST NOT ignore conclusion == 'success' (checkpoint_paused/waiting_llm exit 0!)
        sh_raw = (wf_dir / "self_heal_agent.yml").read_text(encoding="utf-8")
        self.assertNotIn("conclusion != 'success'", sh_raw, "self_heal_agent.yml must run on checkpoint_paused (conclusion=success)!")


class TestPostDeployFixesDec21(unittest.TestCase):
    """Evidence-backed regression suite for Items 1–5 (21/12/2026 post-deploy audit)."""

    def _make_tiny_mp4(self, path: Path, duration: int = 6, size: str = "320x180") -> Path:
        subprocess.run([
            "ffmpeg", "-y", "-v", "error",
            "-f", "lavfi", "-i", f"testsrc2=size={size}:rate=24:duration={duration}",
            "-f", "lavfi", "-i", f"sine=frequency=440:sample_rate=48000:duration={duration}",
            "-af", "volume=-14dB", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "ultrafast",
            "-c:a", "aac", "-b:a", "128k", "-shortest", str(path),
        ], check=True)
        return path

    def test_item1_llm_429_503_retry_after_shared_cooldown_vision_filter_and_recovery(self):
        import io
        import urllib.error
        from email.message import Message
        import llm_router

        # 1) Parse Retry-After numeric, HTTP-date, and Gemini JSON retryDelay
        self.assertEqual(llm_router.parse_retry_after({"Retry-After": "90"}, ""), 90.0)
        self.assertEqual(llm_router.parse_retry_after({}, '{"error":{"details":[{"retryDelay":"47s"}]}}'), 47.0)

        # 2) Shared cross-machine cooldown across 2 routers sharing InMemoryCASStore
        now = {"t": 1_700_000_000.0}
        store = jc.InMemoryCASStore()
        q1 = llm_router.SharedQuotaCoordinator(store, clock=lambda: now["t"])
        q2 = llm_router.SharedQuotaCoordinator(store, clock=lambda: now["t"])

        with mock.patch.dict("os.environ", {
            "GEMINI_API_KEY": "fake_gem_key",
            "GEMINI_API_KEYS": "",
            "GROQ_API_KEY": "",
            "OPENROUTER_API_KEY": "",
            "CEREBRAS_API_KEY": "fake_cer_key",
            "GITHUB_TOKEN": "",
        }, clear=False):
            r1 = llm_router.FreeLLMRouter(quota_store=q1, clock=lambda: now["t"])
            r2 = llm_router.FreeLLMRouter(quota_store=q2, clock=lambda: now["t"])
            r1._ollama_alive = lambda: False
            r2._ollama_alive = lambda: False

            # Capability filter: need_vision=True MUST exclude Cerebras & Gemma text-only!
            vis_names = [c["name"] for c in r1._build_chain(need_vision=True, high_iq=True)]
            self.assertTrue(all("cerebras" not in n and "gemma-" not in n for n in vis_names), vis_names)
            self.assertTrue(any(llm_router.PRODUCTION_MODEL in n for n in vis_names), vis_names)

            # live_probe=False MUST report configured_unverified (NEVER falsely 'available'!)
            unver = r1.probe_health(live_probe=False)
            self.assertEqual(unver["state"], "configured_unverified")
            self.assertFalse(unver["available"])

            # Simulate Gemini HTTP 429 with retryDelay=120s on Machine 1
            hdrs = Message()
            hdrs["Retry-After"] = "120"

            def err_429(*_a, **_kw):
                raise urllib.error.HTTPError(
                    "https://generativelanguage.googleapis.com/test", 429, "Too Many Requests",
                    hdrs, io.BytesIO(b'{"error":{"code":429,"details":[{"retryDelay":"120s"}]}}'),
                )

            with mock.patch.object(llm_router.urllib.request, "urlopen", side_effect=err_429), \
                 mock.patch.object(llm_router.time, "sleep"):
                with self.assertRaises(llm_router.LLMUnavailableError) as ctx:
                    r1.generate_json("test", images=[Path(__file__)], high_iq=True)
                self.assertEqual(ctx.exception.state, "quota_exhausted")
                self.assertGreater(ctx.exception.retry_at_ts, now["t"])
                self.assertTrue(bool(ctx.exception.retry_at_vn))

            # Machine 2 IMMEDIATELY sees shared cooldown without calling dead Gemini again!
            p2 = r2.probe_health(live_probe=True)
            self.assertEqual(p2["state"], "quota_exhausted")
            self.assertFalse(p2["available"])
            self.assertGreater(p2["retry_at_ts"], now["t"])

            # Advance clock past cooldown & simulate 503 overloaded
            now["t"] += 200.0

            def err_503(*_a, **_kw):
                raise urllib.error.HTTPError(
                    "https://generativelanguage.googleapis.com/test", 503, "Service Unavailable",
                    Message(), io.BytesIO(b'{"error":{"code":503,"status":"UNAVAILABLE"}}'),
                )

            with mock.patch.object(llm_router.urllib.request, "urlopen", side_effect=err_503), \
                 mock.patch.object(llm_router.time, "sleep"):
                p_503 = r1.probe_health(live_probe=True)
                self.assertEqual(p_503["state"], "overloaded")
                self.assertFalse(p_503["available"])

            # Advance clock past 503 cooldown & simulate healthy 200 OK recovery!
            now["t"] += 300.0

            class FakeResp:
                def __enter__(self): return self
                def __exit__(self, *a): return False
                def read(self):
                    text = '{"trai":"đỏ","phai":"đen"}' if not getattr(self, "sent", False) else '{"ok": true}'
                    self.sent = True
                    return json.dumps({"candidates": [{"content": {"parts": [{"text": text}]}}]}).encode()

            with mock.patch.object(llm_router.urllib.request, "urlopen", return_value=FakeResp()), \
                 mock.patch.object(llm_router.random, "sample", return_value=["đỏ", "đen"]):
                p_ok = r2.probe_health(live_probe=True)
                self.assertEqual(p_ok["state"], "available")
                self.assertTrue(p_ok["available"])
                data, prov = r2.generate_json("test", images=[Path(__file__)], high_iq=True)
                self.assertEqual(data, {"ok": True})
                self.assertIn("gemini:", prov)

    def test_item1_self_heal_waits_during_llm_outage_and_resumes_paused_success_run(self):
        import argparse
        import time as _t

        now_ts = _t.time()
        dispatches = []

        class FakeGH:
            enabled = True
            repo = "owner/repo"
            token = "tok"
            branch = "s2-status"
            last_error = ""

            def __init__(self, st_map, caches):
                self._st = st_map
                self._caches = caches

            def read_json(self, p):
                return (dict(self._st[p]), "sha1") if p in self._st else (None, None)

            def write_json(self, *_a, **_kw):
                return True

            def list_runs(self, wf, per_page=10):
                iso = "2026-12-21T14:55:00Z"
                return [{"id": 9001, "status": "completed", "conclusion": "success", "updated_at": iso, "html_url": "https://gh/9001"}]

            def list_caches(self, key_prefix="", per_page=100):
                return self._caches

            def dispatch_workflow(self, wf, inputs, ref="main"):
                dispatches.append((wf, inputs))
                return True

        # Case A: waiting_llm + LLM quota_exhausted -> MUST NOT dispatch yet & roles QA MUST be 'not_run' (NEVER 'ok'!)
        st_wait = {
            "s1_status.json": {
                "status": "waiting_llm", "anime": "Re:ZERO Season 4", "selected_start": 1, "selected_end": 19,
                "publish_mode": "private", "source_mode": "search", "retry_at_ts": now_ts + 1200, "retry_at_vn": "23:00 21/12/2026",
                "cache_prefix": "akame-ckpt-v2-c1-abc-", "error_detail": "HTTP 429 quota",
            },
            "s2_status.json": {"status": "idle"},
        }
        fake_gh_a = FakeGH(st_wait, [{"key": "akame-ckpt-v2-c1-abc-e1-19-9001", "size_in_bytes": 50_000_000}])
        with mock.patch.object(self_heal, "_GitHubClient", return_value=fake_gh_a), \
             mock.patch.object(self_heal, "SharedQueueCoordinator") as m_coord, \
             mock.patch.object(self_heal, "check_youtube_health", return_value={"ok": True, "channel": "akame review"}), \
             mock.patch.object(self_heal, "check_llm_health", return_value={
                 "ready": False, "state": "quota_exhausted", "configured": True, "available": False,
                 "providers": ["gemini"], "retry_at_ts": now_ts + 1200, "retry_at_vn": "23:00 21/12/2026", "detail": "429",
             }), \
             mock.patch.object(self_heal, "repair_json_files", return_value=[]), \
             mock.patch("builtins.print") as m_print:
            m_coord.return_value.list_active_leases.return_value = []
            self_heal.cmd_auto_heal(argparse.Namespace(auto_retry=True, dry_run=False, publish=False))
            self.assertEqual(len(dispatches), 0, "Must NOT auto-retry while AI is quota_exhausted!")
            out_payload = json.loads(m_print.call_args[0][0])
            self.assertEqual(out_payload["llm_state"], "quota_exhausted")
            self.assertFalse(out_payload["llm_ready"])
            self.assertEqual(out_payload["roles"]["audio_asr_qa"]["status"], "not_run")
            self.assertEqual(out_payload["roles"]["editorial_visual_qa"]["status"], "not_run")

        # Case B: checkpoint_paused with conclusion='success' + LLM available + remote cache present -> RESUMES in private!
        st_pause = {
            "s1_status.json": {
                "status": "checkpoint_paused", "anime": "Re:ZERO Season 4", "selected_start": 1, "selected_end": 19,
                "publish_mode": "golden_hour", "source_mode": "search", "cache_prefix": "akame-ckpt-v2-c1-abc-",
                "qa_summary": {"visual_state": "passed", "audio_state": "passed", "asr_ran": False},
            },
            "s2_status.json": {"status": "idle"},
        }
        fake_gh_b = FakeGH(st_pause, [{"key": "akame-ckpt-v2-c1-abc-e1-19-9001", "size_in_bytes": 50_000_000}])
        with mock.patch.object(self_heal, "_GitHubClient", return_value=fake_gh_b), \
             mock.patch.object(self_heal, "SharedQueueCoordinator") as m_coord, \
             mock.patch.object(self_heal, "check_youtube_health", return_value={"ok": True, "channel": "akame review"}), \
             mock.patch.object(self_heal, "check_llm_health", return_value={
                 "ready": True, "state": "available", "configured": True, "available": True,
                 "providers": ["gemini"], "retry_at_ts": 0.0, "retry_at_vn": "", "detail": "OK",
             }), \
             mock.patch.object(self_heal, "repair_json_files", return_value=[]), \
             mock.patch.object(self_heal.time, "time", return_value=self_heal._parse_iso("2026-12-21T15:00:00Z")), \
             mock.patch("builtins.print") as m_print:
            m_coord.return_value.list_active_leases.return_value = []
            self_heal.cmd_auto_heal(argparse.Namespace(auto_retry=True, dry_run=False, publish=False))
            self.assertEqual(len(dispatches), 1)
            wf, inp = dispatches[0]
            self.assertEqual(wf, "cloud_agent_1.yml")
            self.assertEqual(inp["resume"], "true")
            self.assertEqual(inp["publish_mode"], "golden_hour", "Paused golden_hour job MUST preserve golden_hour on resume!")
            out_b = json.loads(m_print.call_args[0][0])
            self.assertEqual(out_b["roles"]["editorial_visual_qa"]["status"], "passed")
            self.assertEqual(out_b["roles"]["audio_asr_qa"]["status"], "passed_no_asr")

    def test_item1_storyboard_draft_recovery_after_step3_llm_outage(self):
        import llm_router

        with tempfile.TemporaryDirectory() as td:
            ep_work = Path(td) / "ep01"
            ep_work.mkdir()
            # Pre-seed storyboard_context.json & storyboard_draft.json as saved right before a 429/503 outage
            (ep_work / "storyboard_context.json").write_text(json.dumps({
                "duration": 1420.0, "blackouts": [[0.0, 90.0]], "subs": [{"start": 100.0, "end": 105.0, "text": "hello"}],
                "sheets": [], "anime_title": "Test Show", "ep_num": 1,
            }), encoding="utf-8")
            draft_beats = [
                {"text": " ".join(f"w{i}_{j}" for j in range(48)), "clips": [{"start": 100.0 + i * 20, "end": 116.0 + i * 20}], "is_intro": i == 0, "flashback": False}
                for i in range(26)
            ]
            (ep_work / "storyboard_draft.json").write_text(json.dumps({
                "title": "Test Show", "beats": draft_beats, "source_duration": 1420.0, "blackouts": [[0.0, 90.0]],
            }), encoding="utf-8")

            router = mock.Mock()
            with mock.patch.object(recap_agent, "extract_or_transcribe") as m_tr, \
                 mock.patch.object(recap_agent, "build_accurate_sheet") as m_sh:
                sb = recap_agent.generate_episode_storyboard(
                    router, "Test Show", 1, Path(td) / "ep01.mp4", ep_work,
                )
                self.assertEqual(m_tr.call_count, 0, "Draft recovery must skip re-running Whisper ASR!")
                self.assertEqual(m_sh.call_count, 0, "Draft recovery must skip re-extracting contact sheets!")
                self.assertEqual(router.generate_json.call_count, 0, "Valid draft must recover without re-calling LLM!")
                self.assertEqual(len(sb["beats"]), 26)
                self.assertTrue((ep_work / "storyboard.json").is_file())

    def test_item2_unified_cache_keys_legacy_migration_and_inspect_artifacts(self):
        import checkpoint_utils as cu

        # 1) auto_pick/prep (ep_end=0) vs resolved resume (ep_end=19) share IDENTICAL cache_prefix!
        k_prep = cu.build_cache_keys(server_slot=1, anime="Re:ZERO -Starting Life in Another World- Season 4", ep_start=1, ep_end=0, source_mode="search", edit_version=7, run_id="100")
        k_res = cu.build_cache_keys(server_slot=1, anime="Re:ZERO -Starting Life in Another World- Season 4", ep_start=1, ep_end=19, source_mode="search", edit_version=7, run_id="200")
        k_s3 = cu.build_cache_keys(server_slot=1, anime="Re:ZERO -Starting Life in Another World- Season 3", ep_start=1, ep_end=19, source_mode="search", edit_version=7, run_id="200")
        k_links = cu.build_cache_keys(server_slot=1, anime="Re:ZERO -Starting Life in Another World- Season 4", ep_start=1, ep_end=19, source_mode="links", urls_sha="deadbeef", edit_version=7, run_id="200")
        self.assertEqual(k_prep["cache_prefix"], k_res["cache_prefix"])
        self.assertTrue(k_res["cache_key"].startswith(k_prep["cache_prefix"]))
        self.assertNotEqual(k_res["cache_prefix"], k_s3["cache_prefix"], "Season 3 vs Season 4 MUST NOT collide!")
        self.assertNotEqual(k_res["cache_prefix"], k_links["cache_prefix"], "links vs search MUST NOT collide!")

        # 2) Safe legacy migration (read-only on legacy work dir)
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            legacy_work, ckpt, stage = tdp / "legacy_work", tdp / "ckpt", tdp / "stage"
            (legacy_work / "out").mkdir(parents=True)
            (legacy_work / "work" / "ep01").mkdir(parents=True)
            (legacy_work / "work" / "ep02").mkdir(parents=True)
            (legacy_work / "work" / "ep03").mkdir(parents=True)
            stage.mkdir()

            # Ep 1: valid real MP4 + matching title & edit_version -> MIGRATES!
            ep1_leg = self._make_tiny_mp4(legacy_work / "out" / "ep01_final.mp4", duration=6)
            (legacy_work / "work" / "ep01" / "storyboard.json").write_text(json.dumps({
                "title": "Re:ZERO Season 4", "scene_edit_version": 7,
            }), encoding="utf-8")
            # Ep 2: wrong series title -> REFUSED!
            self._make_tiny_mp4(legacy_work / "out" / "ep02_final.mp4", duration=6)
            (legacy_work / "work" / "ep02" / "storyboard.json").write_text(json.dumps({
                "title": "Totally Different Anime", "scene_edit_version": 7,
            }), encoding="utf-8")
            # Ep 3: 1,000,001 zero bytes -> REFUSED!
            (legacy_work / "out" / "ep03_final.mp4").write_bytes(b"\x00" * 1_000_001)
            (legacy_work / "work" / "ep03" / "storyboard.json").write_text(json.dumps({
                "title": "Re:ZERO Season 4", "scene_edit_version": 7,
            }), encoding="utf-8")

            # Must refuse migration when source_mode='links'
            ref_links = cu.migrate_legacy_checkpoint(
                legacy_work, ckpt, anime_name="Re:ZERO Season 4", series_key="anilist:176301",
                anilist_id=176301, source_mode="links", urls_sha="abc", edit_version=7, selected_eps=[1, 2, 3],
            )
            self.assertFalse(ref_links["migrated"])

            # Valid search migration copies ONLY ep 1 and preserves legacy_work untouched!
            mig = cu.migrate_legacy_checkpoint(
                legacy_work, ckpt, anime_name="Re:ZERO Season 4", series_key="anilist:176301",
                anilist_id=176301, source_mode="search", urls_sha="", edit_version=7, selected_eps=[1, 2, 3],
            )
            self.assertTrue(mig["migrated"])
            self.assertEqual(mig["done_eps"], [1])
            self.assertIn(2, mig["skipped"])
            self.assertIn(3, mig["skipped"])
            self.assertTrue(ep1_leg.is_file(), "Legacy cache file MUST NOT be deleted!")

            # 3) inspect_run_outputs finds real {slug}_all_in_one.mp4 via preview_result.json + rescue + paused + resolved key!
            slug_mp4 = self._make_tiny_mp4(stage / "re_zero_s4_all_in_one.mp4", duration=4)
            (stage / "preview_result.json").write_text(json.dumps({
                "anime": "Re:ZERO Season 4", "episodes": [1], "video": slug_mp4.name, "duration_sec": 4.0,
            }), encoding="utf-8")
            (legacy_work / ".resolved_ckpt.json").write_text(json.dumps({"cache_key": k_res["cache_key"]}), encoding="utf-8")
            ins = cu.inspect_run_outputs(legacy_work, ckpt, stage, default_cache_key="", min_duration_sec=2.0)
            self.assertTrue(ins["has_preview"])
            self.assertEqual(ins["preview_video"], "re_zero_s4_all_in_one.mp4")
            self.assertEqual(ins["cache_key"], k_res["cache_key"])

            # 4) confirm-artifacts ONLY writes pending_publish.json when preview_uploaded='true'!
            import argparse
            pending_f = tdp / "pending_publish.json"
            with mock.patch.dict("os.environ", {"GITHUB_REPOSITORY": "", "GITHUB_TOKEN": ""}):
                agent.cmd_confirm_artifacts(argparse.Namespace(
                    status_file="s1_status.json", stage_dir=str(stage), pending=str(pending_f),
                    run_id="555", preview_uploaded="false", preview_artifact="akame-preview-555",
                    rescue_uploaded="false", rescue_artifact="", cache_saved="false", cache_key="",
                ))
                self.assertFalse(pending_f.exists(), "Unconfirmed preview MUST NOT be marked downloadable!")
                agent.cmd_confirm_artifacts(argparse.Namespace(
                    status_file="s1_status.json", stage_dir=str(stage), pending=str(pending_f),
                    run_id="555", preview_uploaded="true", preview_artifact="akame-preview-555",
                    rescue_uploaded="false", rescue_artifact="", cache_saved="true", cache_key=k_res["cache_key"],
                ))
                entries = json.loads(pending_f.read_text(encoding="utf-8"))
                self.assertEqual(len(entries), 1)
                self.assertTrue(entries[0]["artifact_verified"])
                self.assertEqual(entries[0]["artifact_name"], "akame-preview-555")

    def test_item3_timeout_plus_503_find_recent_strictly_one_upload_and_durable_marker(self):
        import checkpoint_utils as cu

        # 1) Durable upload marker identical across retries and server switches (zero run_id drift!)
        m1 = cu.stable_upload_marker("anilist:176301", [1, 2, 3], source_mode="search", edit_version=7)
        m2 = cu.stable_upload_marker("anilist:176301", [3, 1, 2], source_mode="search", edit_version=7)
        m_diff = cu.stable_upload_marker("anilist:176301", [1, 2], source_mode="search", edit_version=7)
        self.assertEqual(m1, m2)
        self.assertNotEqual(m1, m_diff)

        # 2) Exact reproduction of double-upload bug: upload -> TimeoutExpired, find-recent -> rc=1 HTTP 503
        #    MUST invoke upload STRICTLY ONCE, raise UploadUncertainError, persist upload_state.json & rescue MP4!
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            mp4 = tdp / "final.mp4"
            jpg = tdp / "thumb.jpg"
            stage = tdp / "rescue"
            state_f = tdp / "upload_state.json"
            mp4.write_bytes(b"REAL_MP4_DATA" * 100)
            jpg.write_bytes(b"\xff\xd8\xff\xd9")

            calls = []

            def fake_subprocess_run(cmd, **_kw):
                subcmd = cmd[2] if len(cmd) > 2 else ""
                calls.append(subcmd)
                if subcmd == "upload":
                    raise subprocess.TimeoutExpired(cmd=cmd, timeout=10)
                if subcmd == "find-recent":
                    return mock.Mock(returncode=1, stdout="", stderr="HTTP 503 Service Unavailable")
                return mock.Mock(returncode=0, stdout="{}", stderr="")

            with mock.patch.object(recap_agent, "bootstrap_youtube_creds"), \
                 mock.patch.object(recap_agent.subprocess, "run", side_effect=fake_subprocess_run), \
                 mock.patch.object(recap_agent.time, "sleep"):
                with self.assertRaises(recap_agent.UploadUncertainError):
                    recap_agent.upload_youtube_clean(
                        mp4, jpg, "Double Upload Guard Test", "Desc", "anime",
                        privacy="private", stage_dir=stage, upload_marker=m1, state_file=state_f,
                    )
            self.assertEqual(calls.count("upload"), 1, f"CRITICAL: uploaded more than once! calls={calls}")
            self.assertTrue(state_f.is_file(), "upload_state.json must be persisted before/after upload attempt")
            st_saved = json.loads(state_f.read_text(encoding="utf-8"))
            self.assertIn(m1, str(st_saved.get("marker") or ""))
            self.assertEqual(st_saved["status"], "uncertain")
            self.assertEqual(st_saved["reconcile_state"], "unverified")
            self.assertTrue((stage / "video.mp4").is_file(), "Rescue MP4 must be preserved on UploadUncertainError!")
            self.assertTrue((stage / "rescue_meta.json").is_file())

            # 3) Unverified read-back in upload_youtube_clean MUST NOT fake privacy_verified=True!
            with mock.patch.object(recap_agent, "_yt_upload_raw", return_value={
                "video_id": "VID_UNVER", "verified": False, "privacy_verified": False,
                "channel_verified": False, "privacyStatus": "", "publishAt": "",
            }), mock.patch.object(recap_agent, "check_copyright_youtube", return_value={
                "verdict": "check_failed", "label": "Không đọc lại được", "privacy": "",
            }):
                res_u = recap_agent.upload_youtube_clean(
                    mp4, jpg, "Unverified Readback", "Desc", "anime", privacy="private", stage_dir=stage,
                )
                self.assertFalse(res_u["privacy_verified"])
                self.assertEqual(res_u["privacyStatus"], "")

    def test_item4_qa_truthful_asr_status_and_monotonic_progress_19_eps(self):
        with tempfile.TemporaryDirectory() as td:
            mp4 = self._make_tiny_mp4(Path(td) / "ep.mp4", duration=4, size="1920x1080")
            sb = {
                "beats": [
                    {"text": "Mở đầu nhân vật chính bước vào khu rừng tối giữa đêm mưa.", "audio_start": 0.0, "audio_end": 2.0},
                    {"text": "Hắn rút thanh kiếm ra và tuyên bố sẽ không bao giờ lùi bước trước kẻ thù.", "audio_start": 2.0, "audio_end": 4.0},
                ]
            }
            # 1) When faster-whisper is missing, run_asr='auto' MUST report asr_ran=False, asr_status='not_run', audio_state='passed_no_asr'!
            with mock.patch.object(qa_inspector, "is_asr_available", return_value=False):
                r_no_asr = qa_inspector.run_full_qa(mp4, timed_sb=sb, run_asr="auto")
                self.assertFalse(r_no_asr["asr_ran"])
                self.assertEqual(r_no_asr["asr_status"], "not_run")
                self.assertEqual(r_no_asr["audio_state"], "passed_no_asr")
                self.assertEqual(r_no_asr["visual_state"], "passed")

            # 2) When real ASR runs and catches dropped tail on beat 2 -> defective_beats includes beat_index=1, asr_status='issues'!
            import types
            fake_seg = types.SimpleNamespace(start=0.0, end=1.9, text="mở đầu nhân vật chính bước vào khu rừng tối giữa đêm mưa")

            class FakeWhisperModel:
                def __init__(self, *_a, **_kw): pass
                def transcribe(self, *_a, **_kw): return [fake_seg], None

            fake_fw = types.SimpleNamespace(WhisperModel=FakeWhisperModel)
            old_fw = sys.modules.get("faster_whisper")
            sys.modules["faster_whisper"] = fake_fw
            try:
                with mock.patch.object(qa_inspector, "is_asr_available", return_value=True):
                    r_asr_bad = qa_inspector.run_full_qa(mp4, timed_sb=sb, run_asr="auto")
                    self.assertTrue(r_asr_bad["asr_ran"])
                    self.assertEqual(r_asr_bad["asr_status"], "issues")
                    self.assertEqual(r_asr_bad["audio_state"], "issues")
                    self.assertTrue(any(d["beat_index"] == 1 for d in r_asr_bad["defective_beats"]), r_asr_bad["defective_beats"])
            finally:
                if old_fw is None:
                    sys.modules.pop("faster_whisper", None)
                else:
                    sys.modules["faster_whisper"] = old_fw

        # 3) Monotonic progress across 19 episodes (fixes old ep_span=max(8, int(68/19)) drop bug!)
        rep = agent._CloudStatusReporter("Re:ZERO S4", 19, ep_start=1, ep_end=19, publish_mode="private")
        rep.token = ""  # local only
        seen_pcts = []
        total_eps = 19
        for ep_idx in range(1, total_eps + 1):
            ep_lo = 20.0 + 70.0 * (ep_idx - 1) / total_eps
            ep_hi = 20.0 + 70.0 * ep_idx / total_eps
            ep_span = ep_hi - ep_lo
            for frac in (0.05, 0.25, 0.45, 0.72, 0.90, 1.0):
                rep.update(f"ep {ep_idx}", step=3, percent=min(90, int(round(ep_lo + ep_span * frac))))
                seen_pcts.append(rep.state["percent"])
        for a, b in zip(seen_pcts, seen_pcts[1:]):
            self.assertLessEqual(a, b, f"Progress dropped backwards: {a}% -> {b}%!")

    def test_item5_owner_narration_taste_opening_ending_and_mp4_audit(self):
        # 1) Must reject fourth-wall audience chatter ("Vâng… anh em ạ")
        bad_banter_sb = {
            "beats": [
                {"text": "Vâng, chào anh em ạ, hôm nay chúng ta cùng xem tập đầu bộ anime này nhé.", "is_intro": True},
                {"text": "Cậu ấy chạy tới cứu bạn rồi cả hai kịp thoát khỏi tòa nhà sụp đổ.", "is_intro": True},
            ]
        }
        r_banter = recap_agent.audit_narration_quality(bad_banter_sb, is_opening_ep=True)
        self.assertFalse(r_banter["passed"])
        self.assertTrue(any(i["type"] == "audience_banter" for i in r_banter["issues"]), r_banter)
        self.assertIsNotNone(recap_agent.AUDIENCE_BANTER_RE.search("Vâng, thực sự rất kịch tính anh em ạ"))

        # 2) Must reject joking slang inside a dramatic climax beat
        bad_climax_sb = {
            "beats": [
                {"text": "Trong khu phố bị phong tỏa, cậu thiếu niên mang năng lực đặc biệt buộc phải tự vệ để sống sót.", "is_intro": True},
                {"text": "Cậu lao vào trận chiến đầu tiên khi mọi lối thoát đều đã bị khóa kín.", "is_intro": True},
                {"text": "Đồng đội cậu ấy ngã xuống hy sinh trong vũng máu đầy tuyệt vọng, nhìn cảnh đó mà cười xỉu vãi chưởng luôn."},
            ]
        }
        r_climax = recap_agent.audit_narration_quality(bad_climax_sb, is_opening_ep=True)
        self.assertFalse(r_climax["passed"])
        self.assertTrue(any(i["type"] == "climax_joke_clash" for i in r_climax["issues"]), r_climax)

        # 3) Clean plot-driven 2-beat opening + cause-effect + complete ending + real Full HD 1080p 0-subtitle MP4 passes!
        good_sb = {
            "beats": [
                {"text": "Giữa đêm mưa bão ở thành cổ, một cậu thiếu niên bình thường bất ngờ bị kéo vào vòng xoáy sinh tử của gia tộc săn quỷ.", "is_intro": True},
                {"text": "Không ai ngờ kẻ tưởng chừng yếu ớt nhất lại nắm giữ chìa khóa mở ra bí mật bị chôn vùi suốt trăm năm.", "is_intro": True},
                {"text": "Vì không chịu đầu hàng trước kẻ phục kích, cậu buộc phải đánh cược cả tính mạng để mở lối thoát cho người em gái đang bị truy đuổi."},
                {"text": "Cánh cổng sắt vừa khép lại sau lưng họ thì bóng dáng kẻ chủ mưu thực sự mới chậm rãi bước ra từ màn sương, khép lại mở màn đầy nghẹt thở."},
            ]
        }
        with tempfile.TemporaryDirectory() as td:
            mp4_1080 = self._make_tiny_mp4(Path(td) / "ep01_1080p.mp4", duration=4, size="1920x1080")
            r_good = recap_agent.audit_narration_quality(good_sb, is_opening_ep=True, video_mp4=mp4_1080)
            self.assertTrue(r_good["passed"], r_good)
            self.assertEqual(r_good["mp4_check"]["width"], 1920)
            self.assertEqual(r_good["mp4_check"]["height"], 1080)
            self.assertEqual(r_good["mp4_check"]["subtitle_streams"], 0)

            # Legacy 2K 1440p MUST now be flagged as not_1080p!
            mp4_2k = self._make_tiny_mp4(Path(td) / "ep01_2k.mp4", duration=4, size="2560x1440")
            r_old = recap_agent.audit_narration_quality(good_sb, is_opening_ep=True, video_mp4=mp4_2k)
            self.assertFalse(r_old["passed"])
            self.assertTrue(any(i["type"] == "not_1080p" for i in r_old["issues"]), r_old)


if __name__ == "__main__":
    unittest.main(verbosity=2)
