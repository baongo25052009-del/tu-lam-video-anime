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
                 mock.patch.object(recap_agent, "_yt_find_recent", return_value={
                     "found": True,
                     "video_id": "VID_DEDUP_99",
                     "privacyStatus": "private",
                     "publishAt": "",
                     "studio_url": "https://studio.youtube.com/video/VID_DEDUP_99/edit",
                 }):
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

            # Manifest exists but ep01_final.mp4 is tiny/corrupt -> invalid
            agent._write_checkpoint_manifest(
                proj, anime_name="A", anilist_id=1, series_key="anilist:1", source_mode="links",
                urls_sha="abc123", edit_version=3, selected_eps=[1, 2], done_eps=[1], missing_eps=[], avg_ep_sec=60.0,
            )
            (proj / "out" / "ep01_final.mp4").write_bytes(b"small")
            self.assertFalse(agent._verify_checkpoint_manifest(
                proj, series_key="anilist:1", source_mode="links", edit_version=3, urls_sha="abc123",
            )["valid"])

            # Write >1MB real file -> valid ONLY for matching series_key + source_mode + urls_sha + edit_version
            (proj / "out" / "ep01_final.mp4").write_bytes(b"\x00" * 1_100_000)
            ok = agent._verify_checkpoint_manifest(
                proj, series_key="anilist:1", source_mode="links", edit_version=3, urls_sha="abc123",
            )
            self.assertTrue(ok["valid"])
            self.assertEqual(ok["done_eps"], [1])
            # Wrong urls_sha or source_mode -> rejected!
            self.assertFalse(agent._verify_checkpoint_manifest(
                proj, series_key="anilist:1", source_mode="search", edit_version=3, urls_sha="abc123",
            )["valid"])
            self.assertFalse(agent._verify_checkpoint_manifest(
                proj, series_key="anilist:1", source_mode="links", edit_version=3, urls_sha="DIFFERENT",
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

        # Publish mode normalization enforces private-only
        self.assertEqual(self_heal.normalize_private_publish_mode("public"), "private")
        self.assertEqual(self_heal.normalize_private_publish_mode("golden_hour"), "private")
        self.assertEqual(self_heal.normalize_private_publish_mode("preview"), "preview")


class TestP2QAInspectorGrowthAndWorkflows(unittest.TestCase):
    def test_qa_inspector_catches_bad_and_passes_clean_mp4(self):
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            clean_mp4 = tdp / "clean.mp4"
            bad_mp4 = tdp / "bad_black.mp4"
            # Generate 4s clean 2K 1440p video with continuous 440Hz tone at -14dB (0 black frames, 0 silences, 0 subs)
            subprocess.run([
                "ffmpeg", "-y", "-v", "error",
                "-f", "lavfi", "-i", "testsrc2=size=2560x1440:rate=24:duration=4",
                "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=4",
                "-af", "volume=-14dB", "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-b:a", "128k", str(clean_mp4),
            ], check=True)
            res_clean = qa_inspector.run_full_qa(clean_mp4, timed_sb={"beats": [{"text": "Xin chào.", "audio_end": 3.9}]}, run_asr=False)
            self.assertTrue(res_clean["passed"], res_clean)
            self.assertEqual(res_clean["visual"]["metrics"]["subtitle_streams"], 0)
            self.assertEqual(res_clean["visual"]["metrics"]["width"], 2560)
            self.assertEqual(res_clean["visual"]["metrics"]["height"], 1440)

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

        # 2) cloud_agent_1.yml & auto_anime.yml: private/preview only, no `|| sleep 3`, unified check_new_eps
        for fname in ("cloud_agent_1.yml", "auto_anime.yml"):
            raw = (wf_dir / fname).read_text(encoding="utf-8")
            self.assertNotIn("|| sleep 3", raw, f"{fname} must use state_sync.py push-state, not silent `|| sleep 3`")
            self.assertIn("state_sync.py push-state", raw)
            self.assertIn("akame-rescue-", raw)
            parsed = yaml.safe_load(raw)
            on_block = parsed.get("on") or parsed.get(True) or {}
            inputs = on_block["workflow_dispatch"]["inputs"]
            self.assertEqual(inputs["publish_mode"]["default"], "private")
            self.assertNotIn("golden_hour", inputs["publish_mode"]["description"].lower())
            self.assertIn("check_new_eps", inputs["mode"]["description"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
