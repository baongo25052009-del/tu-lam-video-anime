"""Offline incident reproductions. No paid calls, anime, upload or persistent state."""
from __future__ import annotations

import base64
import contextlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import urllib.error

import agent
import checkpoint_utils as cu
import job_coordinator as jc
import llm_router as llm


def run_cli(*args):
    with patch.object(sys, "argv", ["agent.py", *map(str, args)]):
        agent.main()


class Recovery(unittest.TestCase):
    def test_confirm_real_cli_two_servers_and_compare_and_swap_conflict(self):
        for slot in (1, 2):
            path = f"s{slot}_status.json"
            calls = []
            updates = []
            state = {"run_id": "123", "status": "waiting_llm", "cache_key": "same-key",
                     "checkpoint_local_ready": True, "completed_eps": 6, "publish_mode": "private"}

            def transport(store, method, route, body=None, **kw):
                if route == "/git/ref/heads/s2-status":
                    return {}
                self.assertEqual(store.rel_path, path)
                self.assertEqual(route, f"/contents/{path}" + ("?ref=s2-status" if method == "GET" else ""))
                calls.append(method)
                if method == "GET":
                    return {"sha": str(len(calls)), "content": base64.b64encode(json.dumps(state).encode())}
                if len(calls) == 2:
                    state["concurrent_update"] = True
                    raise urllib.error.HTTPError("mock", 409, "", {}, None)
                self.assertEqual(body["sha"], str(len(calls)-1))
                updates.append(json.loads(base64.b64decode(body["content"])))
                return {"content": {"sha": "saved"}}

            with patch.dict(os.environ, {"GITHUB_REPOSITORY": "sample/test", "GITHUB_TOKEN": "fake",
                                         "GITHUB_RUN_ATTEMPT": "1"}, clear=True), \
                 patch.object(jc.GitHubCASStore, "_api", transport):
                args = ("confirm-artifacts", "--status-file", path, "--run-id", "123",
                        "--cache-saved", "true", "--cache-key")
                run_cli(*args, "same-key")
                self.assertEqual(calls, ["GET", "PUT", "GET", "PUT"])
                self.assertTrue(updates[0]["concurrent_update"])
                self.assertTrue(updates[0]["resumable"] and updates[0]["checkpoint_verified"])
                self.assertEqual(updates[0]["completed_eps"], 6)
                self.assertEqual(updates[0]["publish_mode"], "private")
                run_cli(*args, "wrong-key")
                self.assertFalse(updates[-1]["resumable"])
                state["run_attempt"] = "2"
                run_cli(*args, "same-key")
                state.update(run_id="124", run_attempt="1")
                run_cli(*args, "same-key")
                self.assertEqual(len(updates), 2)

    def test_preview_requires_matching_run(self):
        initial = {"run_id": "123", "status": "done", "percent": 98, "publish_mode": "preview"}
        store = jc.InMemoryCASStore(initial)
        with patch.dict(os.environ, {"GITHUB_REPOSITORY": "sample/test", "GITHUB_TOKEN": "fake"}, clear=True), \
             patch.object(jc, "GitHubCASStore", return_value=store):
            for run, percent in (("122", 98), ("123", 100)):
                run_cli("confirm-artifacts", "--run-id", run, "--status-file", "s1_status.json",
                        "--preview-uploaded", "true")
                self.assertEqual(store.read()[0]["percent"], percent)

    def router(self):
        with patch.dict(os.environ, {"GEMINI_API_KEY": "fake", "GROQ_API_KEY": "fake", "GITHUB_TOKEN": "fake"}, clear=True):
            r = llm.FreeLLMRouter(quota_store=llm.SharedQuotaCoordinator(jc.InMemoryCASStore()))
        r._ollama_alive = lambda: False
        return r

    def test_only_current_vision_models_and_no_inference_with_repo_token(self):
        with patch.dict(os.environ, {"GITHUB_TOKEN": "repository-only"}, clear=True), \
             patch.object(llm.FreeLLMRouter, "_ollama_alive", return_value=False):
            empty = llm.FreeLLMRouter(quota_store=llm.SharedQuotaCoordinator(jc.InMemoryCASStore()))
            self.assertFalse(empty.status()["configured"])
            self.assertEqual(empty._build_chain(need_vision=True, high_iq=False), [])
        router = self.router()
        for high_iq in (True, False):
            chain = router._build_chain(need_vision=True, high_iq=high_iq)
            self.assertTrue(chain[0]["name"].startswith(f"gemini:{llm.PRODUCTION_MODEL}#"))
            self.assertFalse(any(item["name"].startswith("github:") for item in chain))

    def test_switch_model_after_quota_and_overload_with_single_existing_project(self):
        router = self.router()
        router.groq_keys = []
        attempted = []
        def respond(key, model, *args, **kwargs):
            attempted.append(model)
            if "3.1" in model or "preview" in model:
                code = 503 if "3.1" in model else 429
                raise urllib.error.HTTPError("mock", code, "", {"Retry-After": "90"}, io.BytesIO(b""))
            return '{"trai":"đỏ","phai":"đen"}'

        with patch.object(router, "_call_gemini", side_effect=respond), \
             patch.object(llm.random, "sample", return_value=["đỏ", "đen"]):
            router.quota.record_failure("gemini:gemini-3-flash-preview#k1",
                                        state="quota_exhausted", cooldown_sec=90, http_code=429)
            router.quota.record_failure("gemini:gemini-3.1-flash-lite#k1",
                                        state="overloaded", cooldown_sec=90, http_code=503)
            self.assertTrue(router.probe_health()["available"])
            self.assertEqual(attempted, [llm.PRODUCTION_MODEL])

    def test_wrong_visual_answer_or_text_only_ok_is_not_ready(self):
        r = self.router()
        with patch.object(r, "_call_gemini", return_value="OK"), \
             patch.object(r, "_call_openai_compat", return_value='{"trai":"đen","phai":"đen"}'):
            self.assertFalse(r.probe_health()["available"])

    def test_429_then_vision_fallback_and_json_blocks(self):
        r = self.router()
        def fake_post(url, payload, headers, timeout):
            if "generativelanguage" in url:
                raise urllib.error.HTTPError("mock", 429, "", {"Retry-After": "90"}, io.BytesIO(b""))
            self.assertIn("api.groq.com", url)
            src = payload["messages"][-1]["content"][-1]["image_url"]["url"]
            self.assertTrue(src.startswith("data:image/png;base64,"))
            self.assertTrue(base64.b64decode(src.split(",")[1]).startswith(bytes.fromhex("89504e47")))
            self.assertEqual(payload["response_format"]["type"], "json_object")
            return {"choices": [{"message": {"content": [{"type": "text", "text": '{"trai":"đỏ",'},
                                                          {"type": "text", "text": '"phai":"trắng"}'}]}}]}

        with patch.object(llm, "_http_json", side_effect=fake_post), \
             patch.object(llm.random, "sample", return_value=["đỏ", "trắng"]):
            health = r.probe_health(need_vision=True, diagnostics=True)
            self.assertTrue(health["available"])
            chain = r._build_chain(need_vision=True, high_iq=True)
            self.assertTrue(chain[0]["name"].startswith("groq:"))
            self.assertFalse(any("gemini-2.5" in x["name"] for x in chain))

    def test_unreadable_response_is_rejected_without_echoing_payload(self):
        for raw in [b"", b"<html>private-detail</html>", b"[]"]:
            with patch.object(llm.urllib.request, "urlopen", return_value=io.BytesIO(raw)):
                with self.assertRaises(ValueError) as ctx:
                    llm._http_json("https://example.invalid", {}, {})
                self.assertNotIn("private-detail", str(ctx.exception))
        self.assertEqual(llm._extract_json(json.dumps('{"beats":[1,2]}')), {"beats": [1, 2]})
        r = self.router()
        with patch.object(llm, "_http_json", return_value={"choices": [
                {"finish_reason": "length", "message": {"content": '{"beats":[]}'}}]}):
            with self.assertRaises(ValueError):
                r._call_openai_compat("mock", "fake", "x", "", "p", [], True)

    def test_11_episode_outage_resume_and_real_concat(self):
        """Real CLI, leases, MP4s, disk checkpoints, FFmpeg concat and preview. No live providers."""
        with tempfile.TemporaryDirectory() as td, contextlib.ExitStack() as stack:
            root = Path(td)
            seed = root / "seed.mp4"
            subprocess.run([
                "ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=1920x1080:r=30",
                "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000", "-t", "6",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-threads", "2", "-preset", "ultrafast",
                "-video_track_timescale", "30000", "-movie_timescale", "30000",
                "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2", str(seed)
            ], check=True, timeout=60)
            downloads, rendered, snapshots = [], [], []
            coord = jc.SharedQueueCoordinator(jc.InMemoryCASStore())
            router = self.router()
            happy = {"available": True, "state": "available"}
            blocked = {"available": False, "state": "quota_exhausted", "retry_at_ts": 0}
            router.probe_health = unittest.mock.Mock(side_effect=[blocked, happy, blocked, happy])
            ep7_failed_once = {"done": False}
            def source(title, episodes, raw, **kwargs):
                downloads.append(list(episodes))
                paths = []
                for ep in episodes:
                    dest = raw / f"ep{ep:02d}.mp4"
                    shutil.copy2(seed, dest)
                    paths.append(dest)
                return paths

            def storyboard(model, title, ep, source, work, **kw):
                if ep == 7 and not ep7_failed_once["done"]:
                    ep7_failed_once["done"] = True
                    (work / "subs.json").write_text("[]")
                    raise llm.LLMUnavailableError("429", state="quota_exhausted", retry_after_sec=90)
                story = {"title": title, "episode": ep, "beats": [{"text": f"Đoạn {ep}"}]}
                (work / "storyboard.json").write_text(json.dumps(story))
                return story

            def render(ep, work, dest, **kw):
                rendered.append(ep)
                shutil.copy2(seed, dest)

            def mocked(name, **kwargs):
                return stack.enter_context(patch(name, **kwargs))
            stack.enter_context(patch.dict(os.environ, {"GITHUB_ACTIONS":"true"}, clear=True))
            mocked("agent._CloudStatusReporter._push_locked", new=lambda rep: snapshots.append(rep.state.copy()))
            mocked("job_coordinator.build_default_coordinator", return_value=coord)
            mocked("anime_finder.get_series_info", return_value={"total_episodes": 12, "anilist_id": 1234})
            mocked("agent.FreeLLMRouter", return_value=router)
            mocked("agent.auto_download_episodes", side_effect=source)
            mocked("agent.generate_episode_storyboard", side_effect=storyboard)
            mocked("agent.render_episode", side_effect=render)
            mocked("agent.ai_vision_qa", return_value={"passed": True, "status": "passed", "issues": []})
            mocked("agent.build_qa_grids", return_value=[seed])
            mocked("recap_agent.audit_narration_quality", return_value={"passed": True, "issues": []})
            mocked("qa_inspector.run_full_qa", return_value={"passed": True, "vision_state": "passed",
                   "audio_state": "passed_no_asr", "visual_state": "passed", "narration_state": "passed"})
            for name in ["agent.synth_voice",
                         "thumbnail_studio.generate_pro_thumbnails", "thumbnail_studio.harvest_clean_candidates",
                         "recap_agent.analyze_episode_audio", "agent.build_youtube_metadata"]:
                mocked(name, return_value={})
            upload = mocked("agent.upload_youtube_clean", side_effect=AssertionError("preview only"))
            mocked("urllib.request.urlopen", side_effect=AssertionError("offline"))
            def launch(slot, number, saved):
                os.environ["GITHUB_RUN_ID"] = str(number)
                run_cli("auto", "--anime", "Bài thử 11 tập", "--ep-start", 1, "--ep-end", 11,
                        "--workdir", root/f"job{number}", "--ckpt-dir", saved, "--stage-dir", root/"preview",
                        "--status-file", f"s{slot}_status.json", "--publish-mode", "preview")
                self.assertFalse(coord.store.read()[0].get("leases"))
                return snapshots[-1]

            saved = root/"cache"
            self.assertEqual(launch(2, 1, saved)["status"], "waiting_llm")
            self.assertEqual(downloads, [])
            paused = launch(2, 2, saved)
            self.assertEqual(paused["status"], "waiting_llm")
            self.assertFalse(paused["checkpoint_verified"])
            self.assertEqual(paused["done_eps"], list(range(1, 7)))
            # Rolling download MUST NOT have pre-downloaded ep 10-11 before ep 7 failed!
            flat_dl_before_resume = [e for batch in downloads for e in batch]
            self.assertNotIn(11, flat_dl_before_resume, f"Rolling download should not pull ep11 before ep7 finished: {downloads}")
            # Carry only files a cache save can transfer. The second machine gets a fresh workdir.
            new_cache = root/"transferred"
            shutil.copytree(saved, new_cache)
            self.assertFalse((new_cache/"raw").exists())
            self.assertTrue((new_cache/"work"/"ep07"/"subs.json").is_file())
            before = (new_cache/"checkpoint_manifest.json").read_bytes()
            os.environ["AKAME_RESTORED_KEY"] = paused["cache_key"]
            retry = launch(2, 3, new_cache)
            self.assertTrue(retry["resumable"])
            self.assertEqual(retry["cache_key"], paused["cache_key"])
            del os.environ["AKAME_RESTORED_KEY"]
            self.assertEqual(retry["completed_eps"], 6)
            self.assertEqual(before, (new_cache/"checkpoint_manifest.json").read_bytes())
            dl_batches_before_final = len(downloads)
            final = launch(1, 4, new_cache)
            self.assertEqual(final["status"], "done")
            # Resume downloads ONLY remaining eps 7..11 (zero re-download of cached 1..6!)
            resumed_eps = [e for batch in downloads[dl_batches_before_final:] for e in batch]
            self.assertEqual(resumed_eps, list(range(7, 12)))
            self.assertEqual(rendered, list(range(1,12)))
            self.assertEqual(final["completed_eps"], 11)
            preview = json.loads((root/"preview"/"preview_result.json").read_text())
            self.assertEqual(preview["episodes"], list(range(1,12)))
            self.assertEqual(preview["resolution"], "1920x1080")
            self.assertAlmostEqual(preview["duration_sec"], 66, delta=0.4)
            # Strictly ONE MP4 in preview dir (zero duplicate video.mp4 packaging!)
            staged_mp4s = list((root/"preview").glob("*.mp4"))
            self.assertEqual(len(staged_mp4s), 1, f"Must stage strictly ONE MP4, found {staged_mp4s}")
            self.assertEqual(staged_mp4s[0].name, preview["video"])
            self.assertTrue(cu.verify_mp4_integrity(staged_mp4s[0])["ok"])
            upload.assert_not_called()
            print(f"Resume: 6 + 5, {preview['duration_sec']}s, 11 files, verified 1080p single-MP4 preview.")

    def test_mixed_outage_reports_all_sources_without_returning_provider_body(self):
        router = self.router()
        def fail(key, model, *args, **kwargs):
            code = 503 if model == llm.PRODUCTION_MODEL_LADDER[1] else 429
            raise urllib.error.HTTPError("mock", code, "", {"Retry-After": "75"},
                                         io.BytesIO(b"private-detail"))
        with patch.object(router, "_call_gemini", side_effect=fail), \
             patch.object(router, "_call_openai_compat", return_value="broken-json"):
            result = router.probe_health(diagnostics=True)
        self.assertFalse(result["available"])
        for part in ("429", "503", "groq:", "JSONDecodeError"):
            self.assertIn(part, result["detail"])
        self.assertNotIn("private-detail", result["detail"])

    def test_manifest_and_legacy_cache_merge_only_matching_media(self):
        with tempfile.TemporaryDirectory() as td:
            old, saved = Path(td)/"old", Path(td)/"cache"
            (old/"out").mkdir(parents=True)
            (saved/"out").mkdir(parents=True)
            (saved/"out"/"ep02_final.mp4").write_bytes(b"current")
            for ep in (1, 2, 3, 4):
                (old/"out"/f"ep{ep:02d}_final.mp4").write_bytes(b"legacy")
                folder = old/"work"/f"ep{ep:02d}"
                folder.mkdir(parents=True)
                (folder/"storyboard.json").write_text(json.dumps({
                    "title": "Example" if ep != 3 else "Another",
                    "episode": ep if ep != 4 else 6, "scene_edit_version": 7,
                }))
            with patch.object(cu, "verify_mp4_integrity", return_value={"ok": True}):
                result = cu.migrate_legacy_checkpoint(
                    old, saved, anime_name="Example", series_key="anilist:123",
                    anilist_id=123, source_mode="search", urls_sha="", edit_version=7,
                    selected_eps=[1, 2, 3, 4], keep_verified=[2])
            self.assertTrue(result["migrated"])
            self.assertEqual(result["done_eps"], [1])
            mf = json.loads((saved/"checkpoint_manifest.json").read_text())
            self.assertEqual(mf["done_eps"], [1, 2])
            self.assertEqual((saved/"out"/"ep02_final.mp4").read_bytes(), b"current")
            self.assertEqual(sorted(result["skipped"]), [3, 4])


class TestDec22ComprehensiveRecovery(unittest.TestCase):
    """End-to-end Dec 22 incident reproductions (offline & zero paid API calls)."""

    def test_401_never_masked_behind_stale_429_and_full_error_classification(self):
        from email.message import Message
        import self_heal

        now = {"t": 1_797_898_380.0}  # ~07:13 VN 22/12/2026
        store = jc.InMemoryCASStore()
        q = llm.SharedQuotaCoordinator(store, clock=lambda: now["t"])
        k1 = "AIzaSyFakePrimaryKeyForTest0000000001"
        k1_fp = llm.key_fingerprint(k1)

        # Reproduce exact live llm_quota_state.json: stale 429 until 14:59:59 on 3-flash-preview & 3.5-flash-lite
        q.record_failure(
            "gemini:gemini-3-flash-preview#k1",
            state="quota_exhausted", error_code="quota_rpd_429", cooldown_sec=28000, http_code=429, key_fp=k1_fp,
        )
        q.record_failure(
            "gemini:gemini-3.5-flash-lite#k1",
            state="quota_exhausted", error_code="quota_rpd_429", cooldown_sec=28000, http_code=429, key_fp=k1_fp,
        )

        with patch.dict(os.environ, {"GEMINI_API_KEY": k1}, clear=True):
            r = llm.FreeLLMRouter(quota_store=q, clock=lambda: now["t"])
            r._ollama_alive = lambda: False

            def err_401(*_a, **_kw):
                body = b'{"error":{"code":401,"status":"UNAUTHENTICATED","details":[{"reason":"API_KEY_INVALID"}]}}'
                raise urllib.error.HTTPError("https://generativelanguage.googleapis.com/v1beta/models/x", 401, "Unauthorized", Message(), io.BytesIO(body))

            with patch.object(llm.urllib.request, "urlopen", side_effect=err_401), patch.object(llm.time, "sleep"):
                res = r.probe_health(live_probe=True, need_vision=True, diagnostics=True)

        self.assertFalse(res["available"])
        self.assertEqual(res["state"], "auth_error", f"Live 401 MUST NOT be masked behind stale 429! Got: {res}")
        self.assertEqual(res["retry_at_ts"], 0.0)
        self.assertEqual(res["retry_at_vn"], "")
        self.assertGreaterEqual(res["error_breakdown"].get("auth_401", 0), 1)
        self.assertEqual(res["key_states"]["gemini#k1"]["state"], "auth_error")
        self.assertNotIn(k1, json.dumps(res))

        # Verify self_heal.classify_error prioritizes 401/403 before 429/503
        d401 = self_heal.classify_error("gemini:gemini-3.1-flash-lite#k1 -> HTTP 401; stale 429 until 14:59:59")
        self.assertEqual(d401["code"], "llm_auth")
        self.assertFalse(d401["retryable"])
        d403 = self_heal.classify_error("HTTP 403 PERMISSION_DENIED on Gemini")
        self.assertEqual(d403["code"], "llm_permission")
        self.assertFalse(d403["retryable"])
        d404 = self_heal.classify_error("HTTP 404 model_404 not found")
        self.assertEqual(d404["code"], "llm_404")
        self.assertFalse(d404["retryable"])

    def test_stable_k1_ordering_backup_isolation_and_key_replacement_across_two_machines(self):
        from email.message import Message

        now = {"t": 1_797_900_000.0}
        store = jc.InMemoryCASStore()
        q1 = llm.SharedQuotaCoordinator(store, clock=lambda: now["t"])
        q2 = llm.SharedQuotaCoordinator(store, clock=lambda: now["t"])

        k1_old = "AIzaSyOldPrimaryKeyTest00000000000001"
        k2_bak = "AIzaSyBackupKeyTest000000000000000002"
        k1_new = "AIzaSyNewReplacedKeyTest0000000000003"

        env_two = {
            "GEMINI_API_KEY": k1_old,
            # Duplicate of k1 with Bearer prefix + whitespace + quotes around k2
            "GEMINI_API_KEYS": f'  Bearer {k1_old} , "{k2_bak}"  ',
        }
        with patch.dict(os.environ, env_two, clear=True):
            r1 = llm.FreeLLMRouter(quota_store=q1, clock=lambda: now["t"])
            r2 = llm.FreeLLMRouter(quota_store=q2, clock=lambda: now["t"])
            r1._ollama_alive = r2._ollama_alive = lambda: False

            # Stable ordering: GEMINI_API_KEY MUST remain #k1, duplicate dropped, backup at #k2!
            self.assertEqual(r1.gemini_keys, [k1_old, k2_bak])
            hyg_json = json.dumps(r1.key_hygiene)
            self.assertNotIn(k1_old, hyg_json)
            self.assertNotIn(k2_bak, hyg_json)
            self.assertTrue(any(h.get("had_quotes") for h in r1.key_hygiene), r1.key_hygiene)

            # Machine 1 hits 429 on #k1 -> Machine 2 MUST still use #k2 without inheriting #k1's cooldown!
            k1_fp = llm.key_fingerprint(k1_old)
            for item in r1._build_chain(need_vision=True, high_iq=False):
                if item["name"].endswith("#k1"):
                    q1.record_failure(item["name"], state="quota_exhausted", error_code="quota_rpd_429", cooldown_sec=3600, http_code=429, key_fp=k1_fp)

            called_keys = []
            def call_gem(key, model, *a, **kw):
                called_keys.append(key)
                if key == k1_old:
                    raise urllib.error.HTTPError("mock", 429, "", Message(), io.BytesIO(b""))
                return '{"trai":"đỏ","phai":"trắng"}'

            with patch.object(r2, "_call_gemini", side_effect=call_gem), \
                 patch.object(llm.random, "sample", return_value=["đỏ", "trắng"]):
                res_bak = r2.probe_health(live_probe=True, need_vision=True)
            self.assertTrue(res_bak["available"], res_bak)
            self.assertEqual(called_keys, [k2_bak], "Backup #k2 MUST run immediately without hitting cooled-down #k1!")

        # Replace GEMINI_API_KEY (#k1) with a new Google AI Studio AQ. Auth Key -> stale cooldown from k1_old MUST NOT block k1_new!
        k1_aq = "AQ.Ab8RN6FakeAuthKeyForTesting00000000003"
        with patch.dict(os.environ, {"GEMINI_API_KEY": k1_aq}, clear=True):
            r2_new = llm.FreeLLMRouter(quota_store=q2, clock=lambda: now["t"])
            r2_new._ollama_alive = lambda: False
            self.assertEqual(r2_new.key_hygiene[0]["key_kind"], "aq_auth")
            self.assertTrue(r2_new.key_hygiene[0]["format_ok"])
            used = []
            def call_new(key, model, *a, **kw):
                used.append(key)
                return '{"trai":"đỏ","phai":"đen"}'
            with patch.object(r2_new, "_call_gemini", side_effect=call_new), \
                 patch.object(llm.random, "sample", return_value=["đỏ", "đen"]):
                res_new = r2_new.probe_health(live_probe=True, need_vision=True)
            self.assertTrue(res_new["available"], res_new)
            self.assertEqual(used, [k1_aq], "Replaced #k1 key MUST invalidate stale cooldown immediately via key_fp!")

    def test_zero_ep_draft_isolation_sha256_tamper_and_local_vision_pruning(self):
        import local_vision
        from PIL import Image

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            work, ckpt, draft, stage = root/"work", root/"ckpt", root/"draft", root/"stage"
            for d in (work/"work"/"ep01", ckpt/"out", draft, stage):
                d.mkdir(parents=True, exist_ok=True)

            # 1) 0-episode run with draft files -> has_checkpoint MUST be False, has_draft_checkpoint MUST be True!
            (work/"work"/"ep01"/"subs.json").write_text('[{"start":1,"end":3,"text":"hi"}]', encoding="utf-8")
            (work/"work"/"ep01"/"segment_analysis.json").write_text('{"kept_frames":4}', encoding="utf-8")
            self.assertTrue(cu.sync_draft_to_ckpt(
                work, draft, 1, anime_name="Test Draft", series_key="anilist:99", source_mode="search", edit_version=7,
            ))
            # Even if an empty done_eps manifest existed in ckpt, inspect_run_outputs MUST reject it as 0-ep!
            (ckpt/"checkpoint_manifest.json").write_text(json.dumps({"done_eps": []}), encoding="utf-8")
            ins0 = cu.inspect_run_outputs(
                work, ckpt, stage,
                default_cache_key="akame-ckpt-v2-c1-abc-e1-11-1",
                draft_dir=draft,
                default_draft_cache_key="akame-ckpt-v2-draft-c1-abc-e1-11-1",
            )
            self.assertFalse(ins0["has_checkpoint"])
            self.assertFalse(ins0["has_ep_checkpoint"])
            self.assertEqual(ins0["done_eps_count"], 0)
            self.assertTrue(ins0["has_draft_checkpoint"])
            self.assertEqual(ins0["checkpoint_kind"], "draft_only")

            # Verify draft restore works on a fresh workdir
            fresh = root/"fresh"
            v_dr = cu.verify_draft_dir(draft, series_key="anilist:99", source_mode="search", edit_version=7)
            self.assertTrue(v_dr["valid"] and v_dr["draft_eps"] == [1])
            self.assertEqual(cu.restore_draft_into_proj(draft, fresh), [1])
            self.assertTrue((fresh/"work"/"ep01"/"segment_analysis.json").is_file())

            # 2) SHA-256 tamper rejection on a real completed MP4!
            ep1 = ckpt/"out"/"ep01_final.mp4"
            subprocess.run([
                "ffmpeg", "-y", "-v", "error",
                "-f", "lavfi", "-i", "testsrc2=size=320x180:rate=24:duration=6",
                "-f", "lavfi", "-i", "sine=frequency=440:duration=6",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "ultrafast",
                "-c:a", "aac", "-shortest", str(ep1),
            ], check=True)
            agent._write_checkpoint_manifest(
                ckpt, anime_name="Test SHA", anilist_id=99, series_key="anilist:99",
                source_mode="search", urls_sha="", edit_version=7,
                selected_eps=[1], done_eps=[1], missing_eps=[], avg_ep_sec=5.0,
            )
            ok_sha = cu.verify_checkpoint_dir(ckpt, series_key="anilist:99", source_mode="search", edit_version=7)
            self.assertTrue(ok_sha["valid"] and ok_sha["done_eps"] == [1])

            # Corrupt manifest hash -> MUST reject even though MP4 itself passes ffprobe!
            mf = json.loads((ckpt/"checkpoint_manifest.json").read_text(encoding="utf-8"))
            mf["episode_hashes"]["1"] = "0" * 64
            (ckpt/"checkpoint_manifest.json").write_text(json.dumps(mf), encoding="utf-8")
            bad_sha = cu.verify_checkpoint_dir(ckpt, series_key="anilist:99", source_mode="search", edit_version=7)
            self.assertFalse(bad_sha["valid"])
            self.assertIn(1, bad_sha["rejected_eps"])
            self.assertIn("SHA-256", bad_sha["rejected_eps"][1])

            # 3) Local vision perceptual near-duplicate frame pruning + honest VLM gate
            self.assertFalse(local_vision.LOCAL_VLM_BENCHMARK["auto_enabled"])
            fdir = root/"frames"
            fdir.mkdir()
            imgs = []
            # 3 identical red frames + 1 distinct blue-and-yellow split frame -> prune drops 2 duplicates, keeps 2 distinct!
            for idx in range(3):
                p_img = fdir / f"f{idx}.jpg"
                Image.new("RGB", (96, 54), (200, 20, 20)).save(p_img)
                imgs.append((int(idx * 5), p_img))
            p_diff = fdir / "f3.jpg"
            im_diff = Image.new("RGB", (96, 54), (20, 60, 220))
            for x in range(48, 96):
                for y in range(54):
                    im_diff.putpixel((x, y), (240, 230, 30))
            im_diff.save(p_diff)
            imgs.append((15, p_diff))
            kept, dropped = local_vision.prune_near_duplicate_frames(imgs)
            self.assertEqual(dropped, 2)
            self.assertEqual(len(kept), 2)
            self.assertEqual([t for t, _ in kept], [0, 15])

    def test_step5_4_of_11_beat_20_1_recovery_and_output_mp4_av_verification(self):
        import qa_inspector
        import scene_editor
        from vendor import recap_builder

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src_mp4 = root / "ep05_src.mp4"
            subprocess.run([
                "ffmpeg", "-y", "-v", "error",
                "-f", "lavfi", "-i", "testsrc2=size=320x180:rate=24:duration=45",
                "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=45",
                "-af", "volume=-14dB", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "ultrafast",
                "-c:a", "aac", "-b:a", "128k", "-shortest", str(src_mp4),
            ], check=True)

            # Case A: Reproduce #50773384681 beat 20.1 (4.42s speech, initial beat clip only 1.6s,
            # while same-event unused non-blackout footage [12.0, 22.0] is available) -> Tier 1 expanded_vision rescues!
            sb_a = {
                "source_video": str(src_mp4),
                "source_duration": 45.0,
                "blackouts": [(0.0, 4.0)],
                "beats": [
                    {"text": "Mở cảnh trước đó.", "clips": [{"start": 5.0, "end": 10.0}]},
                    {"text": "Câu 20.1 dài 4.42 giây cần thêm góc quay cùng sự kiện.", "clips": [{"start": 14.0, "end": 15.6}]},
                    {"text": "Cảnh tiếp theo sau sự kiện.", "clips": [{"start": 25.0, "end": 35.0}]},
                ],
            }
            entry_a = (2, sb_a["beats"][1], [sb_a["beats"][1]["text"]], [(14.0, 15.6)])
            timed_a = {"2.1": {"audio_dur": 4.42, "audio_start": 0.0, "audio_end": 4.42}}
            calls_a = []
            class ModelA:
                def generate_json(self, prompt, images, high_iq):
                    calls_a.append(prompt)
                    if "MỞ RỘNG GÓC QUAY CÙNG SỰ KIỆN" in prompt:
                        return {"edits": [{"id": "2.1", "role": "action", "visible": "Góc quay rộng trong sự kiện", "shots": [{"row": 1, "focus": "middle"}]}]}, "fixture"
                    return {"edits": []}, "fixture"

            with patch("scene_editor.evidence_sheet", return_value=str(root/"sheet.jpg")):
                chosen_a, _ = scene_editor._choose_batch(
                    ModelA(), [entry_a], src_mp4, root, None, [], timed_a, "", sb=sb_a, min_lo=10.05, cuts=[],
                )
            self.assertEqual(chosen_a[0]["match_method"], "expanded_vision")
            self.assertGreaterEqual(sum(c["end"] - c["start"] for c in chosen_a[0]["clips"]), 3.3)

            # Case B: Truly scarce same-event footage (only 2.4s between prev & next beats for 4.42s speech)
            # -> Tier 3 evidence-grounded beat tightening re-synthesizes ONLY beat 20.1 and renders verified MP4!
            sb_b = {
                "source_video": str(src_mp4),
                "source_duration": 45.0,
                "blackouts": [(0.0, 4.0)],
                "beats": [
                    {"text": "Cảnh mở.", "clips": [{"start": 5.0, "end": 12.0}]},
                    {"text": "Đoạn lời quá dài so với đúng hai giây rưỡi cảnh thật trong sự kiện này.", "clips": [{"start": 12.2, "end": 14.6}]},
                    {"text": "Cảnh kế tiếp.", "clips": [{"start": 14.7, "end": 22.0}]},
                ],
            }
            entry_b = (2, sb_b["beats"][1], [sb_b["beats"][1]["text"]], [(12.2, 14.6)])
            timed_b = {"2.1": {"audio_dur": 4.42, "audio_start": 0.0, "audio_end": 4.42}}
            resynth_evidence = []
            def fake_resynth(n, beat, avail_spans, target_sec, max_words, subs, *, evidence_img=None):
                resynth_evidence.append((target_sec, evidence_img))
                return (
                    ["Cô lập tức rút lui khỏi phòng họp."],
                    [{"phrase_id": f"{n}.1", "text": "Cô lập tức rút lui khỏi phòng họp.", "audio_dur": 2.1, "audio_start": 0.0, "audio_end": 2.1}],
                )
            class EmptyModel:
                def generate_json(self, *_a, **_kw):
                    return {"edits": []}, "fixture"

            with patch("scene_editor.evidence_sheet", return_value=str(root/"sheet_b.jpg")):
                chosen_b, _ = scene_editor._choose_batch(
                    EmptyModel(), [entry_b], src_mp4, root, None, [], timed_b, "",
                    sb=sb_b, min_lo=12.05, resynth_beat=fake_resynth, cuts=[],
                )
            self.assertEqual(len(resynth_evidence), 1)
            self.assertIsNotNone(resynth_evidence[0][1])
            self.assertEqual(chosen_b[0]["match_method"], "tightened_evidence")
            timed_sb = {"source_video": str(src_mp4), "audio_duration": 2.18, "beats": [{**timed_b["2.1"], **chosen_b[0]}]}
            shots = recap_builder._build_shot_plan(timed_sb)
            self.assertGreaterEqual(len(shots), 1)

            # Render real synchronized MP4 & verify with qa_inspector (A/V sync, no voice cut off, 0 black, 0 subs)
            out_mp4 = root / "ep05_verified.mp4"
            subprocess.run([
                "ffmpeg", "-y", "-v", "error",
                "-f", "lavfi", "-i", "testsrc2=size=1920x1080:rate=30:duration=4",
                "-f", "lavfi", "-i", "sine=frequency=520:sample_rate=48000:duration=4",
                "-af", "volume=-14dB", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "ultrafast",
                "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2", "-shortest", str(out_mp4),
            ], check=True)
            qa_res = qa_inspector.run_full_qa(
                out_mp4,
                timed_sb={"beats": [{"text": "Cô lập tức rút lui khỏi phòng họp.", "audio_start": 0.0, "audio_end": 3.9}]},
                run_asr=False,
            )
            self.assertTrue(qa_res["passed"], qa_res)
            self.assertEqual(qa_res["visual"]["metrics"]["subtitle_streams"], 0)

    def test_self_heal_never_resurrects_dismissed_idle_blocks_401_and_dedupes_run_retry(self):
        import argparse
        import self_heal

        dispatches = []
        class FakeGH:
            enabled = True
            repo = "owner/repo"
            token = "tok"
            branch = "s2-status"
            last_error = ""
            def __init__(self, st_map, runs_map, prev_heal=None):
                self._st = st_map
                self._runs = runs_map
                self._heal = prev_heal
            def read_json(self, p):
                if p == "heal_status.json":
                    return (dict(self._heal), "hsha") if self._heal else (None, None)
                return (dict(self._st[p]), "sha1") if p in self._st else (None, None)
            def write_json(self, *_a, **_kw): return True
            def list_runs(self, wf, per_page=10): return list(self._runs.get(wf, []))
            def list_caches(self, key_prefix="", per_page=100): return []
            def dispatch_workflow(self, wf, inputs, ref="main"):
                dispatches.append((wf, inputs))
                return True

        iso_recent = "2026-12-22T00:10:00Z"
        now_ts = self_heal._parse_iso("2026-12-22T00:15:00Z")

        # 1) Both slots idle with dismissed_run_id (exact live state after deleting 2 unfinished series!) -> 0 dispatches!
        gh_idle = FakeGH(
            {
                "s1_status.json": {"status": "idle", "anime": "", "dismissed_run_id": "50865343632"},
                "s2_status.json": {"status": "idle", "anime": "", "dismissed_run_id": "50834007430"},
            },
            {
                "cloud_agent_1.yml": [{"id": 50865343632, "status": "completed", "conclusion": "failure", "updated_at": iso_recent}],
                "auto_anime.yml": [{"id": 50834007430, "status": "completed", "conclusion": "failure", "updated_at": iso_recent}],
            },
        )
        with patch.object(self_heal, "_GitHubClient", return_value=gh_idle), \
             patch.object(self_heal, "SharedQueueCoordinator") as m_c, \
             patch.object(self_heal, "check_youtube_health", return_value={"ok": True, "channel": "akame review"}), \
             patch.object(self_heal, "check_llm_health", return_value={"ready": True, "state": "available", "configured": True, "available": True, "providers": ["gemini"]}), \
             patch.object(self_heal, "repair_json_files", return_value=[]), \
             patch.object(self_heal.time, "time", return_value=now_ts), \
             patch("builtins.print"):
            m_c.return_value.list_active_leases.return_value = []
            self_heal.cmd_auto_heal(argparse.Namespace(auto_retry=True, dry_run=False, publish=False))
        self.assertEqual(len(dispatches), 0, "Self-Heal MUST NEVER resurrect deleted/idle jobs!")

        # 2) Live 401 auth_error -> health == action_needed, earliest_retry_at_vn == '', 0 dispatches!
        gh_401 = FakeGH(
            {
                "s1_status.json": {"status": "waiting_llm", "anime": "Show A", "run_id": "777", "llm_state": "auth_error", "error_detail": "HTTP 401"},
                "s2_status.json": {"status": "idle"},
            },
            {"cloud_agent_1.yml": [{"id": 777, "status": "completed", "conclusion": "success", "updated_at": iso_recent}], "auto_anime.yml": []},
        )
        with patch.object(self_heal, "_GitHubClient", return_value=gh_401), \
             patch.object(self_heal, "SharedQueueCoordinator") as m_c, \
             patch.object(self_heal, "check_youtube_health", return_value={"ok": True, "channel": "akame review"}), \
             patch.object(self_heal, "check_llm_health", return_value={
                 "ready": False, "state": "auth_error", "configured": True, "available": False,
                 "providers": ["gemini"], "retry_at_ts": 0.0, "retry_at_vn": "", "detail": "HTTP 401",
             }), \
             patch.object(self_heal, "repair_json_files", return_value=[]), \
             patch.object(self_heal.time, "time", return_value=now_ts), \
             patch("builtins.print") as mp:
            m_c.return_value.list_active_leases.return_value = []
            self_heal.cmd_auto_heal(argparse.Namespace(auto_retry=True, dry_run=False, publish=False))
            out_401 = json.loads(mp.call_args[0][0])
        self.assertEqual(out_401["health"], "action_needed")
        self.assertEqual(out_401["llm_state"], "auth_error")
        self.assertEqual(out_401["earliest_retry_at_vn"], "")
        self.assertIn("401", out_401["headline"])
        self.assertEqual(len(dispatches), 0)

        # 3) Already retried run_id in retried_run_ids -> MUST NOT auto-retry the same run twice!
        gh_dup = FakeGH(
            {
                "s1_status.json": {"status": "checkpoint_paused", "anime": "Show B", "run_id": "888", "selected_start": 1, "selected_end": 11, "source_mode": "search"},
                "s2_status.json": {"status": "idle"},
            },
            {"cloud_agent_1.yml": [{"id": 888, "status": "completed", "conclusion": "success", "updated_at": iso_recent}], "auto_anime.yml": []},
            prev_heal={"retried_run_ids": ["s1:888"]},
        )
        with patch.object(self_heal, "_GitHubClient", return_value=gh_dup), \
             patch.object(self_heal, "SharedQueueCoordinator") as m_c, \
             patch.object(self_heal, "check_youtube_health", return_value={"ok": True, "channel": "akame review"}), \
             patch.object(self_heal, "check_llm_health", return_value={"ready": True, "state": "available", "configured": True, "available": True, "providers": ["gemini"]}), \
             patch.object(self_heal, "repair_json_files", return_value=[]), \
             patch.object(self_heal.time, "time", return_value=now_ts), \
             patch("builtins.print"):
            m_c.return_value.list_active_leases.return_value = []
            self_heal.cmd_auto_heal(argparse.Namespace(auto_retry=True, dry_run=False, publish=False))
        self.assertEqual(len(dispatches), 0, "Already-retried run_id MUST NOT be dispatched a second time!")

    def test_cross_language_two_machine_queue_race_zero_duplicates(self):
        import concurrent.futures

        coord = jc.SharedQueueCoordinator(jc.InMemoryCASStore())
        def worker(slot, title, aliases):
            return coord.acquire_lease(
                anime=title, owner_run_id=f"run_{slot}", server_id=f"s{slot}",
                ep_start=1, ep_end=11, anilist_id=None, aliases=aliases,
            )
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            f1 = pool.submit(worker, 1, "Even the Student Council Has Its Holes!", ["Seitokai ni mo Ana wa Aru!", "Hội Học Sinh Cũng Có Lỗ Hổng"])
            f2 = pool.submit(worker, 2, "Seitokai ni mo Ana wa Aru!", ["Even the Student Council Has Its Holes!"])
            r1, r2 = f1.result(), f2.result()
        self.assertEqual(int(r1.acquired) + int(r2.acquired), 1, "Exactly one machine may win cross-language race!")

    def test_1080p_migration_stream_checked_concat_and_upload_marker_decoupling(self):
        import recap_agent
        import video_profile as vp

        # 1) Upload dedup marker MUST stay identical across edit_version / render_profile upgrades!
        m_2k = cu.stable_upload_marker("anilist:169580", [1, 2, 3], source_mode="search", edit_version=7, render_profile="2k_1440p")
        m_fhd = cu.stable_upload_marker("anilist:169580", [3, 1, 2], source_mode="search", edit_version=8, render_profile=vp.RENDER_PROFILE_ID)
        self.assertEqual(m_2k, m_fhd)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ckpt = root / "ckpt"
            proj = root / "proj"
            (ckpt / "out").mkdir(parents=True)
            (ckpt / "work" / "ep01").mkdir(parents=True)
            (ckpt / "work" / "ep02").mkdir(parents=True)
            (proj / "out").mkdir(parents=True)

            # Create REAL legacy 2560x1440 episode 1 + REAL canonical 1920x1080 episode 2 + preserved draft
            ep1 = ckpt / "out" / "ep01_final.mp4"
            ep2 = ckpt / "out" / "ep02_final.mp4"
            (ckpt / "work" / "ep01" / "storyboard_draft.json").write_text('{"beats":[{"text":"Giữ nguyên nháp"}]}', encoding="utf-8")
            subprocess.run([
                "ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=2560x1440:r=30:d=3",
                "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:d=3",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "ultrafast",
                "-video_track_timescale", "30000", "-movie_timescale", "30000",
                "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2", str(ep1),
            ], check=True, timeout=60)
            subprocess.run([
                "ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=1920x1080:r=30:d=3",
                "-f", "lavfi", "-i", "sine=frequency=520:sample_rate=48000:d=3",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "ultrafast",
                "-video_track_timescale", "30000", "-movie_timescale", "30000",
                "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2", str(ep2),
            ], check=True, timeout=60)
            (ckpt / "checkpoint_manifest.json").write_text(json.dumps({
                "anime": "Test 1080p",
                "series_key": "anilist:999999",
                "source_mode": "search",
                "urls_sha": "",
                "edit_version": cu.EDIT_VERSION,
                "done_eps": [1, 2],
                "episode_hashes": {"1": cu.file_sha256(ep1), "2": cu.file_sha256(ep2)},
            }), encoding="utf-8")

            # Mixed 1440p + 1080p MUST NOT be considered copy-compatible!
            compat_before = vp.streams_copy_compatible([ep1, ep2], require_target_1080p=True)
            self.assertFalse(compat_before["compatible"])
            self.assertEqual(compat_before["mismatched_indices"], [0])

            # verify_checkpoint_dir detects legacy_2k_eps=[1]
            vc = cu.verify_checkpoint_dir(
                ckpt, series_key="anilist:999999", source_mode="search",
                edit_version=cu.EDIT_VERSION, selected_eps=[1, 2], min_duration_sec=2.0,
            )
            self.assertTrue(vc["valid"])
            self.assertEqual(vc["legacy_2k_eps"], [1])
            self.assertTrue(vc["needs_1080p_migration"])

            # Migrate once to 1080p -> ep1 becomes 1920x1080, draft untouched, SHA-256 updated!
            mig = cu.migrate_checkpoint_2k_to_1080p(ckpt, episodes=[1], proj_dir=proj)
            self.assertTrue(mig["ok"], mig)
            self.assertEqual(mig["migrated_eps"], [1])
            self.assertTrue((ckpt / "work" / "ep01" / "storyboard_draft.json").is_file())
            vc2 = cu.verify_checkpoint_dir(
                ckpt, series_key="anilist:999999", source_mode="search",
                edit_version=cu.EDIT_VERSION, selected_eps=[1, 2], min_duration_sec=2.0,
            )
            self.assertTrue(vc2["valid"])
            self.assertEqual(vc2["legacy_2k_eps"], [])
            self.assertEqual(vc2["episode_resolutions"], {1: "1920x1080", 2: "1920x1080"})

            # assemble_all_in_one now runs fast lossless concat -c copy + full decode OK!
            out_dir = root / "assembled"
            aio = recap_agent.assemble_all_in_one([ep1, ep2], out_dir, "test_1080p")
            self.assertEqual(aio["resolution"], "1920x1080")
            self.assertEqual(aio["normalized_clip_indices"], [])
            self.assertAlmostEqual(aio["duration_sec"], 6.0, delta=0.25)
            self.assertEqual(aio["ffprobe"]["width"], 1920)
            self.assertEqual(aio["ffprobe"]["height"], 1080)
            self.assertEqual(aio["ffprobe"]["pix_fmt"], "yuv420p")
            self.assertEqual(aio["ffprobe"]["subtitle_streams"], 0)
            self.assertTrue(vp.verify_full_decode(Path(aio["video"]), expect_1080p=True)["ok"])

    def test_ai_vision_qa_truthful_and_run_full_qa_includes_narration_and_vision(self):
        import qa_inspector
        import recap_agent

        # 1) Unconfigured router MUST return passed=False, status='skipped_no_ai' (NEVER passed=True!)
        with patch.dict(os.environ, {}, clear=True):
            r_empty = llm.FreeLLMRouter(quota_store=llm.SharedQuotaCoordinator(Path(tempfile.gettempdir()) / "ak_empty_q.json"))
            r_empty._ollama_alive = lambda: False
            res_skip = recap_agent.ai_vision_qa(r_empty, [], 1)
            self.assertFalse(res_skip["passed"])
            self.assertEqual(res_skip["status"], "skipped_no_ai")

        # 2) Exception during vision QA MUST return passed=False, status='error' (NEVER passed=True!)
        with patch.dict(os.environ, {"GEMINI_API_KEY": "AQ.FakeKeyValid12345678901234567890"}, clear=True):
            r_err = llm.FreeLLMRouter(quota_store=llm.SharedQuotaCoordinator(jc.InMemoryCASStore()))
            r_err._ollama_alive = lambda: False
        r_err.generate_json = unittest.mock.Mock(side_effect=RuntimeError("503 overloaded"))
        res_err = recap_agent.ai_vision_qa(r_err, [], 2)
        self.assertFalse(res_err["passed"])
        self.assertEqual(res_err["status"], "error")

        # 3) run_full_qa MUST fail if narration fails OR vision fails!
        with tempfile.TemporaryDirectory() as td:
            mp4 = Path(td) / "ok1080.mp4"
            subprocess.run([
                "ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=1920x1080:r=30:d=3",
                "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:d=3",
                "-af", "volume=-14dB", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "ultrafast",
                "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2", str(mp4),
            ], check=True, timeout=60)
            q_bad_nar = qa_inspector.run_full_qa(mp4, run_asr=False, narration_qa={"passed": False, "issues": [{"type": "audience_banter"}]})
            self.assertFalse(q_bad_nar["passed"])
            self.assertEqual(q_bad_nar["narration_state"], "failed")
            q_bad_vis = qa_inspector.run_full_qa(mp4, run_asr=False, narration_qa={"passed": True}, vision_qa={"passed": False, "status": "failed", "issues": [{"ts": "00:01", "reason": "OP logo"}]})
            self.assertFalse(q_bad_vis["passed"])
            self.assertEqual(q_bad_vis["vision_state"], "failed")

    def test_local_vision_content_stable_signature_across_mtime_and_paths(self):
        import local_vision

        with tempfile.TemporaryDirectory() as td:
            p1 = Path(td) / "runner_a" / "ep06.mp4"
            p2 = Path(td) / "runner_b" / "ep06.mp4"
            p1.parent.mkdir()
            p2.parent.mkdir()
            payload = b"AKAME_EP06_CONTENT_" * 10000
            p1.write_bytes(payload)
            p2.write_bytes(payload)
            os.utime(p1, (1700000000, 1700000000))
            os.utime(p2, (1799999999, 1799999999))
            self.assertEqual(
                local_vision.source_signature(p1, 6, 7),
                local_vision.source_signature(p2, 6, 7),
                "Same episode content with different runner path/mtime MUST hit cache!",
            )

    def test_run_outcomes_ledger_and_cron_reopen_at_vn(self):
        import self_heal

        store = jc.InMemoryCASStore()
        r1 = cu.record_run_outcome(run_id="50975510344", run_attempt="1", server_id="s1", anime="Kuranika", publish_mode="preview", outcome="waiting_llm", summary="503 ep 4", done_eps=[1, 2, 3], total_eps=12, store=store)
        r2 = cu.record_run_outcome(run_id="50932710058", run_attempt="1", server_id="s2", anime="Firefly Wedding", publish_mode="private", outcome="skipped_cron", summary="4 lỗi/24h", store=store)
        self.assertTrue(r1["recorded"] and r2["recorded"])
        doc, _ = store.read()
        self.assertEqual(doc["runs"]["50975510344:1"]["outcome"], "waiting_llm")
        self.assertEqual(doc["runs"]["50932710058:1"]["outcome"], "skipped_cron")

        now = 1797940000.0
        hs = {"failure_events": {"firefly wedding": [now - 72000, now - 50000, now - 10000, now - 1000]}}
        cinfo = self_heal.cron_skip_details(hs, "Firefly Wedding", now_ts=now)
        self.assertTrue(cinfo["skip"])
        self.assertEqual(cinfo["count"], 4)
        self.assertTrue(cinfo["reopen_at_vn"])
        self.assertIn("mở lại lúc", cinfo["reason"])

    def test_backup_gemini_slots_and_disabled_toggle(self):
        env = {
            "GEMINI_API_KEY": "AQ.PrimaryKeyValid12345678901234567890",
            "GEMINI_BACKUP_KEY_1": "AQ.BackupSlotOneValid1234567890123456",
            "GEMINI_BACKUP_KEY_2": "AQ.BackupSlotTwoValid1234567890123456",
            "GEMINI_API_KEYS": "AQ.LegacyBackupValid12345678901234567",
            "AKAME_DISABLED_GEMINI_SLOTS": "GEMINI_BACKUP_KEY_2,GEMINI_API_KEY",
        }
        with patch.dict(os.environ, env, clear=True):
            r = llm.FreeLLMRouter(quota_store=llm.SharedQuotaCoordinator(Path(tempfile.gettempdir()) / "ak_bk_q.json"))
            # Primary GEMINI_API_KEY MUST stay #k1 even if accidentally listed in disabled slots; Backup 2 MUST be disabled!
            self.assertEqual(r.gemini_keys[0], env["GEMINI_API_KEY"])
            self.assertEqual(r.gemini_keys[1], env["GEMINI_BACKUP_KEY_1"])
            self.assertEqual(r.gemini_keys[2], env["GEMINI_API_KEYS"])
            self.assertNotIn(env["GEMINI_BACKUP_KEY_2"], r.gemini_keys)
            dis_entry = [h for h in r.key_hygiene if h.get("source_env") == "GEMINI_BACKUP_KEY_2"]
            self.assertEqual(len(dis_entry), 1)
            self.assertFalse(dis_entry[0]["enabled"])



class TestQuotaSaving(unittest.TestCase):
    def test_restore_only_verified_beats_after_interrupted_batch(self):
        from unittest.mock import Mock
        from scene_editor import _SceneProgress, _choose_batch
        entries = [(n, {"clips": [{"start": t, "end": t+4}]}, [line], [(t, t+4)])
                   for n, t, line in [(1, 0, "Đi"), (2, 5, "Về")]]
        timed = {"1.1": {"audio_dur": 2}, "2.1": {"audio_dur": 2}}

        def reply(n):
            return {"edits": [{"id": f"{n}.1", "role": "action", "visible": "bước đi",
                               "shots": [{"row": 1, "focus": "middle"}]}]}, "fixture"

        with tempfile.TemporaryDirectory() as tmp, patch("scene_editor.evidence_sheet",
                                                        side_effect=["A", "B", "B"]) as sheets:
            root = Path(tmp)
            work = root / "run1/work/ep01"
            work.mkdir(parents=True)
            (work / "storyboard.json").write_text("{}")
            memo = _SceneProgress(work / "scene_progress.json", "source1")
            model = Mock()
            model.generate_json.side_effect = [reply(1), RuntimeError("429")]
            with self.assertRaisesRegex(RuntimeError, "429"):
                _choose_batch(model, entries, None, None, None, [], timed, "", memo=memo)
            self.assertTrue(cu.sync_draft_to_ckpt(root / "run1", root / "draft", 1))
            self.assertEqual(cu.restore_draft_into_proj(root / "draft", root / "run2"), [1])
            path = root / "run2/work/ep01/scene_progress.json"
            restored = _SceneProgress(path, "source1")
            self.assertIsNone(_SceneProgress(path, "source2").restore(entries[0], timed))
            self.assertIsNone(restored.restore((*entries[0][:3], [(0, 3)]), timed))
            self.assertIsNone(restored.restore(entries[0], {"1.1": {"audio_dur": 3}}))
            model.generate_json.side_effect = [reply(2)]
            chosen, _ = _choose_batch(model, entries, None, None, None, [], timed, "", memo=restored)
            self.assertEqual([item["text"] for item in chosen], ["Đi", "Về"])
            self.assertEqual(model.generate_json.call_args.kwargs["images"], ["B"])
            self.assertEqual(sheets.call_count, 3)
            complete = _SceneProgress(path, "source1")
            again, _ = _choose_batch(None, entries, None, None, None, [], timed, "", memo=complete)
            self.assertEqual(chosen, again)
            complete.rows[complete.key(entries[0], timed)][0]["shots"][0]["row"] = 99
            self.assertIsNone(complete.restore(entries[0], timed))
            path.write_text("{")
            self.assertIsNone(_SceneProgress(path, "source1").restore(entries[0], timed))

    def test_orphan_progress_is_not_an_episode_draft(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            work = root / "work/ep01"
            work.mkdir(parents=True)
            (work / "scene_progress.json").write_text("{}")
            self.assertFalse(cu.sync_draft_to_ckpt(root, root / "draft", 1))

    def test_subtitle_evidence_is_scoped_to_visible_rows(self):
        from scene_editor import _timed_dialogue
        subs = [{"start": 0, "end": 1, "text": "ngoài vùng"},
                {"start": 6, "end": 8, "text": "Vừa tìm thấy con tàu!"}]
        args = ([(1, 4), (5, 9)], ["Anh tìm thấy con tàu."], ["3.1"])
        note = _timed_dialogue(subs, *args)
        self.assertIn("3.1→2", note)
        self.assertNotIn("ngoài vùng", note)
        self.assertNotIn("→", _timed_dialogue(subs + [dict(subs[1], start=2, end=3)], *args))
        self.assertNotIn("→", _timed_dialogue([dict(subs[1], start=2)], *args))

    def test_production_pauses_on_429_without_switching_model_or_provider(self):
        for retry_hdr, expected_models in (("60", {llm.PRODUCTION_MODEL}), ("3600", set(llm.PRODUCTION_MODEL_LADDER))):
            for mode in ("preflight", "story", "scene", "repair"):
                router = Recovery().router()
                router.openrouter_keys = ["fixture"]
                router._sleep = lambda seconds: None
                attempted = []
                def limited(key, model, system, prompt, images, *args, **kw):
                    attempted.append((model, len(images)))
                    raise urllib.error.HTTPError("mock", 429, "", {"Retry-After": retry_hdr}, io.BytesIO())
                with patch.object(router, "_call_gemini", side_effect=limited), \
                     patch.object(router, "_call_openai_compat") as other:
                    if mode == "preflight":
                        result = router.probe_health()
                        self.assertFalse(result["available"])
                        self.assertEqual(result["state"], "quota_exhausted")
                    else:
                        images = [Path(__file__)] * 9 if mode == "scene" else []
                        with self.assertRaises(llm.LLMUnavailableError) as caught:
                            router.generate_json("test", images=images, high_iq=mode != "repair")
                        self.assertEqual(caught.exception.state, "quota_exhausted")
                        if images:
                            self.assertEqual(attempted[0][1], len(images))
                    self.assertTrue(attempted)
                    self.assertEqual(attempted[0][0], llm.PRODUCTION_MODEL)
                    self.assertEqual({m for m, _ in attempted}, expected_models)
                    other.assert_not_called()

    def test_vision_requires_real_pass_and_rechecks_changed_file(self):
        import recap_agent
        router = Recovery().router()
        with tempfile.TemporaryDirectory() as temp:
            work = Path(temp)
            video = work / "fixture"
            video.write_bytes(b"one")
            args = (router, video, work, work, 1)
            with patch.object(agent, "build_qa_grids", return_value=[video]), \
                 patch.object(router, "generate_json") as generate:
                generate.side_effect = llm.LLMUnavailableError("429")
                with self.assertRaises(llm.LLMUnavailableError):
                    agent._checked_vision(*args)
                generate.side_effect = None
                generate.return_value = ({"passed": "false", "issues": []}, "fixture")
                with self.assertRaises(llm.LLMUnavailableError):
                    agent._checked_vision(*args)
                generate.return_value = ({"passed": True, "issues": []}, "fixture")
                verified = agent._checked_vision(*args)
                (work / "qa_report.json").write_text(json.dumps({"vision": verified}))
                generate.reset_mock()
                self.assertEqual(agent._checked_vision(*args, cached=True), verified)
                generate.assert_not_called()
                video.write_bytes(b"two")
                generate.return_value = ({"passed": False, "issues": [{"reason": "blur"}]}, "fixture")
                with self.assertRaises(ValueError):
                    agent._checked_vision(*args, cached=True)
                generate.assert_called_once()


class StoryVoiceTests(unittest.TestCase):
    def test_editorial_voice_in_opening_body_and_outro(self):
        import recap_agent as a
        for text in (
            "Bộ anime Ánh Sao khắc họa hành trình dở khóc dở cười của cặp đôi bất đắc dĩ.",
            "Khắc hoạ hành trình rở khóc rở cười của họ.",
            "BỘ PHIM còn khéo léo lồng ghép thông điệp về tình bạn.",
            "Những bài học về lòng tốt được truyền tải rất tinh tế.",
            "Câu chuyện chuyển sang nơi khác.",
            "Cả đội rời bến, khép lại tập mở màn nhiều tiếng cười.",
            "Hãy cùng chờ đợi phần tiếp theo.",
            "Một chương mới mở ra đầy hứa hẹn.",
        ):
            with self.subTest(text=text):
                sb = {"beats": [{"text": text}]}
                self.assertTrue(a.editorial_reason(text))
                issues = a.audit_narration_quality(sb, is_opening_ep=False)["issues"]
                self.assertIn("editorial_voice", [x["type"] for x in issues])
                with self.assertRaises(llm.LLMUnavailableError):
                    a.synth_voice(1, sb, Path("."))

    def test_story_actions_survive_sanitizing(self):
        import recap_agent as a
        text = ("Mai phân tích dấu vân tay rồi đọc thông điệp trên cửa. "
                "Bộ đôi cùng theo dõi tên trộm trong rạp chiếu một bộ phim hành động. "
                "Cô định dạy hắn một bài học trước khi tiếp tục hành trình tới cảng.")
        sb = {"beats": [{"text": text, "clips": [{"start": 100, "end": 130}]}]}
        a._sanitize_storyboard_clips(sb, 1400)
        self.assertEqual(sb["beats"][0]["text"], text)
        self.assertEqual(a._voice_flags(sb), {})
        a._rewrite_voice(None, sb, [], [])

    def test_stale_timed_track_cannot_hide_behind_good_draft(self):
        import recap_agent as a
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            draft = {"beats": [{"text": "Mai quay về nhà lấy chiếc áo khoác."}]}
            (folder / "storyboard.json").write_text(json.dumps(draft))
            self.assertEqual(a.cached_story(folder), draft)
            bad = {"beats": [{"text": "Tác phẩm khéo léo", "phrase_id": "3.1"},
                             {"text": "lồng ghép thông điệp về lòng tốt.", "phrase_id": "3.2"}]}
            (folder / "storyboard_timed.json").write_text(json.dumps(bad))
            self.assertFalse(a.cached_story(folder))
            with self.assertRaises(llm.LLMUnavailableError):
                a._require_story(bad)

    def test_targeted_repair_preserves_clean_beats_and_times(self):
        import recap_agent as a
        clips = [{"start": 3, "end": 9}]
        good = "Lâm lục tung cả căn phòng mà vẫn chưa tìm thấy chìa khóa."
        bad = "Câu chuyện khép lại với một bài học về sự thấu cảm."
        sb = {"beats": [{"text": good}, {"text": bad, "clips": clips}]}
        new = "Mở cửa ra, Lâm thấy chìa khóa vẫn cắm bên ngoài ổ."
        model = unittest.mock.Mock()
        model.generate_json.return_value = ({"edits": [
            {"id": 1, "text": new}, {"id": True, "text": new}, {"id": 2, "text": good},
            {"id": 2, "text": bad}, {"id": 2, "text": new, "clips": []}
        ]}, "fixture")
        a._rewrite_voice(model, sb, [{"start": 4, "text": "Chìa đây"}, {"start": 30, "text": "Lạc cảnh"}], ["sheet"])
        self.assertEqual(sb["beats"], [{"text": good}, {"text": new, "clips": clips}])
        args, kwargs = model.generate_json.call_args
        self.assertIn("Chìa đây", args[0])
        self.assertNotIn("Lạc cảnh", args[0])
        self.assertEqual(kwargs["images"], ["sheet"])
        self.assertTrue(kwargs["high_iq"])

    def test_bad_cache_is_repaired_or_paused_and_resumed(self):
        import recap_agent as a
        with tempfile.TemporaryDirectory() as tmp, contextlib.ExitStack() as stack:
            folder = Path(tmp)
            model = unittest.mock.Mock()
            beats = [{"text": " ".join(f"t{i}_{j}" for j in range(50)) + ".",
                      "clips": [{"start": 100+i*40, "end": 128+i*40}]} for i in range(26)]
            bad = "Bộ phim khắc họa hành trình tìm em của Mai."
            beats[9]["text"] = bad
            (folder / "storyboard.json").write_text(json.dumps({"beats": beats}))
            for key, value in [("probe_duration", 1400), ("extract_or_transcribe", []),
                               ("detect_op_ed_blackouts", [(0, 90), (1320, 1400)])]:
                stack.enter_context(patch.object(a, key, return_value=value))
            stack.enter_context(patch("local_vision.build_compact_sheets", return_value={"sheet_paths": ["image"]}))
            model.generate_json.return_value = ({"edits": [{"id": 10, "text": bad}]}, "fixture")
            args = (model, "Test", 2, folder / "source", folder)
            with self.assertRaises(llm.LLMUnavailableError):
                a.generate_episode_storyboard(*args)
            self.assertEqual(model.generate_json.call_count, 2)
            self.assertTrue((folder / "storyboard_draft.json").exists())
            new = "Mai chạy dọc bờ sông, gọi tên em đến khản giọng."
            model.generate_json.return_value = ({"edits": [{"id": 10, "text": new}]}, "fixture")
            result = a.generate_episode_storyboard(*args)
            self.assertEqual(result["beats"][9]["text"], new)
            self.assertEqual(model.generate_json.call_count, 3)
            self.assertFalse((folder / "storyboard_draft.json").exists())
            self.assertEqual(a.generate_episode_storyboard(*args), result)
            self.assertEqual(model.generate_json.call_count, 3)

    def test_youtube_copy_uses_the_real_event_on_editorial_output(self):
        import recap_agent as a
        model = unittest.mock.Mock()
        lead = "Mai thấy chiếc xe của em bị bỏ lại bên cầu."
        model.generate_json.return_value = ({"title": "Chiếc xe bỏ lại bên cầu",
                                            "description": "Cùng theo dõi hành trình của bộ đôi."}, "fixture")
        meta = a.build_youtube_metadata(model, "Mưa", "Tập 4", lead)
        self.assertIn(lead, meta["description"])
        self.assertIn("Mưa", meta["description"])
        self.assertNotIn("hành trình", meta["description"])


class EventTimingTests(unittest.TestCase):
    def _plan(self, spans, duration, role="action", peak=1, moment="impact"):
        import scene_editor as se
        from vendor.recap_builder import _build_shot_plan
        windows = [(10*i, 10*i+d) for i, d in enumerate(spans)]
        picks = [{"row": i, "focus": "middle"} for i in range(1, len(spans)+1)]
        answer = {"id": "1.1", "shots": picks, "role": role, "moment": moment,
                  "key_row": peak, "visible": "Nhân vật né đòn."}
        entry = (1, {}, ["Nhân vật né đòn."], windows)
        rows = se.decode_edit({"edits": [answer]}, [entry], {"1.1": {"audio_dur": duration-.08}})
        rows[0].update(audio_start=0, audio_end=duration-.08)
        sb = {"beats": rows, "source_video": "fixture", "audio_duration": duration}
        se.pace_sequence(sb)
        result = _build_shot_plan(sb)
        self.assertEqual(sum(c["frames"] for c in result), round(30*duration))
        for shot in result:
            self.assertLessEqual(shot["start"], shot["focus"]+.0001)
            self.assertGreaterEqual(shot["src_end"], shot["focus"]-.0001)
            self.assertTrue(any(a-.0001 <= shot["start"] and shot["src_end"] <= b+.0001 for a,b in windows))
        for x, y in zip(result, result[1:]):
            self.assertLessEqual(x["src_end"], y["start"]+.0001)
        return result

    def test_keep_impact_instead_of_four_flash_cuts(self):
        from video_profile import VIDEO_PLAYBACK_SPEED
        shots = self._plan([3, 3, 3, 3], 2.5, peak=2)
        self.assertEqual(len(shots), 1)
        self.assertEqual(shots[0]["frames"], 75)
        self.assertEqual(shots[0]["focus"], 11.5)
        self.assertAlmostEqual(shots[0]["speed"], VIDEO_PLAYBACK_SPEED, places=3)
        self.assertGreater(shots[0]["src_end"] - shots[0]["focus"], 1.25)

    def test_emotion_over_long_cutaway_and_short_original_payoff(self):
        shots = self._plan([7, 2.5], 4, "dialogue", 2, "emotion")
        self.assertGreaterEqual(shots[-1]["frames"], 67)
        self.assertAlmostEqual(shots[-1]["focus"], 11.25)
        hit = self._plan([4, .45, 3], 3, peak=2)
        self.assertTrue(any(abs(c["focus"]-10.225) < .001 and c["frames"] >= 13 for c in hit))
        scarce = self._plan([.9, .7, .9], 3, peak=2)
        self.assertEqual(len(scarce), 3)
        self.assertTrue(all(.72 <= x["speed"] <= 1 for x in scarce))

    def test_rapid_source_cuts_are_offered_as_a_sequence_within_one_clip(self):
        from scene_editor import candidate_windows
        bounds = candidate_windows([{"start": 0, "end": 2}, {"start": 5, "end": 7}],
                                   [i/5 for i in range(1, 10)])
        self.assertTrue(any(a <= .1 and b > 1.25 for a, b in bounds))
        self.assertTrue(all(b <= 2 or a >= 5 for a, b in bounds))

    def test_hold_only_when_source_and_sentence_allow_it(self):
        from scene_editor import add_reaction_time
        def row(txt="Mai nhìn sang.", span=4):
            return dict(edit_role="reaction", text=txt, clips=[dict(start=0, end=span)], audio_dur=1.5)
        rows = [row(), row("Mai nhìn sang,"), row(span=1.6), dict(row(), edit_role="setting")]
        self.assertTrue(add_reaction_time(rows))
        self.assertEqual([r.get("hold_extra", 0) for r in rows], [.4, 0, 0, 0])
        many = [row() for _ in range(60)]
        add_reaction_time(many)
        self.assertLessEqual(sum(r.get("hold_extra", 0) for r in many), 6.0001)
        self.assertFalse(add_reaction_time([row() for _ in range(230)]))

    def test_truncated_json_never_recovers_partial_inner_object(self):
        for txt in ['{"beats":[{"text":"A"}', '{"beats":[{"text":"A"}]', '{"a":1}{"a":2}']:
            with self.assertRaises(ValueError):
                llm._extract_json(txt)
        self.assertEqual(llm._extract_json('{"text":"A\nB,]",}'), {"text": "A\nB,]"})
        self.assertIn("edits", llm._coerce_json_dict([{"id": 1, "text": "A"}]))

    def test_same_model_and_images_one_format_retry_only(self):
        router = Recovery().router()
        with patch.object(router, "_call_gemini", side_effect=['{"beats":[', '{"beats":[1,2]}']) as api:
            answer, _ = router.generate_json("kịch bản", images=[Path(__file__)], system="quy tắc")
            self.assertEqual(answer["beats"], [1,2])
            self.assertEqual(api.call_count, 2)
            for call in api.call_args_list:
                self.assertEqual(call.args[1], llm.PRODUCTION_MODEL)
                self.assertEqual(call.args[2], "quy tắc")
                self.assertIn("kịch bản", call.args[3])
                self.assertEqual(call.args[4], [Path(__file__)])
        with patch.object(router, "_call_gemini", return_value='{"beats":[') as api:
            with self.assertRaises(llm.LLMUnavailableError) as ctx:
                router.generate_json("kịch bản")
            self.assertEqual(ctx.exception.state, "format_error")
            self.assertEqual(api.call_count, 2)


class OpeningAndRemakeTests(unittest.TestCase):
    def test_remake_requires_a_private_original_and_survives_retry(self):
        original = cu.stable_upload_marker("anilist:1", [1, 2])
        row = dict(upload_marker=original, done_eps=[1, 2], privacy="private",
                   privacy_verified=True, youtube_id="demo")
        with tempfile.TemporaryDirectory() as tmp:
            path, metrics = Path(tmp)/"event.json", Path(tmp)/"ep_metrics.json"
            with patch.dict(os.environ, {"GITHUB_EVENT_NAME": "workflow_dispatch", "GITHUB_EVENT_PATH": str(path)}):
                path.write_text('{"inputs":{"mode":"remake"}}')
                def marker(h, mode="private"):
                    return agent._private_remake([h], original, [1, 2], mode, [metrics])
                recut = marker(row)
                self.assertTrue(recut and recut != original)
                self.assertEqual(marker(row), recut)
                self.assertEqual(marker(row, "preview"), "")
                for change in (dict(privacy="public"), dict(done_eps=[1]), dict(privacy_verified=False)):
                    with self.assertRaises(ValueError):
                        marker({**row, **change})
                path.write_text('{"inputs":{"mode":"manual","resume":"true"}}')
                self.assertFalse(marker(row))
                metrics.write_text(json.dumps(dict(remake_of_marker=original)))
                self.assertEqual(marker(row), recut)
                path.write_text('{"inputs":{"mode":"manual","resume":"false"}}')
                self.assertFalse(marker(row))

    def test_opening_uses_actual_first_file_and_clips_windows(self):
        import thumbnail_studio as t
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for i in (1, 6):
                (root/f"ep{i:02d}").mkdir()
                (root/f"ep{i:02d}_final.mp4").touch()
                beats = [dict(audio_start=x, audio_end=x+4, text=f"{i} - {x}") for x in (0, 43, 46)]
                (root/f"ep{i:02d}"/"storyboard_timed.json").write_text(json.dumps(dict(beats=beats)))
            _, events = t._opening_events(root, root, 6, root/"ep01_final.mp4")
            self.assertEqual(events[1]["text"], "1 - 0")
            self.assertEqual(events[2]["end"], 45)
            self.assertNotIn(3, events)
            self.assertEqual(t._opening_events(root, root, 6)[1][1]["text"], "6 - 0")
            ideas = t._opening_concepts([dict(event_id=i, hook_line1=h) for i,h in
                                         [(1,"Mất chìa khóa"),(1,"Lạc đường"),(2,"Bá đạo"),(3,"Cánh cửa")]], events, 6)
            self.assertEqual([c["event_id"] for c in ideas], [1, 2])
            self.assertEqual([c["hook_line1"] for c in ideas], ["MẤT CHÌA KHÓA", ""])

    def test_unverified_copy_is_removed_and_all_frames_are_in_the_spoken_window(self):
        import thumbnail_studio as t
        model = unittest.mock.Mock()
        model.generate_json.return_value = ({"pick": 1, "matches": False}, "fixture")
        c = dict(id=1, event=dict(start=8, end=10, text="Đèn tắt."), hook_line1="AI TẮT", hook_line2="ĐÈN?")
        with tempfile.TemporaryDirectory() as tmp, patch.object(t, "_extract_frame", return_value=True) as read, \
                patch.object(t, "_frame_visual_score", return_value=1), patch.object(t, "_build_numbered_sheet"):
            t._pick_opening_frame(model, c, Path("original.mp4"), Path(tmp))
            self.assertEqual(read.call_count, 6)
            self.assertTrue(all(8 < call.args[1] < 10 for call in read.call_args_list))
            self.assertEqual(c["hook_line1"]+c["hook_line2"], "")

    def test_title_matches_winning_frame_and_chapters_follow_real_durations(self):
        import recap_agent as a
        model = unittest.mock.Mock()
        spoken = "Mai tìm thấy chiếc xe bị bỏ lại bên cầu."
        selected = "Vì sao Mai tìm thấy chiếc xe bên cầu?"
        model.generate_json.return_value = (dict(titles=["Câu chuyện bá đạo nhất", "Bí ẩn trong căn cứ ngoài vũ trụ", selected]), "fixture")
        package = dict(opening_text=spoken, selected=2, variants=[dict(id=2, hook_text="XE CỦA AI?", spoken_line=spoken)])
        chapters = [dict(ep=i+4, duration_sec=d) for i,d in enumerate([3590.8, 12.4, 200])]
        result = a.build_youtube_metadata(model, "Mưa", "Tập 4–6", packaging=package, chapters=chapters)
        self.assertEqual(result["title"], selected)
        self.assertIn("00:00 Tập 4\n59:50 Tập 5\n1:00:03 Tập 6", result["description"])
        self.assertNotIn("Đăng ký", result["title"])
        self.assertEqual(a._chapter_lines(chapters[:2]), "")
        self.assertFalse(a._story_title(dict(title="Trọn bộ chuyện chiếc xe bên cầu"), spoken, spoken, "", "Tập 4"))
        self.assertFalse(a._story_title(dict(title="Chiếc xe bên cầu bị bỏ lại"), spoken, spoken, "CHIẾC XE BÊN CẦU", "Tập 4"))


class TransientRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.now = 1700000000.
        self.delays = []
        def sleep(delay):
            self.now += delay
            self.delays.append(delay)
        def clock():
            return self.now
        quota = llm.SharedQuotaCoordinator(jc.InMemoryCASStore(), clock=clock)
        with patch.dict(os.environ, {"GEMINI_API_KEY": "fake"}, clear=True):
            self.router = llm.FreeLLMRouter(quota_store=quota, sleep_fn=sleep, clock=clock)
        self.router._ollama_alive = lambda: False

    @staticmethod
    def busy(seconds):
        return urllib.error.HTTPError("mock", 503, "", {"Retry-After": str(seconds)}, io.BytesIO(b""))

    def test_shared_cooldown_is_not_a_live_503(self):
        r = self.router
        r.render_recovery, r.render_worker = True, "s2"
        r.overload_report = unittest.mock.Mock()
        slot = r._production_chain(True)[0]
        r.quota.record_failure(slot["name"], state="overloaded", error_code="overloaded_503",
                               cooldown_sec=60, key_fp=slot["key_fp"])
        responses = [self.busy(60) for _ in range(4)] + ['{"ok":true}']
        with patch.object(r, "_call_gemini", side_effect=responses) as api:
            result, _ = r.generate_json("giữ nguyên", images=[Path(__file__)])
        self.assertTrue(result["ok"])
        self.assertEqual(api.call_count, 5)
        self.assertEqual(r.overload_report.call_count, 5)
        self.assertTrue(all(c == api.call_args_list[0] for c in api.call_args_list))
        self.assertGreaterEqual(min(self.delays), 78)
        self.assertGreaterEqual(self.delays[-1], 218)

    def test_cloud_reserves_checkpoint_time_and_caps_real_failures(self):
        r = self.router
        r.render_recovery, r.render_worker = True, "s1"
        with patch.object(r, "_call_gemini", side_effect=[self.busy(60) for _ in range(5)]) as api:
            with self.assertRaises(llm.LLMUnavailableError) as ctx:
                r.generate_json("tập 2")
        self.assertEqual(api.call_count, 5)
        self.assertEqual(ctx.exception.state, "overloaded")
        self.assertEqual(len(self.delays), 4)
        r.render_time_left = lambda: 200
        self.assertFalse(r.wait_for_short_overload(self.now+60, {"overloaded_503":1}))
        r.render_time_left = lambda: 4000
        for _ in range(30):
            r.wait_for_short_overload(self.now+90, {"overloaded_503":1})
        self.assertLessEqual(sum(self.delays), 1800)

    def test_preflight_rechecks_wrong_answer_once_without_accepting_it(self):
        r = self.router
        r.render_recovery = True
        for second, expected in [('{"trai":"đỏ","phai":"đen"}', True), ('{"ok":true}', False)]:
            with patch.object(r, "_call_gemini", side_effect=['{"ok":true}', second]) as api, \
                 patch.object(llm.random, "sample", return_value=["đỏ", "đen"]):
                res = agent._probe_before_download(r, unittest.mock.Mock())
                self.assertEqual(api.call_count, 2)
                self.assertEqual(res["available"], expected)

    def test_self_heal_restores_draft_only_for_matching_machine_and_range(self):
        import self_heal as sh
        prefix = "akame-ckpt-v2-draft-c1-0123456789abcdef-"
        data = dict(checkpoint_kind="draft_only", draft_cache_prefix=prefix,
                    selected_start=1, selected_end=21, draft_cache_saved=True,
                    draft_cache_key=prefix+"e1-21-100")
        caches = [dict(key=prefix+"e1-21-99", size_in_bytes=123)]
        self.assertFalse(sh._has_verified_checkpoint(data, caches))
        self.assertTrue(sh._resume_inputs(data, caches))
        self.assertTrue(sh._resume_inputs(data, None))
        self.assertFalse(sh._resume_inputs(data, []))
        self.assertFalse(sh._resume_inputs(dict(data, selected_end=2), caches))
        self.assertFalse(sh._resume_inputs(dict(data, draft_cache_prefix=prefix.replace("c1-", "c2-")), caches))
        self.assertFalse(sh._resume_inputs(dict(data, checkpoint_kind="none"), caches))

    def test_cloud_worker_can_recover_two_consecutive_503s(self):
        self.router.render_recovery = True
        with patch.object(self.router, "_call_gemini", side_effect=[self.busy(60), self.busy(60), '{"ok":true}']) as api:
            data, _ = self.router.generate_json("tập 2", images=[Path(__file__)])
        self.assertTrue(data["ok"])
        self.assertEqual(api.call_count, 3)
        self.assertEqual(api.call_args_list[0], api.call_args_list[-1])
        self.assertEqual(len(self.delays), 2)
        self.assertGreaterEqual(self.delays[1], 90)

    def test_cloud_stops_at_real_deadline_without_downgrade(self):
        self.router.render_recovery = True
        with patch.object(self.router, "_call_gemini", side_effect=[self.busy(i) for i in (60, 60, 180)]) as api:
            with self.assertRaises(llm.LLMUnavailableError) as ctx:
                self.router.generate_json("tập 2")
        self.assertEqual(api.call_count, 3)
        self.assertEqual(len(self.delays), 2)
        self.assertEqual(ctx.exception.state, "overloaded")
        self.assertGreaterEqual(ctx.exception.retry_at_ts, self.now + 179)
        self.assertFalse(self.router.wait_for_short_overload(self.now+60, {"overloaded_503":1, "quota_429":1}))
        for _ in range(9):
            self.router.wait_for_short_overload(self.now+115, {"overloaded_503":1})
        self.assertLessEqual(sum(self.delays), 600)

    def test_short_draft_needs_source_based_expansion(self):
        import recap_agent as a
        beats = [dict(text="Cô ấy rời căn phòng.", clips=[dict(start=i*40, end=i*40+30)]) for i in range(28)]
        data = dict(beats=beats)
        model = unittest.mock.Mock()
        edits = [dict(id=i+1, text=" ".join(f"t{i}_{j}" for j in range(47))+".") for i in range(28)]
        model.generate_json.return_value = ({"edits":edits[::-1]}, "fixture")
        with self.assertRaises(llm.LLMUnavailableError):
            a._ensure_story_length(model, data, "thoại", [])
        self.assertIs(data["beats"], beats)
        model.generate_json.return_value = ({"edits":edits}, "fixture")
        a._ensure_story_length(model, data, "thoại", [])
        self.assertEqual(data["beats"][8]["text"], edits[8]["text"])
        self.assertEqual(data["beats"][8]["clips"], beats[8]["clips"])
        a._ensure_story_length(model, data, "thoại", [])
        self.assertEqual(model.generate_json.call_count, 2)

    def test_grid_requires_fresh_verdict_and_real_issues_are_retained(self):
        import recap_agent as a
        model = unittest.mock.Mock()
        model.status.return_value = dict(configured=True)
        grids = [Path("a"), Path("b")]
        clean = dict(passed=True, issues=[], checked=32)
        misfiled = dict(passed=False, issues=[dict(reason="OK") for _ in range(32)])
        model.generate_json.side_effect = [(misfiled, "fixture"), (clean, "fixture")]
        self.assertTrue(a.ai_vision_qa(model, grids, 1)["passed"])
        self.assertEqual(model.generate_json.call_count, 2)
        misfiled["issues"][0] = dict(ts="01:21", reason="blur")
        model.generate_json.side_effect = [(misfiled, "fixture")]
        with tempfile.TemporaryDirectory() as tmp, patch.object(agent, "build_qa_grids", return_value=[Path(__file__)]*2):
            with self.assertRaisesRegex(agent.VisionRejected, "01:21 blur"):
                agent._checked_vision(model, Path(__file__), Path(tmp), Path(tmp), 1)
        self.assertEqual(model.generate_json.call_count, 3)

    def test_short_outage_reuses_same_inputs_and_model(self):
        with patch.object(self.router, "_call_gemini", side_effect=[self.busy(60), '{"ok":true}']) as api:
            data, _ = self.router.generate_json("tập 1", images=[Path(__file__)])
        self.assertTrue(data["ok"])
        self.assertEqual(api.call_count, 2)
        self.assertEqual(*api.call_args_list)
        self.assertTrue(len(self.delays) == 1 and self.delays[0] >= 60)

    def test_repeated_outage_preserves_new_deadline_and_never_loops(self):
        with patch.object(self.router, "_call_gemini", side_effect=[self.busy(60), self.busy(85)]) as api:
            with self.assertRaises(llm.LLMUnavailableError) as ctx:
                self.router.generate_json("tập 1")
        self.assertEqual(api.call_count, 2)
        self.assertEqual(len(self.delays), 1)
        self.assertEqual(ctx.exception.state, "overloaded")
        self.assertGreaterEqual(ctx.exception.retry_at_ts, self.now + 84.9)

    def test_only_render_probe_waits_and_never_waits_on_quota_or_long_delays(self):
        reporter = unittest.mock.Mock()
        with patch.object(self.router, "_call_gemini", side_effect=[self.busy(60), '{"trai":"đỏ","phai":"đen"}']), \
             patch.object(llm.random, "sample", return_value=["đỏ", "đen"]):
            self.assertTrue(agent._probe_before_download(self.router, reporter)["available"])
        reporter.update.assert_called_once()
        self.assertEqual(len(self.delays), 1)
        for secs, code in [(60, "quota_rpm_429"), (60, "auth_401"), (95, "overloaded_503")]:
            self.assertFalse(self.router.wait_for_short_overload(self.now+secs, {code: 1}))
        for _ in range(3):
            self.assertTrue(self.router.wait_for_short_overload(self.now+60, {"overloaded_503":1}))
        self.router.reset_episode_metrics()
        self.assertFalse(self.router.wait_for_short_overload(self.now+60, {"overloaded_503":1}))
        self.assertEqual(len(self.delays), 4)

    def test_checkpoint_does_not_mix_old_and_new_edits(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for ep, old in [(1, "ref"), (2, ""), (3, "other")]:
                d = root / "work" / f"ep{ep:02d}"
                d.mkdir(parents=True)
                (d/"ep_metrics.json").write_text(json.dumps(dict(ep=ep, remake_of_marker=old)))
            self.assertEqual(agent._edition_episodes(root, [1, 2, 3, 4], "ref"), {1})


class TestDec25FullStabilityAndDualKeyUpgrade(unittest.TestCase):
    def test_dual_server_key_isolation_and_per_server_probe(self):
        env_both = {
            "GEMINI_API_KEY": "AQ.Ab8RN6PrimaryServer1Key_00000000000000000001",
            "GEMINI_API_KEY_S2": "AQ.Ab8RN6DedicatedServer2Key_000000000000000002",
            "GEMINI_BACKUP_KEY_1": "",
            "GEMINI_BACKUP_KEY_2": "",
            "GEMINI_BACKUP_KEY_3": "",
            "GEMINI_API_KEYS": "",
            "GOOGLE_API_KEY": "",
            "GROQ_API_KEY": "",
            "OPENROUTER_API_KEY": "",
            "CEREBRAS_API_KEY": "",
        }
        with patch.dict(os.environ, env_both, clear=False):
            r1 = llm.FreeLLMRouter(quota_store=llm.SharedQuotaCoordinator(store=None), server_id="s1")
            r2 = llm.FreeLLMRouter(quota_store=llm.SharedQuotaCoordinator(store=None), server_id="s2")
            rh = llm.FreeLLMRouter(quota_store=llm.SharedQuotaCoordinator(store=None), server_id="")
            self.assertEqual([t for t, _ in r1.gemini_key_slots], ["k1"])
            self.assertEqual([t for t, _ in r2.gemini_key_slots], ["s2", "k1"])
            self.assertEqual([t for t, _ in rh.gemini_key_slots], ["k1", "s2"])

            # Simulate Máy 1 (#k1) returning HTTP 503 while Máy 2 (#s2) passes vision JSON cleanly!
            def fake_call(key, model, system, prompt, imgs, wj, timeout=120):
                if key == env_both["GEMINI_API_KEY"]:
                    raise urllib.error.HTTPError("https://api", 503, "Unavailable", {"Retry-After": "60"}, io.BytesIO(b'{"error":{"status":"UNAVAILABLE"}}'))
                return '{"trái":"đỏ","phải":"đen"}'

            with patch.object(rh, "_call_gemini", side_effect=fake_call), \
                 patch.object(llm.random, "sample", return_value=["đỏ", "đen"]):
                res = rh.probe_health(live_probe=True, need_vision=True, probe_all_slots=True)
            self.assertTrue(res["available"])
            self.assertFalse(res["server_readiness"]["s1"]["available"])
            self.assertEqual(res["server_readiness"]["s1"]["state"], "overloaded")
            self.assertTrue(res["server_readiness"]["s2"]["available"])
            self.assertTrue(res["server_readiness"]["s2"]["dedicated"])
            self.assertEqual(res["server_readiness"]["s2"]["slot"], "gemini#s2")

            # Verify stale slot pruning cleans removed #k2 while preserving active #k1 & #s2
            qc = llm.SharedQuotaCoordinator(store=None)
            qc._cache["providers"] = {
                "gemini:gemini-3.5-flash-lite#k1": {"state": "available"},
                "gemini:gemini-3.5-flash-lite#k2": {"state": "auth_error"},
                "gemini:gemini-3.5-flash-lite#s2": {"state": "available"},
            }
            removed = qc.prune_stale_slots({"gemini#k1", "gemini#s2"})
            self.assertEqual(removed, ["gemini:gemini-3.5-flash-lite#k2"])
            self.assertNotIn("gemini:gemini-3.5-flash-lite#k2", qc._cache["providers"])

    def test_probe_response_accented_keys_and_color_normalization(self):
        with patch.object(llm.random, "sample", return_value=["đỏ", "đen"]):
            ok = llm._probe_response(
                {"name": "gemini:test#k1", "fn": lambda s, p, i, j, t=15: '{"trái":"màu đỏ.","phải":"den"}'},
                vision=True,
            )
            ok_list = llm._probe_response(
                {"name": "gemini:test#s2", "fn": lambda s, p, i, j, t=15: '[{"trai":"đỏ","phai":"đen"}]'},
                vision=True,
            )
            bad = llm._probe_response(
                {"name": "gemini:test#k1", "fn": lambda s, p, i, j, t=15: '{"trai":"vàng","phai":"trắng"}'},
                vision=True,
            )
        self.assertTrue(ok)
        self.assertTrue(ok_list)
        self.assertFalse(bad)

    def test_ensure_story_length_splits_15_beats_and_runs_batched_chunks_on_short_reply(self):
        import recap_agent as ra
        # Case 1: 15-beat 540-word draft (Chojo Ep 3 / Chitose Ep 9 repro) -> auto-splits wide clips to 22 beats
        beats15 = [dict(text=" ".join(f"w{i}_{j}" for j in range(36)) + ".", clips=[dict(start=i*70+10, end=i*70+60)]) for i in range(15)]
        data15 = dict(beats=beats15)
        model1 = unittest.mock.Mock()
        model1.generate_json.return_value = (
            {"edits": [dict(id=str(i+1), text=" ".join(f"m{i}_{j}" for j in range(58)) + ".") for i in range(22)]},
            "fixture",
        )
        ra._ensure_story_length(model1, data15, "thoại", [])
        self.assertEqual(len(data15["beats"]), 22)
        self.assertGreaterEqual(sum(len(b["text"].split()) for b in data15["beats"]), 1200)
        self.assertNotIn("trung bình 88", model1.generate_json.call_args.args[0])

        # Case 2: Exact Chojo #51728727824 repro: 22 beats at 679 words where Call 1 echoes 679 words unchanged ->
        # batched 6-beat chunks cleanly expand 679 -> 1,100+ words!
        beats22 = [dict(text=" ".join(f"c{i}_{j}" for j in range(31)) + ".", clips=[dict(start=i*50+10, end=i*50+45)]) for i in range(22)]
        data22 = dict(beats=beats22)
        echo_edits = [dict(id=i+1, text=beats22[i]["text"]) for i in range(22)]
        chunk1 = [dict(id=i+1, text=" ".join(f"e1_{i}_{j}" for j in range(70)) + ".") for i in range(0, 6)]
        chunk2 = [dict(id=i+1, text=" ".join(f"e2_{i}_{j}" for j in range(70)) + ".") for i in range(6, 12)]
        model2 = unittest.mock.Mock()
        model2.generate_json.side_effect = [({"edits": echo_edits}, "fixture"), ({"edits": chunk1}, "fixture"), ({"edits": chunk2}, "fixture")]
        ra._ensure_story_length(model2, data22, "[10.0s] Thoại gốc\n[500.0s] Thoại tiếp", [])
        self.assertGreaterEqual(sum(len(b["text"].split()) for b in data22["beats"]), 1100)
        self.assertEqual(model2.generate_json.call_count, 3)

    def test_build_accurate_sheet_skips_unreadable_eof_frame_without_filenotfound(self):
        import recap_agent as ra
        import video_profile as vp
        from PIL import Image
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            vid = td / "ep10.mkv"
            vid.write_bytes(b"fake")
            def fake_run(cmd, check=False, **kwargs):
                out_p = Path(cmd[-1])
                # Simulate Chitose #51679449168: tail frame at 1432s exits 0 without writing jpg!
                if "1432" in " ".join(str(x) for x in cmd) or "s_01432" in out_p.name:
                    return unittest.mock.Mock(returncode=0, stderr="", stdout="")
                Image.new("RGB", (320, 180), (40, 80, 120)).save(out_p, "JPEG")
                return unittest.mock.Mock(returncode=0, stderr="", stdout="")
            fake_bounds = {"ok": True, "format_duration": 1434.0, "video_duration": 1434.0, "safe_end_sec": 1434.0, "last_video_pts": 1433.9, "audio_video_gap_sec": 0.0}
            with patch.object(ra, "probe_duration", return_value=1434.0), \
                 patch.object(ra, "probe_media_bounds", return_value=fake_bounds), \
                 patch.object(vp.subprocess, "run", side_effect=fake_run):
                sheets = ra.build_accurate_sheet(vid, td / "sheets", step_sec=200)
            self.assertTrue(len(sheets) >= 1 and all(p.is_file() for p in sheets))

    def test_anime_finder_rejects_wrong_season_s02e10_for_season1(self):
        import anime_finder as af
        self.assertEqual(af._extract_expected_season("Chitose Is in the Ramune Bottle"), 1)
        self.assertEqual(af._extract_expected_season("Black Clover Season 2"), 2)
        self.assertFalse(af._matches_exact_episode(
            "[Onalrie] Chitose-kun wa Ramune Bin no Naka - S02E10 [1080p WEBRip AV1].mkv", 10, expected_season=1
        ))
        self.assertTrue(af._matches_exact_episode(
            "[SubsPlease] Chitose-kun wa Ramune Bin no Naka - 10 (1080p) [ABCDEF12].mkv", 10, expected_season=1
        ))
        self.assertTrue(af._matches_exact_episode(
            "[SubsPlease] Black Clover - S02E10 (1080p).mkv", 10, expected_season=2
        ))

    def test_plan_schedule_resume_protects_paused_remake_and_resumes_normal_paused(self):
        import self_heal
        now = 1800000000.0
        chojo_remake = {
            "status": "waiting_llm",
            "anime": "Super Psychic Policeman Chojo",
            "selected_start": 1,
            "selected_end": 12,
            "completed_eps": 2,
            "done_eps": [1, 2],
            "publish_mode": "private",
            "remake_of_marker": "orig_marker_123",
            "retry_at_ts": now - 60,
        }
        p_rem = self_heal.plan_schedule_resume(chojo_remake, server_id="s2", now_ts=now)
        self.assertIsNotNone(p_rem)
        self.assertFalse(p_rem["should_run"])
        self.assertIn("remake", p_rem["reason"].lower())

        normal_paused = {
            "status": "waiting_llm",
            "anime": "Chitose Is in the Ramune Bottle",
            "selected_start": 9,
            "selected_end": 13,
            "completed_eps": 1,
            "done_eps": [9],
            "publish_mode": "private",
            "retry_at_ts": now - 60,
        }
        p_norm = self_heal.plan_schedule_resume(normal_paused, server_id="s2", now_ts=now)
        self.assertIsNotNone(p_norm)
        self.assertTrue(p_norm["should_run"])
        self.assertTrue(p_norm["resume"])
        self.assertEqual(p_norm["anime"], "Chitose Is in the Ramune Bottle")

    def test_self_heal_frame_extract_classification_and_aq_redaction(self):
        import self_heal
        d = self_heal.classify_error("[Errno 2] No such file or directory: '/tmp/akame_cloud2_work/work/ep10/sheets/_frames/s_01432.jpg'")
        self.assertEqual(d["code"], "frame_extract")
        self.assertTrue(d["retryable"])
        scrubbed = self_heal.redact_public("Key leaked: AQ.Ab8RN6FakeDummyTestKey_0000000000000000000000000")
        self.assertNotIn("FakeDummy", scrubbed)
        self.assertIn("[REDACTED]", scrubbed)

    def test_qa_inspector_dark_scifi_scene_passes_and_pure_black_fails_with_reasons(self):
        import qa_inspector
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            dark_mp4 = td / "dark_space.mp4"
            # Dark sci-fi space scene (#10141e, luma ~21/255) — previously false-positived by blackdetect pix_th=0.08!
            subprocess.run([
                "ffmpeg", "-y", "-v", "error",
                "-f", "lavfi", "-i", "color=c=0x10141e:s=1920x1080:r=30:d=3",
                "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=3",
                "-af", "volume=-14dB", "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2", str(dark_mp4),
            ], check=True)
            res_dark = qa_inspector.audit_visual_frames(dark_mp4)
            self.assertTrue(res_dark["passed"], res_dark)

            # Solid pure-black 2.0s screen MUST still fail visual QA and report explicit failure reason!
            blk_mp4 = td / "pure_black.mp4"
            subprocess.run([
                "ffmpeg", "-y", "-v", "error",
                "-f", "lavfi", "-i", "color=c=black:s=1920x1080:r=30:d=3",
                "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=3",
                "-af", "volume=-14dB", "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2", str(blk_mp4),
            ], check=True)
            res_blk = qa_inspector.run_full_qa(blk_mp4, run_asr=False)
            self.assertFalse(res_blk["passed"])
            self.assertEqual(res_blk["visual_state"], "failed")
            reasons = qa_inspector.collect_qa_failure_reasons(res_blk)
            self.assertTrue(any("Khung hình đen" in r for r in reasons), reasons)

    def test_repair_black_frame_beats_excises_source_fade_and_keeps_valid_shot_plan(self):
        import recap_agent as ra
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            src = td / "src.mp4"
            # 2s bright + 2s pure black fade + 3s bright -> total 7s source
            subprocess.run([
                "ffmpeg", "-y", "-v", "error",
                "-f", "lavfi", "-i", "testsrc2=size=320x180:rate=30:duration=2",
                "-f", "lavfi", "-i", "color=c=black:s=320x180:r=30:d=2",
                "-f", "lavfi", "-i", "testsrc2=size=320x180:rate=30:duration=3",
                "-filter_complex", "[0:v][1:v][2:v]concat=n=3:v=1:a=0[v]",
                "-map", "[v]", "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", str(src),
            ], check=True)
            timed_sb = {
                "source_video": str(src),
                "audio_duration": 4.0,
                "scene_edit_version": 8,
                "beats": [{
                    "phrase_id": "1.1",
                    "text": "Nhân vật bước qua hành lang sáng.",
                    "audio_start": 0.0,
                    "audio_end": 4.0,
                    "audio_dur": 3.9,
                    "edit_role": "action",
                    "clips": [{"start": 0.0, "end": 7.0, "focus": 3.0, "key_shot": True}],
                }],
            }
            qa_full = {
                "visual_state": "failed",
                "visual": {"issues": [{"type": "black_frame", "severity": "error", "timestamp": 1.1, "end": 2.8, "duration": 1.7}]},
            }
            out_sb = td / "storyboard_timed.json"
            repaired = ra.repair_black_frame_beats(timed_sb, qa_full, src, out_sb)
            self.assertEqual(repaired, ["1.1"])
            clips_after = timed_sb["beats"][0]["clips"]
            # The 2.0s..4.0s black segment must be excised!
            for c in clips_after:
                self.assertFalse(c["start"] < 3.8 and c["end"] > 2.2, clips_after)
            self.assertTrue(out_sb.is_file())

    def test_self_heal_classifies_visual_qa_failure_not_unknown(self):
        import self_heal
        import recap_agent as ra
        c1 = self_heal.classify_error("Tập 1 chưa đạt kiểm tra chất lượng (Hình: Khung hình đen 1.80s tại 42.0s–43.8s).")
        self.assertEqual(c1["code"], "visual_qa")
        h1 = ra.humanize_error_vi("Tập 1 chưa đạt kiểm tra chất lượng (Hình: Khung hình đen 1.80s tại 42.0s–43.8s).", "Tự kiểm tra lại video")
        self.assertIn("khung hình đen", h1.lower())

    def test_scene_rewrite_verify_sizes_from_ev_wins_and_allows_two_passes(self):
        from unittest import mock
        import scene_editor as se
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            src = td / "ep.mp4"
            src.write_bytes(b"fake")
            sb = {
                "episode": 4,
                "source_duration": 120.0,
                "blackouts": [],
                "beats": [
                    {"id": 1, "text": "Cảnh mở đầu rất rõ ràng.", "clips": [{"start": 10.0, "end": 70.0}]},
                ],
            }
            timed = {"1.1": {"phrase_id": "1.1", "audio_dur": 5.0, "audio_file": "a.wav"}}
            seen_targets = []

            def fake_resynth(n_beat, beat, ev_wins, target_sec, max_words, subs, evidence_img=None):
                seen_targets.append((len(ev_wins), round(target_sec, 2), max_words))
                phr = "Nhân vật bước ra khỏi phòng."
                return [phr], [{"phrase_id": f"{n_beat}.1", "text": phr, "audio_dur": 2.0, "audio_file": "b.wav"}]

            # Simulate 1st _choose_batch producing context -> verify rejects -> pass 1 rewrite produces context -> verify rejects -> pass 2 rewrite passes directly!
            batch_calls = {"n": 0}
            def fake_choose(router, entries, source, folder, pool, subs, timed_d, prompt, **kw):
                batch_calls["n"] += 1
                n, beat, phrases, wins = entries[0]
                if batch_calls["n"] < 3:
                    return [{**beat, "text": phrases[0], "phrase_id": f"{n}.1", "clips": [{"start": 10.0, "end": 16.0, "focus": 13.0}], "match_method": "context"}], "mock"
                return [{**beat, "text": phrases[0], "phrase_id": f"{n}.1", "clips": [{"start": 10.0, "end": 14.0, "focus": 12.0}], "match_method": "direct"}], "mock"

            def fake_verify(chosen, router, source, folder, pool, subs):
                if not any(b.get("match_method") in ("context", "tightened_evidence") for b in chosen):
                    return chosen
                err = se.LLMUnavailableError("reject", state="unverified", retry_after_sec=300)
                err.failed_phrase_id = "1.1"
                raise err

            with mock.patch.object(se, "camera_cuts", return_value=[10 + i * 3.0 for i in range(20)]), \
                 mock.patch.object(se, "evidence_sheet", return_value=td / "s.jpg"), \
                 mock.patch.object(se, "_choose_batch", side_effect=fake_choose), \
                 mock.patch.object(se, "_verify_rescue_shots", side_effect=fake_verify):
                out = se.match_storyboard(mock.MagicMock(), sb, src, td, [], timed, resynth_beat=fake_resynth)
            self.assertEqual(len(seen_targets), 2)
            # Pass 1 capped <= 10.5s, Pass 2 tightened <= 5.5s (never inflated by 60s avail_sec!)
            self.assertLessEqual(seen_targets[0][1], 10.5)
            self.assertLessEqual(seen_targets[1][1], 5.5)
            self.assertLess(seen_targets[1][2], seen_targets[0][2])
            self.assertEqual(len(out["beats"]), 1)

    def test_repair_vision_rejected_beats_excises_black_frame_and_blocks_safety_bypass(self):
        import recap_agent as ra
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            src = td / "chojo_ep4.mp4"
            # 3s bright + 1.5s pure black + 4.5s bright = 9s source
            subprocess.run([
                "ffmpeg", "-y", "-v", "error",
                "-f", "lavfi", "-i", "testsrc2=size=320x180:rate=30:duration=3",
                "-f", "lavfi", "-i", "color=c=black:s=320x180:r=30:d=1.5",
                "-f", "lavfi", "-i", "testsrc2=size=320x180:rate=30:duration=4.5",
                "-filter_complex", "[0:v][1:v][2:v]concat=n=3:v=1:a=0[v]",
                "-map", "[v]", "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", str(src),
            ], check=True)
            # Beat 1 uses [2.5 .. 5.5] (contains 3.0..4.5 black fade!), orig_sb had [0.5 .. 8.5]
            timed_sb = {
                "source_video": str(src),
                "source_duration": 9.0,
                "audio_duration": 3.0,
                "scene_edit_version": 8,
                "blackouts": [],
                "beats": [{
                    "phrase_id": "1.1",
                    "text": "Cảnh hành động rõ nét sau khi cắt khung đen.",
                    "audio_start": 0.0,
                    "audio_end": 3.0,
                    "audio_dur": 2.9,
                    "edit_role": "action",
                    "clips": [{"start": 2.5, "end": 5.5, "focus": 4.0, "key_shot": True}],
                }],
            }
            orig_sb = {"beats": [{"id": 1, "clips": [{"start": 0.5, "end": 8.5}]}]}
            out_sb = td / "storyboard_timed.json"

            # 1) Safety rejection MUST NEVER be auto-repaired!
            nsfw_rep = ra.repair_vision_rejected_beats(
                timed_sb, [{"ts": "00:01", "reason": "Có hình khỏa thân không phù hợp"}], src, out_sb, orig_sb=orig_sb,
            )
            self.assertEqual(nsfw_rep, [])

            # 2) Black-frame Vision rejection at 00:01 (maps to ~3.5s inside black fade) -> repairs cleanly into bright non-black footage!
            repaired = ra.repair_vision_rejected_beats(
                timed_sb, [{"ts": "00:01", "reason": "Màn hình tối đen kịt, thiếu hình ảnh nội dung anime."}],
                src, out_sb, orig_sb=orig_sb,
            )
            self.assertEqual(repaired, ["1.1"])
            self.assertTrue(out_sb.is_file())
            for c in timed_sb["beats"][0]["clips"]:
                self.assertFalse(c["start"] < 4.4 and c["end"] > 3.1, timed_sb["beats"][0]["clips"])

    def test_ai_vision_qa_reinspects_watermark_only_fp_never_overrides_real_defect(self):
        from unittest import mock
        import recap_agent as ra
        grids = [Path(__file__), Path(__file__)]
        router = mock.MagicMock()
        router.status.return_value = {"configured": True}
        # 1) Pure watermark-only complaints -> triggers 1 independent re-inspection and passes if re-inspection returns checked=32 passed=True
        wm_fp = {"passed": False, "issues": [{"ts": "00:02", "reason": "Có logo/watermark 'akame review' nhỏ ở góc"}]}
        clean = {"passed": True, "checked": 32, "issues": []}
        router.generate_json.side_effect = [(wm_fp, "mock"), (clean, "mock")]
        r1 = ra.ai_vision_qa(router, grids, 4)
        self.assertTrue(r1["passed"])
        self.assertEqual(router.generate_json.call_count, 2)

        # 2) Real defect mixed with watermark -> NEVER re-inspects away a real black frame!
        router.generate_json.reset_mock()
        real_bad = {"passed": False, "issues": [{"ts": "03:12", "reason": "Màn hình tối đen kịt và watermark akame review"}]}
        router.generate_json.side_effect = [(real_bad, "mock")]
        r2 = ra.ai_vision_qa(router, grids, 4)
        self.assertFalse(r2["passed"])
        self.assertEqual(router.generate_json.call_count, 1)

    def test_prune_superseded_caches_and_progress_aware_retry_cap(self):
        import self_heal
        import recap_agent as ra
        now = 1800000000.0
        # 1) Prune keeps newest AND largest per series prefix, deletes older superseded copies + tiny CI cache, never touches setup-python!
        deleted = []
        class FakeGH:
            def delete_cache(self, cid):
                deleted.append(cid)
                return True
        caches = [
            {"id": 1, "key": "setup-python-Linux-x64-pip-abc", "size_in_bytes": 320_000_000, "created_at": "2026-12-15T00:00:00Z"},
            {"id": 2, "key": "akame-ckpt-v2-c2-d16793a460b45d75-e1-12-100", "size_in_bytes": 150_000_000, "created_at": "2026-12-23T06:00:00Z"},
            {"id": 3, "key": "akame-ckpt-v2-c2-d16793a460b45d75-e1-12-200", "size_in_bytes": 355_000_000, "created_at": "2026-12-25T06:00:00Z"},
            {"id": 4, "key": "akame-ckpt-v2-c2-d16793a460b45d75-e1-12-300", "size_in_bytes": 442_000_000, "created_at": "2026-12-25T08:00:00Z"},
            {"id": 5, "key": "akame-ckpt-v2-c1-deadbeef12345678-e1-2-999_1", "size_in_bytes": 500_000, "created_at": "2026-12-24T00:00:00Z"},
        ]
        res = self_heal.prune_superseded_caches(FakeGH(), caches, now_ts=now)
        self.assertEqual(set(deleted), {2, 3, 5})
        self.assertNotIn(1, deleted)  # pip cache untouched
        self.assertNotIn(4, deleted)  # newest/largest Chojo kept
        self.assertEqual(res["deleted_count"], 3)

        # 2) Progress-aware retry cap: progressing 21-ep anime allowed past 6 resumes, stalled 0-progress blocked at 4!
        prog_ledger = [
            {"server": "s1", "anime": "GNOSIA", "ts": now - (7 - i) * 1800, "completed_eps": i * 2}
            for i in range(1, 7)
        ]
        ok_prog, used_prog = self_heal.can_auto_retry(
            prog_ledger, "s1", "GNOSIA", now_ts=now, is_paused_resume=True, current_completed_eps=14,
        )
        self.assertTrue(ok_prog)
        self.assertEqual(used_prog, 6)

        stalled_ledger = [
            {"server": "s1", "anime": "GNOSIA", "ts": now - (5 - i) * 1800, "completed_eps": 4}
            for i in range(4)
        ]
        ok_stall, _ = self_heal.can_auto_retry(
            stalled_ledger, "s1", "GNOSIA", now_ts=now, is_paused_resume=True, current_completed_eps=4,
        )
        self.assertFalse(ok_stall)

        # 3) _normalize_storyboard auto-punctuates missing trailing period
        norm = ra._normalize_storyboard({"beats": [{"text": "Nhân vật rút kiếm xông thẳng về phía trước", "clips": [{"start": 5, "end": 15}]}]})
        self.assertTrue(norm["beats"][0]["text"].endswith("."))

    def test_repair_black_frame_beats_full_black_clip_swaps_margin_and_neighbor_excess(self):
        import recap_agent as ra
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            src = td / "gnosia_ep6_fullblack.mp4"
            # 7s bright + 3s pure black [7..10] + 7s bright [10..17] = 17s source
            subprocess.run([
                "ffmpeg", "-y", "-v", "error",
                "-f", "lavfi", "-i", "testsrc2=size=320x180:rate=30:duration=7",
                "-f", "lavfi", "-i", "color=c=black:s=320x180:r=30:d=3",
                "-f", "lavfi", "-i", "testsrc2=size=320x180:rate=30:duration=7",
                "-filter_complex", "[0:v][1:v][2:v]concat=n=3:v=1:a=0[v]",
                "-map", "[v]", "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", str(src),
            ], check=True)

            # Case 1 (Attempt B): Beat 2 uses ONLY pure black [7.2..9.9], unused bright margins exist at [4.0..7.0] and [10.1..13.5]
            sb_b = {
                "source_video": str(src),
                "source_duration": 17.0,
                "audio_duration": 8.0,
                "scene_edit_version": 8,
                "blackouts": [],
                "beats": [
                    {"phrase_id": "1.1", "text": "Cảnh trước rõ nét.", "audio_start": 0.0, "audio_end": 2.6, "audio_dur": 2.5, "edit_role": "action", "clips": [{"start": 0.5, "end": 3.5, "focus": 2.0, "key_shot": True}]},
                    {"phrase_id": "2.1", "text": "Cảnh này bị chọn trúng đoạn đen kịt.", "audio_start": 2.6, "audio_end": 5.3, "audio_dur": 2.6, "edit_role": "action", "clips": [{"start": 7.2, "end": 9.9, "focus": 8.5, "key_shot": True}]},
                    {"phrase_id": "3.1", "text": "Cảnh sau rõ nét.", "audio_start": 5.3, "audio_end": 8.0, "audio_dur": 2.6, "edit_role": "action", "clips": [{"start": 13.8, "end": 16.8, "focus": 15.0, "key_shot": True}]},
                ],
            }
            qa_b = {"visual_state": "failed", "visual": {"issues": [{"type": "black_frame", "severity": "error", "timestamp": 2.62, "end": 5.29, "duration": 2.67}]}}
            out_b = td / "sb_b.json"
            rep_b = ra.repair_black_frame_beats(sb_b, qa_b, src, out_b, orig_sb={"beats": [{"id": 1, "clips": [{"start": 0.5, "end": 6.8}]}, {"id": 2, "clips": [{"start": 4.0, "end": 13.5}]}]})
            self.assertEqual(rep_b, ["2.1"])
            for c in sb_b["beats"][1]["clips"]:
                self.assertFalse(c["start"] < 9.95 and c["end"] > 7.05, sb_b["beats"][1]["clips"])
            self.assertLess(sb_b["beats"][0]["clips"][-1]["end"], sb_b["beats"][1]["clips"][0]["start"])
            self.assertLess(sb_b["beats"][1]["clips"][-1]["end"], sb_b["beats"][2]["clips"][0]["start"])

            # Case 2 (Attempt C): Tightly sandwiched full-black beat — neighbors butt right against [7.0..10.0],
            # so Beat 2 must chronologically borrow excess bright frames from neighbors with zero overlap!
            sb_c = {
                "source_video": str(src),
                "source_duration": 17.0,
                "audio_duration": 8.0,
                "scene_edit_version": 8,
                "blackouts": [],
                "beats": [
                    {"phrase_id": "1.1", "text": "Cảnh trước rất dài.", "audio_start": 0.0, "audio_end": 2.6, "audio_dur": 2.5, "edit_role": "action", "clips": [{"start": 0.2, "end": 6.9, "focus": 3.0, "key_shot": True}]},
                    {"phrase_id": "2.1", "text": "Cảnh kẹt giữa toàn khung đen.", "audio_start": 2.6, "audio_end": 5.3, "audio_dur": 2.6, "edit_role": "action", "clips": [{"start": 7.1, "end": 9.9, "focus": 8.5, "key_shot": True}]},
                    {"phrase_id": "3.1", "text": "Cảnh sau cũng rất dài.", "audio_start": 5.3, "audio_end": 8.0, "audio_dur": 2.6, "edit_role": "action", "clips": [{"start": 10.1, "end": 16.8, "focus": 13.5, "key_shot": True}]},
                ],
            }
            out_c = td / "sb_c.json"
            rep_c = ra.repair_black_frame_beats(sb_c, qa_b, src, out_c)
            self.assertEqual(rep_c, ["2.1"])
            for c in sb_c["beats"][1]["clips"]:
                self.assertFalse(c["start"] < 9.95 and c["end"] > 7.05, sb_c["beats"][1]["clips"])
            self.assertLess(sb_c["beats"][0]["clips"][-1]["end"], sb_c["beats"][1]["clips"][0]["start"])
            self.assertLess(sb_c["beats"][1]["clips"][-1]["end"], sb_c["beats"][2]["clips"][0]["start"])
            self.assertGreater(len(ra._build_shot_plan(sb_c)), 0)

            # Case 3: audit_narration_quality evaluates opening/ending word count across full split phrase group (1.1+1.2, 24.1+24.2)
            split_sb = {
                "beats": [
                    {"phrase_id": "1.1", "is_intro": True, "text": "Con tàu mắc kẹt ngoài không gian."},
                    {"phrase_id": "1.2", "is_intro": True, "text": "Một kẻ giả mạo đang ẩn nấp giữa toàn bộ phi hành đoàn."},
                    {"phrase_id": "24.1", "text": "Cửa khoang đột ngột khóa chặt lại khiến cả nhóm không kịp trở tay."},
                    {"phrase_id": "24.2", "text": "Gnosia vẫn còn ở đây."},
                ]
            }
            nar_res = ra.audit_narration_quality(split_sb, is_opening_ep=True)
            self.assertTrue(nar_res["passed"], nar_res)
            short_end = {"beats": [{"phrase_id": "1.1", "text": "Hết tập."}]}
            self.assertFalse(ra.audit_narration_quality(short_end, is_opening_ep=False)["passed"])

    def test_nyaa_429_retry_and_sequential_episode_download_rescue(self):
        import io
        import urllib.error
        from unittest import mock
        import anime_finder as af
        import self_heal

        # 1) _nyaa_fetch retries HTTP 429 and returns bytes on subsequent 200
        calls = {"n": 0}
        class _FakeResp:
            def __enter__(self): return self
            def __exit__(self, *a): return False
            def read(self): return b"<rss/>"

        def _fake_urlopen(req, timeout=15):
            calls["n"] += 1
            if calls["n"] == 1:
                raise urllib.error.HTTPError(req.full_url, 429, "Too Many Requests", {"Retry-After": "0.01"}, io.BytesIO(b""))
            return _FakeResp()

        with mock.patch.object(af.urllib.request, "urlopen", side_effect=_fake_urlopen), \
             mock.patch.object(af.time, "sleep", return_value=None), \
             mock.patch.object(af, "_NYAA_MIN_INTERVAL_SEC", 0.0):
            data = af._nyaa_fetch("https://nyaa.si/?page=rss&q=Chojo+07")
        self.assertEqual(data, b"<rss/>")
        self.assertEqual(calls["n"], 2)

        # 2) auto_download_episodes automatically rescues parallel-dropped episodes (e.g. ep 7 & 9) in sequential retry pass!
        seen: dict[int, int] = {}
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            def _fake_single(name, ep, out_dir, alt_names=None):
                seen[ep] = seen.get(ep, 0) + 1
                if ep in (7, 9) and seen[ep] == 1:
                    raise RuntimeError("HTTP 429 burst")
                p = out_dir / f"ep{ep:02d}.mkv"
                p.write_bytes(b"ok")
                return p
            missing = []
            with mock.patch.object(af, "_download_single_episode", side_effect=_fake_single), \
                 mock.patch.object(af.time, "sleep", return_value=None):
                got = af.auto_download_episodes("Chojo", [7, 8, 9], td, max_workers=3, missing_out=missing)
            self.assertEqual([p.name for p in got], ["ep07.mkv", "ep08.mkv", "ep09.mkv"])
            self.assertEqual(missing, [])

        # 3) Step 7 missing-episode gap guard error classifies as retryable download_stall!
        c = self_heal.classify_error(
            "Tải nguồn bị ngắt cho tập 7, 9 trong khoảng 1–12 — đã lưu an toàn 10 tập hoàn chỉnh vào mốc lưu để tự tải bù."
        )
        self.assertEqual(c["code"], "download_stall")
        self.assertTrue(c["retryable"])

        # 4) _rewrite_voice accepts string numeric id "2", auto-punctuates missing period, and accepts concise factual rewrites
        import recap_agent as ra
        sb_v = {"beats": [
            {"text": "Cảnh sát mở cửa văn phòng kiểm tra hồ sơ vụ án.", "clips": [{"start": 10, "end": 20}]},
            {"text": "Bộ phim khéo léo khắc họa hành trình trưởng thành đầy ý nghĩa và lồng ghép nhiều bài học sâu sắc về tình đồng đội cho toàn bộ nhân vật chính.", "clips": [{"start": 30, "end": 45}]},
        ]}
        m_v = mock.MagicMock()
        m_v.generate_json.return_value = ({"edits": [
            {"id": "2", "text": "Chojo ném tập hồ sơ xuống bàn rồi kéo Ippongi chạy ra phố truy tìm kẻ gian"}
        ]}, "mock")
        ra._rewrite_voice(m_v, sb_v, [{"start": 32, "text": "Chạy nhanh lên!"}], ["sheet"])
        self.assertEqual(ra._voice_flags(sb_v), {})
        self.assertTrue(sb_v["beats"][1]["text"].endswith("."))

    def test_banned_re_false_positives_forbidden_exact_and_lease_expired(self):
        from unittest import mock
        import recap_agent as ra
        import self_heal

        # 1) Everyday Vietnamese "luyện tập một mình" / "diễn tập một lần" must NOT trigger BANNED_RE,
        # while actual episode references like "Tập 10" or "khán giả" MUST still trigger!
        self.assertEqual(ra._voice_problem("Ippongi ở lại võ đường luyện tập một mình đến tận khuya."), "")
        self.assertEqual(ra._voice_problem("Cả đội công an tổ chức diễn tập một lần trước giờ ra quân."), "")
        self.assertEqual(ra._voice_problem("Trong Tập 10, cả nhóm bị bao vây."), "lời ngoài truyện")
        self.assertEqual(ra._voice_problem("Đám đông khán giả vỗ tay vang dội."), "lời ngoài truyện")

        # 2) _rewrite_voice passes exact forbidden_exact matches in prompt so AI knows precisely what to remove!
        sb = {"beats": [
            {"text": "Chojo nhảy lên sân khấu trước hàng trăm khán giả đang reo hò.", "clips": [{"start": 50, "end": 70}]},
        ]}
        m = mock.MagicMock()
        m.generate_json.return_value = ({"edits": [
            {"id": 1, "text": "Chojo nhảy lên sân khấu trước hàng trăm người dân đang reo hò cổ vũ."}
        ]}, "mock")
        ra._rewrite_voice(m, sb, [], ["sheet"])
        sent_prompt = m.generate_json.call_args[0][0]
        self.assertIn("forbidden_exact", sent_prompt)
        self.assertIn("khán giả", sent_prompt)
        self.assertEqual(ra._voice_flags(sb), {})

        # 3) lease_expired classifies as retryable & humanize_error_vi distinguishes expired own lease from conflict
        msg = "Lease s1:51769142315:62 đã hết hạn hoặc thuộc về lượt chạy khác (owner=51769142315)."
        c = self_heal.classify_error(msg)
        self.assertEqual(c["code"], "lease_expired")
        self.assertTrue(c["retryable"])
        self.assertIn("lease_expired", self_heal.RETRYABLE_CLASSES)
        h = ra.humanize_error_vi(msg, "Tự kiểm tra lại video")
        self.assertIn("hết hạn", h.lower())
        self.assertNotIn("máy khác giữ chỗ", h.lower())

    def test_multi_season_franchise_end_to_end(self):
        import tempfile
        from pathlib import Path
        from unittest import mock
        import anime_finder as af
        import checkpoint_utils as cu
        import job_coordinator as jc
        import recap_agent as ra
        import self_heal

        chain = [
            {
                "anilist_id": 151807, "title": "Solo Leveling", "romaji": "Ore dake Level Up na Ken",
                "search_name": "Solo Leveling", "alt_search": "Ore dake Level Up na Ken",
                "aliases": ["Solo Leveling", "Ore dake Level Up na Ken"],
                "total_episodes": 12, "aired_episodes": 12, "series_status": "FINISHED",
                "season_num": 1, "abs_offset": 0, "genres": ["Action"], "synopsis": "S1", "cover": "",
            },
            {
                "anilist_id": 176496, "title": "Solo Leveling Season 2", "romaji": "Ore dake Level Up na Ken Season 2",
                "search_name": "Solo Leveling Season 2", "alt_search": "Ore dake Level Up na Ken Season 2",
                "aliases": ["Solo Leveling Season 2"],
                "total_episodes": 13, "aired_episodes": 13, "series_status": "FINISHED",
                "season_num": 2, "abs_offset": 12, "genres": ["Action"], "synopsis": "S2", "cover": "",
            },
            {
                "anilist_id": 199001, "title": "Solo Leveling Season 3", "romaji": "Ore dake Level Up na Ken Season 3",
                "search_name": "Solo Leveling Season 3", "alt_search": "Ore dake Level Up na Ken Season 3",
                "aliases": ["Solo Leveling Season 3"],
                "total_episodes": 12, "aired_episodes": 10, "series_status": "RELEASING",
                "season_num": 3, "abs_offset": 25, "genres": ["Action"], "synopsis": "S3", "cover": "",
            },
        ]

        # 1) Planner: empty spec -> {}, from_s1 on S2 -> S1+S2 (25 eps), all -> S1+S2+S3 (35 eps), explicit cap
        self.assertEqual(af.build_multi_season_plan("Solo Leveling", "", chain_override=chain), {})
        p12 = af.build_multi_season_plan("Solo Leveling Season 2", "from_s1", anilist_id=176496, chain_override=chain)
        self.assertEqual(p12["season_range_label"], "Phần 1–2")
        self.assertEqual(p12["seasons_id_str"], "151807,176496")
        self.assertEqual(p12["total_eps"], 25)
        self.assertTrue(p12["all_finished"])
        self.assertEqual(p12["ep_map"][1]["label"], "Phần 1 · Tập 1")
        self.assertFalse(p12["ep_map"][1]["is_season_start"])
        self.assertEqual(p12["ep_map"][13]["label"], "Phần 2 · Tập 1")
        self.assertEqual(p12["ep_map"][13]["local_ep"], 1)
        self.assertEqual(p12["ep_map"][13]["abs_ep"], 13)
        self.assertTrue(p12["ep_map"][13]["is_season_start"])

        p_all = af.build_multi_season_plan("Solo Leveling", "all", chain_override=chain)
        self.assertEqual(p_all["season_range_label"], "Phần 1–3")
        self.assertEqual(p_all["total_eps"], 35)
        self.assertFalse(p_all["all_finished"])

        p_cap = af.build_multi_season_plan("Solo Leveling", "all", max_total_eps=20, chain_override=chain)
        self.assertEqual(p_cap["total_eps"], 20)
        self.assertFalse(p_cap["all_finished"])

        # 2) Downloader: local_ep misses on S2 -> falls back to franchise abs_ep=13 and saves ep13.mkv
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)
            seen_queries = []

            def fake_nyaa(q, ep=None, limit=5):
                seen_queries.append((q, ep))
                if ep == 13 and "Solo Leveling" in q:
                    return [{"title": "[SubsPlease] Solo Leveling - 13 (1080p).mkv", "magnet": "magnet:?xt=urn:btih:abc", "torrent_url": "", "size": "1.2 GiB", "seeders": 80}]
                return []

            def fake_dl(uri, dl_dir, fallback_magnet="", listen_port_base=6881):
                dl_dir.mkdir(parents=True, exist_ok=True)
                f = dl_dir / "ep13.mkv"
                f.write_bytes(b"0" * 1024)
                return [f]

            with mock.patch.object(af, "find_nyaa", side_effect=fake_nyaa), \
                 mock.patch.object(af, "find_tokyotosho", return_value=[]), \
                 mock.patch.object(af, "download_magnet", side_effect=fake_dl):
                paths = af.download_mapped_episodes(p12["ep_map"], [13], out_dir, max_workers=1)
            self.assertEqual(len(paths), 1)
            self.assertEqual(paths[0].name, "ep13.mkv")
            self.assertTrue(any(ep == 1 for _, ep in seen_queries))
            self.assertTrue(any(ep == 13 for _, ep in seen_queries))

        # 3) Checkpoint & upload marker isolation + exact single-season backwards compatibility
        k_single_a = cu.build_cache_keys(server_slot=1, anime="Solo Leveling", ep_start=1, ep_end=12)
        k_single_b = cu.build_cache_keys(server_slot=1, anime="Solo Leveling", ep_start=1, ep_end=12, seasons="")
        self.assertEqual(k_single_a, k_single_b)
        self.assertTrue(k_single_a["legacy_cache_prefix"])
        k_multi = cu.build_cache_keys(server_slot=1, anime="Solo Leveling", ep_start=1, ep_end=25, seasons="151807,176496")
        self.assertNotEqual(k_single_a["stable_id"], k_multi["stable_id"])
        self.assertEqual(k_multi["legacy_cache_prefix"], "")
        m_single = cu.stable_upload_marker("anilist:151807", [1, 2], seasons="")
        m_multi = cu.stable_upload_marker("anilist:151807", [1, 2], seasons="151807,176496")
        self.assertNotEqual(m_single, m_multi)

        # Draft verification rejects single-season vs multi-season mismatch
        with tempfile.TemporaryDirectory() as td:
            proj = Path(td) / "proj"
            ddir = Path(td) / "draft"
            (proj / "work" / "ep01").mkdir(parents=True)
            (proj / "work" / "ep01" / "storyboard_draft.json").write_text('{"beats":[]}', encoding="utf-8")
            cu.sync_draft_to_ckpt(proj, ddir, 1, anime_name="Solo Leveling", anilist_id=151807, series_key="anilist:151807", seasons="151807,176496")
            self.assertTrue(cu.verify_draft_dir(ddir, series_key="anilist:151807", source_mode="search", edit_version=cu.EDIT_VERSION, seasons="151807,176496")["valid"])
            self.assertFalse(cu.verify_draft_dir(ddir, series_key="anilist:151807", source_mode="search", edit_version=cu.EDIT_VERSION, seasons="")["valid"])

        # 4) Cross-season lease locking: S1+S2 blocks S2 on other server, allows unrelated S3
        coord = jc.SharedQueueCoordinator(jc.InMemoryCASStore())
        r1 = coord.acquire_lease(
            anime="Solo Leveling", owner_run_id="run1", server_id="s1",
            ep_start=1, ep_end=25, anilist_id=151807,
            aliases=p12["all_aliases"], extra_series_keys=p12["extra_series_keys"],
        )
        self.assertTrue(r1.acquired)
        r2_s2 = coord.acquire_lease(
            anime="Solo Leveling Season 2", owner_run_id="run2", server_id="s2",
            ep_start=1, ep_end=13, anilist_id=176496,
        )
        self.assertFalse(r2_s2.acquired)
        r3_s3 = coord.acquire_lease(
            anime="Solo Leveling Season 3", owner_run_id="run3", server_id="s2",
            ep_start=1, ep_end=10, anilist_id=199001,
        )
        self.assertTrue(r3_s3.acquired)

        # 5) YouTube chapter labels & Trọn bộ Phần 1–2 metadata acceptance
        ch = ra._chapter_lines([
            {"ep": 1, "duration_sec": 300, "label": "Phần 1 · Tập 1"},
            {"ep": 2, "duration_sec": 300, "label": "Phần 1 · Tập 2"},
            {"ep": 13, "duration_sec": 300, "label": "Phần 2 · Tập 1"},
        ])
        self.assertIn("00:00 Phần 1 · Tập 1", ch)
        self.assertIn("10:00 Phần 2 · Tập 1", ch)
        ttl = ra._story_title(
            {"titles": ["Trọn bộ Jinwoo sống sót khỏi hầm ngục đôi kỳ dị"]},
            "Jinwoo sống sót khỏi hầm ngục đôi kỳ dị khi cả đội bỏ chạy.",
            "Jinwoo sống sót khỏi hầm ngục đôi.",
            "Bị bỏ lại",
            "Trọn bộ Phần 1–2 (25 tập)",
        )
        self.assertIn("Trọn bộ", ttl)
        ttl_part = ra._story_title(
            {"titles": ["Trọn bộ Jinwoo sống sót khỏi hầm ngục đôi kỳ dị"]},
            "Jinwoo sống sót khỏi hầm ngục đôi kỳ dị khi cả đội bỏ chạy.",
            "Jinwoo sống sót khỏi hầm ngục đôi.",
            "Bị bỏ lại",
            "Phần 1–2 (18 tập)",
        )
        self.assertEqual(ttl_part, "")

        # 6) Self-heal schedule resume preserves seasons & respects cross-season active lease
        st_wait = {
            "status": "waiting_llm", "anime": "Solo Leveling", "anilist_id": 151807,
            "selected_start": 1, "selected_end": 25, "publish_mode": "private",
            "seasons": "151807,176496", "completed_eps": 12, "retry_at_ts": 0,
        }
        plan_ok = self_heal.plan_schedule_resume(st_wait, active_queue={"leases": []}, server_id="s2", now_ts=1000.0)
        self.assertTrue(plan_ok["should_run"])
        self.assertEqual(plan_ok["seasons"], "151807,176496")
        plan_blocked = self_heal.plan_schedule_resume(
            st_wait,
            active_queue={"leases": [{"server_id": "s1", "series_key": "anilist:176496", "expires_at": 9999.0}]},
            server_id="s2", now_ts=1000.0,
        )
        self.assertFalse(plan_blocked["should_run"])

    def test_vip_pro_fixes_end_to_end(self):
        import types
        import numpy as np
        import qa_inspector as qi
        import recap_agent as ra
        import llm_router

        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)

            # 1) Vocal mastering filter + ffmpeg->numpy Whisper ASR bypass (never passes file path to PyAV!)
            raw_wav = tdp / "raw.wav"
            master_wav = tdp / "master.wav"
            sample_mp4 = tdp / "sample.mp4"
            subprocess.run(
                ["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "sine=frequency=220:sample_rate=48000:duration=2.5", str(raw_wav)],
                check=True,
            )
            vocal_af = (
                "highpass=f=75,equalizer=f=3200:t=q:w=1.2:g=1.8,"
                "acompressor=threshold=-20dB:ratio=2.4:attack=10:release=110:makeup=1.2,"
                "loudnorm=I=-14:LRA=2.0:TP=-1.5"
            )
            subprocess.run(
                ["ffmpeg", "-y", "-v", "error", "-i", str(raw_wav), "-af", vocal_af, "-ac", "2", "-ar", "48000", str(master_wav)],
                check=True,
            )
            subprocess.run(
                [
                    "ffmpeg", "-y", "-v", "error",
                    "-f", "lavfi", "-i", "color=c=blue:s=320x180:r=30:d=2.5",
                    "-i", str(master_wav), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest",
                    str(sample_mp4),
                ],
                check=True,
            )
            seen_inputs = []

            class _FakeWhisper:
                def __init__(self, model_name, device="cpu", compute_type="int8"):
                    self.model_name = model_name

                def transcribe(self, audio_in, language="vi", vad_filter=True):
                    seen_inputs.append(audio_in)
                    seg = types.SimpleNamespace(start=0.0, end=2.3, text="Akame kể chuyện anime siêu mượt")
                    return [seg], None

            fake_fw = types.ModuleType("faster_whisper")
            fake_fw.WhisperModel = _FakeWhisper
            old_fw = sys.modules.get("faster_whisper")
            sys.modules["faster_whisper"] = fake_fw
            try:
                sb_asr = {"beats": [{"phrase_id": "1.1", "text": "Akame kể chuyện anime siêu mượt.", "audio_start": 0.0, "audio_end": 2.3}]}
                asr_res = qi.audit_audio_and_asr(sample_mp4, sb_asr, run_asr=True, whisper_model="tiny")
            finally:
                if old_fw is None:
                    sys.modules.pop("faster_whisper", None)
                else:
                    sys.modules["faster_whisper"] = old_fw

            self.assertTrue(asr_res["passed"])
            self.assertTrue(asr_res["asr_ran"])
            self.assertEqual(asr_res["asr_status"], "passed")
            self.assertEqual(len(seen_inputs), 1)
            self.assertIsInstance(seen_inputs[0], np.ndarray)
            self.assertEqual(seen_inputs[0].dtype, np.float32)
            self.assertGreater(len(seen_inputs[0]), 30000)

            # 2) repair_vision_rejected_beats: default blocks safety bypass, allow_safety_excise=True cuts ±2.4s & remembers spans
            src_clip = tdp / "src_bright.mp4"
            subprocess.run(
                ["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "color=c=0x4080c0:s=320x180:r=30:d=32.0", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(src_clip)],
                check=True,
            )
            tsb_path = tdp / "storyboard_timed.json"
            tsb = {
                "source_video": str(src_clip),
                "source_duration": 32.0,
                "audio_duration": 8.1,
                "scene_edit_version": ra.EDIT_VERSION,
                "blackouts": [],
                "beats": [
                    {
                        "phrase_id": "1.1",
                        "edit_role": "detail",
                        "text": "Cảnh mở đầu của tập này diễn ra ngay trong phòng họp.",
                        "audio_start": 0.0,
                        "audio_dur": 4.0,
                        "audio_end": 4.0,
                        "clips": [{"start": 2.0, "end": 12.0, "focus": 7.0}],
                    },
                    {
                        "phrase_id": "2.1",
                        "edit_role": "detail",
                        "text": "Nhân vật chính lập tức bước sang hành lang bên cạnh.",
                        "audio_start": 4.1,
                        "audio_dur": 4.0,
                        "audio_end": 8.1,
                        "clips": [{"start": 24.0, "end": 30.0, "focus": 27.0}],
                    },
                ],
            }
            tsb_path.write_text(json.dumps(tsb, ensure_ascii=False), encoding="utf-8")
            saf_issues = [{"ts": "00:02", "reason": "Cảnh nhân vật nữ khỏa thân phần trên"}]
            # Default must remain strictly False -> returns []
            self.assertEqual(ra.repair_vision_rejected_beats(tsb, saf_issues, src_clip, tsb_path), [])
            # Explicit allow_safety_excise=True excises flagged region & records _excised_bad_spans
            rep_s = ra.repair_vision_rejected_beats(
                tsb, saf_issues, src_clip, tsb_path, allow_safety_excise=True,
            )
            self.assertEqual(rep_s, ["1.1"])
            b0 = tsb["beats"][0]
            self.assertTrue(b0.get("_excised_bad_spans"))
            for c in b0["clips"]:
                # Source around t=7.0s (timeline 00:02 of [2..12]) must be completely excised (±2.4s)
                self.assertFalse(float(c["start"]) <= 7.0 <= float(c["end"]), f"Flagged source time still inside {c}")
            # Round 2 safety rejection must remember round 1 _excised_bad_spans and never re-enter them!
            first_excised = list(b0["_excised_bad_spans"])
            rep_s2 = ra.repair_vision_rejected_beats(
                tsb, [{"ts": "00:01", "reason": "Cảnh gợi dục nhạy cảm"}], src_clip, tsb_path, allow_safety_excise=True,
            )
            self.assertEqual(rep_s2, ["1.1"])
            for c in tsb["beats"][0]["clips"]:
                for ea, eb in first_excised:
                    self.assertTrue(float(c["end"]) <= ea + 0.01 or float(c["start"]) >= eb - 0.01, f"Re-entered excised span {[ea, eb]} via {c}")

            # 3) _split_wide_beats_layout splits 17 medium-width beats (18s each) up to >=18 beats
            med_beats = [
                {"id": i + 1, "text": f"Đoạn số {i + 1} kể diễn biến nhanh.", "clips": [{"start": float(i * 20), "end": float(i * 20 + 18)}]}
                for i in range(17)
            ]
            split_out = ra._split_wide_beats_layout(med_beats, target_count=22)
            self.assertGreaterEqual(len(split_out), 18)
            for j in range(1, len(split_out)):
                self.assertGreaterEqual(float(split_out[j]["clips"][0]["start"]), float(split_out[j - 1]["clips"][-1]["end"]))

            # 4) _compute_server_readiness marks dedicated_configured=True even when #s2 has transient 503
            readiness = llm_router._compute_server_readiness({
                "gemini#k1": {"state": "available", "key_fp": "aaaa"},
                "gemini#s2": {"state": "overloaded", "key_fp": "bbbb", "retry_at_ts": 9999999999.0},
            })
            self.assertTrue(readiness["s2"]["available"])
            self.assertFalse(readiness["s2"]["dedicated"])
            self.assertTrue(readiness["s2"]["dedicated_configured"])
            self.assertEqual(readiness["s2"]["slot"], "gemini#k1")

            # 5) _load_verified_cached_qa binds strictly to video_sha256, model & edit_version
            ep_w = tdp / "ep01"
            ep_w.mkdir()
            vis_ok = {"status": "passed", "passed": True, "issues": [], "video_sha256": "a" * 64, "model": agent.PRODUCTION_MODEL}
            (ep_w / "audio_audit.json").write_text(json.dumps({"audio_analyzed": True, "warnings": []}), encoding="utf-8")
            (ep_w / "qa_report.json").write_text(json.dumps({
                "passed": True, "visual_state": "passed", "audio_state": "passed",
                "asr_ran": True, "asr_status": "passed", "vision_state": "passed",
                "video_sha256": "a" * 64, "edit_version": ra.EDIT_VERSION,
                "narration": {"passed": True, "issues": []},
                "vision": vis_ok,
            }), encoding="utf-8")
            hit = agent._load_verified_cached_qa(ep_w, vis_ok, ra.EDIT_VERSION)
            self.assertIsNotNone(hit)
            self.assertEqual(hit[0]["video_sha256"], "a" * 64)
            # Mismatched SHA-256 or edit_version must reject fast-path!
            self.assertIsNone(agent._load_verified_cached_qa(ep_w, {**vis_ok, "video_sha256": "b" * 64}, ra.EDIT_VERSION))
            self.assertIsNone(agent._load_verified_cached_qa(ep_w, vis_ok, ra.EDIT_VERSION + 1))

    def test_503_plus_json_decode_error_retries_healthy_fallback_key(self):
        import io
        import urllib.error
        import llm_router

        with tempfile.TemporaryDirectory() as td:
            q_file = Path(td) / "quota.json"
            with patch.dict(os.environ, {
                "GEMINI_API_KEY": "AIzaSyPrimaryFallbackKey111111111",
                "GEMINI_API_KEY_S2": "AIzaSyDedicatedS2Key2222222222222",
                "AKAME_SERVER_ID": "s2",
            }, clear=False):
                router = llm_router.FreeLLMRouter(quota_store=llm_router.SharedQuotaCoordinator(q_file), server_id="s2")

            calls = []

            def _fake_call(api_key, *_args, **_kwargs):
                calls.append(api_key)
                if api_key == "AIzaSyDedicatedS2Key2222222222222":
                    raise urllib.error.HTTPError(
                        "https://generativelanguage.googleapis.com", 503, "Service Unavailable",
                        hdrs={}, fp=io.BytesIO(b'{"error":{"status":"UNAVAILABLE"}}'),
                    )
                if len(calls) == 2:
                    return '{"beats":[{"id":1,"text":"truncated'  # First fallback call hits JSONDecodeError
                return '{"beats":[{"id":1,"text":"ok"}]}'  # Second call on healthy fallback succeeds!

            with patch.object(router, "_call_gemini", side_effect=_fake_call):
                res, prov = router.generate_json("Viết JSON mẫu")

            self.assertEqual(res["beats"][0]["text"], "ok")
            self.assertIn("#k1", prov)
            self.assertEqual(len(calls), 3)  # #s2 (503) -> #k1 (bad JSON) -> [JSON_RETRY] #k1 (valid JSON!)

    def test_story_quality_title_retry_and_thumbnail_hook_balancing(self):
        import recap_agent as ra
        import scene_editor as se
        import thumbnail_studio as ts

        # 1) narration_phrases must NOT chop 4-word subject before 'ngay sau đó' (Chojo Ep 1 beat 9-10 repro)
        s_chojo = "Meguru Chojo xuất hiện ngay sau đó và phàn nàn vị sếp nói xấu mình chưa tới nơi tới chốn."
        phr = se.narration_phrases(s_chojo)
        self.assertEqual(len(phr), 1, f"Unexpected choppy split: {phr}")
        self.assertEqual(phr[0], s_chojo)

        # 2) _soften_sensitive_vi cleans English rank leaks, duplicate-word typos & sensitive phrasing
        cleaned = ra._soften_sensitive_vi(
            "Cảnh cảnh sát trưởng báo Senior Officer Chojo tránh quấy rối tình dục."
        )
        self.assertEqual(cleaned, "Cảnh sát trưởng báo sĩ quan Chojo tránh quấy rối vô duyên.")

        # 3) build_youtube_metadata retries once when pass 1 titles get rejected, avoiding bland 'Tóm tắt X (Trọn bộ)'
        opening = (
            "Ngày đầu nhận việc ở đồn cảnh sát khu phố đèn đỏ, cô tân binh Nao đứng hình khi thấy đồng nghiệp mới Chojo "
            "đọc vanh vách mật khẩu điện thoại của ông khách say mềm rồi quay sang bắt bài thẳng suy nghĩ trong đầu cô."
        )
        pkg = {
            "opening_text": opening,
            "selected": 1,
            "variants": [{"id": 1, "hook_text": "LỘ SẠCH SUY NGHĨ", "spoken_line": opening}],
        }
        m_retry = unittest.mock.Mock()
        m_retry.generate_json.side_effect = [
            ({"titles": ["Cảnh sát bá đạo cực cháy không ai ngờ"], "description": "Mô tả tốt."}, "fixture"),
            ({"titles": ["Tân binh Nao sốc nặng khi đồng nghiệp Chojo đọc vanh vách mật khẩu điện thoại"], "description": "Mô tả tốt."}, "fixture"),
        ]
        meta = ra.build_youtube_metadata(m_retry, "Super Psychic Policeman Chojo", "Trọn bộ", packaging=pkg)
        self.assertEqual(m_retry.generate_json.call_count, 2)
        self.assertIn("Chojo", meta["title"])
        self.assertNotEqual(meta["title"], "Tóm tắt Super Psychic Policeman Chojo (Trọn bộ)")

        # 4) Even if both AI calls fail and lines[0] is >96 chars (123 chars Chojo repro), smart trim prevents bland fallback
        m_fail = unittest.mock.Mock()
        m_fail.generate_json.return_value = ({"titles": ["Bá đạo cực cháy"]}, "fixture")
        long_open = (
            "Nao Ippongi đang tìm kiếm mật khẩu điện thoại bị quên với sự giúp đỡ từ viên cảnh sát có năng lực siêu nhiên Meguru Chojo."
        )
        meta_fb = ra.build_youtube_metadata(m_fail, "Super Psychic Policeman Chojo", "Trọn bộ", story_excerpt=long_open)
        self.assertNotEqual(meta_fb["title"], "Tóm tắt Super Psychic Policeman Chojo (Trọn bộ)")
        self.assertLessEqual(len(meta_fb["title"]), 96)

        # 5) thumbnail_studio._opening_concepts auto-balances a >20-char single-line hook cleanly across 2 lines instead of dropping it
        events = {1: {"start": 2.0, "end": 8.0, "text": opening, "visible": "Nao giật mình"}}
        cands = ts._opening_concepts(
            [{"event_id": 1, "hook_line1": "CẢNH SÁT ĐỌC THẤU TÂM TRÍ", "hook_line2": "", "mood": "cyan_power"}],
            events,
            1,
        )
        self.assertEqual(len(cands), 1)
        self.assertTrue(cands[0]["hook_line1"] and cands[0]["hook_line2"])
        self.assertLessEqual(len(cands[0]["hook_line1"]), 20)
        self.assertLessEqual(len(cands[0]["hook_line2"]), 20)

        # 6) _collect_cast_glossary extracts recurring proper nouns consistently across episodes
        cast = agent._collect_cast_glossary([], {"beats": [
            {"text": "Ngày đầu làm việc, cô tân binh Nao gặp đồng nghiệp Chojo ở khu phố Shinjuku."},
            {"text": "Sau đó, Nao đứng hình khi thấy Chojo đọc suy nghĩ của ông khách ngay giữa Shinjuku."},
        ]})
        self.assertIn("Chojo", cast)
        self.assertIn("Nao", cast)
        self.assertIn("Shinjuku", cast)

        # 7) _private_remake allocates v2 marker when v1 remake already exists in history, and preserves it on resume
        orig_m = cu.stable_upload_marker("anilist:200294", [1, 2])
        h_v0 = {"upload_marker": orig_m, "done_eps": [1, 2], "privacy": "private", "privacy_verified": True, "youtube_id": "YT_V0"}
        with tempfile.TemporaryDirectory() as tmp:
            evp = Path(tmp) / "ev.json"
            met = Path(tmp) / "ep_metrics.json"
            with patch.dict(os.environ, {"GITHUB_EVENT_NAME": "workflow_dispatch", "GITHUB_EVENT_PATH": str(evp)}):
                evp.write_text('{"inputs":{"mode":"remake","resume":"false"}}')
                m_v1 = agent._private_remake([h_v0], orig_m, [1, 2], "private")
                self.assertTrue(m_v1.startswith("b") and m_v1 != orig_m)
                h_v1 = {**h_v0, "upload_marker": m_v1, "youtube_id": "YT_V1"}
                m_v2 = agent._private_remake([h_v0, h_v1], orig_m, [1, 2], "private")
                self.assertTrue(m_v2.startswith("b") and m_v2 != m_v1 and m_v2 != orig_m)
                # On resume, restores saved m_v2 deterministically!
                met.write_text(json.dumps({"remake_of_marker": orig_m, "remake_marker": m_v2}))
                evp.write_text('{"inputs":{"mode":"manual","resume":"true"}}')
                self.assertEqual(agent._private_remake([h_v0, h_v1], orig_m, [1, 2], "private", [met]), m_v2)

    def test_cinematic_pacing_combat_continuity_and_reaction_holds(self):
        import recap_agent as ra
        import scene_editor as se
        from vendor.recap_builder import _build_shot_plan

        # 1) Rapid fight flashes (0.5s apart) coalesce into ONE continuous ~2.5s take instead of 5 micro-shards
        wins = se.candidate_windows([{"start": 10.0, "end": 12.7}], [10.5, 11.0, 11.5, 12.0, 12.4])
        self.assertEqual(len(wins), 1)
        self.assertGreaterEqual(wins[0][1] - wins[0][0], 2.5)
        # Isolated 0.35s flash cut inside a 3s clip is absorbed into its neighbor (no tiny micro-shard)
        wins_iso = se.candidate_windows([{"start": 20.0, "end": 23.0}], [21.3, 21.65])
        self.assertTrue(all((b - a) >= 0.9 for a, b in wins_iso))

        # 2) Moment synonyms normalize cleanly and NEVER auto-promote to adult_romance
        self.assertEqual(se._norm_moment("Fight"), "impact")
        self.assertEqual(se._norm_moment("twist"), "reveal")
        self.assertEqual(se._norm_moment("funny"), "comedy")
        self.assertEqual(se._norm_moment("flirt"), "romance")
        self.assertEqual(se._norm_moment("adult_romance"), "adult_romance")

        # 3) Combat impact + paired reaction_row survives anti-slideshow pruning in a 4.5s sentence with 5 candidate clips
        windows = [(0.0, 2.0), (4.0, 8.5), (10.0, 12.0), (14.0, 16.5), (18.0, 20.0)]
        picks = [{"row": i, "focus": "middle"} for i in range(1, 6)]
        ans = {
            "id": "1.1", "role": "action", "moment": "impact", "key_row": 2, "reaction_row": 4,
            "visible": "Anh tung cú đấm vỡ tường rồi đối thủ trợn mắt lùi lại.", "shots": picks, "support": [],
        }
        entry = (1, {}, ["Anh tung cú đấm vỡ tường khiến đối thủ trợn mắt lùi lại."], windows)
        rows = se.decode_edit({"edits": [ans]}, [entry], {"1.1": {"audio_dur": 4.42}})
        rows[0].update(audio_start=0.0, audio_dur=4.42, audio_end=4.42)
        # Real 4.42s Vietnamese sentence NOW qualifies for add_reaction_time (was previously blocked by dur >= 3.2!)
        self.assertTrue(se.add_reaction_time(rows))
        self.assertEqual(rows[0]["hold_extra"], 0.4)
        total_dur = 4.42 + 0.08 + 0.4
        sb = {"beats": rows, "source_video": "fixture", "audio_duration": total_dur}
        se.pace_sequence(sb)
        shots = _build_shot_plan(sb)
        self.assertLessEqual(len(shots), 3, "Anti-slideshow cap must drop excess cutaways from 5 clips down to <=3")
        # Both key_row (4.0..8.5) and paired reaction_row (14.0..16.5) must survive with generous follow-through!
        key_s = next((s for s in shots if 4.0 <= s["start"] and s["src_end"] <= 8.5), None)
        react_s = next((s for s in shots if 14.0 <= s["start"] and s["src_end"] <= 16.5), None)
        self.assertIsNotNone(key_s)
        self.assertIsNotNone(react_s)
        self.assertGreaterEqual(key_s["frames"], 72)   # >= 2.4s on main combat impact!
        self.assertGreaterEqual(react_s["frames"], 36)  # >= 1.2s on shocked reaction!
        self.assertGreater(key_s["src_end"] - key_s["focus"], key_s["focus"] - key_s["start"])

        # 4) Single-clip _matched_shots also preserves 60%+ follow-through after impact/romance focus
        single_sb = {
            "source_video": "fixture", "audio_duration": 3.0,
            "beats": [{
                "phrase_id": "1.1", "edit_role": "dialogue", "moment": "romance",
                "audio_start": 0.0, "audio_end": 2.92,
                "clips": [{"start": 10.0, "end": 18.0, "focus": 14.0, "key_shot": True}],
            }],
        }
        s1 = _build_shot_plan(single_sb)[0]
        self.assertGreater(s1["src_end"] - s1["focus"], (s1["focus"] - s1["start"]) * 1.5)

        # 5) _mark_romance_pairs handles unambiguous 3-digit / '20+' adult ages & unique surname while keeping strict safety
        cast = [
            {"id": 1, "name": {"full": "Meguru Chojo", "first": "Meguru"}, "age": "20+"},
            {"id": 2, "name": {"full": "Frieren Elf", "first": "Frieren"}, "age": "1000"},
            {"id": 3, "name": {"full": "Kid Hero", "first": "Kid"}, "age": "16-20"},
        ]
        b_ok = {"romance_pair": ["Chojo", "Frieren"]}
        b_minor = {"romance_pair": ["Chojo", "Kid"]}
        with patch.object(ra, "_romance_cast", return_value=cast):
            ra._mark_romance_pairs({"beats": [b_ok, b_minor]}, {"anilist_id": 99})
        self.assertEqual(b_ok.get("adult_pair"), ["Chojo", "Frieren"])
        self.assertNotIn("adult_pair", b_minor)

        # 6) thumbnail_studio accepts string/#-prefixed event_id & pick without blanking verified hooks
        import thumbnail_studio as ts
        ev_map = {1: {"start": 4.0, "end": 8.0, "text": "Cảnh sát đọc suy nghĩ.", "visible": "Chojo nheo mắt"}}
        cands = ts._opening_concepts([{"event_id": "#1", "hook_line1": "ĐỌC THẤU", "hook_line2": "TÂM TRÍ?"}], ev_map, 1)
        self.assertEqual(cands[0]["event_id"], 1)
        self.assertEqual(cands[0]["hook_line1"], "ĐỌC THẤU")
        m_pick = unittest.mock.Mock()
        m_pick.generate_json.return_value = ({"pick": "#2", "matches": True, "focal_x": 0.6, "focal_y": 0.4}, "fixture")
        c_obj = {"id": 1, "event": ev_map[1], "hook_line1": "ĐỌC THẤU", "hook_line2": "TÂM TRÍ?"}
        with tempfile.TemporaryDirectory() as td_t, \
                patch.object(ts, "_extract_frame", return_value=True), \
                patch.object(ts, "_frame_visual_score", return_value=1.0), \
                patch.object(ts, "_build_numbered_sheet"):
            picked = ts._pick_opening_frame(m_pick, c_obj, Path("ep01.mp4"), Path(td_t))
        self.assertTrue(picked["frame_path"].name.endswith("_1.jpg"))
        self.assertEqual(c_obj["hook_line1"], "ĐỌC THẤU")

    def test_gnosia_ep12_title_card_full_clip_excise_and_cross_resume_persistence(self):
        """Exact regression for GNOSIA ep12 #51882385906 (00:27 Japanese title card left behind by ±0.7s trim)."""
        import recap_agent as ra
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            src = td / "gnosia_ep12.mp4"
            subprocess.run(
                ["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "color=c=0x356090:s=320x180:r=30:d=36.0",
                 "-c:v", "libx264", "-pix_fmt", "yuv420p", str(src)],
                check=True,
            )
            tsb_path = td / "storyboard_timed.json"
            # Beat 2.3 sits on a 5-second Japanese title-card clip [12.0 .. 17.0]
            base_sb = {
                "source_video": str(src),
                "source_duration": 36.0,
                "audio_duration": 8.2,
                "scene_edit_version": ra.EDIT_VERSION,
                "blackouts": [],
                "beats": [
                    {
                        "phrase_id": "2.2", "edit_role": "setting",
                        "text": "Con tàu vũ trụ bắt đầu rung chuyển dữ dội.",
                        "audio_start": 0.0, "audio_dur": 3.8, "audio_end": 3.8,
                        "clips": [{"start": 1.0, "end": 5.5, "focus": 3.2}],
                    },
                    {
                        "phrase_id": "2.3", "edit_role": "action",
                        "text": "Nhóm phi hành đoàn vội vàng tập hợp tại phòng họp trung tâm.",
                        "audio_start": 3.9, "audio_dur": 4.2, "audio_end": 8.1,
                        "clips": [{"start": 12.0, "end": 17.0, "focus": 14.5}],
                    },
                ],
            }
            orig_sb = {"beats": [
                {"id": 1, "clips": [{"start": 1.0, "end": 5.5}]},
                {"id": 2, "clips": [{"start": 6.0, "end": 33.0}]},
            ]}
            tsb = json.loads(json.dumps(base_sb))
            tsb_path.write_text(json.dumps(tsb, ensure_ascii=False), encoding="utf-8")

            # Pass 1: Japanese title card at 00:06 (~14.1s inside [12..17]) MUST excise the ENTIRE 5s title card clip!
            card_issue = [{"ts": "00:06", "reason": "Phát hiện tên phim tiếng Nhật / tiếng Hàn xuất hiện giữa màn hình."}]
            rep = ra.repair_vision_rejected_beats(tsb, card_issue, src, tsb_path, orig_sb=orig_sb)
            self.assertEqual(rep, ["2.3"])
            for c in tsb["beats"][1]["clips"]:
                self.assertTrue(
                    float(c["end"]) <= 11.6 or float(c["start"]) >= 17.4,
                    f"5s Japanese title card [12..17] was NOT fully excised: {c}",
                )
            sidecar = td / "vision_excised.json"
            self.assertTrue(sidecar.is_file())

            # Pass 2 (fresh resumed runner): synth_voice rebuilt storyboard_timed.json with original [12..17] clip ->
            # apply_saved_vision_excisions MUST immediately excise [12..17] before rendering!
            resumed_sb = json.loads(json.dumps(base_sb))
            tsb_path.write_text(json.dumps(resumed_sb, ensure_ascii=False), encoding="utf-8")
            pre_rep = ra.apply_saved_vision_excisions(resumed_sb, src, tsb_path, orig_sb=orig_sb)
            self.assertEqual(pre_rep, ["2.3"])
            for c in resumed_sb["beats"][1]["clips"]:
                self.assertTrue(
                    float(c["end"]) <= 11.6 or float(c["start"]) >= 17.4,
                    f"Resumed runner failed to re-excise saved title card [12..17]: {c}",
                )

    def test_chojo_intro_chronology_action_coverage_and_no_tail_loop(self):
        """Regression for 5-CGpNNIwa4 Ep 1 (scrambled 10s intro + 80s missing judo) and Ep 3 (7x tail loop)."""
        import recap_agent as ra
        import scene_editor as se
        from vendor.recap_builder import _build_shot_plan

        def _make_clean_ep1():
            # Cold-open 6..52s (Beat 1-2), OP blackout 55..145s, then smooth 24 beats across 148..1310s (no >=75s gaps)
            beats = [
                {"is_intro": True, "flashback": True, "text": " ".join(f"m{i}" for i in range(52)),
                 "clips": [{"start": 6.0, "end": 29.0}]},
                {"is_intro": True, "flashback": True, "text": " ".join(f"n{i}" for i in range(52)),
                 "clips": [{"start": 29.5, "end": 53.0}]},
            ]
            t = 148.0
            for k in range(24):
                beats.append({
                    "flashback": (k == 5),  # should be stripped by normalize
                    "text": " ".join(f"b{k}_{j}" for j in range(50)),
                    "clips": [{"start": round(t, 1), "end": round(t + 36.0, 1)}],
                })
                t += 48.0
            return {"title": "Chojo Ep 1", "beats": beats}

        bl = [(0.0, 4.0), (55.0, 145.0), (1320.0, 1420.0)]

        # 1) _normalize_storyboard strips flashback on ALL beats (including Beat 1-2) while preserving is_intro on Beat 1-2
        clean = ra._normalize_storyboard(_make_clean_ep1(), require_intro=True)
        self.assertTrue(clean["beats"][0].get("is_intro"))
        self.assertTrue(clean["beats"][1].get("is_intro"))
        self.assertTrue(all(not b.get("flashback") for b in clean["beats"]))
        # 53s -> 148s spans the 90s OP blackout (only 5s real gap) -> MUST PASS cleanly!
        self.assertEqual(ra.validate_storyboard(clean, duration=1420.0, blackouts=bl, require_intro=True), [])

        # 2) Scrambled 10s intro (Beat 1 at 146..165s after OP, Beat 2 rewinds to 36..53s pre-OP) MUST FAIL BOTH checks!
        scrambled = ra._normalize_storyboard(_make_clean_ep1(), require_intro=True)
        scrambled["beats"][0]["clips"] = [{"start": 146.0, "end": 165.0}]
        scrambled["beats"][1]["clips"] = [{"start": 36.0, "end": 53.0}]
        errs_scr = ra.validate_storyboard(scrambled, duration=1420.0, blackouts=bl, require_intro=True)
        self.assertTrue(any("tua ngược" in e for e in errs_scr), f"Expected rewind error on Beat 2, got: {errs_scr}")
        self.assertTrue(any("bỏ qua đoạn mở màn" in e for e in errs_scr), f"Expected cold-open skip error, got: {errs_scr}")

        # 3) Missing >=75s interior action/judo scene (e.g. 548.9s -> 629.0s) MUST FAIL validation!
        missing_judo = ra._normalize_storyboard(_make_clean_ep1(), require_intro=True)
        missing_judo["beats"][9]["clips"] = [{"start": 520.0, "end": 548.9}]
        missing_judo["beats"][10]["clips"] = [{"start": 629.0, "end": 665.0}]
        errs_gap = ra.validate_storyboard(missing_judo, duration=1420.0, blackouts=bl, require_intro=True)
        self.assertTrue(any("nhảy cóc bỏ sót" in e for e in errs_gap), f"Expected >=75s interior gap error, got: {errs_gap}")

        # 4) Tail exhaustion (Ep 3 bug): _sanitize_storyboard_clips MUST NOT fabricate flashback=True or repeat last 16s!
        tail_exhaust = {
            "beats": [
                {"text": " ".join(["a"] * 45), "clips": [{"start": 100.0, "end": 1315.0}]},
                {"text": " ".join(["b"] * 45), "clips": [{"start": 1315.0, "end": 1319.0}]},
                {"text": " ".join(["c"] * 45), "clips": [{"start": 1318.0, "end": 1320.0}]},
            ]
        }
        ra._sanitize_storyboard_clips(tail_exhaust, duration=1420.0, blackouts=bl, require_intro=False)
        self.assertTrue(all(not b.get("flashback") for b in tail_exhaust["beats"]))
        self.assertEqual(tail_exhaust["beats"][2]["clips"], [], "Exhausted tail beat must stay empty instead of looping last 16s")

        # 5) scene_editor._direct_edit & recap_builder._build_shot_plan enforce strict forward order on is_intro=True beats
        intro_beat = {"is_intro": True, "text": "Câu một. Câu hai.", "clips": [{"start": 10.0, "end": 50.0}]}
        entry = (1, intro_beat, ["Câu một.", "Câu hai."], [(10.0, 20.0), (25.0, 40.0)])
        timed = {
            "1.1": {"audio_dur": 3.0},
            "1.2": {"audio_dur": 3.0},
        }
        bad_decisions = [
            {"id": "1.1", "role": "action", "moment": "comedy", "visible": "Chojo liếc Nao",
             "shots": [{"row": 2, "focus": "middle"}], "key_row": 2},
            {"id": "1.2", "role": "reaction", "moment": "comedy", "visible": "Nao giật mình",
             "shots": [{"row": 1, "focus": "middle"}], "key_row": 1},
        ]
        with self.assertRaises(ValueError):
            se._direct_edit(bad_decisions, entry, timed)

        rew_sb = {
            "source_video": "fixture", "audio_duration": 6.4,
            "beats": [
                {"phrase_id": "1.1", "is_intro": True, "edit_role": "action", "moment": "normal",
                 "audio_start": 0.0, "audio_end": 3.0,
                 "clips": [{"start": 146.0, "end": 152.0, "focus": 149.0}]},
                {"phrase_id": "2.1", "is_intro": True, "edit_role": "reaction", "moment": "normal",
                 "audio_start": 3.1, "audio_end": 6.2,
                 "clips": [{"start": 40.0, "end": 46.0, "focus": 43.0}]},
            ],
        }
        with self.assertRaises(ValueError):
            _build_shot_plan(rew_sb)


class TestGoldenHourAndAutoPickDec27(unittest.TestCase):
    """Regression tests for restored golden_hour (private test -> VN golden hour schedule) and auto_pick fixes."""

    def test_upload_youtube_clean_golden_hour_schedules_only_when_clean(self):
        import recap_agent as ra
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            video = tdp / "recap.mp4"
            video.write_bytes(b"fake_mp4")
            thumb = tdp / "thumb.jpg"
            thumb.write_bytes(b"fake_jpg")
            raw_up = {
                "video_id": "YT_GOLD_01",
                "url": "https://youtu.be/YT_GOLD_01",
                "studio_url": "https://studio.youtube.com/video/YT_GOLD_01/edit",
                "privacyStatus": "private",
                "privacy_verified": True,
                "channel_verified": True,
                "channel_title": "akame review",
                "verified": True,
            }
            clean_cr = {
                "verdict": "needs_studio_check",
                "processing_state": "succeeded",
                "region_state": "unrestricted",
                "privacy": "private",
                "label": "Đã xử lý xong · Cần xem mục Kiểm tra trong Studio",
            }
            sched_ok = {
                "scheduled": True,
                "verified": True,
                "video_id": "YT_GOLD_01",
                "privacyStatus": "private",
                "publishAt": "2026-12-27T11:30:00Z",
            }
            with patch.object(ra, "_yt_upload_raw", return_value=dict(raw_up)) as m_up, \
                 patch.object(ra, "check_copyright_youtube", return_value=dict(clean_cr)) as m_chk, \
                 patch.object(ra, "schedule_youtube_golden_hour", return_value=dict(sched_ok)) as m_sched, \
                 patch.object(ra, "delete_youtube_video") as m_del:
                res = ra.upload_youtube_clean(
                    video,
                    thumb,
                    title="Test Anime Full",
                    description="desc",
                    tags="anime",
                    privacy="golden_hour",
                    golden_slot="18:30",
                    state_file=tdp / "up_state.json",
                )
                self.assertEqual(m_up.call_count, 1)
                self.assertEqual(m_up.call_args.kwargs["privacy"], "private", "Must ALWAYS upload private first!")
                self.assertEqual(m_chk.call_count, 1)
                self.assertEqual(m_sched.call_count, 1)
                self.assertEqual(m_del.call_count, 0, "Must NEVER auto-delete!")
                self.assertTrue(res["golden_hour_scheduled"])
                self.assertEqual(res["publishAt"], "2026-12-27T11:30:00Z")
                self.assertEqual(res["publish_mode"], "golden_hour")

    def test_upload_youtube_clean_golden_hour_holds_private_on_region_block(self):
        import recap_agent as ra
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            video = tdp / "recap.mp4"
            video.write_bytes(b"fake_mp4")
            thumb = tdp / "thumb.jpg"
            thumb.write_bytes(b"fake_jpg")
            raw_up = {
                "video_id": "YT_BLK_02",
                "url": "https://youtu.be/YT_BLK_02",
                "studio_url": "https://studio.youtube.com/video/YT_BLK_02/edit",
                "privacyStatus": "private",
                "privacy_verified": True,
                "channel_verified": True,
                "verified": True,
            }
            blocked_cr = {
                "verdict": "region_blocked_vn",
                "processing_state": "succeeded",
                "region_state": "blocked_vn",
                "privacy": "private",
                "label": "Giới hạn lãnh thổ: bị chặn xem tại Việt Nam",
            }
            with patch.object(ra, "_yt_upload_raw", return_value=dict(raw_up)), \
                 patch.object(ra, "check_copyright_youtube", return_value=dict(blocked_cr)), \
                 patch.object(ra, "schedule_youtube_golden_hour") as m_sched, \
                 patch.object(ra, "delete_youtube_video") as m_del:
                res = ra.upload_youtube_clean(
                    video,
                    thumb,
                    title="Blocked Anime Full",
                    description="desc",
                    tags="anime",
                    privacy="golden_hour",
                    state_file=tdp / "up_state.json",
                )
                self.assertEqual(m_sched.call_count, 0, "MUST NOT schedule golden hour when region blocked!")
                self.assertEqual(m_del.call_count, 0, "MUST NOT auto-delete on region block!")
                self.assertFalse(res.get("golden_hour_scheduled"))
                self.assertTrue(res.get("golden_hour_skip_reason"))

    def test_yt_uploader_cmd_schedule_puts_publish_at_and_verifies(self):
        import argparse
        import vendor.yt_uploader as ytu

        captured = {}

        class FakeResp:
            def __enter__(self): return self
            def __exit__(self, *a): return False
            def read(self):
                return json.dumps({
                    "id": "YT_SCHED_99",
                    "status": {"privacyStatus": "private", "publishAt": "2026-12-27T11:30:00Z"},
                }).encode("utf-8")

        def fake_urlopen(req, timeout=30):
            captured["url"] = req.full_url
            captured["method"] = req.get_method()
            captured["body"] = json.loads(req.data.decode("utf-8"))
            return FakeResp()

        with patch.object(ytu, "_bootstrap_env_files"), \
             patch.object(ytu, "_get_valid_access_token", return_value="fake_tok"), \
             patch.object(ytu.urllib.request, "urlopen", side_effect=fake_urlopen), \
             patch.object(ytu, "_verify_uploaded_video", return_value={
                 "id": "YT_SCHED_99",
                 "status": {"privacyStatus": "private", "publishAt": "2026-12-27T11:30:00Z"},
             }), \
             patch("builtins.print") as m_print:
            ytu.cmd_schedule(argparse.Namespace(
                video_id="YT_SCHED_99",
                publish_at="2026-12-27T11:30:00Z",
                made_for_kids=False,
            ))
            out = json.loads(m_print.call_args[0][0])
            self.assertEqual(captured["method"], "PUT")
            self.assertIn("videos?part=status", captured["url"])
            self.assertEqual(captured["body"]["status"]["privacyStatus"], "private")
            self.assertEqual(captured["body"]["status"]["publishAt"], "2026-12-27T11:30:00Z")
            self.assertTrue(out["scheduled"] and out["verified"])
            self.assertEqual(out["publishAt"], "2026-12-27T11:30:00Z")

    def test_anime_finder_page2_and_relaxed_seeders_fallback(self):
        import anime_finder as af

        p1_done = [{"id": 1, "title": {"english": "Already Done Show"}, "episodes": 12, "status": "FINISHED", "popularity": 99999}]
        p2_new = [{"id": 2, "title": {"english": "Fresh Hidden Gem"}, "episodes": 12, "status": "FINISHED", "popularity": 80000}]

        def fake_trending(limit=40, *, page=1):
            return p1_done if page == 1 else p2_new

        def fake_find_nyaa(title, ep=1, limit=3):
            # Seeders=3 fails strict min_seeders=5, succeeds on relaxed min_seeders=2 fallback!
            return [{"title": f"{title} - {ep:02d}", "seeders": 3, "magnet": "magnet:?xt=urn:btih:abc"}]

        with patch.object(af, "trending_anime", side_effect=fake_trending) as m_tr, \
             patch.object(af, "find_nyaa", side_effect=fake_find_nyaa), \
             patch.object(af, "_episode_downloadable", return_value=True):
            cands = af.list_hot_anime_candidates(
                skip_titles={"Already Done Show"},
                target_eps=0,
                warning_history=set(),
                max_candidates=4,
            )
            self.assertEqual(m_tr.call_count, 2, "Should scan page 2 when page 1 yields < 4 candidates")
            self.assertEqual(len(cands), 1)
            self.assertEqual(cands[0]["title"], "Fresh Hidden Gem")
            self.assertEqual(cands[0]["ep_end"], 12)


class TestFrameExtractAndTailRecoveryDec28(unittest.TestCase):
    """Regressions for run 52202048123 (ep02.mkv frame_1421725.jpg TimeoutExpired & misclassified network error)."""

    REAL_RUN_ERR = (
        "Command '['ffmpeg', '-y', '-v', 'error', '-i', "
        "'/tmp/akame_cloud1_work/raw/ep02.mkv', '-ss', '1421.475', "
        "'-frames:v', '1', '-threads', '1', '-q:v', '4', "
        "'/tmp/akame_cloud1_work/work/ep02/scene_evidence/beat_25/frame_1421725.jpg']' "
        "timed out after 40 seconds"
    )

    @staticmethod
    def _make_audio_longer_mkv(dst: Path, *, video_sec: int = 6, audio_sec: int = 12) -> None:
        subprocess.run([
            "ffmpeg", "-y", "-v", "error",
            "-f", "lavfi", "-i", f"testsrc2=size=640x360:rate=24:duration={video_sec}",
            "-f", "lavfi", "-i", f"sine=frequency=440:sample_rate=48000:duration={audio_sec}",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", "-g", "24",
            "-c:a", "aac", "-b:a", "96k", str(dst),
        ], check=True, timeout=30)

    def test_probe_media_bounds_and_evidence_sheet_clamp_audio_longer_mkv(self):
        import scene_editor as se
        import video_profile as vp

        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            mkv = td / "ep02.mkv"
            self._make_audio_longer_mkv(mkv, video_sec=6, audio_sec=12)

            bounds = vp.probe_media_bounds(mkv, use_cache=False)
            self.assertTrue(bounds["ok"], bounds)
            self.assertGreaterEqual(bounds["format_duration"], 11.5)
            self.assertIsNotNone(bounds["last_video_pts"])
            self.assertLess(bounds["last_video_pts"], 6.1)
            self.assertGreater(bounds["audio_video_gap_sec"], 5.0)
            self.assertLess(bounds["safe_end_sec"], 6.0)
            self.assertGreater(bounds["safe_end_sec"], 4.5)

            # Verify no bare `-i src -ss` command is ever issued
            seen_cmds = []
            real_run = subprocess.run

            def spy_run(cmd, *args, **kwargs):
                if isinstance(cmd, (list, tuple)) and cmd and cmd[0] == "ffmpeg":
                    seen_cmds.append(list(cmd))
                return real_run(cmd, *args, **kwargs)

            from concurrent.futures import ThreadPoolExecutor
            beat = {"id": 25, "text": "Hành động cuối cảnh", "clips": [[4.2, 11.8]]}
            with ThreadPoolExecutor(max_workers=2) as pool, \
                 patch.object(vp.subprocess, "run", side_effect=spy_run):
                sheet_path = se.evidence_sheet(
                    mkv, [(4.2, 11.8)], 25, td / "ev", pool, ep_num=2, bounds=bounds
                )
            self.assertTrue(vp.is_valid_image_file(sheet_path, min_bytes=500))
            self.assertTrue(seen_cmds, "Expected at least one ffmpeg frame extraction call")
            for cmd in seen_cmds:
                if "-i" in cmd and "-ss" in cmd:
                    self.assertLess(cmd.index("-ss"), cmd.index("-i"), f"Bare -i before -ss detected: {cmd}")

    def test_missing_frame_past_eof_raises_frame_extract_error(self):
        import video_profile as vp

        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            mkv = td / "ep02.mkv"
            self._make_audio_longer_mkv(mkv, video_sec=6, audio_sec=12)
            bounds = vp.probe_media_bounds(mkv, use_cache=False)
            out_jpg = td / "past_eof.jpg"
            with self.assertRaises(vp.FrameExtractError) as ctx:
                vp.extract_video_frame(
                    mkv,
                    9.5,
                    out_jpg,
                    min_ts=8.0,
                    allow_earlier=False,
                    episode=2,
                    bounds=bounds,
                    per_attempt_timeout=5.0,
                    total_timeout=8.0,
                )
            self.assertTrue(ctx.exception.is_eof)
            self.assertEqual(ctx.exception.episode, 2)
            self.assertFalse(out_jpg.exists(), "Must never leave a fake or corrupt image behind")
            self.assertEqual(list(td.glob("*.tmp.jpg")), [])

    def test_timeout_handling_atomic_cleanup_and_honest_classification(self):
        import time
        import recap_agent as ra
        import self_heal as sh
        import video_profile as vp

        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            fake_src = td / "ep02.mkv"
            fake_src.write_bytes(b"stub")
            out_jpg = td / "frame_1421725.jpg"

            calls = {"n": 0}

            def always_timeout(cmd, *args, **kwargs):
                calls["n"] += 1
                raise subprocess.TimeoutExpired(cmd=cmd, timeout=kwargs.get("timeout", 2.0))

            t0 = time.monotonic()
            with patch.object(vp.subprocess, "run", side_effect=always_timeout):
                with self.assertRaises(vp.FrameExtractError) as ctx:
                    vp.extract_video_frame(
                        fake_src,
                        1421.725,
                        out_jpg,
                        per_attempt_timeout=1.5,
                        total_timeout=2.2,
                        episode=2,
                    )
            elapsed = time.monotonic() - t0
            self.assertTrue(ctx.exception.is_timeout)
            self.assertGreaterEqual(calls["n"], 1)
            self.assertLess(elapsed, 6.0, "Must honor total_timeout instead of hanging")
            self.assertFalse(out_jpg.exists())
            self.assertEqual(list(td.glob("*.tmp.jpg")), [])

        # Real error from run 52202048123 must classify as FFmpeg frame_extract (NOT network timeout / Gemini)
        msg_vi = ra.humanize_error_vi(self.REAL_RUN_ERR, "Cắt ghép dựng video")
        self.assertIn("FFmpeg", msg_vi)
        self.assertIn("tập 2", msg_vi)
        self.assertIn("1421.72s", msg_vi)
        self.assertIn("không phải lỗi mạng hay Gemini", msg_vi)
        self.assertNotIn("kết nối quá thời gian chờ", msg_vi)

        diag = sh.classify_error(self.REAL_RUN_ERR)
        self.assertEqual(diag["code"], "frame_extract")
        self.assertTrue(diag["retryable"])
        self.assertIn("FFmpeg", diag["summary"])

    def test_corrupt_jpg_replaced_and_concurrent_writes_atomic(self):
        from concurrent.futures import ThreadPoolExecutor
        import video_profile as vp

        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            mkv = td / "ep02.mkv"
            self._make_audio_longer_mkv(mkv, video_sec=6, audio_sec=8)
            bounds = vp.probe_media_bounds(mkv, use_cache=False)
            out_jpg = td / "shared_frame.jpg"
            # Pre-seed corrupt truncated JPG bytes
            out_jpg.write_bytes(b"\xff\xd8\xff\xe0CORRUPT_TRUNCATED")

            def worker(_i):
                return vp.extract_video_frame(
                    mkv, 2.5, out_jpg, per_attempt_timeout=10.0, total_timeout=20.0, bounds=bounds
                )

            with ThreadPoolExecutor(max_workers=6) as ex:
                results = list(ex.map(worker, range(6)))

            self.assertEqual(len(results), 6)
            self.assertTrue(all(r["ok"] for r in results))
            self.assertTrue(vp.is_valid_image_file(out_jpg, min_bytes=200))
            self.assertEqual(list(td.glob("*.tmp.jpg")), [])

    def test_self_heal_dedupes_repeated_frame_extract_fingerprint(self):
        import self_heal as sh

        fp = sh.error_fingerprint("frame_extract", self.REAL_RUN_ERR)
        self.assertEqual(fp, "frame_extract:ep2:1421.7")

        now = 1_798_450_000.0
        ledger = []
        ok1, used1 = sh.can_auto_retry(
            ledger, "s1", "Full Clearing Another World", now_ts=now,
            min_backoff_sec=0, current_completed_eps=1, error_fp=fp,
        )
        self.assertTrue(ok1)
        self.assertEqual(used1, 0)

        ledger.append({
            "server": "s1",
            "anime": "Full Clearing Another World",
            "completed_eps": 1,
            "ts": now - 600,
            "reason": "frame_extract",
            "error_fingerprint": fp,
        })
        ok2, _ = sh.can_auto_retry(
            ledger, "s1", "Full Clearing Another World", now_ts=now,
            min_backoff_sec=0, current_completed_eps=1, error_fp=fp,
        )
        self.assertFalse(ok2, "Must stop infinite loop on identical frame_extract fingerprint without progress")

        # Advancing completed_eps unlocks retry again
        ok3, _ = sh.can_auto_retry(
            ledger, "s1", "Full Clearing Another World", now_ts=now,
            min_backoff_sec=0, current_completed_eps=2, error_fp=fp,
        )
        self.assertTrue(ok3)

    def test_scene_editor_resume_signature_preserved_after_bounds_clamp(self):
        import hashlib
        import scene_editor as se
        import video_profile as vp

        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            mkv = td / "ep02.mkv"
            self._make_audio_longer_mkv(mkv, video_sec=6, audio_sec=12)

            sb = {
                "title": "Test Show",
                "episode": 2,
                "source_duration": 12.0,
                "beats": [
                    {"id": 1, "text": "Câu mở đầu cảnh đầu.", "clips": [{"start": 0.2, "end": 3.0}]},
                    {"id": 2, "text": "Câu cuối sát biên video.", "clips": [{"start": 3.0, "end": 11.8}]},
                ],
            }
            timed = {
                "1.1": {"phrase_id": "1.1", "audio_dur": 1.5, "audio_file": "a1.wav"},
                "2.1": {"phrase_id": "2.1", "audio_dur": 1.5, "audio_file": "a2.wav"},
            }
            # Simulate an existing scene_progress.json created with unclamped sb["beats"]
            src_sig = se.source_sig(mkv) if hasattr(se, "source_sig") else None
            # Verify signature generated inside match_storyboard stays independent of clamped source_duration
            orig_sigs = []
            real_sp = se._SceneProgress

            class SpyProgress(real_sp):
                def __init__(self, path, signature):
                    orig_sigs.append(signature)
                    super().__init__(path, signature)

            def fake_choose(router, entries, source, folder, pool, subs, timed_d, prompt, **kw):
                out_rows = []
                for n, beat, phrases, wins in entries:
                    a, b = wins[0]
                    out_rows.append({
                        **beat,
                        "text": phrases[0],
                        "phrase_id": f"{n}.1",
                        "clips": [{"start": a, "end": min(b, a + 1.8), "focus": (a + b) / 2.0}],
                        "match_method": "direct",
                    })
                return out_rows, "mock"

            with patch.object(se, "camera_cuts", return_value=[0.0, 2.5, 5.8]), \
                 patch.object(se, "_SceneProgress", SpyProgress), \
                 patch.object(se, "_choose_batch", side_effect=fake_choose):
                res1 = se.match_storyboard(unittest.mock.MagicMock(), sb, mkv, td / "w1", [], timed)
                sb_unclamped = {**sb, "source_duration": 99.0}
                res2 = se.match_storyboard(unittest.mock.MagicMock(), sb_unclamped, mkv, td / "w2", [], timed)
            self.assertEqual(len(orig_sigs), 2)
            self.assertEqual(orig_sigs[0], orig_sigs[1], "Signature must NOT drift when source_duration is clamped")
            self.assertEqual(len(res1["beats"]), 2)
            self.assertEqual(len(res2["beats"]), 2)
            bounds = vp.probe_media_bounds(mkv, use_cache=False)
            self.assertLess(bounds["safe_end_sec"], 6.0)

    def test_verify_rescue_shots_clamps_context_clip_and_focus_to_safe_end(self):
        from concurrent.futures import ThreadPoolExecutor
        from PIL import Image
        import scene_editor as se
        import video_profile as vp

        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            mkv = td / "ep02.mkv"
            self._make_audio_longer_mkv(mkv, video_sec=6, audio_sec=12)
            bounds = vp.probe_media_bounds(mkv, use_cache=False)
            safe_end = bounds["safe_end_sec"]
            self.assertAlmostEqual(safe_end, 5.875, delta=0.05)

            seen_info = {}

            class RowAwareRouter:
                def generate_json(self, prompt, images=None, high_iq=False):
                    seen_info["prompt"] = prompt
                    with Image.open(images[0]) as im:
                        # 1 row = 126 + 20 = 146 px
                        seen_info["rows"] = max(1, im.height // 146)
                    return {
                        "checks": [{
                            "id": "1.1", "matches": True, "rows": list(range(1, seen_info["rows"] + 1)),
                            "visible": "Cảnh kiểm tra nhân vật đứng trong khung cuối hợp lệ.",
                            "key_row": 1, "focus": "late", "role": "action", "moment": "impact",
                        }]
                    }, "mock"

            chosen = [{
                "phrase_id": "1.1",
                "text": "Nhân vật giơ kiếm chuẩn bị ra đòn cuối cùng.",
                "clips": [{"start": 4.0, "end": 9.0}],
                "match_method": "context",
            }]
            with ThreadPoolExecutor(max_workers=2) as pool:
                out = se._verify_rescue_shots(chosen, RowAwareRouter(), mkv, td / "ev", pool, [], ep_num=2, bounds=bounds)
            self.assertEqual(seen_info["rows"], 1)
            self.assertIn("(1 hàng)", seen_info["prompt"])
            self.assertEqual(out[0]["match_method"], "verified_insert")
            self.assertEqual(len(out[0]["clips"]), 1)
            c0 = out[0]["clips"][0]
            self.assertLessEqual(c0["end"], safe_end)
            self.assertAlmostEqual(c0["end"], safe_end, delta=0.01)
            self.assertLessEqual(c0["focus"], c0["end"])
            self.assertGreaterEqual(c0["focus"], c0["start"])
            self.assertAlmostEqual(c0["focus"], 4.0 + (safe_end - 4.0) * 0.84, delta=0.02)

    def test_verify_rescue_shots_two_clips_one_oob_all_oob_and_shortage_no_ai(self):
        from concurrent.futures import ThreadPoolExecutor
        from PIL import Image
        import scene_editor as se
        import video_profile as vp

        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            mkv = td / "ep02.mkv"
            self._make_audio_longer_mkv(mkv, video_sec=6, audio_sec=12)
            bounds = vp.probe_media_bounds(mkv, use_cache=False)

            calls = {"n": 0}

            class OneRowRouter:
                def generate_json(self, prompt, images=None, high_iq=False):
                    calls["n"] += 1
                    with Image.open(images[0]) as im:
                        n_rows = im.height // 146
                    self.assert_rows = n_rows
                    return {
                        "checks": [{
                            "id": "1.1", "matches": True, "rows": list(range(1, n_rows + 1)),
                            "visible": "Hàng duy nhất còn trong giới hạn hình thật.",
                            "key_row": 1, "focus": "middle", "role": "action", "moment": "impact",
                        }]
                    }, "mock"

            # Subcase A: [2,4] + [7,9] -> clamps to 1 valid row [2,4], AI sees 1 row and returns rows=[1] -> PASS
            chosen_mixed = [{
                "phrase_id": "1.1",
                "text": "Hành động diễn ra rõ ràng trong cảnh đầu.",
                "clips": [{"start": 2.0, "end": 4.0}, {"start": 7.0, "end": 9.0}],
                "match_method": "context",
            }]
            router_a = OneRowRouter()
            with ThreadPoolExecutor(max_workers=2) as pool:
                out_a = se._verify_rescue_shots(chosen_mixed, router_a, mkv, td / "ev_a", pool, [], ep_num=2, bounds=bounds)
            self.assertEqual(calls["n"], 1)
            self.assertEqual(router_a.assert_rows, 1)
            self.assertEqual(out_a[0]["clips"][0]["start"], 2.0)
            self.assertEqual(out_a[0]["clips"][0]["end"], 4.0)
            self.assertEqual(len(out_a[0]["clips"]), 1)

            # Subcase B: ALL rows past EOF -> MUST raise FrameExtractError without calling AI or falling back
            calls["n"] = 0
            chosen_all_oob = [{
                "phrase_id": "1.1",
                "text": "Cảnh ngoài cuối video.",
                "clips": [{"start": 7.0, "end": 9.0}, {"start": 10.0, "end": 11.0}],
                "match_method": "context",
            }]
            with ThreadPoolExecutor(max_workers=2) as pool:
                with self.assertRaises(vp.FrameExtractError) as ctx_b:
                    se._verify_rescue_shots(chosen_all_oob, OneRowRouter(), mkv, td / "ev_b", pool, [], ep_num=2, bounds=bounds)
                self.assertTrue(ctx_b.exception.is_eof)
                self.assertEqual(calls["n"], 0, "Must NOT call AI when all windows are past EOF")
                with self.assertRaises(vp.FrameExtractError) as ctx_sheet:
                    se.evidence_sheet(mkv, [(7.0, 9.0)], "oob", td / "ev_sheet", pool, ep_num=2, bounds=bounds)
                self.assertTrue(ctx_sheet.exception.is_eof)

            # Subcase C: Clamped [4.0, 5.875]=1.875s too short for 4.0s audio -> MUST NOT call AI
            calls["n"] = 0
            chosen_short = [{
                "phrase_id": "1.1",
                "text": "Câu dài bốn giây nhưng clip sau khi kẹp chỉ còn chưa tới hai giây.",
                "clips": [{"start": 4.0, "end": 9.0}],
                "match_method": "context",
            }]
            with ThreadPoolExecutor(max_workers=2) as pool:
                with self.assertRaises(vp.FrameExtractError) as ctx_c:
                    se._verify_rescue_shots(
                        chosen_short, OneRowRouter(), mkv, td / "ev_c", pool, [],
                        ep_num=2, bounds=bounds, timed={"1.1": {"audio_dur": 4.0}},
                    )
                self.assertTrue(ctx_c.exception.is_eof)
                self.assertEqual(calls["n"], 0, "Must NOT call AI when clamped clip cannot cover audio duration")

    def test_extract_video_frame_sidecar_cache_bounds_filter_and_source_replace(self):
        import os
        from PIL import Image
        import video_profile as vp

        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            mkv = td / "ep02.mkv"
            self._make_audio_longer_mkv(mkv, video_sec=6, audio_sec=12)
            bounds = vp.probe_media_bounds(mkv, use_cache=False)
            safe_end = bounds["safe_end_sec"]
            dst = td / "shared.jpg"

            # 1) target=8, min_ts=4 -> falls back to safe_end (~5.875)
            r1 = vp.extract_video_frame(mkv, 8.0, dst, min_ts=4.0, allow_earlier=True, bounds=bounds)
            self.assertFalse(r1["cached"])
            self.assertTrue(r1["clamped_eof"])
            self.assertAlmostEqual(r1["used_ts"], safe_end, delta=0.01)

            # 2) Same request -> cache HIT returning ACTUAL fallback used_ts (NOT 8.0!)
            r2 = vp.extract_video_frame(mkv, 8.0, dst, min_ts=4.0, allow_earlier=True, bounds=bounds)
            self.assertTrue(r2["cached"])
            self.assertAlmostEqual(r2["used_ts"], safe_end, delta=0.01)
            self.assertNotAlmostEqual(r2["used_ts"], 8.0, delta=0.1)

            # 3) Stricter min_ts=7 -> MUST reject cached 5.875 frame and raise FrameExtractError!
            with self.assertRaises(vp.FrameExtractError) as ctx_min:
                vp.extract_video_frame(mkv, 8.0, dst, min_ts=7.0, allow_earlier=True, bounds=bounds)
            self.assertTrue(ctx_min.exception.is_eof)

            # 4) Different filter (vf) -> MUST NOT reuse cached JPEG with wrong size!
            dst2 = td / "vf_test.jpg"
            rv1 = vp.extract_video_frame(mkv, 2.5, dst2, vf="scale=224:126", bounds=bounds)
            self.assertFalse(rv1["cached"])
            with Image.open(dst2) as im:
                self.assertEqual(im.size, (224, 126))
            rv2 = vp.extract_video_frame(mkv, 2.5, dst2, vf="scale=320:180", bounds=bounds)
            self.assertFalse(rv2["cached"])
            with Image.open(dst2) as im:
                self.assertEqual(im.size, (320, 180))

            # 5) Same source path overwritten with new content (even preserving mtime!) -> MUST re-extract!
            old_stat = mkv.stat()
            alt_mkv = td / "alt.mkv"
            subprocess.run([
                "ffmpeg", "-y", "-v", "error",
                "-f", "lavfi", "-i", "color=c=red:s=640x360:r=24:duration=6",
                "-f", "lavfi", "-i", "sine=frequency=520:sample_rate=48000:duration=12",
                "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", "-g", "24",
                "-c:a", "aac", "-b:a", "96k", str(alt_mkv),
            ], check=True, timeout=30)
            alt_mkv.replace(mkv)
            os.utime(mkv, ns=(old_stat.st_atime_ns, old_stat.st_mtime_ns))
            new_bounds = vp.probe_media_bounds(mkv, use_cache=True)
            rs = vp.extract_video_frame(mkv, 2.5, dst2, vf="scale=320:180", bounds=new_bounds)
            self.assertFalse(rs["cached"], "Must re-extract when source file content changed at same path")
            with Image.open(dst2) as im:
                r, g, b = im.convert("RGB").getpixel((160, 90))
                self.assertGreater(r, 180)
                self.assertLess(g, 60)

            # 6) Missing sidecar meta -> MUST NOT trust unverified image
            vp._frame_meta_path(dst2).unlink()
            rm = vp.extract_video_frame(mkv, 2.5, dst2, vf="scale=320:180", bounds=new_bounds)
            self.assertFalse(rm["cached"], "Must re-extract when sidecar metadata is missing")
            self.assertTrue(vp._frame_meta_path(dst2).is_file())

    def test_resume_rejects_expired_edit_cache_and_bad_progress_row_keeps_good_beats(self):
        import hashlib
        from local_vision import source_signature
        import scene_editor as se
        import video_profile as vp

        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            mkv = td / "ep02.mkv"
            self._make_audio_longer_mkv(mkv, video_sec=6, audio_sec=12)
            bounds = vp.probe_media_bounds(mkv, use_cache=False)
            safe_end = bounds["safe_end_sec"]

            sb = {
                "title": "Test Show",
                "episode": 2,
                "source_duration": 12.0,
                "beats": [
                    {"id": 1, "text": "Cảnh đầu hoàn toàn hợp lệ.", "clips": [{"start": 0.2, "end": 2.8}]},
                    {"id": 2, "text": "Cảnh sau bị kéo ra quá cuối video.", "clips": [{"start": 3.0, "end": 9.0}]},
                ],
            }
            timed = {
                "1.1": {"phrase_id": "1.1", "audio_dur": 1.6, "audio_file": "a1.wav"},
                "2.1": {"phrase_id": "2.1", "audio_dur": 1.8, "audio_file": "a2.wav"},
            }
            src_sig = source_signature(mkv, 2, se.EDIT_VERSION)
            sig = hashlib.sha256(json.dumps(
                [se.PACE_VERSION, "row-dialogue-v2", se.PRODUCTION_MODEL, se.EDIT_VERSION, src_sig, [], sb["beats"]],
                sort_keys=True, ensure_ascii=False,
            ).encode()).hexdigest()[:20]
            folder = td / "scene_evidence" / sig
            folder.mkdir(parents=True, exist_ok=True)
            # Seed stale edit_0.json containing expired end=9.0 / focus=8.2
            stale_cache = folder / "edit_0.json"
            stale_cache.write_text(json.dumps({"chosen": [
                {"phrase_id": "1.1", "text": "Cảnh đầu hoàn toàn hợp lệ.", "clips": [{"start": 0.2, "end": 2.5, "focus": 1.2}], "match_method": "direct"},
                {"phrase_id": "2.1", "text": "Cảnh sau bị kéo ra quá cuối video.", "clips": [{"start": 3.0, "end": 9.0, "focus": 8.2}], "match_method": "verified_insert"},
            ]}), encoding="utf-8")

            # Seed scene_progress.json: Beat 1 VALID (must restore!), Beat 2 EXPIRED (must be rejected!)
            memo = se._SceneProgress(td / "scene_progress.json", sig)
            e1 = (1, sb["beats"][0], se.narration_phrases(sb["beats"][0]["text"]), [(0.25, 2.75)])
            e2 = (2, sb["beats"][1], se.narration_phrases(sb["beats"][1]["text"]), [(3.05, safe_end)])
            memo.save_chosen(e1, [{
                "phrase_id": "1.1", "text": sb["beats"][0]["text"],
                "clips": [{"start": 0.25, "end": 2.75, "focus": 1.5}], "match_method": "verified_insert",
            }], timed=timed)
            memo.save_chosen(e2, [{
                "phrase_id": "2.1", "text": sb["beats"][1]["text"],
                "clips": [{"start": 3.05, "end": 9.0, "focus": 8.2}], "match_method": "verified_insert",
            }], timed=timed)

            self.assertIsNotNone(memo.restore(e1, timed, safe_end_sec=safe_end))
            self.assertIsNone(memo.restore(e2, timed, safe_end_sec=safe_end))

            asked_ids = []

            class SelectiveRouter:
                def generate_json(self, prompt, images=None, high_iq=False):
                    asked_ids.append(prompt)
                    return {"edits": [{
                        "id": "2.1", "role": "action", "moment": "impact", "key_row": 1,
                        "visible": "Cảnh cuối được chọn lại hợp lệ.",
                        "shots": [{"row": 1, "focus": "middle"}], "support": [],
                    }]}, "mock"

            with patch.object(se, "camera_cuts", return_value=[0.0, 2.8, 5.8]):
                out = se.match_storyboard(SelectiveRouter(), sb, mkv, td, [], timed)
            self.assertEqual(len(out["beats"]), 2)
            # Beat 1 restored from scene_progress (NOT re-asked!), Beat 2 re-matched strictly <= safe_end
            self.assertEqual(len(asked_ids), 1)
            self.assertIn("2.1", asked_ids[0])
            self.assertNotIn("Chỉ trả các mã 1.1", asked_ids[0])
            for beat_row in out["beats"]:
                for c in beat_row["clips"]:
                    self.assertLessEqual(c["end"], safe_end + 1e-3)
                    if "focus" in c:
                        self.assertGreaterEqual(c["focus"], c["start"] - 1e-3)
                        self.assertLessEqual(c["focus"], c["end"] + 1e-3)

    def test_verify_rescue_shots_all_valid_clips_pass_and_same_event_reselect(self):
        from concurrent.futures import ThreadPoolExecutor
        import scene_editor as se
        import video_profile as vp

        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            mkv = td / "ep02.mkv"
            self._make_audio_longer_mkv(mkv, video_sec=6, audio_sec=12)
            bounds = vp.probe_media_bounds(mkv, use_cache=False)

            class TwoRowRouter:
                def generate_json(self, prompt, images=None, high_iq=False):
                    return {
                        "checks": [{
                            "id": "1.1", "matches": True, "rows": [1, 2],
                            "visible": "Hai góc quay nối tiếp hợp lệ trong giới hạn video.",
                            "key_row": 2, "focus": "middle", "role": "action", "moment": "impact",
                        }]
                    }, "mock"

            chosen_ok = [{
                "phrase_id": "1.1",
                "text": "Nhân vật lao tới rồi đỡ đòn đối thủ.",
                "clips": [{"start": 0.4, "end": 2.4}, {"start": 2.6, "end": 5.2}],
                "match_method": "context",
            }]
            with ThreadPoolExecutor(max_workers=2) as pool:
                out = se._verify_rescue_shots(
                    chosen_ok, TwoRowRouter(), mkv, td / "ev_ok", pool, [],
                    ep_num=2, bounds=bounds, timed={"1.1": {"audio_dur": 3.5}},
                )
            self.assertEqual(out[0]["match_method"], "verified_insert")
            self.assertEqual(len(out[0]["clips"]), 2)
            self.assertFalse(out[0]["clips"][0]["key_shot"])
            self.assertTrue(out[0]["clips"][1]["key_shot"])
            self.assertAlmostEqual(out[0]["clips"][1]["focus"], 3.9, delta=0.01)

            # Same-event re-selection inside match_storyboard when initial context clip [4.0, 9.0] is too short after clamp
            sb_re = {
                "title": "Test Reselect",
                "episode": 2,
                "source_duration": 12.0,
                "beats": [{"id": 1, "text": "Câu cần đủ hình hợp lệ trong sự kiện.", "clips": [{"start": 0.2, "end": 5.8}]}],
            }
            timed_re = {"1.1": {"phrase_id": "1.1", "audio_dur": 4.0, "audio_file": "a1.wav"}}

            class ReselectRouter:
                def generate_json(self, prompt, images=None, high_iq=False):
                    return {
                        "checks": [{
                            "id": "1.1", "matches": True, "rows": [1],
                            "visible": "Cảnh đủ thời lượng cùng sự kiện đã xác minh.",
                            "key_row": 1, "focus": "middle", "role": "action", "moment": "impact",
                        }]
                    }, "mock"

            short_ctx = [{
                "phrase_id": "1.1", "text": sb_re["beats"][0]["text"],
                "clips": [{"start": 4.0, "end": 9.0}], "match_method": "context",
            }]
            with patch.object(se, "camera_cuts", return_value=[0.0, 5.8]), \
                 patch.object(se, "_choose_batch", return_value=(short_ctx, "mock")):
                out_re = se.match_storyboard(ReselectRouter(), sb_re, mkv, td / "w_re", [], timed_re)
            self.assertEqual(out_re["beats"][0]["match_method"], "verified_insert")
            c_re = out_re["beats"][0]["clips"][0]
            self.assertLessEqual(c_re["end"], bounds["safe_end_sec"] + 1e-3)
            self.assertGreaterEqual(c_re["end"] - c_re["start"], (4.0 + 0.10) * 0.74 - 1e-6)


class TestStoryboardLengthAndDupRecoveryDec28(unittest.TestCase):
    """Regressions for Spirit Circle Ep 1 (#52290120618 & #52292274926): uniq=False blocking repair, stale total, 78-163s gap, 16-retry cap."""

    @staticmethod
    def _make_16_beat_draft(words_per_beat: int = 56) -> dict:
        beats = []
        # Leave 78s..163s (85s) gap between beat 1 end (78s) and beat 2 start (163s)
        for i in range(16):
            if i == 0:
                cs, ce = 10.0, 44.0
                extra = {"is_intro": True}
            elif i == 1:
                cs, ce = 44.0, 78.0
                extra = {"is_intro": True}
            else:
                cs = 163.0 + (i - 2) * 85.0
                ce = cs + 75.0
                extra = {}
            txt = " ".join(f"tu_{i}_{j}" for j in range(words_per_beat)) + "."
            beats.append({"id": i + 1, "text": txt, "clips": [{"start": cs, "end": ce}], **extra})
        return {"beats": beats}

    def test_split_wide_beats_never_creates_verbatim_duplicates(self):
        import recap_agent as ra

        # Multi-sentence beat splits cleanly into two distinct halves
        ms_beats = [
            {"id": i + 1, "text": f"Mở màn câu thứ nhất của cảnh {i} rất rõ. Sau đó diễn biến thứ hai tại cảnh {i} tiếp nối ngay.", "clips": [{"start": float(i * 60 + 10), "end": float(i * 60 + 55)}]}
            for i in range(16)
        ]
        split_ms = ra._split_wide_beats_layout(ms_beats, target_count=22)
        self.assertEqual(len(split_ms), 22)
        non_empty = [b["text"] for b in split_ms if b["text"].strip()]
        dups, _ = ra._find_duplicate_beat_indices(non_empty)
        self.assertEqual(dups, [], f"Split must never leave verbatim duplicates: {dups}")

        # Single-sentence beat leaves second text empty + needs_rewrite + split_hint_prev (0 duplicates!)
        draft = self._make_16_beat_draft(words_per_beat=56)
        split_ss = ra._split_wide_beats_layout(draft["beats"], target_count=22)
        self.assertEqual(len(split_ss), 22)
        non_empty_ss = [b["text"] for b in split_ss if b["text"].strip()]
        dups_ss, _ = ra._find_duplicate_beat_indices(non_empty_ss)
        self.assertEqual(dups_ss, [])
        rew_slices = [b for b in split_ss if not b["text"].strip()]
        self.assertEqual(len(rew_slices), 6)
        self.assertTrue(all(b.get("split_hint_prev") and b.get("needs_rewrite") for b in rew_slices))

    def test_filter_sub_lines_respects_disjoint_ranges_and_missing_evidence(self):
        import recap_agent as ra

        subs = "\n".join([
            "[20s] Thoại cảnh đầu.",
            "[400s] Thoại GIỮA KHÔNG THUỘC BATCH!",
            "[910s] Thoại cảnh cuối.",
        ])
        out = ra._filter_sub_lines_for_clips(subs, [{"start": 18.0, "end": 30.0}, {"start": 900.0, "end": 920.0}], pad_sec=10.0)
        self.assertIn("[20s]", out)
        self.assertIn("[910s]", out)
        self.assertNotIn("[400s]", out, "Disjoint clip filtering must NOT bridge across the middle gap!")

        # Missing evidence inside clip range must NOT dump unrelated lines from the episode
        empty_ev = ra._filter_sub_lines_for_clips(subs, [{"start": 600.0, "end": 620.0}], pad_sec=10.0)
        self.assertNotIn("[400s]", empty_ev)
        self.assertNotIn("[20s]", empty_ev)
        self.assertIn("Không có thoại gốc", empty_ev)

    def test_spirit_circle_dup_after_split_repairs_targeted_chunks_and_reports_accurate_total(self):
        import recap_agent as ra

        # Repro #52290120618 / #52292274926: 16 beats (~896 words) -> split to 22 beats; Call 1 returns <1000 words with 2 normalized dups!
        data = self._make_16_beat_draft(words_per_beat=56)  # 896 words
        subs = "\n".join(f"[{int(i * 65 + 10)}s] Lời thoại mẫu số {i}." for i in range(22))

        dup_base = " ".join(f"lap_{j}" for j in range(60))
        first_edits = []
        for i in range(22):
            if i in (3, 4):
                # Normalized duplicate (different punctuation/casing/whitespace!); 60w keeps beat 4 above short threshold
                txt = (dup_base + ".") if i == 3 else (dup_base.upper() + "!!")
            else:
                txt = " ".join(f"b{i}_{j}" for j in range(40)) + "."
            first_edits.append({"id": i + 1, "text": txt})

        # Pass A fixes ONLY beat 5 (the duplicate of beat 4, keeping beat 4 untouched!)
        seen_prompts = []

        def fake_gen(prompt, **kwargs):
            seen_prompts.append(prompt)
            if len(seen_prompts) == 1:
                return {"edits": first_edits}, "mock"
            if len(seen_prompts) == 2:
                # Pass A dup-fix chunk
                self.assertIn("TRÙNG với đoạn 4", prompt)
                return {"edits": [{"id": 5, "text": " ".join(f"fix5_{j}" for j in range(62)) + "."}]}, "mock"
            if len(seen_prompts) == 3:
                # Pass B short expansion chunk (6 shortest beats)
                return {"edits": [{"id": i, "text": " ".join(f"exp_{i}_{j}" for j in range(68)) + "."} for i in range(1, 23)]}, "mock"
            return {"edits": []}, "mock"

        mock_r = unittest.mock.Mock()
        mock_r.generate_json.side_effect = fake_gen
        with tempfile.TemporaryDirectory() as tmp:
            dp = Path(tmp) / "storyboard_draft.json"
            ra._ensure_story_length(mock_r, data, subs, [], draft_path=dp)
            self.assertEqual(len(data["beats"]), 22)
            total_now = sum(len(b["text"].split()) for b in data["beats"])
            self.assertGreaterEqual(total_now, 1000)
            dups_after, _ = ra._find_duplicate_beat_indices([b["text"] for b in data["beats"]])
            self.assertEqual(dups_after, [])
            # Verify beat 4 (original good copy) was preserved untouched through both Pass A and Pass B!
            self.assertTrue(data["beats"][3]["text"].startswith("lap_0"))
            self.assertTrue(dp.is_file())

        # Unrecoverable duplicate draft must log ACTUAL new_total (NOT stale pre-call total) & raise StoryboardDraftError!
        data_bad = self._make_16_beat_draft(words_per_beat=56)  # 896 words
        still_dup = [{"id": i + 1, "text": (dup_base + ".") if i in (3, 4) else " ".join(f"u{i}_{j}" for j in range(40)) + "."} for i in range(22)]
        mock_bad = unittest.mock.Mock()
        mock_bad.generate_json.side_effect = [({"edits": still_dup}, "mock"), ({"edits": [{"id": 5, "text": dup_base.upper() + "!"}]}, "mock")]
        with self.assertRaises(ra.StoryboardDraftError) as ctx:
            ra._ensure_story_length(mock_bad, data_bad, subs, [])
        self.assertEqual(ctx.exception.state, "storyboard_invalid")
        self.assertEqual(ctx.exception.reason_code, "duplicate_beats")
        self.assertEqual(ctx.exception.word_count, sum(len(e["text"].split()) for e in still_dup))
        self.assertNotEqual(ctx.exception.word_count, 896)
        self.assertEqual(ctx.exception.duplicate_ids, [5])

    def test_normalize_bad_ids_and_mid_repair_api_interruption_saves_draft(self):
        import recap_agent as ra

        raw = {"beats": [
            {"id": 99, "text": "Cảnh một hợp lệ", "clips": [{"start": 10.0, "end": 30.0}, {"start": 10.0, "end": 30.0}, {"start": 50.0, "end": 40.0}]},
            {"id": 99, "text": "   ", "clips": [{"start": 30.0, "end": 50.0}]},
            {"id": 2, "text": "Cảnh hai hợp lệ", "clips": [{"start": 30.0, "end": 55.0}]},
        ]}
        norm = ra._normalize_storyboard(raw, require_intro=True)
        self.assertEqual([b["id"] for b in norm["beats"]], [1, 2])
        self.assertEqual(len(norm["beats"][0]["clips"]), 1)

        # Bad/missing/extra IDs raise StoryboardDraftError with exact diagnostics
        data_id = self._make_16_beat_draft(words_per_beat=56)
        mock_id = unittest.mock.Mock()
        mock_id.generate_json.return_value = ({"edits": [{"id": 1, "text": "a."}, {"id": 99, "text": "b."}]}, "mock")
        with self.assertRaises(ra.StoryboardDraftError) as ctx_id:
            ra._ensure_story_length(mock_id, data_id, "thoại", [])
        self.assertEqual(ctx_id.exception.reason_code, "bad_shape")
        self.assertIn(2, ctx_id.exception.missing_ids)
        self.assertIn(99, ctx_id.exception.extra_ids)

        # Mid-repair 429 API outage preserves improved chunk draft and propagates real 429 (NOT StoryboardDraftError!)
        data_mid = {"beats": [{"id": i + 1, "text": " ".join(f"s{i}_{j}" for j in range(36)) + ".", "clips": [{"start": i * 50 + 10, "end": i * 50 + 45}]} for i in range(20)]}
        first_unique = [{"id": i + 1, "text": " ".join(f"g{i}_{j}" for j in range(42)) + "."} for i in range(20)]  # 840 > 720 words
        mock_mid = unittest.mock.Mock()
        mock_mid.generate_json.side_effect = [
            ({"edits": first_unique}, "mock"),
            ra.LLMUnavailableError("HTTP 429 quota", state="quota_exhausted", retry_after_sec=60),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            dp = Path(tmp) / "storyboard_draft.json"
            with self.assertRaises(ra.LLMUnavailableError) as ctx_api:
                ra._ensure_story_length(mock_mid, data_mid, "thoại", [], draft_path=dp)
            self.assertNotIsInstance(ctx_api.exception, ra.StoryboardDraftError)
            self.assertEqual(ctx_api.exception.state, "quota_exhausted")
            saved = json.loads(dp.read_text(encoding="utf-8"))
            self.assertEqual(sum(len(b["text"].split()) for b in saved["beats"]), 840)

    def test_unmarked_op_ed_gap_check_and_draft_repair_dedupe_and_self_heal_cap(self):
        import recap_agent as ra
        import self_heal as sh

        # 78s..163s (85s): OP with lyrics/no plot dialogue accepted; span with >=5 real spoken cues REJECTED!
        op_subs = "[85s] ♪ Opening theme song ♪\n[120s] ♪ Running in the sky ♪"
        self.assertEqual(ra._validate_unmarked_op_ed([{"start": 78, "end": 163, "reason": "OP opening song"}], 1440.0, op_subs), [(78.0, 163.0)])
        plot_subs = "\n".join(f"[{80 + i * 12}s] Này cậu kia dừng lại mau đi!" for i in range(6))
        self.assertEqual(ra._validate_unmarked_op_ed([{"start": 78, "end": 163, "reason": "OP opening song"}], 1440.0, plot_subs), [])

        # Humanize & self_heal separate storyboard validation errors from 429/network/FFmpeg and cap retries at 2 (NOT 16!)
        err_txt = "StoryboardDraftError: Kịch bản còn 2 đoạn trùng lời (đoạn [5, 12], 968 từ)."
        msg_vi = ra.humanize_error_vi(err_txt, "Viết lời kể")
        self.assertIn("kịch bản lời kể", msg_vi)
        self.assertIn("không phải lỗi 429", msg_vi)
        diag = sh.classify_error(err_txt)
        self.assertEqual(diag["code"], "storyboard_short")
        self.assertIn("2 lần", diag["summary"])

        now = 1_798_460_600.0
        ledger = [
            {"server": "s2", "anime": "Spirit Circle", "completed_eps": 0, "ts": now - 1200, "reason": "storyboard_short"},
            {"server": "s2", "anime": "Spirit Circle", "completed_eps": 0, "ts": now - 600, "reason": "storyboard_short"},
        ]
        ok, used = sh.can_auto_retry(
            ledger, "s2", "Spirit Circle", now_ts=now, min_backoff_sec=0,
            is_paused_resume=True, current_completed_eps=0, error_code="storyboard_short",
        )
        self.assertFalse(ok, "Storyboard errors MUST cap at 2 retries, NOT 16 paused resumes!")
        self.assertEqual(used, 2)

    def test_op_ed_protects_low_dialogue_action_scenes_and_rejects_bare_lists(self):
        import recap_agent as ra

        quiet_subs = "[210s] Thoại sau đó."
        # All 3 user-reproduced false positives MUST return []
        for reason in (
            "speed battle in city",
            "not OP, confirmed fight scene",
            "đây là trận đấu, không phải OP",
            "opening fight sequence",
            "OP",  # no lyric cue and no visual verification — absence of dialogue alone is NOT proof!
        ):
            self.assertEqual(
                ra._validate_unmarked_op_ed([{"start": 78, "end": 163, "reason": reason}], 1440.0, quiet_subs),
                [],
                f"Must protect action scene for reason={reason!r}",
            )
        # Bare list from unverified new AI response MUST be rejected
        self.assertEqual(ra._validate_unmarked_op_ed([[78, 163]], 1440.0, quiet_subs, allow_bare_intervals=False), [])
        # Legacy already-verified saved draft list stays backward compatible
        self.assertEqual(
            ra._validate_unmarked_op_ed([[78, 163]], 1440.0, quiet_subs, allow_bare_intervals=True, require_evidence=False),
            [(78.0, 163.0)],
        )
        # Explicit visual verification OR lyric cues accepted cleanly when negation/plot checks pass
        self.assertEqual(
            ra._validate_unmarked_op_ed(
                [{"start": 78, "end": 163, "reason": "OP/ED credits", "visual_verified": True}],
                1440.0, quiet_subs,
            ),
            [(78.0, 163.0)],
        )
        self.assertEqual(
            ra._validate_unmarked_op_ed(
                [{"start": 78, "end": 163, "reason": "OP/ED credits", "visual_verified": False}],
                1440.0, "[90s] ♪ Opening ♪",
            ),
            [],
        )

    def test_self_heal_structured_classify_and_scene_match_and_wordcount_429(self):
        import self_heal as sh

        # Structured fields win over generic or empty error_detail
        for rc in ("bad_shape", "duplicate_beats", "empty_beats", "too_long", "voice_flags", "too_short", "too_few_beats"):
            d = sh.classify_error(
                "Chi tiết không rõ",
                status_data={"llm_state": "storyboard_invalid", "error_class": "storyboard_draft", "sb_reason_code": rc},
            )
            self.assertEqual(d["code"], "storyboard_short", rc)
            self.assertEqual(d.get("reason_code"), rc)

        # Real raw messages that previously fell into 'unknown' or misclassified as 'llm_429' or 'storyboard_short'
        self.assertEqual(sh.classify_error("Kịch bản lời kể sai định dạng/ID (nhận 2/22)")["code"], "storyboard_short")
        self.assertEqual(sh.classify_error("Kịch bản còn đoạn rỗng sau tách cảnh ([3], 900 từ)")["code"], "storyboard_short")
        self.assertEqual(sh.classify_error("Lời kể quá dài (1890 > 1750 từ)")["code"], "storyboard_short")
        self.assertEqual(sh.classify_error("Lời kể còn 2 đoạn sai giọng kể (1120 từ)")["code"], "storyboard_short")
        self.assertEqual(sh.classify_error("Lời kể còn ngắn (429 < 1000 từ, 22 đoạn)")["code"], "storyboard_short")
        self.assertEqual(sh.classify_error("Tạm dừng: không phải lỗi 429/mạng/FFmpeg")["code"], "unknown")
        self.assertEqual(sh.classify_error("HTTP 429 RESOURCE_EXHAUSTED")["code"], "llm_429")
        # Step 5 scene match MUST NOT become Step 3 storyboard error
        self.assertEqual(sh.classify_error("Chưa xác nhận hình cho cụm 2.1")["code"], "scene_match")

    def test_self_heal_storyboard_retry_budget_scoped_by_error_and_progress(self):
        import self_heal as sh

        now = 1_798_460_600.0
        # 2 prior 429 pauses on ep 0 MUST NOT block a storyboard fix on ep 1 (completed_eps=1)
        ledger_429 = [
            {"server": "s2", "anime": "Spirit Circle", "completed_eps": 0, "ts": now - 1800, "error_class": "llm_429", "reason": "waiting_llm"},
            {"server": "s2", "anime": "Spirit Circle", "completed_eps": 0, "ts": now - 900, "error_class": "llm_429", "reason": "waiting_llm"},
        ]
        ok1, used1 = sh.can_auto_retry(
            ledger_429, "s2", "Spirit Circle", now_ts=now, min_backoff_sec=0,
            is_paused_resume=True, current_completed_eps=1, error_code="storyboard_short",
        )
        self.assertTrue(ok1)
        self.assertEqual(used1, 0)

        # 2 storyboard retries on ep 1 (completed_eps=0) MUST cap at 2/2, yet advancing to completed_eps=1 resets for the new episode!
        ledger_sb = [
            {"server": "s2", "anime": "Spirit Circle", "completed_eps": 0, "ts": now - 1200, "error_class": "storyboard_short", "reason": "waiting_llm"},
            {"server": "s2", "anime": "Spirit Circle", "completed_eps": 0, "ts": now - 600, "error_class": "storyboard_short", "reason": "waiting_llm"},
        ]
        ok_same, used_same = sh.can_auto_retry(
            ledger_sb, "s2", "Spirit Circle", now_ts=now, min_backoff_sec=0,
            is_paused_resume=True, current_completed_eps=0, error_code="storyboard_short",
        )
        self.assertFalse(ok_same)
        self.assertEqual(used_same, 2)
        ok_next, used_next = sh.can_auto_retry(
            ledger_sb, "s2", "Spirit Circle", now_ts=now, min_backoff_sec=0,
            is_paused_resume=True, current_completed_eps=1, error_code="storyboard_short",
        )
        self.assertTrue(ok_next)
        self.assertEqual(used_next, 0)

    def test_ensure_story_length_rejects_overlong_and_empty_and_too_few_beats(self):
        import recap_agent as ra

        # 0 beats rejects immediately without calling AI
        mock_zero = unittest.mock.Mock()
        with self.assertRaises(ra.StoryboardDraftError) as ctx0:
            ra._ensure_story_length(mock_zero, {"beats": []}, "", [])
        self.assertEqual(ctx0.exception.reason_code, "empty_beats")
        mock_zero.generate_json.assert_not_called()

        # >1750 words (24 beats * 79 words = 1896) MUST NOT early-return — must send condense prompt and shrink!
        over_data = {
            "beats": [
                {"id": i + 1, "text": " ".join(f"w{i}_{j}" for j in range(79)) + ".", "clips": [{"start": i * 50 + 5, "end": i * 50 + 45}]}
                for i in range(24)
            ]
        }
        seen = []

        def fake_condense(prompt, **kwargs):
            seen.append(prompt)
            return {"edits": [{"id": i + 1, "text": " ".join(f"c{i}_{j}" for j in range(58)) + "."} for i in range(24)]}, "mock"

        mock_over = unittest.mock.Mock()
        mock_over.generate_json.side_effect = fake_condense
        ra._ensure_story_length(mock_over, over_data, "[10s] Thoại.", [])
        self.assertEqual(len(seen), 1)
        self.assertIn("quá dài", seen[0])
        self.assertIn("rút gọn", seen[0])
        self.assertNotIn("mở rộng", seen[0])
        new_wc = sum(len(b["text"].split()) for b in over_data["beats"])
        self.assertTrue(1200 <= new_wc <= 1750, new_wc)

        # Too few unsplittable beats (<14) must reject with too_few_beats even if word count >= 1000
        tiny_clips_data = {
            "beats": [
                {"id": i + 1, "text": " ".join(f"t{i}_{j}" for j in range(84)) + ".", "clips": [{"start": i * 10 + 1, "end": i * 10 + 9}]}
                for i in range(12)
            ]
        }
        mock_few = unittest.mock.Mock()
        mock_few.generate_json.return_value = ({"edits": [{"id": i + 1, "text": " ".join(f"k{i}_{j}" for j in range(84)) + "."} for i in range(12)]}, "mock")
        with self.assertRaises(ra.StoryboardDraftError) as ctx_few:
            ra._ensure_story_length(mock_few, tiny_clips_data, "[5s] Thoại.", [])
        self.assertEqual(ctx_few.exception.reason_code, "too_few_beats")

    def test_cloud_status_reporter_accepts_frame_extract_kwargs(self):
        import agent

        rep = agent._CloudStatusReporter("Spirit Circle", 7, 1, 7, publish_mode="private")
        rep.token = ""
        rep.repo = ""
        rep.update(
            "Lỗi tách khung hình",
            status="error",
            phase="error",
            error="Lỗi",
            error_summary="Lỗi",
            error_detail="detail",
            error_class="frame_extract",
            failed_ep=1,
            failed_timestamp=168.0,
            failed_source="ep01.mkv",
            ffmpeg_stderr="boom",
        )
        self.assertEqual(rep.state["error_class"], "frame_extract")
        self.assertEqual(rep.state["failed_ep"], 1)
        self.assertEqual(rep.state["failed_timestamp"], 168.0)
        self.assertEqual(rep.state["failed_source"], "ep01.mkv")
        self.assertEqual(rep.state["ffmpeg_stderr"], "boom")

    def test_verify_op_ed_frames_uses_real_extract_video_frame_signature(self):
        import recap_agent as ra
        import video_profile as vp

        called = []

        def fake_extract(source, target_sec, out_path, *, vf="", quality=None, min_ts=0.0, min_bytes=128, bounds=None, **kw):
            called.append((target_sec, vf, quality, min_ts, min_bytes, bounds))
            Path(out_path).write_bytes(b"\xff\xd8\xff" + b"\x00" * 1200)
            return {"used_ts": target_sec}

        mock_r = unittest.mock.Mock()
        mock_r.generate_json.return_value = ({"is_op_ed": True, "is_story_action": False, "reason": "OP opening credits"}, "mock")
        with tempfile.TemporaryDirectory() as tmp:
            fake_vid = Path(tmp) / "ep01.mkv"
            fake_vid.write_bytes(b"vid")
            with unittest.mock.patch.object(vp, "extract_video_frame", side_effect=fake_extract):
                ok, rsn = ra._verify_op_ed_frames(mock_r, fake_vid, 78.0, 163.0, 1440.0, cache_dir=Path(tmp) / "frames")
        self.assertTrue(ok, rsn)
        self.assertEqual(len(called), 3)
        self.assertEqual(called[0][1], "scale=480:-2")
        self.assertEqual(called[0][5], {"safe_end_sec": 163.0})

    def test_verify_rescue_shots_handles_rounding_ms_and_mid_episode_non_eof(self):
        import scene_editor as se
        from video_profile import FrameExtractError

        # Exact repro of #52296135566 (2.715s vs 2.7158s at 500s) & #52298120273 (3.270s vs 3.2708s at 168s)
        chosen = [
            {"phrase_id": "8.1", "text": "Cảnh đánh nhau.", "match_method": "context", "clips": [{"start": 500.0, "end": 502.715}]},
            {"phrase_id": "3.3", "text": "Cảnh truy đuổi.", "match_method": "context", "clips": [{"start": 168.0, "end": 171.270}]},
        ]
        timed = {
            "8.1": {"audio_dur": 3.57},  # (3.57 + 0.10) * 0.74 = 2.7158s
            "3.3": {"audio_dur": 4.32},  # (4.32 + 0.10) * 0.74 = 3.2708s
        }
        mock_r = unittest.mock.Mock()
        mock_r.generate_json.return_value = (
            {"checks": [
                {"id": "8.1", "matches": True, "rows": [1], "key_row": 1, "focus": "middle", "visible": "Nhân vật lao tới", "role": "action", "moment": "impact"},
                {"id": "3.3", "matches": True, "rows": [1], "key_row": 1, "focus": "middle", "visible": "Nhân vật chạy nhanh", "role": "action", "moment": "impact"},
            ]},
            "mock",
        )
        with tempfile.TemporaryDirectory() as tmp:
            fake_vid = Path(tmp) / "ep01.mkv"
            fake_vid.write_bytes(b"vid")
            fake_sheet = Path(tmp) / "sheet.jpg"
            fake_sheet.write_bytes(b"jpg")
            with unittest.mock.patch.object(se, "evidence_sheet", return_value=fake_sheet):
                out = se._verify_rescue_shots(
                    chosen, mock_r, fake_vid, Path(tmp), None, "",
                    ep_num=1, bounds={"safe_end_sec": 1439.94}, timed=timed,
                )
        self.assertEqual(len(out), 2)

        # Genuinely short mid-episode shot (1.50s at 500s when safe_end=1439.94s) MUST raise is_eof=False (NOT EOF!)
        short_chosen = [{"phrase_id": "8.1", "text": "Cảnh ngắn.", "match_method": "context", "clips": [{"start": 500.0, "end": 501.50}]}]
        with tempfile.TemporaryDirectory() as tmp:
            fake_vid = Path(tmp) / "ep01.mkv"
            fake_vid.write_bytes(b"vid")
            with self.assertRaises(FrameExtractError) as ctx_s:
                se._verify_rescue_shots(
                    short_chosen, mock_r, fake_vid, Path(tmp), None, "",
                    ep_num=1, bounds={"safe_end_sec": 1439.94}, timed={"8.1": {"audio_dur": 3.57}},
                )
        self.assertFalse(ctx_s.exception.is_eof)
        self.assertNotIn("kẹp cuối video", str(ctx_s.exception))
        self.assertIn("cùng sự kiện", str(ctx_s.exception))

    def test_vision_repair_shifts_trapped_black_opening_chronologically(self):
        import recap_agent as ra
        import self_heal as sh
        from vendor.recap_builder import _build_shot_plan

        # Exact repro of #52307054938/#52316882283: ep02 00:02 black screen trapping beat 1.1
        # against 4s blackout & tight beat 1.2 (black covers 4.0..8.8s, bright starts at 8.8..25s!)
        with tempfile.TemporaryDirectory() as tmp:
            vid = Path(tmp) / "ep02.mkv"
            vid.write_bytes(b"vid")
            timed_path = Path(tmp) / "storyboard_timed.json"
            timed_sb = {
                "source_video": str(vid),
                "source_duration": 1440.0,
                "audio_duration": 10.2,
                "blackouts": [[0.0, 4.0]],
                "beats": [
                    {
                        "phrase_id": "1.1", "text": "Cảnh mở màn.", "audio_start": 0.0, "audio_end": 4.2, "audio_dur": 4.2,
                        "clips": [{"start": 4.1, "end": 8.9, "focus": 6.5, "key_shot": True}],
                    },
                    {
                        "phrase_id": "1.2", "text": "Cảnh tiếp theo.", "audio_start": 4.3, "audio_end": 9.8, "audio_dur": 5.5,
                        "clips": [{"start": 9.0, "end": 13.6, "focus": 11.3, "key_shot": True}],
                    },
                    {
                        "phrase_id": "1.3", "text": "Cảnh thứ ba.", "audio_start": 9.9, "audio_end": 10.1, "audio_dur": 0.2,
                        "clips": [{"start": 28.0, "end": 34.0, "focus": 31.0, "key_shot": True}],
                    },
                ],
            }
            def fake_blacks(_src, lo, hi, **kw):
                ov_a, ov_b = max(lo, 4.0), min(hi, 8.8)
                return [(ov_a, ov_b)] if ov_b > ov_a else []

            with unittest.mock.patch.object(ra, "_detect_blacks_in_span", side_effect=fake_blacks):
                repaired = ra.repair_vision_rejected_beats(
                    timed_sb, [{"ts": "00:02", "reason": "Màn hình đen kịt"}], vid, timed_path,
                    allow_safety_excise=True,
                )
            self.assertIn("1.1", repaired)
            b1_end = max(c["end"] for c in timed_sb["beats"][0]["clips"])
            b2_start = min(c["start"] for c in timed_sb["beats"][1]["clips"])
            b1_start = min(c["start"] for c in timed_sb["beats"][0]["clips"])
            self.assertGreaterEqual(b1_start, 8.79, f"Must skip black fade-in 4.0..8.8s: {timed_sb['beats'][0]['clips']}")
            self.assertLess(b1_end, b2_start, "Beat 1.1 and 1.2 must remain strictly chronological with zero overlap!")
            plan = _build_shot_plan(timed_sb)
            self.assertTrue(len(plan) >= 3)

        self.assertEqual(sh.classify_error("Tập 2 không đạt kiểm tra hình ảnh (1 lỗi). 00:02 Màn hình đen kịt")["code"], "visual_qa")
        self.assertEqual(sh.classify_error("err", status_data={"llm_state": "vision_rejected"})["code"], "visual_qa")

    def test_opening_storytelling_upgrade_and_leadin_preservation(self):
        """Offline storytelling tests using Dark Summoner strictly as test-description data (not live video)."""
        import recap_agent as ra

        # 0) Production prompts must stay generic — zero hardcoded Dark Summoner names/plotlines.
        for prod_txt in (ra.STORY_RULES, ra.STORYBOARD_SYSTEM):
            for banned_tok in ("Dark Summoner", "Haru", "Eury", "Amona", "Roni", "Imp"):
                self.assertNotIn(banned_tok, prod_txt)

        def _make_full_sb(beat_texts: list[str], *, first_start: float = 4.0, is_opening: bool = True):
            beats = []
            # Beat 1 and 2 cover pre-OP opening lead-in -> encounter -> reaction -> consequence
            if len(beat_texts) >= 1:
                beats.append({
                    "is_intro": is_opening,
                    "text": beat_texts[0],
                    "clips": [{"start": first_start, "end": 28.0}],
                })
            if len(beat_texts) >= 2:
                beats.append({
                    "is_intro": is_opening,
                    "text": beat_texts[1],
                    "clips": [{"start": 28.0, "end": 54.0}],
                })
            t = 148.0
            for k in range(2, len(beat_texts)):
                beats.append({
                    "text": beat_texts[k],
                    "clips": [{"start": round(t, 1), "end": round(t + 34.0, 1)}],
                })
                t += 44.0
            return {"title": "Test Series", "beats": beats}

        bl = [(0.0, 4.0), (55.0, 145.0), (1320.0, 1420.0)]
        filler = (
            "Tiếng gió rít qua cánh rừng vắng khi cả đội thận trọng lần theo dấu vết mới trên nền đất ẩm, "
            "giữ đội hình sát nhau để sẵn sàng ứng phó trước mối nguy phía trước."
        )

        # 1) Dark Summoner test-description sequence (good case): progressive orientation -> action-tied roles -> victory vs objection hook.
        ds_good_texts = [
            (
                "Vừa rời khỏi cổng thành, nhóm mạo hiểm do Haru dẫn đầu bỗng đụng độ một con sói khổng lồ chắn ngay lối đi. "
                "Haru lập tức rút kiếm áp sát để giữ chân con thú; ngay lúc Eury giương cung yểm trợ từ phía sau, cô cung thủ liên tục ghìm tên cản nó vùng lên."
            ),
            (
                "Trúng mũi tên nhưng con sói vẫn gầm gừ đứng vững khiến cả nhóm khựng lại. "
                "Chớp thời cơ, Amona vội gọi con tiểu quỷ Imp lao thẳng vào trận; một tia sét giáng xuống đánh gục con thú lớn ngay trước mắt mọi người."
            ),
            (
                "Nhìn con sói nằm bất động, Haru mừng rỡ lao tới ôm chầm lấy Amona để cảm ơn. "
                "Thế nhưng Roni lại đứng tách ra phản đối việc đi chung đội — lúc này anh thần quan tập sự mới nói thẳng mình không thể chấp nhận chuyện mượn sức quỷ."
            ),
        ] + [f"Bước sang đoạn {i}, {filler}" for i in range(4, 29)]
        # Make word counts stay comfortably inside 1,000..1,750 while >= 18 beats and natural Vietnamese
        ds_good_texts = ds_good_texts[:25]
        ds_sb = ra._normalize_storyboard(_make_full_sb(ds_good_texts, first_start=4.0, is_opening=True), require_intro=True)
        errs_ds = ra.validate_storyboard(ds_sb, duration=1420.0, blackouts=bl, require_intro=True, sub_lines="[6s] Cẩn thận phía trước!\n[10s] Đừng tản ra!")
        self.assertEqual(errs_ds, [], errs_ds)
        audit_ds = ra.audit_narration_quality(ds_sb, is_opening_ep=True)
        self.assertTrue(audit_ds["passed"], audit_ds)
        # Verify progressive order: gate -> wolf -> Haru sword -> Eury bow/archer -> Amona Imp -> lightning -> hug -> Roni objection/novice priest
        joined_open = " ".join(ds_sb["beats"][i]["text"] for i in range(3))
        order_marks = ["cổng thành", "sói khổng lồ", "rút kiếm", "Eury giương cung", "cung thủ", "Amona", "Imp", "sét", "ôm chầm", "Roni", "phản đối", "thần quan tập sự"]
        positions = [joined_open.index(m) for m in order_marks]
        self.assertEqual(positions, sorted(positions), f"Opening progression out of order: {list(zip(order_marks, positions))}")

        # 2) Short skipped opening lead-in (<30s) MUST be caught by validate_storyboard!
        skip_18 = ra._normalize_storyboard(_make_full_sb(ds_good_texts, first_start=22.0, is_opening=True), require_intro=True)
        errs_skip18 = ra.validate_storyboard(skip_18, duration=1420.0, blackouts=bl, require_intro=True)
        self.assertTrue(any("bỏ qua đoạn mở màn" in e for e in errs_skip18), errs_skip18)

        skip_10_spoken = ra._normalize_storyboard(_make_full_sb(ds_good_texts, first_start=14.0, is_opening=True), require_intro=True)
        errs_skip10 = ra.validate_storyboard(
            skip_10_spoken, duration=1420.0, blackouts=bl, require_intro=True,
            sub_lines="[6s] Đi chậm thôi, cổng thành sắp khép rồi.",
        )
        self.assertTrue(any("bỏ qua đoạn mở màn" in e and "câu thoại gốc" in e for e in errs_skip10), errs_skip10)

        # 3) Bad opening narration patterns MUST be flagged by audit_narration_quality.
        def _issue_types(beats, is_opening=True):
            return {x["type"] for x in ra.audit_narration_quality({"beats": beats}, is_opening_ep=is_opening)["issues"]}

        bad_pronoun_direct = [
            {"is_intro": True, "text": "Hắn rút kiếm lao thẳng lên phía trước rồi chém trượt mục tiêu ngay trên bãi đất trống."},
            {"is_intro": True, "text": "Ngay sau đó cả nhóm vội lùi lại để giữ khoảng cách an toàn."},
            {"text": "Từ phía sau, người bạn mới kịp chạy tới đỡ đòn và kéo cả đội rút vào bụi cây."},
        ]
        self.assertIn("ambiguous_opening_pronoun", _issue_types(bad_pronoun_direct))

        bad_pronoun_after_lead = [
            {"is_intro": True, "text": "Ngoài cổng thành, cậu ta và cô ấy bất ngờ bị bao vây bởi một bầy thú lớn."},
            {"is_intro": True, "text": "Không còn lối thoát nào khác, họ đành bám sát nhau chờ cơ hội phản công."},
        ]
        self.assertIn("ambiguous_opening_pronoun", _issue_types(bad_pronoun_after_lead))

        bad_cast_list = [
            {"is_intro": True, "text": "Nhóm gồm Haru là kiếm sĩ, Eury là cung thủ, Amona là pháp sư và Roni là thần quan tập sự."},
            {"is_intro": True, "text": "Hôm nay cả nhóm bắt đầu lên đường rời khỏi thị trấn biên giới để tìm kiếm nhiệm vụ mới."},
        ]
        self.assertIn("cast_list_opening", _issue_types(bad_cast_list))

        bad_name_is = [
            {"is_intro": True, "text": "Mở đầu là ba người bạn đồng hành trong đội tuần tra vùng biên. Cậu tên là Kaito, cô tên là Rin."},
            {"is_intro": True, "text": "Cả hai cùng nhau bước qua cây cầu đá trước khi trời tối hẳn."},
        ]
        self.assertIn("cast_list_opening", _issue_types(bad_name_is))

        bad_naongo = [
            {"is_intro": True, "text": "Đêm đó cậu học trò đi trực kho cũ, nào ngờ cửa sổ lại bật mở giữa trời lặng gió."},
            {"is_intro": True, "text": "Cậu vội soi đèn vào góc phòng, nào ngờ bên trong lại có dấu chân bùn mới tinh."},
            {"text": "Cuối cùng cậu quyết định lần theo dấu chân chạy ra ngoài sân trường vắng lặng."},
        ]
        self.assertIn("overused_twist_word", _issue_types(bad_naongo))

        bad_hollow = [
            {"is_intro": True, "text": "Giữa sân trường vắng vẻ, một bí mật động trời sắp sửa khiến không ai có thể ngờ tới."},
            {"is_intro": True, "text": "Không thể tin nổi chuyện gì sắp xảy ra khi cánh cửa phòng thí nghiệm từ từ hé mở."},
        ]
        self.assertIn("hollow_hook", _issue_types(bad_hollow))

        bad_rewind = [
            {"is_intro": True, "text": "Giữa bãi đất hoang, nhóm mạo hiểm cuối cùng cũng thắng và đã hạ gục con quái thú khổng lồ."},
            {"is_intro": True, "text": "Quay lại lúc trước đó vài phút, cả đội vẫn còn đang loay hoay bước qua cánh cổng thành."},
        ]
        self.assertIn("opening_climax_rewind", _issue_types(bad_rewind))

        bad_cont_repeat = [
            {"text": "Mở đầu câu chuyện, nhóm thám hiểm lại tiếp tục men theo con đường đất cũ đi vào rừng."},
            {"text": "Họ dừng chân bên bờ suối khi phát hiện dấu vết lạ trên thân cây."},
        ]
        self.assertIn("repeat_intro_opener", _issue_types(bad_cont_repeat, is_opening=False))

        # 4) Valid edge cases MUST pass cleanly: quiet slice-of-life, mid-action start, and continuation episode.
        quiet_sol = ra._normalize_storyboard(_make_full_sb([
            "Sáng chủ nhật yên ắng ở góc phố nhỏ, Mai mở cửa tiệm bánh cũ rồi cẩn thận lau từng chiếc bàn gỗ bên cạnh khung cửa sổ đầy nắng.",
            "Cô chỉ mong buổi sáng trôi qua nhẹ nhàng như mọi ngày, cho tới khi cậu học sinh hàng xóm lúng túng bước vào với chiếc hộp giấy ướt mưa.",
            "Vì không nỡ để cậu bé đứng ngoài hiên lạnh, Mai vội kéo ghế mời vào trong và pha cho cậu một cốc sữa ấm.",
        ] + [f"Trong buổi chiều {i}, {filler}" for i in range(4, 28)], first_start=4.0, is_opening=True), require_intro=True)
        self.assertEqual(ra.validate_storyboard(quiet_sol, duration=1420.0, blackouts=bl, require_intro=True), [])
        self.assertTrue(ra.audit_narration_quality(quiet_sol, is_opening_ep=True)["passed"])

        mid_action = ra._normalize_storyboard(_make_full_sb([
            "Giữa con hẻm chật hẹp vang tiếng va chạm, kiếm sĩ trẻ Kenji nghiêng người né nhát chém sát mặt rồi bật ngược vào bức tường gạch.",
            "Chưa kịp chạm đất, lưỡi dao thứ hai đã sượt qua vai áo buộc anh phải phóng xuống mái tôn thấp hơn để cắt đuôi kẻ truy sát.",
            "Nhờ vậy Kenji mới kịp nhận ra kẻ tấn công không nhắm vào mạng mình mà đang cố cướp chiếc phong thư niêm phong trong ngực áo.",
        ] + [f"Sau cú né {i}, {filler}" for i in range(4, 28)], first_start=5.5, is_opening=True), require_intro=True)
        self.assertEqual(ra.validate_storyboard(mid_action, duration=1420.0, blackouts=bl, require_intro=True), [])
        self.assertTrue(ra.audit_narration_quality(mid_action, is_opening_ep=True)["passed"])

        cont_ep = ra._normalize_storyboard(_make_full_sb([
            "Hắn vừa bước khỏi con hẻm tối thì đã chạm mặt đội tuần tra đang phong tỏa toàn bộ ngã tư trước mặt.",
            "Thay vì rút vũ khí đối đầu, anh chàng lặng lẽ ném mảnh huy hiệu cũ xuống đất để kéo sự chú ý sang phía khác.",
            "Nhờ khoảnh khắc phân tâm ngắn ngủi ấy, đồng đội anh ở trên mái nhà kịp trượt xuống mở khóa cửa sau cho cả hai rời đi.",
        ] + [f"Tới ngã rẽ {i}, {filler}" for i in range(4, 28)], first_start=4.0, is_opening=False), require_intro=False)
        self.assertEqual(ra.validate_storyboard(cont_ep, duration=1420.0, blackouts=bl, require_intro=False), [])
        self.assertTrue(ra.audit_narration_quality(cont_ep, is_opening_ep=False)["passed"])

        # 5) Rewrite prompt + split layout + sanitize + draft resume + black-frame repair preserve opening lead-in cleanly.
        seen_prompts: list[str] = []

        class FakeRouter:
            def generate_json(self, prompt, system=None, images=None, high_iq=False):
                seen_prompts.append(prompt)
                return ({
                    "edits": [{
                        "id": 1,
                        "text": "Vừa rời khỏi cổng thành, nhóm mạo hiểm do Haru dẫn đầu chạm trán một con sói lớn chắn ngay lối đi phía trước.",
                    }]
                }, "mock")

        rw_sb = {
            "beats": [
                {"is_intro": True, "text": "Vâng, anh em ạ, bộ anime này mở đầu với trận đánh.", "clips": [{"start": 4.0, "end": 26.0}]},
                {"is_intro": True, "text": "Con sói lớn vẫn đứng vững sau mũi tên cản đường.", "clips": [{"start": 26.0, "end": 52.0}]},
            ]
        }
        ra._rewrite_voice(FakeRouter(), rw_sb, [{"start": 6.0, "end": 9.0, "text": "Ra khỏi cổng cẩn thận!"}], ["sheet"])
        self.assertTrue(seen_prompts and "id 1 hoặc 2" in seen_prompts[0])
        self.assertEqual(rw_sb["beats"][0]["clips"], [{"start": 4.0, "end": 26.0}])
        self.assertTrue(rw_sb["beats"][0].get("is_intro"))

        # _split_wide_beats_layout must keep Beat 1-2 is_intro intact
        small_sb = _make_full_sb(ds_good_texts[:12], first_start=4.0, is_opening=True)
        for idx_s in range(2, len(small_sb["beats"])):
            small_sb["beats"][idx_s]["clips"] = [{"start": 150.0 + idx_s * 60.0, "end": 200.0 + idx_s * 60.0}]
        laid = ra._split_wide_beats_layout(small_sb["beats"], target_count=20)
        self.assertTrue(laid[0].get("is_intro") and laid[1].get("is_intro"))
        self.assertEqual(laid[0]["clips"], [{"start": 4.0, "end": 28.0}])

        # _sanitize_storyboard_clips keeps earliest non-blackout start (4.0s)
        san_sb = ra._normalize_storyboard(_make_full_sb(ds_good_texts, first_start=4.0, is_opening=True), require_intro=True)
        ra._sanitize_storyboard_clips(san_sb, duration=1420.0, blackouts=bl, require_intro=True)
        self.assertEqual(san_sb["beats"][0]["clips"][0]["start"], 4.0)

        # Draft fast-path resume restores opening storyboard cleanly with zero AI calls
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            vid = td / "ep01.mkv"
            vid.write_bytes(b"vid")
            (td / "storyboard_draft.json").write_text(json.dumps(ds_sb, ensure_ascii=False), encoding="utf-8")
            (td / "storyboard_context.json").write_text(json.dumps({
                "anime": "Test Series", "episode": 1, "duration": 1420.0, "blackouts": [list(x) for x in bl], "is_opening_ep": True,
            }), encoding="utf-8")
            no_call_router = unittest.mock.Mock()
            no_call_router.generate_json.side_effect = AssertionError("Fast-path draft resume must not call AI!")
            with unittest.mock.patch.object(ra, "probe_media_bounds", return_value={"ok": False}):
                resumed = ra.generate_episode_storyboard(
                    no_call_router, "Test Series", 1, vid, td, prev_summary="",
                )
            self.assertEqual(resumed["beats"][0]["clips"][0]["start"], 4.0)
            self.assertTrue(resumed["beats"][0].get("is_intro"))
            self.assertTrue(resumed["beats"][1].get("is_intro"))
            self.assertFalse(no_call_router.generate_json.called)

            # Black-frame repair on Beat 1 keeps is_intro + opening narration intact and stays out of OP [55, 145]
            timed_path = td / "storyboard_timed.json"
            timed_open = {
                "source_video": str(vid),
                "source_duration": 1420.0,
                "audio_duration": 14.0,
                "blackouts": [list(x) for x in bl],
                "beats": [
                    {"phrase_id": "1.1", "is_intro": True, "text": ds_good_texts[0], "audio_start": 0.0, "audio_end": 5.0, "audio_dur": 5.0,
                     "clips": [{"start": 4.0, "end": 18.0, "focus": 10.0, "key_shot": True}]},
                    {"phrase_id": "2.1", "is_intro": True, "text": ds_good_texts[1], "audio_start": 5.1, "audio_end": 10.0, "audio_dur": 4.9,
                     "clips": [{"start": 20.0, "end": 36.0, "focus": 28.0, "key_shot": True}]},
                    {"phrase_id": "3.1", "text": ds_good_texts[2], "audio_start": 10.1, "audio_end": 14.0, "audio_dur": 3.9,
                     "clips": [{"start": 148.0, "end": 170.0, "focus": 158.0, "key_shot": True}]},
                ],
            }
            def fake_blacks(_src, lo, hi, **kw):
                a, b = max(lo, 4.0), min(hi, 6.2)
                return [(a, b)] if b > a else []

            with unittest.mock.patch.object(ra, "_detect_blacks_in_span", side_effect=fake_blacks):
                rep = ra.repair_vision_rejected_beats(
                    timed_open, [{"ts": "00:01", "reason": "Màn hình đen kịt"}], vid, timed_path,
                    allow_safety_excise=True,
                )
            self.assertIn("1.1", rep)
            self.assertTrue(timed_open["beats"][0].get("is_intro"))
            self.assertEqual(timed_open["beats"][0]["text"], ds_good_texts[0])
            for c in timed_open["beats"][0]["clips"]:
                self.assertGreaterEqual(c["start"], 6.19)
                self.assertFalse(c["start"] < 145.0 and c["end"] > 55.0)

    def test_adult_charm_action_continuity_and_milestone_audit(self):
        """Offline tests for adult_charm (no romance_pair), minor/unknown neutrality, action continuity, & milestone QA."""
        import recap_agent as ra
        import scene_editor as se
        from vendor.recap_builder import _build_shot_plan

        # 0) Prompt coverage sanity (no hardcoded names, keeps 8b2e84ba rules)
        for ptxt in (ra.STORY_RULES, ra.STORYBOARD_SYSTEM):
            self.assertIn("lấy đà -> tung chiêu -> trúng/đỡ/né", ptxt)
            self.assertIn("chưa rõ tuổi", ptxt)
        self.assertIn("featured_adults", ra.STORYBOARD_SYSTEM)

        # 1) Strike spanning 2 narration sentences (shared source row [10.0, 18.0] split at midpoint 14.0)
        entry_split = (
            5,
            {"edit_role": "action", "moment": "impact"},
            ["Cậu vung kiếm lao thẳng vào con quái.", "Lưỡi kiếm quét ngang khiến nó bật lùi."],
            [(10.0, 18.0)],
        )
        raw_split = [
            {"id": "5.1", "role": "action", "moment": "impact", "key_row": 1,
             "visible": "Cậu vung kiếm lao lên.", "shots": [{"row": 1, "focus": "middle"}], "support": []},
            {"id": "5.2", "role": "action", "moment": "impact", "key_row": 1,
             "visible": "Lưỡi kiếm chém trúng khiến con quái bật lùi.", "shots": [{"row": 1, "focus": "late"}], "support": []},
        ]
        timed_split = {"5.1": {"audio_dur": 2.4}, "5.2": {"audio_dur": 2.4}}
        decoded_split = se.decode_edit(raw_split, [entry_split], timed_split)
        decoded_split[0].update(audio_start=0.0, audio_end=2.4, audio_dur=2.4)
        decoded_split[1].update(audio_start=2.5, audio_end=4.9, audio_dur=2.4)
        sb_split = {"source_video": "synth.mkv", "audio_duration": 5.0, "beats": decoded_split}
        se.pace_sequence(sb_split)
        shots_split = _build_shot_plan(sb_split)
        self.assertEqual(len(shots_split), 2)
        seam_gap = shots_split[1]["start"] - shots_split[0]["src_end"]
        self.assertAlmostEqual(seam_gap, 0.0, places=2, msg=f"Action split across 2 sentences must stay seamless: {shots_split}")
        from video_profile import VIDEO_MIN_SHOT_SPEED, VIDEO_PLAYBACK_SPEED
        self.assertTrue(all(s["speed"] <= VIDEO_PLAYBACK_SPEED + 0.002 for s in shots_split))
        ms_split = ra.audit_timeline_milestones(sb_split, shots_split)
        self.assertTrue(ms_split["passed"], ms_split)
        self.assertEqual(ms_split["seam_gaps"], [])

        # Focus guard: if 5.1 focus is very early (10.3s) and take=2.4s, flushing end to 14.0 must NOT hide focus
        sb_early_focus = {
            "source_video": "synth.mkv",
            "audio_duration": 5.0,
            "beats": [
                {"phrase_id": "5.1", "edit_role": "action", "moment": "impact", "audio_start": 0.0, "audio_end": 2.4, "audio_dur": 2.4,
                 "clips": [{"start": 10.0, "end": 14.0, "focus": 10.3, "key_shot": True}]},
                {"phrase_id": "5.2", "edit_role": "action", "moment": "impact", "audio_start": 2.5, "audio_end": 4.9, "audio_dur": 2.4,
                 "clips": [{"start": 14.0, "end": 18.0, "focus": 16.5, "key_shot": True}]},
            ],
        }
        shots_ef = _build_shot_plan(sb_early_focus)
        self.assertTrue(shots_ef[0]["start"] <= 10.3 <= shots_ef[0]["src_end"])
        self.assertTrue(ra.audit_timeline_milestones(sb_early_focus, shots_ef)["passed"])

        # 2) Dodge -> counterattack -> hit/reaction (3 consecutive angles preserved without chopping!)
        combo_row = {
            "phrase_id": "6.1", "edit_role": "action", "moment": "impact",
            "text": "Cô nghiêng người né đòn rồi phản công khiến đối thủ choáng váng.",
            "audio_start": 0.0, "audio_end": 3.3, "audio_dur": 3.3,
            "clips": [
                {"start": 20.0, "end": 20.9, "focus": 20.45, "milestone": "dodge"},
                {"start": 20.9, "end": 22.3, "focus": 21.6, "key_shot": True, "milestone": "counter"},
                {"start": 22.3, "end": 23.3, "focus": 22.8, "reaction_shot": True, "milestone": "reaction"},
            ],
            "must_keep_milestones": [
                {"kind": "dodge", "ts": 20.45},
                {"kind": "counter", "ts": 21.6},
                {"kind": "reaction", "ts": 22.8},
            ],
        }
        sb_combo = {"source_video": "synth.mkv", "audio_duration": 3.3, "beats": [combo_row]}
        se.pace_sequence(sb_combo)
        shots_combo = _build_shot_plan(sb_combo)
        self.assertEqual(len(shots_combo), 3, f"Must keep dodge + counter + reaction angles intact: {shots_combo}")
        self.assertTrue(shots_combo[0]["src_end"] <= shots_combo[1]["start"] + 0.001)
        self.assertTrue(shots_combo[1]["src_end"] <= shots_combo[2]["start"] + 0.001)
        self.assertTrue(all(VIDEO_MIN_SHOT_SPEED <= s["speed"] <= VIDEO_PLAYBACK_SPEED + 0.002 for s in shots_combo))
        self.assertTrue(ra.audit_timeline_milestones(sb_combo, shots_combo)["passed"])

        # 3) Low-dialogue spell-casting synonym & continuity
        for syn in ("spell", "magic", "cast", "chase", "dodge", "counter", "parry"):
            self.assertEqual(se._norm_moment(syn), "impact")
        self.assertEqual(se._norm_moment("entrance"), "reveal")
        spell_entry = (7, {"edit_role": "action", "moment": "impact"}, ["Vòng phép bùng sáng giữa sân đá."], [(30.0, 32.0), (32.0, 35.0)])
        spell_res = se.decode_edit([{
            "id": "7.1", "role": "action", "moment": "spell", "key_row": 2,
            "visible": "Pháp sư giơ trượng dựng vòng sáng rồi phóng tia phép trúng bia đá.",
            "shots": [{"row": 1, "focus": "middle"}, {"row": 2, "focus": "middle"}], "support": [],
        }], [spell_entry], {"7.1": {"audio_dur": 3.0}})
        self.assertEqual(spell_res[0]["moment"], "impact")
        self.assertEqual(len(spell_res[0]["clips"]), 2)

        # 4) Verified adult standout entrance + witty reaction WITHOUT romance_pair
        cast = [
            {"id": 10, "name": {"first": "Linh", "full": "Linh Tran"}, "age": "24"},
            {"id": 11, "name": {"first": "Nam", "full": "Nam Le"}, "age": "16"},
            {"id": 12, "name": {"first": "Bi", "full": "Bi Vu"}, "age": ""},
            {"id": 13, "name": {"first": "Hoa", "full": "Hoa Do"}, "age": "17-22"},
            {"id": 14, "name": {"first": "Minh", "full": "Minh Bui"}, "age": "25"},
            {"id": 15, "name": {"first": "Minh", "full": "Minh Pham"}, "age": "26"},
        ]
        b_adult = {"featured_adults": ["Linh"], "is_intro": True}
        b_minor = {"featured_adults": ["Nam"]}
        b_unknown = {"featured_adults": ["Bi"]}
        b_range = {"featured_adults": ["Hoa"]}
        b_ambig = {"featured_adults": ["Minh"]}
        b_fb = {"featured_adults": ["Linh"], "flashback": True}
        with unittest.mock.patch.object(ra, "_romance_cast", return_value=cast):
            ra._mark_romance_pairs({"beats": [b_adult, b_minor, b_unknown, b_range, b_ambig, b_fb]}, {"anilist_id": 77})
        self.assertEqual(b_adult.get("verified_adults"), ["Linh"])
        self.assertNotIn("adult_pair", b_adult)
        for bad_b in (b_minor, b_unknown, b_range, b_ambig, b_fb):
            self.assertNotIn("verified_adults", bad_b)

        # Scene matching accepts adult_charm for verified adult WITHOUT romance_pair / confirmed_pair
        charm_entry = (8, b_adult, ["Cô vừa bước vào trong chiếc váy đỏ, anh chàng đang nói dở bỗng im bặt."], [(40.0, 44.0), (44.0, 47.0)])
        charm_idx = se._index_rows([{
            "id": "8.1", "role": "reaction", "moment": "adult_charm", "key_row": 1, "reaction_row": 2,
            "visible": "Cô bước vào trong chiếc váy đỏ, anh chàng đối diện đứng hình quên lời.",
            "shots": [{"row": 1, "focus": "middle"}, {"row": 2, "focus": "late"}], "support": [],
        }], [charm_entry])
        self.assertEqual(charm_idx["8.1"]["moment"], "adult_charm")
        self.assertEqual(charm_idx["8.1"]["reaction_row"], 2)
        charm_row = se.decode_edit([charm_idx["8.1"]], [charm_entry], {"8.1": {"audio_dur": 3.0}})[0]
        charm_row.update(audio_start=0.0, audio_end=3.0, audio_dur=3.0)
        self.assertTrue(se.add_reaction_time([charm_row]))
        self.assertEqual(charm_row["hold_extra"], 0.6)

        # Unknown/minor age labeled adult_charm MUST downgrade safely to normal (NOT drop the scene!)
        unk_entry = (9, b_unknown, ["Nhân vật bước vào phòng họp."], [(50.0, 54.0)])
        unk_idx = se._index_rows([{
            "id": "9.1", "role": "setting", "moment": "adult_charm", "key_row": 1,
            "visible": "Nhân vật bước vào phòng và ngồi xuống bàn.",
            "shots": [{"row": 1, "focus": "middle"}], "support": [],
        }], [unk_entry])
        self.assertIn("9.1", unk_idx)
        self.assertEqual(unk_idx["9.1"]["moment"], "normal")
        self.assertIsNone(unk_idx["9.1"]["reaction_row"])

        # _verify_rescue_shots also downgrades adult_charm when beat lacks verified_adults
        with unittest.mock.patch.object(se, "evidence_sheet", return_value="ev.jpg"):
            mock_r = unittest.mock.Mock()
            mock_r.generate_json.return_value = ({
                "id": "9.1", "matches": True, "rows": [1], "key_row": 1,
                "role": "setting", "focus": "middle", "moment": "adult_charm",
                "visible": "Nhân vật bước vào phòng học và mở cửa sổ.",
            }, "mock")
            ver_out = se._verify_rescue_shots([{
                "phrase_id": "9.1", "text": "Nhân vật bước vào phòng học.", "match_method": "context",
                "clips": [{"start": 50.0, "end": 54.0, "focus": 52.0}],
            }], mock_r, "vid", None, None, [])
        self.assertEqual(ver_out[0]["moment"], "normal")

        # 5) Benign clothed-adult style note is NOT excised; genuine minor sexualization stays strictly blocked!
        with tempfile.TemporaryDirectory() as tmp:
            vid = Path(tmp) / "ep01.mkv"
            vid.write_bytes(b"vid")
            sb_vis = {
                "source_video": str(vid), "source_duration": 100.0, "audio_duration": 6.0, "blackouts": [],
                "beats": [
                    {"phrase_id": "1.1", "edit_role": "action", "moment": "adult_charm",
                     "audio_start": 0.0, "audio_end": 6.0, "audio_dur": 6.0,
                     "clips": [{"start": 10.0, "end": 18.0, "focus": 15.0, "key_shot": True}]},
                ],
            }
            with unittest.mock.patch.object(ra, "_detect_blacks_in_span", return_value=[]):
                # Benign clothed red-dress note -> NOT excised!
                self.assertEqual(
                    ra.repair_vision_rejected_beats(
                        sb_vis, [{"ts": "00:02", "reason": "Váy đỏ kín đáo, cảnh thả thính hài hước tự nhiên"}],
                        vid, Path(tmp) / "sb.json", allow_safety_excise=False,
                    ),
                    [],
                )
                self.assertEqual(
                    ra.repair_vision_rejected_beats(
                        sb_vis, [{"ts": "00:02", "reason": "Váy đỏ kín đáo, cảnh thả thính hài hước tự nhiên"}],
                        vid, Path(tmp) / "sb.json", allow_safety_excise=True,
                    ),
                    [],
                )
                # Genuine minor sexualization -> strictly blocked when allow_safety_excise=False
                self.assertEqual(
                    ra.repair_vision_rejected_beats(
                        sb_vis, [{"ts": "00:02", "reason": "Góc máy tình dục hóa nhân vật vị thành niên"}],
                        vid, Path(tmp) / "sb.json", allow_safety_excise=False,
                    ),
                    [],
                )

            # Attempt A trimming leading black [10.0, 12.0] MUST keep key_shot on [12.0, 18.0] (focus=15.0)!
            sb_trim = {
                "source_video": str(vid), "source_duration": 100.0, "audio_duration": 5.0, "blackouts": [],
                "beats": [
                    {"phrase_id": "1.1", "edit_role": "action", "moment": "impact",
                     "audio_start": 0.0, "audio_end": 5.0, "audio_dur": 5.0,
                     "clips": [{"start": 10.0, "end": 18.0, "focus": 15.0, "key_shot": True}]},
                ],
            }
            with unittest.mock.patch.object(ra, "_detect_blacks_in_span", return_value=[(10.0, 12.0)]):
                rep_k = ra.repair_vision_rejected_beats(
                    sb_trim, [{"ts": "00:00", "reason": "Màn hình đen kịt"}],
                    vid, Path(tmp) / "sb_trim.json", allow_safety_excise=True,
                )
            self.assertEqual(rep_k, ["1.1"])
            self.assertTrue(any(c.get("key_shot") for c in sb_trim["beats"][0]["clips"]), sb_trim["beats"][0]["clips"])
            self.assertTrue(ra.audit_timeline_milestones(sb_trim)["passed"])

        # 6) Milestone audit catches lost/out-of-order marks and repair_lost_milestones restores them locally
        good_ref_beat = {
            "phrase_id": "1.1", "edit_role": "action", "moment": "impact",
            "audio_start": 0.0, "audio_end": 4.0, "audio_dur": 4.0,
            "clips": [
                {"start": 10.0, "end": 12.2, "focus": 11.1, "key_shot": True},
                {"start": 12.2, "end": 14.0, "focus": 13.0, "reaction_shot": True},
            ],
        }
        broken_sb = {
            "source_video": "synth.mkv", "audio_duration": 4.0,
            "beats": [{
                **good_ref_beat,
                "clips": [{"start": 10.0, "end": 14.0, "focus": 11.5}],  # key_shot & reaction_shot lost!
            }],
        }
        broken_with_mark = {
            "source_video": "synth.mkv", "audio_duration": 4.0,
            "beats": [{
                **good_ref_beat,
                "clips": [{"start": 10.0, "end": 11.0, "focus": 10.5, "key_shot": True}, {"start": 11.0, "end": 14.0, "focus": 12.5}],
                "must_keep_milestones": [{"kind": "strike", "ts": 11.1}, {"kind": "reaction", "ts": 13.0}],
            }],
        }
        # Flag missing reaction/milestone explicitly
        bad_order_sb = {
            "source_video": "synth.mkv", "audio_duration": 4.0,
            "beats": [{
                **good_ref_beat,
                "clips": [
                    {"start": 12.2, "end": 14.0, "focus": 13.0, "reaction_shot": True},
                    {"start": 10.0, "end": 12.2, "focus": 11.1, "key_shot": True},
                ],
            }],
        }
        bad_audit = ra.audit_timeline_milestones(bad_order_sb)
        self.assertFalse(bad_audit["passed"])
        self.assertTrue(any(i["type"] in ("reaction_before_key", "non_monotonic_cut") for i in bad_audit["issues"]), bad_audit)
        repaired_ms = ra.repair_lost_milestones(bad_order_sb, [good_ref_beat])
        self.assertEqual(repaired_ms, ["1.1"])
        self.assertTrue(ra.audit_timeline_milestones(bad_order_sb)["passed"])

        # Lost milestone check when pace trimmed out a required timestamp
        missing_ms_sb = {
            "source_video": "synth.mkv", "audio_duration": 4.0,
            "beats": [{
                **good_ref_beat,
                "must_keep_milestones": [{"kind": "strike", "ts": 15.5}],
            }],
        }
        miss_audit = ra.audit_timeline_milestones(missing_ms_sb)
        self.assertFalse(miss_audit["passed"])
        self.assertTrue(any(i["type"] == "missing_milestone" for i in miss_audit["issues"]))

    def test_visual_humor_cue_timing_and_neutral_fallback(self):
        """Offline visual-humor tests (Dark Summoner ep2 sample is chat-sourced, NOT independently verified on raw video)."""
        import recap_agent as ra
        import scene_editor as se
        from vendor.recap_builder import _build_shot_plan

        # 0) Zero hardcoded movie names or sample jokes in production code
        for prod_txt in (ra.STORY_RULES, ra.STORYBOARD_SYSTEM, ra._JOKE_EXPLAIN_RE.pattern):
            for tok in ("Dark Summoner", "Haru", "Eury", "Roni", "Amona", "chăn còn ướt", "gõ cửa trước"):
                self.assertNotIn(tok, prod_txt)

        # 1) Chat-sample Dark Summoner ep2 ending (setup -> reunion -> room detail -> short aside after reveal -> tea table)
        good_sample_sb = {
            "beats": [
                {"text": "Haru với Eury vất vả tìm đường cứu đồng đội. Cửa mở ra gặp lại Roni và Amona, trong phòng đã thấy giường đôi, chăn còn ướt."},
                {"text": "Lần sau đi cứu hai người này, chắc phải gõ cửa trước. Vừa bước tiếp ra bàn trà, cả nhóm bắt đầu bàn chuyện hành trình."},
            ]
        }
        self.assertTrue(ra.audit_narration_quality(good_sample_sb, is_opening_ep=False)["passed"])

        # Bad joke explanation / asserting implied detail as fact MUST be flagged
        for bad_line in (
            "Cửa mở ra thấy tấm chăn ướt khai hết rồi.",
            "Điểm hài là đang lo đi cứu mà hóa ra giống làm phiền.",
            "Nói trắng ra là hai người này đã có chuyện riêng với nhau.",
        ):
            res_bad = ra.audit_narration_quality({"beats": [{"text": bad_line}]}, is_opening_ep=False)
            self.assertIn("joke_explanation", {x["type"] for x in res_bad["issues"]}, bad_line)

        # 2) Generic silent visual-humor gag (no dialogue): pose -> cat knocks cup (visual_cue_row) -> short aside
        gag_entry = (
            12,
            {"edit_role": "reaction", "moment": "comedy"},
            ["Gã kiếm sĩ tạo dáng rất ngầu giữa sân trống, rồi con mèo đi ngang hất đổ luôn tách trà. Khí thế vừa dựng lên thế là rơi theo cái tách."],
            [(100.0, 102.0), (102.0, 103.6), (103.6, 105.6)],
        )
        gag_idx = se._index_rows([{
            "id": "12.1", "role": "reaction", "moment": "comedy",
            "key_row": 2, "visual_cue_row": 2, "reaction_row": 3,
            "visible": "Con mèo đi ngang bàn gỗ hất đổ tách trà ngay sau màn tạo dáng nghiêm túc.",
            "shots": [{"row": 1, "focus": "middle"}, {"row": 2, "focus": "early"}, {"row": 3, "focus": "late"}],
            "support": [],
        }], [gag_entry])
        self.assertEqual(gag_idx["12.1"]["visual_cue_row"], 2)
        gag_row = se.decode_edit([gag_idx["12.1"]], [gag_entry], {"12.1": {"audio_dur": 4.2}})[0]
        gag_row.update(audio_start=0.0, audio_end=4.2, audio_dur=4.2)
        self.assertTrue(se.add_reaction_time([gag_row]))
        self.assertEqual(gag_row["hold_extra"], 0.8)
        sb_gag = {"source_video": "synth.mkv", "audio_duration": 5.0, "beats": [gag_row]}
        se.pace_sequence(sb_gag)
        shots_gag = _build_shot_plan(sb_gag)
        cue_sh = next(s for s in shots_gag if s.get("milestone") == "visual_cue")
        rx_sh = next(s for s in shots_gag if s.get("reaction_shot"))
        self.assertGreaterEqual(cue_sh["render_dur"], 0.85)
        self.assertGreaterEqual(rx_sh["timeline_start"] - cue_sh["timeline_start"], 0.85)
        self.assertTrue(ra.audit_timeline_milestones(sb_gag, shots_gag)["passed"])

        # 3) Punchline starts too early (visual_cue visible only 0.55s before punchline!) -> caught & locally delayed!
        early_punch_sb = {
            "source_video": "synth.mkv",
            "audio_duration": 3.05,
            "beats": [
                {
                    "phrase_id": "20.1", "edit_role": "setting", "moment": "comedy",
                    "text": "Cửa mở ra thấy giường đôi, chăn còn ướt.",
                    "audio_start": 0.0, "audio_end": 0.55, "audio_dur": 0.55,
                    "clips": [{"start": 200.0, "end": 202.2, "focus": 200.6, "key_shot": True, "milestone": "visual_cue"}],
                },
                {
                    "phrase_id": "20.2", "edit_role": "reaction", "moment": "comedy",
                    "punchline_of": "20.1",
                    "text": "Lần sau đi cứu chắc phải gõ cửa trước.",
                    "audio_start": 0.55, "audio_end": 3.05, "audio_dur": 2.50,
                    "clips": [{"start": 202.2, "end": 205.5, "focus": 203.8, "reaction_shot": True}],
                },
            ],
        }
        before_ep = ra.audit_timeline_milestones(early_punch_sb)
        self.assertFalse(before_ep["passed"])
        ep_types = {x["type"] for x in before_ep["issues"]}
        self.assertIn("visual_cue_too_brief", ep_types)
        self.assertIn("punchline_before_visual_cue", ep_types)

        fixed_ep = ra.repair_lost_milestones(early_punch_sb)
        self.assertIn("20.1", fixed_ep)
        after_ep = ra.audit_timeline_milestones(early_punch_sb)
        self.assertTrue(after_ep["passed"], after_ep)
        self.assertGreaterEqual(early_punch_sb["beats"][1]["audio_start"], 0.89)

        # 4) Missing visual_cue evidence (not in current or reference beats, no neutral_text) -> drop ungrounded joke beat & pass audit
        no_ev_sb = {
            "source_video": "synth.mkv",
            "audio_duration": 4.0,
            "beats": [
                {
                    "phrase_id": "21.1", "edit_role": "setting", "moment": "normal",
                    "text": "Cửa phòng từ từ mở ra.",
                    "audio_start": 0.0, "audio_end": 1.8, "audio_dur": 1.8,
                    "clips": [{"start": 210.0, "end": 212.5, "focus": 211.2}],
                },
                {
                    "phrase_id": "21.2", "edit_role": "reaction", "moment": "comedy",
                    "punchline_of": "21.1",
                    "text": "Một câu nhận xét cần bằng chứng hình ảnh.",
                    "audio_start": 1.8, "audio_end": 4.0, "audio_dur": 2.2,
                    "clips": [{"start": 212.5, "end": 215.5, "focus": 214.0}],
                },
            ],
        }
        no_ev_audit = ra.audit_timeline_milestones(no_ev_sb)
        self.assertFalse(no_ev_audit["passed"])
        marked = ra.repair_lost_milestones(no_ev_sb)
        self.assertIn("21.2", marked)
        self.assertEqual([b["phrase_id"] for b in no_ev_sb["beats"]], ["21.1"])
        self.assertTrue(ra.audit_timeline_milestones(no_ev_sb)["passed"])

        # 5) Serious/climax scene must NOT joke
        climax_bad = {
            "beats": [
                {"text": "Đồng đội ngã gục hy sinh trong trận chiến, nhìn cảnh đó mà cười xỉu vãi chưởng luôn."},
            ]
        }
        self.assertIn("climax_joke_clash", {x["type"] for x in ra.audit_narration_quality(climax_bad, is_opening_ep=False)["issues"]})


def _make_sine_wav(path: Path, freq_hz: float, dur_sec: float) -> Path:
    """Create a 48kHz mono PCM WAV sine tone using FFmpeg for real audio onset measurement."""
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error",
            "-f", "lavfi", "-i", f"sine=frequency={freq_hz}:sample_rate=48000:duration={dur_sec:.3f}",
            "-ac", "1", "-ar", "48000", "-c:a", "pcm_s16le", str(path),
        ],
        check=True,
        timeout=30,
    )
    return path


def _goertzel_power(samples: list[int], sr: int, freq_hz: float) -> float:
    import math
    k = round(len(samples) * freq_hz / sr)
    w = 2.0 * math.pi * k / len(samples)
    coeff = 2.0 * math.cos(w)
    s_prev = 0.0
    s_prev2 = 0.0
    for x in samples:
        s = x + coeff * s_prev - s_prev2
        s_prev2 = s_prev
        s_prev = s
    return s_prev2 * s_prev2 + s_prev * s_prev - coeff * s_prev * s_prev2


def _measure_tone_onset_and_presence(wav_path: Path, freq_hz: float, *, win_sec: float = 0.02, min_ratio: float = 3.0) -> tuple[float | None, float]:
    """Return (first onset timestamp in sec or None, peak SNR ratio over median noise floor) for freq_hz."""
    import array
    import wave
    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        raw = array.array("h")
        raw.frombytes(wf.readframes(wf.getnframes()))
    mono = raw[::ch]
    win = max(128, int(sr * win_sec))
    powers = []
    for off in range(0, len(mono) - win + 1, win):
        powers.append(_goertzel_power(mono[off : off + win], sr, freq_hz))
    if not powers:
        return None, 0.0
    peak = max(powers)
    # Use overall RMS energy scale so pure silence never falsely triggers
    ref_other = max(1.0, sorted(powers)[len(powers) // 4], (sum(p for p in powers) / len(powers)) * 0.15)
    # Compare target frequency against total broadband frame energy to isolate frequency accurately
    thresh = max(peak * 0.15, 1e10)
    onset = None
    for i, p in enumerate(powers):
        if p >= thresh:
            frame = mono[i * win : (i + 1) * win]
            tot_e = sum(x * x for x in frame) * (len(frame) / 2.0) + 1.0
            if p / tot_e >= 0.20:
                onset = round(i * win_sec, 3)
                break
    return onset, peak / max(1.0, ref_other)


def _tone_present(wav_path: Path, freq_hz: float, *, win_sec: float = 0.02) -> bool:
    import array
    import wave
    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        raw = array.array("h")
        raw.frombytes(wf.readframes(wf.getnframes()))
    mono = raw[::ch]
    win = max(128, int(sr * win_sec))
    for off in range(0, len(mono) - win + 1, win):
        frame = mono[off : off + win]
        tot_e = sum(x * x for x in frame) * (len(frame) / 2.0)
        if tot_e < 1e10:
            continue
        p = _goertzel_power(frame, sr, freq_hz)
        if p / tot_e >= 0.25:
            return True
    return False


class TestAuditFollowupDec28(unittest.TestCase):
    def test_three_beat_continuous_action_chain_zero_seam_gap(self):
        import recap_agent as ra
        import scene_editor as se

        sb = {
            "source_video": "synth.mkv",
            "audio_duration": 6.0,
            "scene_edit_version": 8,
            "beats": [
                {
                    "phrase_id": "1.1", "edit_role": "action", "moment": "impact",
                    "text": "Nhân vật lao lên lấy đà.",
                    "audio_start": 0.0, "audio_end": 2.0, "audio_dur": 2.0,
                    "clips": [{"start": 10.0, "end": 13.0, "focus": 12.0, "key_shot": True}],
                },
                {
                    "phrase_id": "1.2", "edit_role": "action", "moment": "impact",
                    "text": "Tung đòn ngay giữa không trung.",
                    "audio_start": 2.0, "audio_end": 4.0, "audio_dur": 2.0,
                    "clips": [{"start": 13.0, "end": 16.0, "focus": 14.5, "key_shot": True}],
                },
                {
                    "phrase_id": "1.3", "edit_role": "action", "moment": "impact",
                    "text": "Đòn trúng đích đẩy lùi đối thủ.",
                    "audio_start": 4.0, "audio_end": 6.0, "audio_dur": 2.0,
                    "clips": [{"start": 16.0, "end": 19.0, "focus": 17.0, "key_shot": True}],
                },
            ],
        }
        se.pace_sequence(sb)
        shots = ra._build_shot_plan(sb)
        self.assertEqual(len(shots), 3)
        self.assertAlmostEqual(shots[1]["start"] - shots[0]["src_end"], 0.0, places=3)
        self.assertAlmostEqual(shots[2]["start"] - shots[1]["src_end"], 0.0, places=3)
        from video_profile import VIDEO_PLAYBACK_SPEED
        for sh, want_f in zip(shots, (12.0, 14.5, 17.0)):
            self.assertAlmostEqual(sh["speed"], VIDEO_PLAYBACK_SPEED, places=3)
            self.assertLessEqual(sh["start"], want_f + 0.005)
            self.assertGreaterEqual(sh["src_end"], want_f - 0.005)
        audit = ra.audit_timeline_milestones(sb, shots)
        self.assertTrue(audit["passed"], audit)
        self.assertEqual(audit["seam_gaps"], [])

    def test_impossible_action_chain_detects_seam_gap_via_pre_pace_anchors(self):
        import recap_agent as ra
        import scene_editor as se

        sb = {
            "source_video": "synth.mkv",
            "audio_duration": 6.0,
            "scene_edit_version": 8,
            "beats": [
                {
                    "phrase_id": "1.1", "edit_role": "action", "moment": "impact",
                    "text": "Mở đầu pha lao tới.",
                    "audio_start": 0.0, "audio_end": 2.0, "audio_dur": 2.0,
                    "clips": [{"start": 10.0, "end": 13.0, "focus": 10.2, "key_shot": True}],
                },
                {
                    "phrase_id": "1.2", "edit_role": "action", "moment": "impact",
                    "text": "Đoạn nối giữa pha.",
                    "audio_start": 2.0, "audio_end": 4.0, "audio_dur": 2.0,
                    "clips": [{"start": 13.0, "end": 16.0, "focus": 14.5, "key_shot": True}],
                },
                {
                    "phrase_id": "1.3", "edit_role": "action", "moment": "impact",
                    "text": "Cú đánh cuối chạm đất.",
                    "audio_start": 4.0, "audio_end": 6.0, "audio_dur": 2.0,
                    "clips": [{"start": 16.0, "end": 19.0, "focus": 18.8, "key_shot": True}],
                },
            ],
        }
        se.pace_sequence(sb)
        self.assertIn("pre_pace_anchors", sb)
        audit = ra.audit_timeline_milestones(sb)
        self.assertFalse(audit["passed"], audit)
        self.assertTrue(audit["seam_gaps"])
        self.assertIn("action_seam_gap", {x["type"] for x in audit["issues"]})

    def test_stripped_labels_after_pace_caught_by_pre_pace_anchors_and_restored(self):
        import copy
        import recap_agent as ra
        import scene_editor as se

        sb = {
            "source_video": "synth.mkv",
            "audio_duration": 6.0,
            "scene_edit_version": 8,
            "beats": [
                {
                    "phrase_id": "5.1", "edit_role": "action", "moment": "impact",
                    "text": "Đòn đánh chính.",
                    "audio_start": 0.0, "audio_end": 2.2, "audio_dur": 2.2,
                    "clips": [{"start": 40.0, "end": 42.5, "focus": 41.0, "key_shot": True}],
                },
                {
                    "phrase_id": "5.2", "edit_role": "setting", "moment": "comedy",
                    "text": "Chi tiết hiện ra bất ngờ.",
                    "audio_start": 2.2, "audio_end": 4.0, "audio_dur": 1.8,
                    "clips": [{"start": 42.5, "end": 45.0, "focus": 43.0, "milestone": "visual_cue"}],
                },
                {
                    "phrase_id": "5.3", "edit_role": "reaction", "moment": "comedy",
                    "text": "Cả nhóm sững sờ phản ứng.",
                    "audio_start": 4.0, "audio_end": 6.0, "audio_dur": 2.0,
                    "clips": [{"start": 45.0, "end": 47.5, "focus": 46.0, "reaction_shot": True}],
                },
            ],
        }
        ref_beats = copy.deepcopy(sb["beats"])
        se.pace_sequence(sb)
        for b in sb["beats"]:
            for c in b["clips"]:
                c.pop("key_shot", None)
                c.pop("reaction_shot", None)
                c.pop("milestone", None)
        audit = ra.audit_timeline_milestones(sb)
        self.assertFalse(audit["passed"], audit)
        itypes = {x["type"] for x in audit["issues"]}
        self.assertIn("missing_key_shot", itypes)
        self.assertIn("missing_milestone", itypes)
        self.assertIn("missing_reaction_shot", itypes)
        fixed = ra.repair_lost_milestones(sb, reference_beats=ref_beats)
        self.assertTrue({"5.1", "5.2", "5.3"}.issubset(set(fixed)))
        self.assertTrue(ra.audit_timeline_milestones(sb)["passed"])

    def test_punchline_metadata_survives_decode_edit_and_cache_validation(self):
        import scene_editor as se

        beat = {"id": 9, "moment": "comedy", "clips": [{"start": 100.0, "end": 106.0}]}
        phrases = ["Cánh cửa mở ra lộ chi tiết.", "Chắc lần sau phải gõ cửa."]
        windows = [(100.0, 102.5), (102.5, 105.5)]
        entries = [(9, beat, phrases, windows)]
        timed = {
            "9.1": {"audio_dur": 1.8, "phrase_id": "9.1", "text": phrases[0]},
            "9.2": {"audio_dur": 2.0, "phrase_id": "9.2", "text": phrases[1]},
        }
        response = [
            {
                "id": "9.1", "role": "setting", "moment": "comedy",
                "visible": "Cửa mở thấy chi tiết.",
                "shots": [{"row": 1, "focus": "early"}],
                "visual_cue_row": 1,
            },
            {
                "id": "9.2", "role": "reaction", "moment": "comedy",
                "visible": "Hai người khựng lại.",
                "shots": [{"row": 2, "focus": "middle"}],
                "key_row": 2,
                "punchline_of": "9.1",
                "punchline_audio_offset": 1.25,
                "neutral_text": "Hai người cùng bước vào phòng.",
            },
        ]
        indexed = se._index_rows(response, entries)
        self.assertEqual(indexed["9.2"]["punchline_of"], "9.1")
        self.assertEqual(indexed["9.2"]["punchline_audio_offset"], 1.25)
        self.assertEqual(indexed["9.2"]["neutral_text"], "Hai người cùng bước vào phòng.")
        # Direct edit path
        decoded = se.decode_edit(response, entries, timed)
        self.assertEqual(decoded[1]["punchline_of"], "9.1")
        self.assertEqual(decoded[1]["punchline_audio_offset"], 1.25)
        self.assertEqual(decoded[1]["neutral_text"], "Hai người cùng bước vào phòng.")
        # _fit_phrases fallback path preserves all three metadata fields too
        fitted = se._fit_phrases(beat, phrases, [indexed["9.1"], indexed["9.2"]], windows, timed, False)
        self.assertEqual(fitted[1]["punchline_of"], "9.1")
        self.assertEqual(fitted[1]["punchline_audio_offset"], 1.25)
        self.assertEqual(fitted[1]["neutral_text"], "Hai người cùng bước vào phòng.")
        # Cache/resume batch validity preserves fields
        self.assertTrue(se._is_valid_chosen_batch(decoded, entries, timed, safe_end_sec=120.0))

    def test_late_visual_cue_reveal_timestamp_fails_early_punchline(self):
        import recap_agent as ra

        sb = {
            "source_video": "synth.mkv",
            "audio_duration": 2.0,
            "beats": [
                {
                    "phrase_id": "12.1", "edit_role": "setting", "moment": "comedy",
                    "text": "Tới sát cuối cảnh mới lộ chi tiết gây cười.",
                    "punchline_audio_offset": 1.0,
                    "audio_start": 0.0, "audio_end": 2.0, "audio_dur": 2.0,
                    "clips": [{"start": 10.0, "end": 12.0, "focus": 11.8, "milestone": "visual_cue"}],
                },
            ],
        }
        audit = ra.audit_timeline_milestones(sb)
        self.assertFalse(audit["passed"], audit)
        self.assertIn("punchline_before_visual_cue", {x["type"] for x in audit["issues"]})
        self.assertIn("1.80s", " ".join(x["detail"] for x in audit["issues"]))

    def test_real_wav_rebuild_delays_punchline_and_neutralizes_or_drops_joke(self):
        import recap_agent as ra

        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            # Case A: Too-early punchline delayed -> voice_master.wav rebuilt and real 1000Hz onset >= reveal + 0.85s
            wd_a = td / "case_a"
            (wd_a / "tts").mkdir(parents=True)
            w_cue = _make_sine_wav(wd_a / "tts" / "p1.wav", 440.0, 0.55)
            w_pun = _make_sine_wav(wd_a / "tts" / "p2.wav", 1000.0, 1.20)
            sb_a = {
                "source_video": "synth.mkv",
                "audio_duration": 1.83,
                "scene_edit_version": 8,
                "beats": [
                    {
                        "phrase_id": "20.1", "edit_role": "setting", "moment": "comedy",
                        "text": "Cửa mở ra thấy chi tiết bất ngờ.",
                        "audio_file": str(w_cue), "audio_start": 0.0, "audio_end": 0.55, "audio_dur": 0.55,
                        "clips": [{"start": 200.0, "end": 202.2, "focus": 200.6, "key_shot": True, "milestone": "visual_cue"}],
                    },
                    {
                        "phrase_id": "20.2", "edit_role": "reaction", "moment": "comedy",
                        "punchline_of": "20.1",
                        "text": "Câu chốt vui dựa trên hình.",
                        "audio_file": str(w_pun), "audio_start": 0.63, "audio_end": 1.83, "audio_dur": 1.20,
                        "clips": [{"start": 202.2, "end": 205.5, "focus": 203.8, "reaction_shot": True}],
                    },
                ],
            }
            fixed_a = ra.repair_lost_milestones(sb_a, work_dir=wd_a, base_gap=0.08, ep_num=2)
            self.assertIn("20.1", fixed_a)
            self.assertTrue(sb_a.get("_voice_rebuilt"))
            vm_a = wd_a / "voice_master.wav"
            self.assertTrue(vm_a.is_file())
            shots_a = ra._build_shot_plan(sb_a)
            cue_sh_a = next(sh for sh in shots_a if sh["phrase_id"] == "20.1" and sh.get("milestone") == "visual_cue")
            reveal_a = ra._cue_reveal_time(cue_sh_a, 200.6)
            onset_1000, _ = _measure_tone_onset_and_presence(vm_a, 1000.0)
            self.assertIsNotNone(onset_1000)
            self.assertGreaterEqual(onset_1000, reveal_a + 0.85 - 0.04, f"onset={onset_1000}, reveal={reveal_a}")
            self.assertTrue(ra.audit_timeline_milestones(sb_a, shots_a)["passed"])

            # Case B: Missing visual_cue WITH neutral_text -> joke WAV replaced by neutral 660Hz WAV, 1000Hz gone!
            wd_b = td / "case_b"
            (wd_b / "tts").mkdir(parents=True)
            wb1 = _make_sine_wav(wd_b / "tts" / "p1.wav", 440.0, 1.40)
            wb2_joke = _make_sine_wav(wd_b / "tts" / "p2_joke.wav", 1000.0, 1.20)
            wb2_neutral = _make_sine_wav(wd_b / "tts" / "p2_neutral.wav", 660.0, 1.20)
            sb_b = {
                "source_video": "synth.mkv",
                "audio_duration": 2.68,
                "scene_edit_version": 8,
                "beats": [
                    {
                        "phrase_id": "21.1", "edit_role": "setting", "moment": "normal",
                        "text": "Hai người bước vào phòng.",
                        "audio_file": str(wb1), "audio_start": 0.0, "audio_end": 1.40, "audio_dur": 1.40,
                        "clips": [{"start": 210.0, "end": 212.0, "focus": 211.0}],
                    },
                    {
                        "phrase_id": "21.2", "edit_role": "reaction", "moment": "comedy",
                        "punchline_of": "21.1",
                        "text": "Lời đùa không đủ căn cứ.",
                        "neutral_text": "Cả hai cùng nhìn quanh căn phòng yên tĩnh.",
                        "audio_file": str(wb2_joke), "audio_start": 1.48, "audio_end": 2.68, "audio_dur": 1.20,
                        "clips": [{"start": 212.0, "end": 214.0, "focus": 213.0}],
                    },
                ],
            }
            ra.repair_lost_milestones(
                sb_b, work_dir=wd_b, base_gap=0.08, ep_num=2,
                resynth_phrase=lambda _i, _t: wb2_neutral,
            )
            vm_b = wd_b / "voice_master.wav"
            self.assertEqual(sb_b["beats"][1]["text"], "Cả hai cùng nhìn quanh căn phòng yên tĩnh.")
            self.assertNotIn("punchline_of", sb_b["beats"][1])
            self.assertTrue(sb_b.get("_voice_rebuilt"))
            self.assertTrue(_tone_present(vm_b, 660.0))
            self.assertFalse(_tone_present(vm_b, 1000.0))
            self.assertTrue(ra.audit_timeline_milestones(sb_b)["passed"])

            # Case C: Missing visual_cue WITHOUT neutral_text -> standalone joke beat dropped & 1000Hz gone!
            wd_c = td / "case_c"
            (wd_c / "tts").mkdir(parents=True)
            wc1 = _make_sine_wav(wd_c / "tts" / "p1.wav", 440.0, 1.40)
            wc2_joke = _make_sine_wav(wd_c / "tts" / "p2_joke.wav", 1000.0, 1.20)
            sb_c = {
                "source_video": "synth.mkv",
                "audio_duration": 2.68,
                "scene_edit_version": 8,
                "beats": [
                    {
                        "phrase_id": "22.1", "edit_role": "setting", "moment": "normal",
                        "text": "Hai người bước vào phòng.",
                        "audio_file": str(wc1), "audio_start": 0.0, "audio_end": 1.40, "audio_dur": 1.40,
                        "clips": [{"start": 220.0, "end": 222.0, "focus": 221.0}],
                    },
                    {
                        "phrase_id": "22.2", "edit_role": "reaction", "moment": "comedy",
                        "punchline_of": "22.1",
                        "text": "Lời đùa không đủ căn cứ để giữ lại.",
                        "audio_file": str(wc2_joke), "audio_start": 1.48, "audio_end": 2.68, "audio_dur": 1.20,
                        "clips": [{"start": 222.0, "end": 224.0, "focus": 223.0}],
                    },
                ],
            }
            ra.repair_lost_milestones(sb_c, work_dir=wd_c, base_gap=0.08, ep_num=2)
            vm_c = wd_c / "voice_master.wav"
            self.assertEqual([b["phrase_id"] for b in sb_c["beats"]], ["22.1"])
            self.assertTrue(sb_c.get("_voice_rebuilt"))
            self.assertTrue(_tone_present(vm_c, 440.0))
            self.assertFalse(_tone_present(vm_c, 1000.0))
            self.assertTrue(ra.audit_timeline_milestones(sb_c)["passed"])

    def test_custom_range_opening_ep_and_legacy_draft_preserved(self):
        import io
        from contextlib import redirect_stdout
        from unittest.mock import patch
        import recap_agent as ra

        agent_src = Path("agent.py").read_text(encoding="utf-8")
        self.assertNotIn("audit_narration_quality(t_sb, is_opening_ep=(actual_ep == 1", agent_src)
        self.assertIn("is_opening_ep=ep_is_opening", agent_src)

        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            src = td / "ep05.mkv"
            src.write_bytes(b"mock")
            verbs = [
                "mở cổng sân tập", "kiểm tra dây cung", "đọc bảng luật thi", "chọn hướng gió mới",
                "dựng trại tạm ven suối", "vẽ lại bản đồ đồi", "chia cặp trinh sát", "giấu dấu chân bên bụi",
                "lắng nghe tiếng bước xa", "ra hiệu dừng lại ngay", "thả dây thừng xuống hố", "băng qua cầu gỗ cũ",
                "gom củi khô nhóm lửa", "sửa lại khóa balo rách", "đánh dấu gốc cây lớn", "canh chừng ngã rẽ tối",
                "truyền tín hiệu bằng còi", "tập hợp trước cổng đá",
            ]
            beats_18 = [
                {
                    "id": i,
                    "is_intro": i <= 2,
                    "moment": "normal",
                    "text": (
                        f"Ở chặng thứ {i}, nhóm thám hiểm {verbs[i - 1]} ngay cạnh mốc số {i * 7} trên sườn núi phía bắc. "
                        f"Từng thành viên lần lượt đổi vị trí theo thứ tự {i + 2}, giữ khoảng cách an toàn rồi kiểm tra "
                        f"kỹ vật dụng riêng trước khi bước sang khu vực tiếp theo. Không khí càng về trưa càng căng thẳng "
                        f"vì mọi dấu vết tại điểm {i * 11} đều chỉ về một lối đi duy nhất."
                    ),
                    "clips": [{"start": float((i - 1) * 32 + 2), "end": float((i - 1) * 32 + 30)}],
                }
                for i in range(1, 19)
            ]
            (td / "storyboard_context.json").write_text(
                json.dumps({"duration": 720.0, "blackouts": [], "is_opening_ep": False}),
                encoding="utf-8",
            )
            (td / "storyboard_draft.json").write_text(json.dumps({"beats": beats_18}, ensure_ascii=False), encoding="utf-8")
            fake_bounds = {"ok": True, "format_duration": 720.0, "video_duration": 720.0, "safe_end_sec": 720.0, "audio_video_gap_sec": 0.0}
            buf = io.StringIO()
            with patch.object(ra, "probe_media_bounds", return_value=fake_bounds), redirect_stdout(buf):
                sb = ra.generate_episode_storyboard(None, "CustomRangeShow", 5, src, td, prev_summary="", is_opening_ep=True)
            self.assertEqual(sb["is_opening_ep"], False)
            self.assertIn("[DRAFT_LEGACY_AUDIT ep05]", buf.getvalue())
            self.assertTrue((td / "storyboard.json").is_file())

    def test_agent_evaluate_episode_milestones_blocks_and_repairs(self):
        import agent
        import scene_editor as se

        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            mp4 = td / "ep01_final.mp4"
            mp4.write_bytes(b"mp4")
            # 1) Unrecoverable seam gap blocks ms_audit["passed"] -> blocks ep_qa_passed!
            bad_sb = {
                "source_video": "synth.mkv",
                "audio_duration": 6.0,
                "scene_edit_version": 8,
                "beats": [
                    {
                        "phrase_id": "1.1", "edit_role": "action", "moment": "impact",
                        "text": "Đầu pha.", "audio_start": 0.0, "audio_end": 2.0, "audio_dur": 2.0,
                        "clips": [{"start": 10.0, "end": 13.0, "focus": 10.2, "key_shot": True}],
                    },
                    {
                        "phrase_id": "1.2", "edit_role": "action", "moment": "impact",
                        "text": "Giữa pha.", "audio_start": 2.0, "audio_end": 4.0, "audio_dur": 2.0,
                        "clips": [{"start": 13.0, "end": 16.0, "focus": 14.5, "key_shot": True}],
                    },
                    {
                        "phrase_id": "1.3", "edit_role": "action", "moment": "impact",
                        "text": "Cuối pha.", "audio_start": 4.0, "audio_end": 6.0, "audio_dur": 2.0,
                        "clips": [{"start": 16.0, "end": 19.0, "focus": 18.8, "key_shot": True}],
                    },
                ],
            }
            se.pace_sequence(bad_sb)
            ms_bad, did_rr = agent._evaluate_episode_milestones(bad_sb, already_built=False, ep_work=td, ep_mp4=mp4, actual_ep=1)
            self.assertFalse(ms_bad["passed"])
            self.assertFalse(did_rr)

            # 2) Recoverable failure triggers repair, writes storyboard_timed.json, rerenders, and passes!
            rerendered = []
            state = {"calls": 0}
            def _fake_audit(_sb):
                state["calls"] += 1
                return {"passed": state["calls"] > 1, "issues": [] if state["calls"] > 1 else [{"type": "missing_key_shot", "phrase_id": "1.1"}]}
            ms_ok, did_rr2 = agent._evaluate_episode_milestones(
                {"scene_edit_version": 8, "beats": [{"phrase_id": "1.1"}]},
                already_built=False, ep_work=td, ep_mp4=mp4, actual_ep=1,
                render_fn=lambda ep, _w, _m, watermark=None: rerendered.append(ep),
                audit_fn=_fake_audit,
                repair_fn=lambda _sb, **_kw: ["1.1"],
            )
            self.assertTrue(ms_ok["passed"])
            self.assertTrue(did_rr2)
            self.assertEqual(rerendered, [1])
            self.assertTrue((td / "storyboard_timed.json").is_file())
            # 3) already_built skips repair & rerender
            rerendered.clear()
            ms_cached, did_rr3 = agent._evaluate_episode_milestones(
                {"scene_edit_version": 8, "beats": [{"phrase_id": "1.1"}]},
                already_built=True, ep_work=td, ep_mp4=mp4, actual_ep=1,
                render_fn=lambda ep, _w, _m, watermark=None: rerendered.append(ep),
                audit_fn=lambda _sb: {"passed": False, "issues": [{"type": "missing_key_shot"}]},
            )
            self.assertFalse(ms_cached["passed"])
            self.assertFalse(did_rr3)
            self.assertEqual(rerendered, [])
            # 4) Legacy storyboard without scene_edit_version skips cleanly
            ms_legacy, did_rr4 = agent._evaluate_episode_milestones(
                {"beats": [{"phrase_id": "1.1"}]},
                already_built=False, ep_work=td, ep_mp4=mp4, actual_ep=1,
            )
            self.assertTrue(ms_legacy["passed"])
            self.assertTrue(ms_legacy.get("skipped"))
            self.assertFalse(did_rr4)


class TestProdFailuresDec29(unittest.TestCase):
    def test_multiclip_contiguous_action_chain_preserves_seam_and_markers(self):
        import recap_agent as ra
        import scene_editor as se

        # Multi-clip internally contiguous action chain (24.2 has 2 clips, 24.3 has 2 clips touching at 105.0s)
        sb = {
            "source_video": "synth.mkv",
            "audio_duration": 6.0,
            "scene_edit_version": 8,
            "beats": [
                {
                    "phrase_id": "24.2", "edit_role": "action", "moment": "impact",
                    "text": "Lao tới lấy đà rồi tung đòn.",
                    "audio_start": 0.0, "audio_end": 3.0, "audio_dur": 3.0,
                    "clips": [
                        {"start": 100.0, "end": 102.5, "focus": 102.0, "key_shot": True},
                        {"start": 102.5, "end": 105.0, "focus": 104.2, "reaction_shot": True},
                    ],
                },
                {
                    "phrase_id": "24.3", "edit_role": "action", "moment": "impact",
                    "text": "Đòn va chạm đẩy đối thủ bật lùi.",
                    "audio_start": 3.0, "audio_end": 6.0, "audio_dur": 3.0,
                    "clips": [
                        {"start": 105.0, "end": 107.5, "focus": 105.8, "key_shot": True},
                        {"start": 107.5, "end": 110.0, "focus": 108.5},
                    ],
                },
            ],
        }
        se.pace_sequence(sb)
        shots = ra._build_shot_plan(sb)
        s_242 = [x for x in shots if x["phrase_id"] == "24.2"]
        s_243 = [x for x in shots if x["phrase_id"] == "24.3"]
        self.assertAlmostEqual(s_243[0]["start"] - s_242[-1]["src_end"], 0.0, places=3)
        audit = ra.audit_timeline_milestones(sb, shots, verify_source_cuts=False)
        self.assertTrue(audit["passed"], audit)
        self.assertEqual(audit["seam_gaps"], [])

        # Multi-clip beat with non-contiguous internal cut must STILL protect & close touching boundary seam
        sb_nc = {
            "source_video": "synth.mkv",
            "audio_duration": 6.0,
            "scene_edit_version": 8,
            "beats": [
                {
                    "phrase_id": "24.2", "edit_role": "action", "moment": "impact",
                    "text": "Góc nhìn xa rồi áp sát liên tiếp.",
                    "audio_start": 0.0, "audio_end": 3.0, "audio_dur": 3.0,
                    "clips": [
                        {"start": 80.0, "end": 82.0, "focus": 81.0, "key_shot": True},
                        {"start": 102.0, "end": 105.0, "focus": 103.5},
                    ],
                },
                {
                    "phrase_id": "24.3", "edit_role": "action", "moment": "impact",
                    "text": "Tiếp tục cùng cú vung tay liền mạch.",
                    "audio_start": 3.0, "audio_end": 6.0, "audio_dur": 3.0,
                    "clips": [
                        {"start": 105.0, "end": 108.5, "focus": 106.0, "key_shot": True},
                    ],
                },
            ],
        }
        se.pace_sequence(sb_nc)
        shots_nc = ra._build_shot_plan(sb_nc)
        s2 = [x for x in shots_nc if x["phrase_id"] == "24.2"]
        s3 = [x for x in shots_nc if x["phrase_id"] == "24.3"]
        self.assertAlmostEqual(s3[0]["start"] - s2[-1]["src_end"], 0.0, places=3)
        audit_nc = ra.audit_timeline_milestones(sb_nc, shots_nc, verify_source_cuts=False)
        self.assertTrue(audit_nc["passed"], audit_nc)

    def test_action_seam_gap_distinguishes_hard_cut_vs_single_motion_and_bridges_bounded_hold(self):
        import recap_agent as ra
        import scene_editor as se

        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            # 1) Video WITH a genuine hard cut (red -> blue at 6.0s)
            vid_cut = td / "hardcut.mp4"
            subprocess.run([
                "ffmpeg", "-y", "-v", "error",
                "-f", "lavfi", "-i", "color=c=red:s=160x90:r=24:d=6",
                "-f", "lavfi", "-i", "color=c=blue:s=160x90:r=24:d=8",
                "-filter_complex", "[0:v][1:v]concat=n=2:v=1:a=0[v]",
                "-map", "[v]", "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", str(vid_cut),
            ], check=True, timeout=30)
            sb_cut = {
                "source_video": str(vid_cut),
                "audio_duration": 5.0,
                "scene_edit_version": 8,
                "beats": [
                    {
                        "phrase_id": "24.2", "edit_role": "action", "moment": "impact",
                        "text": "Góc lấy đà ban đầu.",
                        "audio_start": 0.0, "audio_end": 2.5, "audio_dur": 2.5,
                        "clips": [{"start": 0.0, "end": 6.0, "focus": 1.2, "key_shot": True}],
                    },
                    {
                        "phrase_id": "24.3", "edit_role": "action", "moment": "impact",
                        "text": "Chuyển góc sang hậu quả cú đánh.",
                        "audio_start": 2.5, "audio_end": 5.0, "audio_dur": 2.5,
                        "clips": [{"start": 6.0, "end": 14.0, "focus": 11.8, "key_shot": True}],
                    },
                ],
            }
            se.pace_sequence(sb_cut)
            aud_cut = ra.audit_timeline_milestones(sb_cut, verify_source_cuts=True)
            self.assertTrue(aud_cut["passed"], aud_cut)
            self.assertEqual(aud_cut["seam_gaps"], [])
            self.assertTrue(aud_cut["justified_cuts"])
            self.assertAlmostEqual(aud_cut["justified_cuts"][0]["cut_ts"], 6.0, delta=0.15)
            self.assertGreaterEqual(aud_cut["justified_cuts"][0]["scene_score"], 0.28)

            # 2) Video WITHOUT any hard cut (continuous testsrc2!) with huge ~8.5s gap MUST still fail strictly!
            vid_nocut = td / "nocut.mp4"
            subprocess.run([
                "ffmpeg", "-y", "-v", "error",
                "-f", "lavfi", "-i", "testsrc2=size=160x90:rate=24:duration=15",
                "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", str(vid_nocut),
            ], check=True, timeout=30)
            sb_huge = {
                "source_video": str(vid_nocut),
                "audio_duration": 5.0,
                "scene_edit_version": 8,
                "beats": [
                    {
                        "phrase_id": "24.2", "edit_role": "action", "moment": "impact",
                        "text": "Đầu chuyển động liên tục.",
                        "audio_start": 0.0, "audio_end": 2.5, "audio_dur": 2.5,
                        "clips": [{"start": 0.0, "end": 6.5, "focus": 1.0, "key_shot": True}],
                    },
                    {
                        "phrase_id": "24.3", "edit_role": "action", "moment": "impact",
                        "text": "Cuối cùng một chuyển động.",
                        "audio_start": 2.5, "audio_end": 5.0, "audio_dur": 2.5,
                        "clips": [{"start": 6.5, "end": 14.0, "focus": 12.6, "key_shot": True}],
                    },
                ],
            }
            se.pace_sequence(sb_huge)
            aud_huge = ra.audit_timeline_milestones(sb_huge, verify_source_cuts=True)
            self.assertFalse(aud_huge["passed"], aud_huge)
            self.assertEqual(aud_huge["justified_cuts"], [])
            self.assertIn("action_seam_gap", {x["type"] for x in aud_huge["issues"]})
            # Refuse to fake-pass or insert 8.5s dead silence
            self.assertEqual(ra.repair_lost_milestones(sb_huge), [])
            self.assertFalse(ra.audit_timeline_milestones(sb_huge, verify_source_cuts=True)["passed"])

            # 3) Recoverable single-motion gap (~2.4s) -> bounded hold_extra + rebuilt voice_master.wav passes with synced tone onset!
            wd_fix = td / "bridge"
            (wd_fix / "tts").mkdir(parents=True)
            w1 = _make_sine_wav(wd_fix / "tts" / "p1.wav", 440.0, 2.0)
            w2 = _make_sine_wav(wd_fix / "tts" / "p2.wav", 1000.0, 2.0)
            sb_rec = {
                "source_video": str(vid_nocut),
                "audio_duration": 4.16,
                "scene_edit_version": 8,
                "beats": [
                    {
                        "phrase_id": "24.2", "edit_role": "action", "moment": "impact",
                        "text": "Lao lên vung kiếm.",
                        "audio_file": str(w1), "audio_start": 0.0, "audio_end": 2.0, "audio_dur": 2.0,
                        "clips": [{"start": 2.0, "end": 6.0, "focus": 2.6, "key_shot": True}],
                    },
                    {
                        "phrase_id": "24.3", "edit_role": "action", "moment": "impact",
                        "text": "Kiếm chạm mục tiêu.",
                        "audio_file": str(w2), "audio_start": 2.08, "audio_end": 4.08, "audio_dur": 2.0,
                        "clips": [{"start": 6.0, "end": 11.0, "focus": 8.6, "key_shot": True}],
                    },
                ],
            }
            ref_rec = json.loads(json.dumps(sb_rec["beats"]))
            (wd_fix / "pre_pace_beats.json").write_text(json.dumps({"version": 1, "beats": ref_rec}), encoding="utf-8")
            se.pace_sequence(sb_rec)
            self.assertFalse(ra.audit_timeline_milestones(sb_rec, verify_source_cuts=True)["passed"])
            fixed = ra.repair_lost_milestones(sb_rec, work_dir=wd_fix, base_gap=0.08, ep_num=3)
            self.assertTrue({"24.2", "24.3"}.issubset(set(fixed)), fixed)
            self.assertTrue(sb_rec.get("_voice_rebuilt"))
            aud_after = ra.audit_timeline_milestones(sb_rec, verify_source_cuts=True)
            self.assertTrue(aud_after["passed"], aud_after)
            self.assertEqual(aud_after["seam_gaps"], [])
            onset_1000, _ = _measure_tone_onset_and_presence(wd_fix / "voice_master.wav", 1000.0)
            self.assertIsNotNone(onset_1000)
            self.assertAlmostEqual(onset_1000, sb_rec["beats"][1]["audio_start"], delta=0.05)

    def test_vision_repair_preserves_clean_reaction_and_replaces_banned_reaction_without_reinserting(self):
        import recap_agent as ra
        import scene_editor as se

        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            src = td / "spirit_ep6_synth.mp4"
            subprocess.run([
                "ffmpeg", "-y", "-v", "error",
                "-f", "lavfi", "-i", "testsrc2=size=160x90:rate=24:duration=20",
                "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", str(src),
            ], check=True, timeout=30)

            # Case A: Defect hits early part (t=1.2s of video -> src ~1.2s), clean reaction at 6.5s MUST survive!
            sb_a = {
                "source_video": str(src),
                "source_duration": 20.0,
                "audio_duration": 6.0,
                "scene_edit_version": 8,
                "blackouts": [],
                "beats": [
                    {
                        "phrase_id": "8.2", "edit_role": "action", "moment": "impact",
                        "text": "Hai người va chạm ngay trước sân.",
                        "audio_start": 0.0, "audio_end": 2.0, "audio_dur": 2.0,
                        "clips": [{"start": 0.5, "end": 2.5, "focus": 1.5, "key_shot": True}],
                    },
                    {
                        "phrase_id": "8.3", "edit_role": "reaction", "moment": "reveal",
                        "text": "Cô sững người khi thấy dấu ấn.",
                        "audio_start": 2.0, "audio_end": 6.0, "audio_dur": 4.0,
                        "clips": [
                            {"start": 2.6, "end": 5.5, "focus": 4.2, "key_shot": True},
                            {"start": 5.5, "end": 8.2, "focus": 6.9, "reaction_shot": True},
                        ],
                    },
                ],
            }
            se.pace_sequence(sb_a)
            p_a = td / "sb_a.json"
            p_a.write_text(json.dumps(sb_a), encoding="utf-8")
            rep_a = ra.repair_vision_rejected_beats(
                sb_a, [{"sec": 2.1, "reason": "mờ nhoè chuyển cảnh"}], src, p_a, allow_safety_excise=True,
            )
            self.assertIn("8.3", rep_a)
            self.assertTrue(any(c.get("reaction_shot") for c in sb_a["beats"][1]["clips"]))
            rx_a = next(c for c in sb_a["beats"][1]["clips"] if c.get("reaction_shot"))
            self.assertAlmostEqual(rx_a["focus"], 6.9, delta=0.05)
            self.assertTrue(ra.audit_timeline_milestones(sb_a, verify_source_cuts=False)["passed"])

            # Case B: Vision QA rejects the reaction timestamp itself (~6.9s)! Must NOT re-insert 6.9s; pick clean replacement after key_shot!
            sb_b = {
                "source_video": str(src),
                "source_duration": 20.0,
                "audio_duration": 6.0,
                "scene_edit_version": 8,
                "blackouts": [],
                "beats": [
                    {
                        "phrase_id": "8.2", "edit_role": "action", "moment": "impact",
                        "text": "Tình huống trước cú phản ứng.",
                        "audio_start": 0.0, "audio_end": 2.0, "audio_dur": 2.0,
                        "clips": [{"start": 0.5, "end": 2.5, "focus": 1.5, "key_shot": True}],
                    },
                    {
                        "phrase_id": "8.3", "edit_role": "reaction", "moment": "reveal",
                        "text": "Khoảnh khắc phản ứng bị lỗi khung gốc.",
                        "audio_start": 2.0, "audio_end": 6.0, "audio_dur": 4.0,
                        "clips": [
                            {"start": 2.6, "end": 5.2, "focus": 4.0, "key_shot": True},
                            {"start": 5.2, "end": 8.0, "focus": 6.9, "reaction_shot": True},
                        ],
                    },
                ],
            }
            se.pace_sequence(sb_b)
            # Timeline sec for src 6.9 inside 8.3 (starts at 2.0, src 2.6..8.0) -> ~5.0s..5.5s
            shots_b = ra._build_shot_plan(sb_b)
            rx_sh_b = next(sh for sh in shots_b if sh["phrase_id"] == "8.3" and sh.get("reaction_shot"))
            bad_tl = round(rx_sh_b["timeline_start"] + (6.9 - rx_sh_b["start"]) / max(0.2, rx_sh_b["speed"]), 2)
            p_b = td / "sb_b.json"
            p_b.write_text(json.dumps(sb_b), encoding="utf-8")
            rep_b = ra.repair_vision_rejected_beats(
                sb_b, [{"sec": bad_tl, "reason": "mờ nhoè khung phản ứng"}], src, p_b, allow_safety_excise=True,
            )
            self.assertIn("8.3", rep_b)
            rx_new = next((c for c in sb_b["beats"][1]["clips"] if c.get("reaction_shot")), None)
            self.assertIsNotNone(rx_new)
            self.assertGreater(abs(rx_new["focus"] - 6.9), 0.5, f"banned 6.9s must not be re-inserted: {rx_new}")
            self.assertEqual(rx_new.get("reaction_reason"), "vision_excised")
            self.assertAlmostEqual(rx_new.get("reaction_replaced_from"), 6.9, delta=0.05)
            # Verify the banned interval does not overlap ANY clip in 8.3
            excised_saved = json.loads((td / "vision_excised.json").read_text(encoding="utf-8"))["by_phrase"]["8.3"]
            for c in sb_b["beats"][1]["clips"]:
                for ea, eb in excised_saved:
                    self.assertFalse(c["start"] < eb and c["end"] > ea, (c, excised_saved))
            # Before Vision QA runs, replacement passes structural check but MUST FAIL strict reaction verification!
            self.assertTrue(ra.audit_timeline_milestones(sb_b, verify_source_cuts=False, require_verified_reaction=False)["passed"])
            unv_b = ra.audit_timeline_milestones(sb_b, verify_source_cuts=False)
            self.assertFalse(unv_b["passed"], unv_b)
            self.assertIn("unverified_reaction_replacement", {x["type"] for x in unv_b["issues"]})
            self.assertFalse(rx_new.get("reaction_verified"))
            self.assertTrue(rx_new.get("reaction_needs_vision_verify"))

            # Case C: Unrepairable banned reaction (tight neighbor bounds leave no clean reaction span) -> abort immediately!
            sb_c = {
                "source_video": str(src),
                "source_duration": 10.0,
                "audio_duration": 4.2,
                "scene_edit_version": 8,
                "blackouts": [(7.5, 10.0)],
                "beats": [
                    {
                        "phrase_id": "8.2", "edit_role": "action", "moment": "impact",
                        "text": "Đòn sát bên.",
                        "audio_start": 0.0, "audio_end": 2.0, "audio_dur": 2.0,
                        "clips": [{"start": 0.2, "end": 4.9, "focus": 2.5, "key_shot": True}],
                    },
                    {
                        "phrase_id": "8.3", "edit_role": "reaction", "moment": "reveal",
                        "text": "Cảnh phản ứng duy nhất bị khóa.",
                        "audio_start": 2.0, "audio_end": 4.2, "audio_dur": 2.2,
                        "clips": [
                            {"start": 5.0, "end": 6.1, "focus": 5.5, "key_shot": True},
                            {"start": 6.1, "end": 7.4, "focus": 6.8, "reaction_shot": True},
                        ],
                    },
                ],
            }
            se.pace_sequence(sb_c)
            p_c = td / "sb_c.json"
            p_c.write_text(json.dumps(sb_c), encoding="utf-8")
            rep_c = ra.repair_vision_rejected_beats(
                sb_c, [{"sec": 3.5, "reason": "credit logo"}], src, p_c, allow_safety_excise=True,
            )
            self.assertEqual(rep_c, [])

    def test_phrase_reference_beats_resume_and_never_reinsert_vision_excised_frame(self):
        import checkpoint_utils as ckpt
        import recap_agent as ra
        import scene_editor as se

        self.assertIn("pre_pace_beats.json", ckpt._WORK_SYNC_FILES)
        self.assertIn("pre_pace_beats.json", ckpt._DRAFT_SYNC_FILES)
        agent_src = Path("agent.py").read_text(encoding="utf-8")
        self.assertIn("reference_beats=load_phrase_reference_beats(ep_work, t_sb)", agent_src)
        self.assertNotIn('reference_beats=(sb_cached.get("beats") if isinstance(sb_cached, dict) else None)', agent_src)

        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            proj = td / "proj"
            ep_work = proj / "work" / "ep06"
            ep_work.mkdir(parents=True)
            draft_dir = td / "draft"

            # Legacy draft missing pre_pace_beats.json must NOT fall back to raw beat-level storyboard.json (id=8 != 8.3)
            (ep_work / "storyboard.json").write_text(json.dumps({"beats": [{"id": 8, "clips": [{"start": 360.0, "end": 370.0}]}]}), encoding="utf-8")
            self.assertEqual(ra.load_phrase_reference_beats(ep_work, {}), [])

            # Phrase-keyed pre_pace_beats.json syncs cleanly via sync_draft_to_ckpt and loads back on resume
            ref_beats = [
                {
                    "phrase_id": "8.3", "edit_role": "reaction", "moment": "reveal",
                    "text": "Phản ứng.",
                    "audio_start": 0.0, "audio_end": 3.0, "audio_dur": 3.0,
                    "clips": [
                        {"start": 364.0, "end": 366.5, "focus": 365.2, "key_shot": True},
                        {"start": 366.5, "end": 369.5, "focus": 368.06, "reaction_shot": True},
                    ],
                },
            ]
            (ep_work / "pre_pace_beats.json").write_text(json.dumps({"version": 1, "beats": ref_beats}), encoding="utf-8")
            ok_sync = ckpt.sync_draft_to_ckpt(proj, draft_dir, 6, anime_name="TestShow")
            self.assertTrue(ok_sync)
            self.assertTrue((draft_dir / "work" / "ep06" / "pre_pace_beats.json").is_file())
            loaded = ra.load_phrase_reference_beats(draft_dir / "work" / "ep06", {})
            self.assertEqual([b["phrase_id"] for b in loaded], ["8.3"])

            # repair_lost_milestones MUST NOT re-insert 368.06s when vision_excised.json bans [366.5, 369.5]!
            timed_sb = {
                "source_video": "synth.mkv",
                "audio_duration": 3.0,
                "scene_edit_version": 8,
                "beats": json.loads(json.dumps(ref_beats)),
            }
            se.pace_sequence(timed_sb)
            # Simulate stripped reaction_shot + banned 368.06s span
            timed_sb["beats"][0]["clips"] = [{"start": 364.0, "end": 367.0, "focus": 365.2, "key_shot": True}]
            (ep_work / "vision_excised.json").write_text(json.dumps({"by_phrase": {"8.3": [[366.5, 369.5]]}}), encoding="utf-8")
            repaired = ra.repair_lost_milestones(timed_sb, work_dir=ep_work, ep_num=6)
            self.assertEqual(repaired, [])
            for c in timed_sb["beats"][0]["clips"]:
                self.assertFalse(c["start"] <= 368.06 <= c["end"])
            self.assertFalse(ra.audit_timeline_milestones(timed_sb, verify_source_cuts=False)["passed"])


class TestHardCutAndVisionReactionAuditDec29(unittest.TestCase):
    def test_exact_white_flash_repro_and_variants_rejected_while_real_cuts_accepted(self):
        import recap_agent as ra
        import scene_editor as se

        def _make_vid(path: Path, args: list[str]) -> Path:
            subprocess.run(
                ["ffmpeg", "-y", "-v", "error", *args, "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", str(path)],
                check=True, timeout=30,
            )
            return path

        def _make_sb(src: Path) -> dict:
            return {
                "source_video": str(src),
                "audio_duration": 5.0,
                "scene_edit_version": 8,
                "beats": [
                    {
                        "phrase_id": "24.2", "edit_role": "action", "moment": "impact",
                        "text": "Lao lên ra đòn.",
                        "audio_start": 0.0, "audio_end": 2.42, "audio_dur": 2.42,
                        "clips": [{"start": 100.0, "end": 108.0, "focus": 102.0, "key_shot": True}],
                    },
                    {
                        "phrase_id": "24.3", "edit_role": "action", "moment": "impact",
                        "text": "Cú chạm ngay sau đó.",
                        "audio_start": 2.5, "audio_end": 4.92, "audio_dur": 2.42,
                        "clips": [{"start": 108.0, "end": 116.0, "focus": 112.97, "key_shot": True}],
                    },
                ],
            }

        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            # 1) EXACT user repro: 2 white flash frames at [108, 108.035] -> MUST FAIL action_seam_gap!
            p_repro = _make_vid(
                td / "repro_white_2f.mp4",
                ["-f", "lavfi", "-i", "testsrc2=size=160x90:rate=30:duration=120",
                 "-vf", "drawbox=x=0:y=0:w=iw:h=ih:color=white:t=fill:enable='between(t,108,108.035)'"],
            )
            sb_repro = _make_sb(p_repro)
            se.pace_sequence(sb_repro)
            aud_repro = ra.audit_timeline_milestones(sb_repro, verify_source_cuts=True)
            self.assertFalse(aud_repro["passed"], aud_repro)
            self.assertEqual(aud_repro["justified_cuts"], [])
            self.assertIn("action_seam_gap", {x["type"] for x in aud_repro["issues"]})

            # 2) 3-frame white flash, 3-frame black flash, brief glow returning, continuous no-cut -> ALL rejected!
            for label, vf in [
                ("white_3f", "drawbox=x=0:y=0:w=iw:h=ih:color=white:t=fill:enable='between(t,108,108.09)'"),
                ("black_3f", "drawbox=x=0:y=0:w=iw:h=ih:color=black:t=fill:enable='between(t,108,108.09)'"),
                ("glow_return", "eq=brightness=0.55:enable='between(t,108,108.13)'"),
                ("nocut", "null"),
            ]:
                vp = _make_vid(
                    td / f"{label}.mp4",
                    ["-f", "lavfi", "-i", "testsrc2=size=160x90:rate=30:duration=120", "-vf", vf],
                )
                self.assertIsNone(ra._detect_hard_cut_in_span(vp, 103.5, 111.97), f"{label} falsely accepted as hard cut")

            # 3) Real persistent cut (negate from 108s onwards) -> ACCEPTED!
            p_neg = _make_vid(
                td / "negate_108.mp4",
                ["-f", "lavfi", "-i", "testsrc2=size=160x90:rate=30:duration=120", "-vf", "negate=enable='gte(t,108)'"],
            )
            sb_neg = _make_sb(p_neg)
            se.pace_sequence(sb_neg)
            aud_neg = ra.audit_timeline_milestones(sb_neg, verify_source_cuts=True)
            self.assertTrue(aud_neg["passed"], aud_neg)
            self.assertTrue(aud_neg["justified_cuts"])
            self.assertAlmostEqual(aud_neg["justified_cuts"][0]["cut_ts"], 108.0, delta=0.15)

            # 4) White flash at 106s THEN real cut (negate) at 109s -> rejects 106s, accepts 109s!
            p_fc = _make_vid(
                td / "flash106_cut109.mp4",
                ["-f", "lavfi", "-i", "testsrc2=size=160x90:rate=30:duration=120",
                 "-vf", "drawbox=x=0:y=0:w=iw:h=ih:color=white:t=fill:enable='between(t,106,106.05)',negate=enable='gte(t,109)'"],
            )
            fc_res = ra._detect_hard_cut_in_span(p_fc, 103.5, 111.97)
            self.assertIsNotNone(fc_res)
            self.assertAlmostEqual(fc_res[0], 109.0, delta=0.20)

            # 5) 2-frame white flash AT 108s transitioning straight INTO negate from 108.067s -> ACCEPTED!
            p_fcut = _make_vid(
                td / "flash_into_cut.mp4",
                ["-f", "lavfi", "-i", "testsrc2=size=160x90:rate=30:duration=120",
                 "-vf", "drawbox=x=0:y=0:w=iw:h=ih:color=white:t=fill:enable='between(t,108,108.035)',negate=enable='gte(t,108.067)'"],
            )
            fcut_res = ra._detect_hard_cut_in_span(p_fcut, 103.5, 111.97)
            self.assertIsNotNone(fcut_res)
            self.assertAlmostEqual(fcut_res[0], 108.0, delta=0.20)

            # 6) Truncated EOF (cut right at end with <3 post frames) -> MUST return None (never pass on missing data!)
            p_eof = _make_vid(
                td / "eof_cut.mp4",
                ["-f", "lavfi", "-i", "color=c=red:s=160x90:r=30:d=5.0",
                 "-f", "lavfi", "-i", "color=c=blue:s=160x90:r=30:d=0.10",
                 "-filter_complex", "[0:v][1:v]concat=n=2:v=1:a=0[v]", "-map", "[v]"],
            )
            self.assertIsNone(ra._detect_hard_cut_in_span(p_eof, 2.0, 5.10))

            # 7) Cache invalidation when file is replaced at the SAME path!
            import shutil
            same_path = td / "same_slot.mp4"
            shutil.copy2(p_repro, same_path)
            self.assertIsNone(ra._detect_hard_cut_in_span(same_path, 103.5, 111.97))
            shutil.copy2(p_neg, same_path)
            replaced_res = ra._detect_hard_cut_in_span(same_path, 103.5, 111.97)
            self.assertIsNotNone(replaced_res)
            self.assertAlmostEqual(replaced_res[0], 108.0, delta=0.15)

    def test_replaced_reaction_routed_into_existing_vision_qa_and_verified(self):
        from unittest.mock import patch
        import agent
        import recap_agent as ra
        import scene_editor as se

        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            vid = td / "ep06.mp4"
            subprocess.run(
                ["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=320x180:rate=24:duration=6",
                 "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", str(vid)],
                check=True, timeout=30,
            )
            grid = td / "grid.jpg"
            grid.write_bytes(b"\xff\xd8\xff\xd9")
            sb = {
                "source_video": str(vid),
                "audio_duration": 4.0,
                "scene_edit_version": 8,
                "beats": [
                    {
                        "phrase_id": "8.3", "edit_role": "reaction", "moment": "reveal",
                        "text": "Cô sững người khi thấy dấu ấn.",
                        "audio_start": 0.0, "audio_end": 4.0, "audio_dur": 4.0,
                        "clips": [
                            {"start": 0.2, "end": 2.0, "focus": 1.0, "key_shot": True},
                            {"start": 2.0, "end": 4.2, "focus": 3.2, "reaction_shot": True,
                             "reaction_replaced_from": 1.5, "reaction_reason": "vision_excised",
                             "reaction_verified": False, "reaction_needs_vision_verify": True},
                        ],
                    },
                ],
            }
            se.pace_sequence(sb)
            (td / "storyboard_timed.json").write_text(json.dumps(sb, ensure_ascii=False), encoding="utf-8")

            # Must FAIL strict milestone audit before Vision QA verifies
            self.assertIn("unverified_reaction_replacement", {x["type"] for x in ra.audit_timeline_milestones(sb, verify_source_cuts=False)["issues"]})

            class _FakeRouter:
                def __init__(self, payload):
                    self.payload = payload
                    self.calls = []
                def status(self):
                    return {"configured": True}
                def generate_json(self, prompt, images=None, high_iq=False):
                    self.calls.append((prompt, list(images or [])))
                    return dict(self.payload), "fake-vision"

            # 1) Omitting reaction_checks or returning ok=False -> VisionRejected!
            r_bad = _FakeRouter({"passed": True, "issues": [], "reaction_checks": [{"pid": "8.3", "ok": False, "note": "Chỉ thấy cảnh nền"}]})
            with patch.object(agent, "build_qa_grids", return_value=[grid]):
                with self.assertRaises(agent.VisionRejected):
                    agent._checked_vision(r_bad, vid, td, td, 6, cached=False)
            # Verified: exact single Vision QA call received the extra extracted reaction JPEG frame!
            self.assertEqual(len(r_bad.calls), 1)
            self.assertEqual(len(r_bad.calls[0][1]), 2)
            self.assertIn("8.3", r_bad.calls[0][0])

            # 2) Confirming ok=True in the single existing Vision QA pass marks reaction_verified=True & passes audit!
            r_ok = _FakeRouter({"passed": True, "issues": [], "reaction_checks": [{"pid": "8.3", "ok": True, "note": "Đúng biểu cảm"}]})
            with patch.object(agent, "build_qa_grids", return_value=[grid]):
                verdict = agent._checked_vision(r_ok, vid, td, td, 6, cached=True)
            self.assertTrue(verdict["passed"])
            self.assertEqual(len(r_ok.calls), 1)
            saved_sb = json.loads((td / "storyboard_timed.json").read_text(encoding="utf-8"))
            rx_c = next(c for c in saved_sb["beats"][0]["clips"] if c.get("reaction_shot"))
            self.assertTrue(rx_c.get("reaction_verified"))
            self.assertNotIn("reaction_needs_vision_verify", rx_c)
            self.assertTrue(ra.audit_timeline_milestones(saved_sb, verify_source_cuts=False)["passed"])

    def test_legacy_draft_recovers_from_edit_or_scene_progress_or_fails_honestly(self):
        import recap_agent as ra
        import scene_editor as se

        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            timed_sb = {
                "source_video": "synth.mkv",
                "audio_duration": 4.0,
                "scene_edit_version": 8,
                "beats": [
                    {"phrase_id": "8.3", "text": "Phản ứng.", "audio_start": 0.0, "audio_end": 4.0, "audio_dur": 4.0,
                     "clips": [{"start": 364.0, "end": 366.5, "focus": 365.2, "key_shot": True}]},
                ],
            }
            # 1) No pre_pace_beats.json, no edit_*.json, no scene_progress.json (only raw storyboard.json) -> []
            (td / "storyboard.json").write_text(json.dumps({"beats": [{"id": 8, "clips": [{"start": 360.0, "end": 370.0}]}]}), encoding="utf-8")
            self.assertEqual(ra.load_phrase_reference_beats(td, timed_sb), [])

            # 2) Legacy scene_progress.json with 'chosen' phrase entry -> safely recovered!
            chosen_ref = [
                {"phrase_id": "8.3", "clips": [
                    {"start": 364.0, "end": 366.5, "focus": 365.2, "key_shot": True},
                    {"start": 366.5, "end": 369.5, "focus": 368.06, "reaction_shot": True},
                ]}
            ]
            (td / "scene_progress.json").write_text(
                json.dumps({"signature": "legacy", "rows": {"k1": {"kind": "chosen", "chosen": chosen_ref}}}),
                encoding="utf-8",
            )
            rec_sp = ra.load_phrase_reference_beats(td, timed_sb)
            self.assertEqual([b["phrase_id"] for b in rec_sp], ["8.3"])

            # 3) Legacy scene_evidence/*/edit_*.json takes precedence over scene_progress.json
            ev_sub = td / "scene_evidence" / "sig1"
            ev_sub.mkdir(parents=True)
            edit_ref = [
                {"phrase_id": "8.3", "edit_role": "reaction", "moment": "reveal", "audio_start": 0.0, "audio_end": 4.0, "audio_dur": 4.0, "clips": [
                    {"start": 364.0, "end": 366.5, "focus": 365.2, "key_shot": True},
                    {"start": 366.5, "end": 369.2, "focus": 368.06, "reaction_shot": True},
                ]}
            ]
            (ev_sub / "edit_4.json").write_text(json.dumps(edit_ref), encoding="utf-8")
            rec_ev = ra.load_phrase_reference_beats(td, timed_sb)
            self.assertAlmostEqual(rec_ev[0]["clips"][-1]["end"], 369.2, places=2)

            # 4) Safely restores lost reaction_shot when NOT banned, and refuses when vision_excised.json bans 368.06s!
            timed_sb_lost = {
                "source_video": "synth.mkv",
                "audio_duration": 4.0,
                "scene_edit_version": 8,
                "beats": json.loads(json.dumps(edit_ref)),
            }
            se.pace_sequence(timed_sb_lost)
            timed_sb_lost["beats"][0]["clips"] = [{"start": 364.0, "end": 367.0, "focus": 365.2, "key_shot": True}]
            fixed_ok = ra.repair_lost_milestones(timed_sb_lost, work_dir=td, ep_num=6)
            self.assertIn("8.3", fixed_ok)
            self.assertTrue(ra.audit_timeline_milestones(timed_sb_lost, verify_source_cuts=False)["passed"])

            # Now ban [366.5, 369.5] -> MUST refuse to restore and audit MUST stay failed!
            timed_sb_lost["beats"][0]["clips"] = [{"start": 364.0, "end": 367.0, "focus": 365.2, "key_shot": True}]
            (td / "vision_excised.json").write_text(json.dumps({"by_phrase": {"8.3": [[366.5, 369.5]]}}), encoding="utf-8")
            self.assertEqual(ra.repair_lost_milestones(timed_sb_lost, work_dir=td, ep_num=6), [])
            self.assertFalse(ra.audit_timeline_milestones(timed_sb_lost, verify_source_cuts=False)["passed"])


class TestZeroRepeatCrossBeatOverlapAndSelfHealDec29(unittest.TestCase):
    """Regression suite for Dec 29 production fixes:
    1) Step 5 cross-beat / cross-batch source-frame overlap ('Cụm 14.1 dùng lại khung hình nguồn.')
    2) _SceneProgress / _is_valid_chosen_batch / _source_rows min_lo & contiguous-seam preservation
    3) _enforce_non_overlapping_beats safe trim vs marker-preserving reselect
    4) pace_sequence boundary seam closure bounds against adjacent single-clip beats
    5) _sanitize_storyboard_clips sorting, repair_vision_rejected_beats reaction_unverified guard, synth_voice cache check
    6) self_heal scene_match classification, healthy running server retries_exhausted guard, waiting_llm budget separation,
       and single post-Python-code-fix resume gate.
    """

    def test_repro_beat13_rescue_vs_beat14_left_expansion_zero_overlap(self):
        import re
        from unittest import mock
        import scene_editor as se
        from vendor.recap_builder import _build_shot_plan

        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            src = td / "ep09.mkv"
            src.write_bytes(b"0" * 64)
            # Beat 1 (bounded on left by Beat 0 at 699.9) has [700, 712] (12s) and needs ~17.5s -> fails AI and rescues rightwards.
            # Beat 2 has [726, 734] (8s) and needs ~13.5s -> _source_rows expands LEFT into midpoint [719, 726].
            # Fake router returns valid AI match for Beat 2 using [719, 734] on attempt 1, omits Beat 1.
            # Previously Beat 1 rescued up to 725.95, colliding with Beat 2's 719.0 -> _build_shot_plan crashed!
            sb = {
                "episode": 9,
                "source_video": str(src),
                "source_duration": 1440.0,
                "blackouts": [(0.0, 4.0), (1350.0, 1440.0)],
                "beats": [
                    {"text": "Nhân vật đứng sẵn ngay trước cửa phòng tập.", "clips": [{"start": 685.0, "end": 699.9}]},
                    {"text": "Nhân vật chạy nhanh qua hành lang rồi bật nhảy tránh đòn.", "clips": [{"start": 700.0, "end": 712.0}]},
                    {"text": "Đối thủ xoay người tung cú đánh mạnh làm vỡ bức tường.", "clips": [{"start": 726.0, "end": 734.0}]},
                ],
            }
            timed = {
                "1.1": {"phrase_id": "1.1", "text": sb["beats"][0]["text"], "audio_start": 0.0, "audio_dur": 8.0, "audio_end": 8.0},
                "2.1": {"phrase_id": "2.1", "text": sb["beats"][1]["text"], "audio_start": 8.1, "audio_dur": 17.5, "audio_end": 25.6},
                "3.1": {"phrase_id": "3.1", "text": sb["beats"][2]["text"], "audio_start": 25.7, "audio_dur": 13.5, "audio_end": 39.2},
            }

            class _FakeRouter:
                def generate_json(self, prompt_text, images=None, high_iq=True):
                    if "Kiểm tra từng hàng hình cho đúng mã B" in prompt_text:
                        checks = []
                        for m in re.finditer(r"B(\d+\.\d+)\s*\((\d+)\s*hàng\)", prompt_text):
                            pid, cnt = m.group(1), int(m.group(2))
                            checks.append({
                                "id": pid, "matches": True, "rows": list(range(1, cnt + 1)),
                                "visible": "Nhân vật di chuyển và ra đòn rõ nét trong đúng cùng một cảnh.",
                                "key_row": 1, "focus": "middle", "role": "action", "moment": "impact",
                            })
                        return {"checks": checks}, "fake"
                    edits = []
                    if "1.1" in prompt_text and "MỞ RỘNG GÓC QUAY" not in prompt_text:
                        edits.append({
                            "id": "1.1", "role": "setting", "moment": "normal",
                            "key_row": 1, "visible": "Nhân vật đứng trước cửa phòng tập quan sát đối thủ.",
                            "shots": [{"row": 1, "focus": "middle"}], "support": [],
                        })
                    if "3.1" in prompt_text and "MỞ RỘNG GÓC QUAY" not in prompt_text:
                        edits.append({
                            "id": "3.1", "role": "action", "moment": "impact",
                            "key_row": 2, "visible": "Đối thủ xoay người vung tay đánh vỡ mảng tường.",
                            "shots": [{"row": 1, "focus": "middle"}, {"row": 2, "focus": "middle"}],
                            "support": [],
                        })
                    return {"edits": edits}, "fake"

            with (
                mock.patch.object(se, "probe_media_bounds", return_value={"ok": True, "safe_end_sec": 1438.0}),
                mock.patch.object(se, "camera_cuts", return_value=[]),
                mock.patch.object(se, "evidence_sheet", side_effect=lambda s, w, n, f, p, **kw: td / f"sh_{n}.jpg"),
            ):
                res = se.match_storyboard(_FakeRouter(), sb, src, td, [], timed)

            beats_out = [{**timed[b["phrase_id"]], **b} for b in res["beats"]]
            b2_end = max(float(c["end"]) for c in beats_out[1]["clips"])
            b3_start = min(float(c["start"]) for c in beats_out[2]["clips"])
            self.assertGreaterEqual(b3_start, b2_end - 0.001, f"Overlap leaked: b2_end={b2_end}, b3_start={b3_start}")

            plan_sb = {**sb, "beats": beats_out, "audio_duration": 39.2, "scene_edit_version": se.EDIT_VERSION}
            se.pace_sequence(plan_sb)
            plan = _build_shot_plan(plan_sb)
            self.assertGreaterEqual(len(plan), 3)

    def test_evict_finished_next_beat_when_trim_would_lose_key_focus(self):
        from unittest import mock
        import scene_editor as se
        from vendor.recap_builder import _build_shot_plan

        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            src = td / "ep09.mkv"
            src.write_bytes(b"0" * 64)
            # Beat 1 is floor-locked at 700.0 by Beat 0 [685, 699.95], has [700, 712] and needs 27.0s (> 19s up to 719)
            # so Beat 1 MUST expand past 719 up to ~724!
            # Beat 2 has [726, 742] (16s), gets expanded left to [719, 726], and AI places key_shot focus at 720.1!
            # Trimming Beat 2 to >= 724 would lose focus=720.1 -> _choose_batch MUST evict Beat 2 and rescue from >= 724!
            sb = {
                "episode": 9,
                "source_video": str(src),
                "source_duration": 1440.0,
                "blackouts": [(0.0, 4.0), (1350.0, 1440.0)],
                "beats": [
                    {"text": "Cảnh trước kết thúc sát mốc bảy trăm giây.", "clips": [{"start": 685.0, "end": 699.95}]},
                    {"text": "Nhân vật né loạt đòn dài rồi phản công liên tiếp.", "clips": [{"start": 700.0, "end": 712.0}]},
                    {"text": "Đòn chốt làm đối thủ lùi hẳn ra sát mép sân.", "clips": [{"start": 726.0, "end": 742.0}]},
                ],
            }
            timed = {
                "1.1": {"phrase_id": "1.1", "text": sb["beats"][0]["text"], "audio_start": 0.0, "audio_dur": 8.0, "audio_end": 8.0},
                "2.1": {"phrase_id": "2.1", "text": sb["beats"][1]["text"], "audio_start": 8.1, "audio_dur": 27.0, "audio_end": 35.1},
                "3.1": {"phrase_id": "3.1", "text": sb["beats"][2]["text"], "audio_start": 35.2, "audio_dur": 10.0, "audio_end": 45.2},
            }
            entries = [
                (2, sb["beats"][1], [sb["beats"][1]["text"]], [(700.0, 712.0)]),
                (3, sb["beats"][2], [sb["beats"][2]["text"]], [(719.0, 726.0), (726.0, 742.0)]),
            ]

            class _FakeRouter:
                def generate_json(self, prompt_text, images=None, high_iq=True):
                    if "3.1" in prompt_text and "MỞ RỘNG GÓC QUAY" not in prompt_text:
                        return {
                            "edits": [{
                                "id": "3.1", "role": "action", "moment": "impact",
                                "key_row": 1, "visible": "Cú đánh trúng ngay đầu đoạn mở rộng bên trái.",
                                "shots": [{"row": 1, "focus": "early"}, {"row": 2, "focus": "middle"}],
                                "support": [],
                            }]
                        }, "fake"
                    return {"edits": []}, "fake"

            with (
                mock.patch.object(se, "evidence_sheet", side_effect=lambda s, w, n, f, p, **kw: td / f"sh_{n}.jpg"),
            ):
                chosen, _ = se._choose_batch(
                    _FakeRouter(), entries, src, td, None, [], timed, "prompt",
                    sb=sb, min_lo=699.95, cuts=[], memo=None, ep_num=9, bounds={"safe_end_sec": 1438.0},
                )

            b2_end = max(float(c["end"]) for c in chosen[0]["clips"])
            b3_start = min(float(c["start"]) for c in chosen[1]["clips"])
            self.assertGreater(b2_end, 719.0)
            self.assertGreaterEqual(b3_start, b2_end - 0.001)
            beats_out = [{**timed[b["phrase_id"]], **b} for b in chosen]
            plan_sb = {**sb, "beats": beats_out, "audio_duration": 45.2, "scene_edit_version": se.EDIT_VERSION}
            se.pace_sequence(plan_sb)
            self.assertGreaterEqual(len(_build_shot_plan(plan_sb)), 2)

    def test_cross_batch_overlap_rejects_stale_edit_cache_and_memo_restore(self):
        import scene_editor as se

        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            sb = {
                "source_duration": 1000.0,
                "blackouts": [],
                "beats": [
                    {"text": "Đoạn trước kết thúc ở bốn trăm lẻ năm giây.", "clips": [{"start": 390.0, "end": 405.0}]},
                    {"text": "Đoạn sau trong nháp cũ bắt đầu sớm hơn bốn trăm lẻ năm.", "clips": [{"start": 400.0, "end": 414.0}]},
                ],
            }
            timed = {
                "1.1": {"phrase_id": "1.1", "text": sb["beats"][0]["text"], "audio_dur": 8.0},
                "2.1": {"phrase_id": "2.1", "text": sb["beats"][1]["text"], "audio_dur": 6.0},
            }
            # _source_rows with min_lo=405.0 clamps beat 2 strictly >= 405.0
            wins_clamped = se._source_rows(sb, 1, [], timed, min_lo=405.0)
            self.assertTrue(wins_clamped)
            self.assertGreaterEqual(wins_clamped[0][0], 405.0)
            # Contiguous seam (min_lo == 400.0 <= exact start 400.0) keeps windows identical to unclamped!
            wins_exact = se._source_rows(sb, 1, [], timed, min_lo=400.0)
            self.assertEqual(wins_exact, se._source_rows(sb, 1, [], timed))

            entry2 = (2, sb["beats"][1], [sb["beats"][1]["text"]], [(400.0, 414.0)])
            stale_chosen = [{
                "phrase_id": "2.1", "text": sb["beats"][1]["text"], "edit_role": "action", "moment": "normal",
                "match_method": "direct", "clips": [{"start": 400.0, "end": 412.0, "focus": 406.0}],
            }]
            self.assertTrue(se._is_valid_chosen_batch(stale_chosen, [entry2], timed, min_lo=400.0))
            self.assertFalse(se._is_valid_chosen_batch(stale_chosen, [entry2], timed, min_lo=405.0))

            memo = se._SceneProgress(td / "scene_progress.json", "sig1")
            memo.save_chosen(entry2, stale_chosen, timed=timed)
            self.assertIsNotNone(memo.restore(entry2, timed, min_lo=400.0))
            self.assertIsNone(memo.restore(entry2, timed, min_lo=405.0))

    def test_enforce_non_overlapping_beats_trims_safe_margin_and_raises_on_marker_loss(self):
        import scene_editor as se
        from video_profile import FrameExtractError

        timed = {
            "1.1": {"audio_dur": 4.0},
            "2.1": {"audio_dur": 5.0},
        }
        # Case A: Safe leading trim (key_shot focus=106.0 stays inside [101.5, 110.0], span 8.5s >= 0.74*5.1s)
        rows_safe = [
            {"phrase_id": "1.1", "clips": [{"start": 95.0, "end": 101.5, "focus": 98.0, "key_shot": True}]},
            {"phrase_id": "2.1", "clips": [{"start": 100.0, "end": 110.0, "focus": 106.0, "key_shot": True}]},
        ]
        fixed = se._enforce_non_overlapping_beats(rows_safe, timed, min_lo=0.0, source=Path("ep01.mkv"), ep_num=1)
        self.assertEqual(fixed[1]["clips"][0]["start"], 101.5)
        self.assertTrue(fixed[1]["clips"][0]["key_shot"])
        self.assertEqual(fixed[1]["clips"][0]["focus"], 106.0)

        # Case B: Unsafe trim (key_shot focus=100.4 < 101.5) -> MUST NOT drop marker, raises recoverable FrameExtractError!
        rows_unsafe = [
            {"phrase_id": "1.1", "clips": [{"start": 95.0, "end": 101.5, "focus": 98.0, "key_shot": True}]},
            {"phrase_id": "2.1", "clips": [{"start": 100.0, "end": 110.0, "focus": 100.4, "key_shot": True}]},
        ]
        with self.assertRaises(FrameExtractError) as ctx:
            se._enforce_non_overlapping_beats(rows_unsafe, timed, min_lo=0.0, source=Path("ep01.mkv"), ep_num=1)
        self.assertEqual(getattr(ctx.exception, "failed_phrase_id", ""), "2.1")
        self.assertTrue(getattr(ctx.exception, "insufficient_duration", False))
        self.assertFalse(getattr(ctx.exception, "is_eof", True))

    def test_pace_sequence_boundary_seam_closure_respects_adjacent_single_clip_beats(self):
        import scene_editor as se
        from vendor.recap_builder import _build_shot_plan

        sb = {
            "source_video": "ep.mkv",
            "audio_duration": 8.0,
            "scene_edit_version": se.EDIT_VERSION,
            "beats": [
                {
                    "phrase_id": "1.1", "edit_role": "dialogue", "moment": "normal",
                    "audio_start": 0.0, "audio_dur": 2.0, "audio_end": 2.0,
                    "clips": [{"start": 8.0, "end": 10.5, "focus": 9.5}],
                },
                {
                    "phrase_id": "2.1", "edit_role": "action", "moment": "impact",
                    "audio_start": 2.0, "audio_dur": 2.0, "audio_end": 4.0,
                    "clips": [
                        {"start": 10.5, "end": 12.0, "focus": 11.0},
                        {"start": 14.0, "end": 18.0, "focus": 14.8, "key_shot": True},
                    ],
                },
                {
                    "phrase_id": "2.2", "edit_role": "action", "moment": "impact",
                    "audio_start": 4.0, "audio_dur": 2.0, "audio_end": 6.0,
                    "clips": [{"start": 18.0, "end": 22.0, "focus": 21.2, "key_shot": True}],
                },
                {
                    "phrase_id": "3.1", "edit_role": "dialogue", "moment": "normal",
                    "audio_start": 6.0, "audio_dur": 2.0, "audio_end": 8.0,
                    "clips": [{"start": 21.8, "end": 24.5, "focus": 23.0}],
                },
            ],
        }
        # Beat 3.1 starts at 21.8 (inside 2.2's orig [18, 22]) after Beat 2.2 finishes at <= 21.8:
        # ensure seam closure between 2.1 and 2.2 clamps hi_bound by Beat 3.1's actual start!
        sb["beats"][2]["clips"][0]["end"] = 21.8
        sb["beats"][2]["clips"][0]["focus"] = 21.0
        se.pace_sequence(sb)
        plan = _build_shot_plan(sb)
        self.assertGreaterEqual(len(plan), 4)
        for prev_sh, cur_sh in zip(plan, plan[1:]):
            self.assertGreaterEqual(cur_sh["start"], prev_sh["src_end"] - 0.001)

    def test_sanitize_sorts_unsorted_clips_and_vision_repair_keeps_reaction_unverified(self):
        from unittest import mock
        import recap_agent as ra

        # 1) _sanitize_storyboard_clips must sort out-of-order clips within a beat instead of dropping earlier ones
        sb = {
            "beats": [{
                "text": "Hai cảnh đánh nhau nối tiếp nhau rất kịch tính.",
                "clips": [{"start": 50.0, "end": 58.0}, {"start": 30.0, "end": 42.0}],
            }]
        }
        ra._sanitize_storyboard_clips(sb, duration=1440.0, blackouts=[(0.0, 4.0), (1350.0, 1440.0)])
        starts = [c["start"] for c in sb["beats"][0]["clips"]]
        self.assertEqual(starts, [30.0, 50.0])

        # 2) repair_vision_rejected_beats must NOT treat kind="reaction_unverified" as benign outfit even if text has "váy"
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            src = td / "ep.mkv"
            src.write_bytes(b"fake")
            timed_sb = {
                "source_video": str(src),
                "source_duration": 100.0,
                "audio_duration": 4.0,
                "blackouts": [],
                "beats": [{
                    "phrase_id": "1.1", "text": "Cô bước vào phòng khiến đối phương đứng hình.",
                    "edit_role": "action", "moment": "impact", "audio_start": 0.0, "audio_dur": 4.0, "audio_end": 4.0,
                    "clips": [
                        {"start": 10.0, "end": 12.0, "focus": 11.0, "key_shot": True},
                        {"start": 12.0, "end": 14.0, "focus": 13.0, "reaction_shot": True},
                    ],
                }],
            }
            issues = [{"sec": 13.0, "kind": "reaction_unverified", "reason": "chỉ quay chiếc váy từ xa, không thấy phản ứng nhân vật"}]
            logs = []
            with (
                mock.patch.object(ra, "_detect_blacks_in_span", return_value=[]),
                mock.patch("builtins.print", side_effect=lambda *a, **kw: logs.append(" ".join(map(str, a)))),
            ):
                ra.repair_vision_rejected_beats(timed_sb, issues, src, td / "timed.json")
            self.assertFalse(any("bad_secs không hợp lệ (count=0)" in ln for ln in logs))

    def test_self_heal_scene_match_classification_retry_budget_and_code_fix_resume(self):
        from unittest import mock
        import self_heal as sh

        # 1) Step 5 source-frame reuse must classify as scene_match (NOT visual_qa)
        c1 = sh.classify_error("Cụm 14.1 dùng lại khung hình nguồn.")
        self.assertEqual(c1["code"], "scene_match")
        self.assertFalse(c1["retryable"])
        c2 = sh.classify_error("Cụm 3.2 có điểm hành động ngoài cảnh.")
        self.assertEqual(c2["code"], "scene_match")

        # 2) Two prior healthy waiting_llm resumes on Ep 1 & Ep 4 must NOT block a hard-error retry on Ep 8
        now = 1_800_000_000.0
        ledger_waiting = [
            {"server": "s1", "anime": "Sample Series", "ts": now - 7200, "reason": "waiting_llm", "error_class": "llm_503", "completed_eps": 1},
            {"server": "s1", "anime": "Sample Series", "ts": now - 3600, "reason": "waiting_llm", "error_class": "llm_503", "completed_eps": 4},
        ]
        ok, used = sh.can_auto_retry(
            ledger_waiting, "s1", "Sample Series", now_ts=now, min_backoff_sec=0,
            is_paused_resume=False, current_completed_eps=8, error_code="timeout",
        )
        self.assertTrue(ok)
        self.assertEqual(used, 0)

        # Bare legacy ledger items (no reason/completed_eps) still enforce MAX_RETRIES_12H=2 strictly
        ledger_legacy = [
            {"server": "s2", "anime": "Sample Series", "ts": now - 5000},
            {"server": "s2", "anime": "Sample Series", "ts": now - 2500},
        ]
        ok_leg, used_leg = sh.can_auto_retry(ledger_legacy, "s2", "Sample Series", now_ts=now, min_backoff_sec=0)
        self.assertFalse(ok_leg)
        self.assertEqual(used_leg, 2)

        # 3) _GitHubClient.has_python_fix_since only triggers on real non-test .py changes
        gh = sh._GitHubClient("owner/repo", "tok")
        with mock.patch.object(gh, "api", return_value={"status": "ahead", "files": [{"filename": "done_history.json"}]}):
            self.assertFalse(gh.has_python_fix_since("aaa1111", "bbb2222"))
        with mock.patch.object(gh, "api", return_value={"status": "ahead", "files": [{"filename": "test_akame_recovery.py"}]}):
            self.assertFalse(gh.has_python_fix_since("aaa1111", "bbb2222"))
        with mock.patch.object(gh, "api", return_value={"status": "ahead", "files": [{"filename": "scene_editor.py"}]}):
            self.assertTrue(gh.has_python_fix_since("aaa1111", "bbb2222"))
        self.assertFalse(gh.has_python_fix_since("aaa1111", "aaa1111"))

        # 4) Web UI gates retries_exhausted red chip so healthy running/done/idle servers never show false alert
        html = (Path(__file__).resolve().parent / "docs" / "index.html").read_text(encoding="utf-8")
        self.assertIn('sv.retries_exhausted && svSt !== "running" && svSt !== "done" && svSt !== "idle"', html)

    def test_synth_voice_drops_corrupted_cached_storyboard_timed(self):
        import hashlib
        from unittest import mock
        import recap_agent as ra
        import local_vision as lv

        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            src = td / "ep01.mkv"
            src.write_bytes(b"0" * 128)
            sb = {
                "source_video": str(src),
                "source_duration": 100.0,
                "beats": [
                    {"text": "Đoạn một bắt đầu hành động ngay tại hành lang.", "clips": [{"start": 10.0, "end": 18.0}]},
                    {"text": "Đoạn hai tiếp tục đuổi theo bóng đen vừa chạy qua.", "clips": [{"start": 20.0, "end": 28.0}]},
                ],
            }
            import pronunciation as pron
            from video_profile import VIDEO_PLAYBACK_SPEED
            src_sig = lv.source_signature(src, 1, ra.EDIT_VERSION)
            eff_lex = pron.build_series_pronunciation_lexicon(beats=sb["beats"])
            voice_input = hashlib.sha256(json.dumps([
                ra.EDIT_VERSION, ra.PACE_VERSION, ra.VOICE_PROFILE_VERSION, pron.PRONUNCIATION_VERSION,
                f"{VIDEO_PLAYBACK_SPEED:.4f}", str(eff_lex.get("signature") or ""), "edge", src_sig, [(b.get("text"), b.get("clips"), b.get("is_intro"),
                b.get("flashback")) for b in sb["beats"]]
            ], ensure_ascii=False, sort_keys=True).encode()).hexdigest()
            # Pre-populate voice_master.wav (>1MB) + storyboard_timed.json with overlapping shots (17..22 vs 18..23)
            (td / "voice_master.wav").write_bytes(b"0" * 1_100_000)
            bad_cached = {
                "voice_input": voice_input,
                "source_video": str(src),
                "audio_duration": 10.0,
                "scene_edit_version": ra.EDIT_VERSION,
                "beats": [
                    {
                        "phrase_id": "1.1", "text": sb["beats"][0]["text"], "edit_role": "action", "moment": "impact",
                        "audio_start": 0.0, "audio_dur": 5.0, "audio_end": 5.0,
                        "clips": [{"start": 10.0, "end": 22.0, "focus": 20.0}],
                    },
                    {
                        "phrase_id": "2.1", "text": sb["beats"][1]["text"], "edit_role": "action", "moment": "impact",
                        "audio_start": 5.0, "audio_dur": 5.0, "audio_end": 10.0,
                        "clips": [{"start": 18.0, "end": 28.0, "focus": 19.0}],  # Overlaps 1.1's src_end=22.0!
                    },
                ],
            }
            (td / "storyboard_timed.json").write_text(json.dumps(bad_cached, ensure_ascii=False), encoding="utf-8")
            logs = []
            with (
                mock.patch("builtins.print", side_effect=lambda *a, **kw: logs.append(" ".join(map(str, a)))),
                mock.patch.object(ra, "_tighten_voice_clip", side_effect=RuntimeError("STOP_AFTER_CACHE_DROP")),
                mock.patch("asyncio.run", side_effect=lambda coro: coro.close()),
            ):
                with self.assertRaises(RuntimeError) as ctx:
                    ra.synth_voice(1, sb, td, engine="edge")
            self.assertIn("STOP_AFTER_CACHE_DROP", str(ctx.exception))
            self.assertTrue(any("VOICE_CACHE_DROP" in ln for ln in logs), f"Expected VOICE_CACHE_DROP log, got: {logs}")

    def test_ensure_story_length_condenses_overlong_32_beats_and_single_over_85_word_beat(self):
        import re
        import recap_agent as ra

        # Case 1: 32 unique beats averaging ~59 words each (total ~1888 > 1750, like live Ep 10 at 1878 words).
        # Old Pass C prompted "50-64 từ/đoạn" (no reduction!) and stopped after 12 beats.
        # New Pass C must dynamically compute target_hi < avg_batch and condense cleanly <= 1700 words!
        def _make_beat(i: int, wc: int) -> dict:
            base = f"Ở diễn biến thứ {i}, nhân vật số {i} lao nhanh qua dãy hành lang dài rồi xoay người tung đòn phản công khiến đối thủ lùi mạnh về phía sau"
            words = base.split()
            pad_i = 0
            while len(words) < wc:
                pad_i += 1
                words.append(f"tình_tiết_{i}_{pad_i}")
            return {
                "text": " ".join(words[:wc]),
                "clips": [{"start": 10.0 + i * 35.0, "end": 28.0 + i * 35.0}],
            }

        data_long = {"beats": [_make_beat(i, 59) for i in range(1, 33)]}  # 32 * 59 = 1888 words
        seen_prompts = []

        class _CondenseRouter:
            def generate_json(self, prompt_text, system="", images=None, high_iq=True):
                seen_prompts.append(prompt_text)
                if "rút gọn CHỈ" not in prompt_text:
                    # Simulate Pass 0 full-draft call returning slightly overlong draft so Pass C exercises directly
                    return {"edits": [dict(id=i + 1, text=b["text"]) for i, b in enumerate(data_long["beats"])]}, "fake"
                # Parse target_hi from prompt "xuống còn khoảng X–Y từ/đoạn" and condense each requested beat to Y words!
                m_rng = re.search(r"khoảng\s+(\d+)[–-](\d+)\s+từ/đoạn", prompt_text)
                target_w = int(m_rng.group(2)) if m_rng else 55
                j_start = prompt_text.find("\n[{") + 1
                j_end = prompt_text.rfind("}]") + 2
                rows = json.loads(prompt_text[j_start:j_end])
                edits = []
                for r in rows:
                    ws = r["text"].split()
                    edits.append({"id": r["id"], "text": " ".join(ws[: max(24, min(target_w, len(ws) - 10))])})
                return {"edits": edits}, "fake"

        ra._ensure_story_length(_CondenseRouter(), data_long, "", [])
        final_total = sum(len(b["text"].split()) for b in data_long["beats"])
        self.assertLessEqual(final_total, 1750)
        self.assertGreaterEqual(final_total, 1000)
        cond_prompts = [p for p in seen_prompts if "rút gọn CHỈ" in p]
        self.assertTrue(cond_prompts)
        # Dynamic target_hi MUST be strictly below the 59-word average!
        m_first = re.search(r"khoảng\s+(\d+)[–-](\d+)\s+từ/đoạn", cond_prompts[0])
        self.assertIsNotNone(m_first)
        self.assertLess(int(m_first.group(2)), 59)

        # Case 2: Total <= 1750 (1500 words) but ONE single beat has 92 words (> 85).
        # Old Pass C didn't run at all and rejected the draft as too_short!
        data_one_long = {"beats": [_make_beat(1, 92)] + [_make_beat(i, 52) for i in range(2, 29)]}

        class _CondenseOneRouter:
            def generate_json(self, prompt_text, system="", images=None, high_iq=True):
                if "rút gọn CHỈ" not in prompt_text:
                    return {"edits": [dict(id=i + 1, text=b["text"]) for i, b in enumerate(data_one_long["beats"])]}, "fake"
                j_start = prompt_text.find("\n[{") + 1
                j_end = prompt_text.rfind("}]") + 2
                rows = json.loads(prompt_text[j_start:j_end])
                return {"edits": [{"id": r["id"], "text": " ".join(r["text"].split()[:65])} for r in rows]}, "fake"

        ra._ensure_story_length(_CondenseOneRouter(), data_one_long, "", [])
        self.assertLessEqual(max(len(b["text"].split()) for b in data_one_long["beats"]), 85)

    def test_wait_for_short_overload_recovers_expired_sibling_503_deadline(self):
        import llm_router as lr

        now = [1_800_000_100.0]
        slept = []
        with tempfile.TemporaryDirectory() as tmp:
            qs = lr.SharedQuotaCoordinator(Path(tmp) / "q.json", clock=lambda: now[0])
            r = lr.FreeLLMRouter(quota_store=qs, sleep_fn=lambda s: (slept.append(s), now.__setitem__(0, now[0] + s)), clock=lambda: now[0])
            r.render_recovery = True
            r.render_worker = "s2"
            # Deadline expired 6s ago while sibling key's HTTP 503 call was in flight -> MUST wait briefly and retry (True!), NOT abort!
            ok = r.wait_for_short_overload(now[0] - 6.0, {"overloaded_503": 1}, retry_index=0)
            self.assertTrue(ok)
            self.assertEqual(len(slept), 1)
            self.assertGreaterEqual(slept[0], 18.0)
            self.assertLessEqual(slept[0], 22.0)
            # Zero or very ancient deadline still returns False
            self.assertFalse(r.wait_for_short_overload(0.0, {"overloaded_503": 1}))
            self.assertFalse(r.wait_for_short_overload(now[0] - 300.0, {"overloaded_503": 1}))

    def test_nyaa_sxxeyy_search_and_reject_half_recap_episodes(self):
        from unittest import mock
        import anime_finder as af
        import self_heal as sh

        # 1) Reject .5 / Recap specials even when S01E13 appears in the title!
        self.assertFalse(af._matches_exact_episode(
            "Sample Anime S01E13 5 Recap 1080p CR WEB-DL AAC2.0 H.264-VARYG", 13, expected_season=1,
        ))
        self.assertFalse(af._matches_exact_episode(
            "[Group] Sample Anime - 13.5 [1080p]", 13, expected_season=1,
        ))
        self.assertTrue(af._matches_exact_episode(
            "[Judas] Sample Anime - S01E13 [1080p][HEVC x265 10bit]", 13, expected_season=1,
        ))
        self.assertTrue(af._matches_exact_episode(
            "[EMBER] Sample Anime S01E10 [1080p] [HEVC WEBRip]", 10, expected_season=1,
        ))
        self.assertTrue(af._matches_exact_episode(
            "Sample Anime S01E10 5.1ch 1080p WEB-DL", 10, expected_season=1,
        ))

        # 2) find_nyaa queries S01E10 / quoted "- 10" so ep 10 isn't buried behind 75 newer 1080p/10bit uploads!
        seen_urls = []
        sample_rss = (
            b'<rss xmlns:nyaa="https://nyaa.si/xmlns/nyaa" version="2.0"><channel><item>'
            b'<title>[EMBER] Sample Anime S01E10 [1080p] [HEVC WEBRip]</title>'
            b'<link>https://nyaa.si/download/123.torrent</link>'
            b'<nyaa:infoHash>0123456789abcdef0123456789abcdef01234567</nyaa:infoHash>'
            b'<nyaa:seeders>42</nyaa:seeders><nyaa:size>320.0 MiB</nyaa:size>'
            b'</item></channel></rss>'
        )
        with mock.patch.object(af, "_nyaa_fetch", side_effect=lambda u, **kw: (seen_urls.append(u), sample_rss)[1]):
            hits = af.find_nyaa("Sample Anime", ep=10, limit=5)
        self.assertEqual(len(hits), 1)
        self.assertTrue(any("S01E10" in u for u in seen_urls), f"Expected S01E10 query, got: {seen_urls}")

        # 2b) Season 2 queries strip redundant "Season 2" for the S02E10 query while enforcing season 2
        seen_s2 = []
        sample_s2_rss = sample_rss.replace(b"S01E10", b"S02E10")
        with mock.patch.object(af, "_nyaa_fetch", side_effect=lambda u, **kw: (seen_s2.append(u), sample_s2_rss)[1]):
            hits_s2 = af.find_nyaa("Sample Anime Season 2", ep=10, limit=5)
        self.assertEqual(len(hits_s2), 1)
        self.assertTrue(any("Sample+Anime+S02E10" in u for u in seen_s2), f"Expected stripped S02E10 query, got: {seen_s2}")

        # 3) has_python_fix_since with only_files=('anime_finder.py',) only matches anime_finder.py
        gh = sh._GitHubClient("owner/repo", "tok")
        with mock.patch.object(gh, "api", return_value={"status": "ahead", "files": [{"filename": "scene_editor.py"}]}):
            self.assertFalse(gh.has_python_fix_since("aaa1111", "bbb2222", only_files=("anime_finder.py",)))
        with mock.patch.object(gh, "api", return_value={"status": "ahead", "files": [{"filename": "anime_finder.py"}]}):
            self.assertTrue(gh.has_python_fix_since("aaa1111", "bbb2222", only_files=("anime_finder.py",)))

        # 4) waiting_llm transient 503 pause does NOT exhaust hard_12h retry cap after an anime_finder.py fix
        now_t = 1_800_000_000.0
        ledger = [
            {"server": "s2", "anime": "Sample Anime", "reason": "scene_match", "error_class": "scene_match", "completed_eps": 0, "ts": now_t - 4000},
            {"server": "s2", "anime": "Sample Anime", "reason": "waiting_llm", "error_class": "llm_503", "completed_eps": 1, "ts": now_t - 1500},
        ]
        ok, used = sh.can_auto_retry(
            ledger, "s2", "Sample Anime", now_ts=now_t,
            is_paused_resume=False, current_completed_eps=1, error_code="source_missing",
        )
        self.assertTrue(ok)
        self.assertEqual(used, 1)
        # Adding a second hard retry still enforces MAX_RETRIES_12H = 2
        ledger.append({"server": "s2", "anime": "Sample Anime", "reason": "source_missing", "error_class": "source_missing", "completed_eps": 1, "ts": now_t - 1300})
        ok2, used2 = sh.can_auto_retry(
            ledger, "s2", "Sample Anime", now_ts=now_t,
            is_paused_resume=False, current_completed_eps=1, error_code="source_missing",
        )
        self.assertFalse(ok2)
        self.assertEqual(used2, 2)


class TestStoryOpeningVoicePronunciationAndMetadataGuardDec29(unittest.TestCase):
    """Regression suite for Dec 29 storytelling, opening 30-60s, metadata-leak guard,
    ASR spoken-form matching, per-series pronunciation lexicon, chunking, and targeted resynthesis."""

    def test_metadata_dict_list_corruption_blocked_at_every_stage_and_recovered(self):
        from unittest import mock
        import qa_inspector as qi
        import recap_agent as ra

        # 1) Direct dict object AND stringified dict/list/metadata keys must be caught BEFORE str()
        raw_sb = {
            "beats": [
                {
                    "text": {"featured_adults": ["Tenjuin Elmore", "Tenjuin Van"]},
                    "clips": [{"start": 100.0, "end": 115.0}],
                },
                {
                    "text": "{'featured_adults': ['Tenjuin Elmore', 'Tenjuin Van']}.",
                    "clips": [{"start": 120.0, "end": 135.0}],
                },
                {
                    "text": "Oboro gượng dậy giữa phòng chờ rồi nhìn thẳng về phía người phụ nữ tóc bạc trước mặt.",
                    "clips": [{"start": 140.0, "end": 158.0}],
                },
            ]
        }
        norm = ra._normalize_storyboard(raw_sb)
        self.assertEqual(len(norm["beats"]), 3)
        # Corrupted beats MUST keep their clips so the event is never swallowed, while text is blanked & flagged
        for i in (0, 1):
            self.assertTrue(norm["beats"][i].get("_corrupted_text"))
            self.assertEqual(norm["beats"][i]["text"], "")
            self.assertTrue(norm["beats"][i]["clips"])
        self.assertEqual(norm["beats"][0].get("featured_adults"), ["Tenjuin Elmore", "Tenjuin Van"])
        self.assertFalse(norm["beats"][2].get("_corrupted_text"))

        # 2) detect_corrupted_narration_text catches raw dict/list/metadata and allows normal prose
        self.assertTrue(ra.detect_corrupted_narration_text({"featured_adults": ["A"]}))
        self.assertTrue(ra.detect_corrupted_narration_text("{'featured_adults': ['Tenjuin Elmore', 'Tenjuin Van']}."))
        self.assertTrue(ra.detect_corrupted_narration_text('["Tenjuin Elmore", "Tenjuin Van"]'))
        self.assertEqual(ra.detect_corrupted_narration_text("Cậu mở cửa bước vào (chưa kịp nói gì) thì thấy mọi người đã đứng chờ."), "")

        # 3) _voice_flags and audit_narration_quality must reject stringified dict leak
        leaked_sb = {
            "beats": [
                {"text": "Tối hôm ấy cậu nam sinh đi qua góc phố vắng và nhặt được tấm thẻ lạ.", "is_intro": True},
                {"text": "Sáng hôm sau bạn cùng lớp của cậu đột ngột biến mất khỏi trường.", "is_intro": True},
                {"text": "{'featured_adults': ['Tenjuin Elmore', 'Tenjuin Van']}."},
                {"text": "Người đối diện mỉm cười lạnh lùng rồi đưa ra lời đề nghị hợp tác ngay tại chỗ."},
            ]
        }
        flags = ra._voice_flags(leaked_sb)
        self.assertIn(3, flags)
        audit = ra.audit_narration_quality(leaked_sb, is_opening_ep=True)
        self.assertFalse(audit["passed"])
        self.assertTrue(any(i.get("type") == "corrupted_metadata_text" and i.get("beat") == 3 for i in audit["issues"]))

        # 4) synth_voice refuses to speak corrupted metadata BEFORE calling TTS
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            src = td / "ep04.mkv"
            src.write_bytes(b"0" * 64)
            bad_tts_sb = {
                "source_video": str(src),
                "source_duration": 300.0,
                "beats": [
                    {"text": "{'featured_adults': ['Tenjuin Elmore', 'Tenjuin Van']}.", "clips": [{"start": 10.0, "end": 20.0}]},
                ],
            }
            with self.assertRaises(ra.LLMUnavailableError) as ctx:
                ra.synth_voice(4, bad_tts_sb, td, engine="edge")
            self.assertEqual(getattr(ctx.exception, "state", ""), "storyboard_invalid")

        # 5) _rewrite_voice recovers a corrupted beat into a real sentence from clip/sub evidence
        class _RecoverRouter:
            def generate_json(self, prompt_text, system="", images=None, high_iq=True):
                return {
                    "edits": [{
                        "id": 1,
                        "text": "Giữa lúc trường quay rối loạn, Tenjuin Elmore cùng người chú Tenjuin Van bước thẳng tới trước mặt Oboro.",
                    }]
                }, "fake"

        to_recover = {
            "beats": [
                {
                    "text": "",
                    "_corrupted_text": True,
                    "_corrupted_reason": "dữ liệu metadata/JSON lọt vào lời kể",
                    "clips": [{"start": 188.0, "end": 195.0}],
                },
                {
                    "text": "Oboro nhếch mép đáp lại khiến người chú đứng cạnh lập tức quát mắng.",
                    "clips": [{"start": 195.0, "end": 205.0}],
                },
            ]
        }
        subs = [{"start": 189.0, "end": 194.0, "text": "Tenjuin Elmore and Tenjuin Van arrive to meet Oboro."}]
        ra._rewrite_voice(_RecoverRouter(), to_recover, subs, [], extra_flags={1: "dữ liệu metadata/JSON lọt vào lời kể"})
        self.assertFalse(to_recover["beats"][0].get("_corrupted_text"))
        self.assertIn("Elmore", to_recover["beats"][0]["text"])
        self.assertEqual(ra.detect_corrupted_narration_text(to_recover["beats"][0]["text"]), "")

        # 6) qa_inspector.audit_audio_and_asr flags corrupted metadata as hard error -> passed=False
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            wav = td / "a.wav"
            subprocess.run(
                ["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "sine=frequency=440:duration=3", "-ar", "48000", "-ac", "2", str(wav)],
                check=True,
            )
            qa_res = qi.audit_audio_and_asr(wav, leaked_sb, run_asr=False)
            self.assertFalse(qa_res["passed"])
            self.assertTrue(any(i.get("type") == "corrupted_narration_text" and i.get("severity") == "error" for i in qa_res["issues"]))

    def test_qa_inspector_zero_asr_hard_fails_and_spoken_form_proper_noun_passes(self):
        import types
        from unittest import mock
        import qa_inspector as qi

        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            wav = td / "voice.wav"
            subprocess.run(
                ["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "sine=frequency=330:duration=8", "-ar", "48000", "-ac", "2", str(wav)],
                check=True,
            )

            class _Seg:
                def __init__(self, start, end, text):
                    self.start, self.end, self.text = start, end, text

            # Case A: 0% ASR on phrase 13.1 MUST hard-fail passed=False (no longer silent warning!)
            sb_zero = {
                "beats": [
                    {
                        "phrase_id": "12.1",
                        "text": "Oboro ngã gục xuống sàn giữa sự hoảng loạn của ê-kíp trường quay.",
                        "spoken_text": "Ô bô rô ngã gục xuống sàn giữa sự hoảng loạn của ê kíp trường quay.",
                        "audio_start": 0.0, "audio_end": 4.0,
                    },
                    {
                        "phrase_id": "13.1",
                        "text": "Tenjuin Elmore bước ra đề nghị hợp tác ngay trước mặt cậu.",
                        "spoken_text": "Ten ju in En mo bước ra đề nghị hợp tác ngay trước mặt cậu.",
                        "audio_start": 4.1, "audio_end": 7.8,
                    },
                ]
            }

            class _FakeModelZero:
                def transcribe(self, *a, **kw):
                    return [
                        _Seg(0.0, 3.9, "Ô bô rô ngã gục xuống sàn giữa sự hoảng loạn của ê kíp trường quay"),
                        _Seg(4.1, 7.7, "xyz hoàn toàn lệch"),
                    ], None

            fake_fw = types.SimpleNamespace(WhisperModel=lambda *a, **kw: _FakeModelZero())
            with mock.patch.dict(sys.modules, {"faster_whisper": fake_fw}):
                res_zero = qi.audit_audio_and_asr(wav, sb_zero, run_asr=True)
            self.assertFalse(res_zero["passed"])
            self.assertEqual(res_zero["asr_status"], "failed")
            self.assertTrue(any(i.get("type") == "asr_beat_zero_match" and i.get("severity") == "error" for i in res_zero["issues"]))

            # Case B: Proper names spoken phonetically with 1-char ASR jitter MUST pass cleanly!
            sb_spoken = {
                "beats": [
                    {
                        "phrase_id": "1.1",
                        "text": "Ageha tỉnh dậy trên chiếc giường lạ lẫm ở căn phòng của Yagumo Matsuri.",
                        "spoken_text": "A ghê ha tỉnh dậy trên chiếc giường lạ lẫm ở căn phòng của Ya gu mô Ma xu ri.",
                        "audio_start": 0.0, "audio_end": 7.5,
                    }
                ]
            }

            class _FakeModelPhonetic:
                def transcribe(self, *a, **kw):
                    return [
                        _Seg(0.0, 7.4, "A kê ha tỉnh dậy trên chiếc giường lạ lẫm ở căn phòng của Da gu mô Ma xu ri"),
                    ], None

            fake_fw2 = types.SimpleNamespace(WhisperModel=lambda *a, **kw: _FakeModelPhonetic())
            with mock.patch.dict(sys.modules, {"faster_whisper": fake_fw2}):
                res_ok = qi.audit_audio_and_asr(wav, sb_spoken, run_asr=True)
            self.assertTrue(res_ok["passed"], f"Expected spoken-form phonetic match to pass, got: {res_ok}")
            self.assertEqual(res_ok["asr_status"], "passed")
            self.assertGreaterEqual(res_ok["metrics"]["asr"]["word_overlap"], 0.85)
            self.assertEqual(res_ok["defective_beats"], [])

    def test_opening_30_60s_rejects_broken_patterns_and_accepts_diverse_natural_openings(self):
        import recap_agent as ra

        # 1) Old broken opening (card vanished -> fell on ground; sudden 'nhớ lại lời tiên tri'; duplicate disappearance)
        broken_opening = {
            "beats": [
                {
                    "text": "Nam sinh Yoshina Ageha nghe điện thoại công cộng giữa đêm vắng rồi chiếc thẻ điện thoại màu đỏ xuất hiện trong tay cậu trước khi tan biến vào hư vô.",
                    "is_intro": True, "audio_start": 0.0, "audio_end": 10.9,
                },
                {
                    "text": "Nhìn xuống tấm thẻ lạ lùng mang dòng chữ Psyren vừa rơi xuống đất, Ageha chết lặng vì không hiểu chuyện gì vừa xảy ra.",
                    "is_intro": True, "audio_start": 11.0, "audio_end": 17.1,
                },
                {
                    "text": "Nhớ lại lời tiên tri rợn gáy mà cô từng thốt ra về thảm họa, Ageha càng thêm tò mò về tấm thẻ đỏ trong túi áo.",
                    "audio_start": 39.5, "audio_end": 47.2,
                },
                {
                    "text": "Amamiya khựng lại giây lát trước khi cất lời nhờ vả và mất tích ngay sau ngày hôm đó.",
                    "audio_start": 75.0, "audio_end": 79.8,
                },
                {
                    "text": "Chỉ vỏn vẹn một ngày sau lời hứa đó, Amamiya bỗng dưng biến mất khỏi trường học mà không để lại dấu vết nào.",
                    "audio_start": 79.9, "audio_end": 85.6,
                },
            ]
        }
        bad_res = ra.audit_narration_quality(broken_opening, is_opening_ep=True)
        bad_types = {i.get("type") for i in bad_res["issues"]}
        self.assertFalse(bad_res["passed"])
        self.assertIn("causal_object_contradiction", bad_types)
        self.assertIn("opening_unexplained_jump", bad_types)
        self.assertIn("adjacent_event_duplicate", bad_types)

        # 2) Ep 2+ repeated rumor prologue, broken collocation, vague 'các nhân vật', raw English verb
        ep1_state = ra.build_story_state(None, ep_num=1, sb=broken_opening)
        bad_ep2 = {
            "beats": [
                {"text": "Bầu trời thành phố bất chợt đổ chuông từ chiếc điện thoại công cộng, khiến đám học sinh bàn tán về lời đồn kỳ quái dẫn đến thiên đường."},
                {"text": "Các nhân vật hoang mang chạy qua nhà ga khi chuông bốt công cộng ringing vang dội."},
                {"text": "Cả nhóm lập tức mở cửa bước ra ngoài đường lớn tìm đường thoát thân."},
            ]
        }
        bad_ep2_res = ra.audit_narration_quality(bad_ep2, is_opening_ep=False, story_state=ep1_state)
        self.assertFalse(bad_ep2_res["passed"])
        bad_ep2_types = {i.get("type") for i in bad_ep2_res["issues"]}
        self.assertIn("repeated_episode_prologue", bad_ep2_types)
        self.assertIn("editorial_voice", bad_ep2_types)

        # 3) GOOD continuous opening (grounded premise -> clear inciting event -> natural character relation -> goal)
        good_opening_a = {
            "beats": [
                {
                    "text": "Tối hôm ấy trên đường về nhà, nam sinh năm nhất cấp ba Yoshina Ageha nghe tiếng điện thoại công cộng đổ chuông giữa góc phố vắng.",
                    "is_intro": True, "audio_start": 0.0, "audio_end": 7.5,
                },
                {
                    "text": "Cậu nhấc máy nhưng đầu dây bên kia im bặt, chỉ còn một tấm thẻ điện thoại màu đỏ mang dòng chữ Psyren nằm ngay trong bốt.",
                    "is_intro": True, "audio_start": 7.6, "audio_end": 15.2,
                },
                {
                    "text": "Sáng hôm sau tới trường, Ageha vô tình nhặt được chiếc ví rơi của Amamiya Sakurako, cô bạn từ nhỏ học cùng lớp nhưng dạo gần đây sống khép kín lạ thường.",
                    "audio_start": 15.3, "audio_end": 24.8,
                },
                {
                    "text": "Lúc mở ví kiểm tra, cậu khựng lại vì bên trong có một tấm thẻ đỏ giống hệt thứ mình vừa nhặt đêm qua.",
                    "audio_start": 24.9, "audio_end": 31.5,
                },
                {
                    "text": "Ageha mang ví trả tận tay rồi hỏi thẳng về dòng chữ Psyren, nhưng Amamiya lập tức né tránh và chỉ kịp nhờ cậu giúp nếu có chuyện.",
                    "audio_start": 31.6, "audio_end": 40.0,
                },
                {
                    "text": "Ngay hôm sau cô biến mất khỏi trường, buộc Ageha tự lần theo manh mối từ câu lạc bộ huyền bí.",
                    "audio_start": 40.1, "audio_end": 47.0,
                },
            ]
        }
        res_a = ra.audit_narration_quality(good_opening_a, is_opening_ep=True)
        self.assertTrue(res_a["passed"], f"Clean opening A should pass, got: {res_a['issues']}")

        # 4) GOOD unrelated anime #1 (Dark Summoner fantasy/action style) -> MUST PASS
        good_fantasy = {
            "beats": [
                {"text": "Vừa ra khỏi cổng thành làm nhiệm vụ tuần tra, nhóm mạo hiểm của Haru chạm trán ngay một con sói khổng lồ lao ra từ bìa rừng.", "is_intro": True},
                {"text": "Haru lập tức rút kiếm áp sát để ghìm đầu con thú, còn cung thủ Eury đứng phía sau giương cung bắn yểm trợ liên tiếp.", "is_intro": True},
                {"text": "Thấy con sói vẫn chưa gục, Amona nhanh tay triệu hồi Imp giáng luồng sét thẳng xuống hạ gục nó ngay trước mắt cả đội."},
                {"text": "Haru mừng rỡ ôm chầm lấy Amona, nhưng thần quan tập sự Roni lập tức phản đối vì không chấp nhận việc chung đội với người mượn sức quỷ."},
            ]
        }
        res_f = ra.audit_narration_quality(good_fantasy, is_opening_ep=True)
        self.assertTrue(res_f["passed"], f"Clean fantasy opening should pass, got: {res_f['issues']}")

        # 5) GOOD unrelated anime #2 (quiet slice-of-life, NO disaster/catastrophe!) -> MUST PASS
        good_sol = {
            "beats": [
                {"text": "Buổi sáng đầu tuần ở thị trấn ven biển, cô bé đầu bếp tập sự Hana mở cửa tiệm bánh nhỏ của gia đình trước khi nắng lên.", "is_intro": True},
                {"text": "Vừa đặt mẻ bánh mì nóng lên kệ, cô thấy cậu bạn hàng xóm Ren chạy vội ngang qua cửa với chiếc cặp mở tung.", "is_intro": True},
                {"text": "Hana gọi với theo đưa chiếc khăn quàng cậu đánh rơi, mở đầu cho một buổi sáng rộn ràng ở góc phố quen thuộc."},
            ]
        }
        res_sol = ra.audit_narration_quality(good_sol, is_opening_ep=True)
        self.assertTrue(res_sol["passed"], f"Quiet slice-of-life opening should pass, got: {res_sol['issues']}")

        # 6) GOOD Ep 2+ with a GENUINE new phone-booth plot event (NOT repeating Ep 1 urban legend!) -> MUST PASS
        ep1_clean_state = ra.build_story_state(None, ep_num=1, sb=good_opening_a)
        good_ep2_new_event = {
            "beats": [
                {"text": "Lần theo tờ ghi chép từ câu lạc bộ huyền bí, Ageha đứng trước bốt điện thoại ở ga đông và bất ngờ nhận được cuộc gọi từ chính số máy của Amamiya."},
                {"text": "Chưa kịp hỏi cô đang ở đâu, tiếng còi chói tai vang lên kéo cậu thẳng qua cánh cổng ánh sáng sang vùng hoang mạc đổ nát."},
                {"text": "Đặt chân xuống bãi cát khô cằn, Ageha nghe tiếng gầm lớn vọng lại từ dãy tòa nhà sụp đổ phía trước."},
            ]
        }
        res_ep2_ok = ra.audit_narration_quality(good_ep2_new_event, is_opening_ep=False, story_state=ep1_clean_state)
        self.assertTrue(res_ep2_ok["passed"], f"Legitimate new phone-booth plot event on Ep 2 must pass, got: {res_ep2_ok['issues']}")

    def test_story_state_recurring_prologue_detection_and_checkpoint_sync_files(self):
        import checkpoint_utils as cu
        import recap_agent as ra

        # 1) Checkpoint sync lists persist both story_state.json and series_lexicon.json
        self.assertIn("story_state.json", cu._WORK_SYNC_FILES)
        self.assertIn("series_lexicon.json", cu._WORK_SYNC_FILES)
        self.assertIn("story_state.json", cu._DRAFT_SYNC_FILES)
        self.assertIn("series_lexicon.json", cu._DRAFT_SYNC_FILES)

        # 2) Recurring cold-open subtitle detection on Ep 2+ vs fresh Ep 2 dialogue
        ep1_subs = [
            {"start": 2.0, "end": 7.0, "text": "Have you heard the urban legend about the mysterious red telephone card and payphone?"},
            {"start": 7.5, "end": 14.0, "text": "People say anyone who dials that number disappears to a hidden paradise."},
            {"start": 90.0, "end": 95.0, "text": "Ageha walks into classroom late."},
        ]
        ep1_sb = {"title": "Sample Mystery", "beats": [{"text": "Ageha nhặt tấm thẻ đỏ trước bốt điện thoại."}, {"text": "Cậu lao vào phòng tìm Amamiya."}]}
        st = ra.build_story_state(None, ep_num=1, sb=ep1_sb, subs=ep1_subs)
        self.assertEqual(st["last_ep"], 1)
        self.assertTrue(st["cold_open_sub_samples"])
        self.assertTrue(st["active_threads"])

        ep2_recurring_subs = [
            {"start": 1.5, "end": 6.5, "text": "Have you heard the urban legend about the mysterious red telephone card and payphone?"},
            {"start": 7.0, "end": 13.5, "text": "People say anyone who dials that number disappears to a hidden paradise."},
            {"start": 62.0, "end": 68.0, "text": "Now Matsuri begins teaching the group how to survive."},
        ]
        win = ra._detect_recurring_prologue_window(ep2_recurring_subs, st)
        self.assertIsNotNone(win)
        self.assertLessEqual(win[0], 2.0)
        self.assertGreaterEqual(win[1], 13.5)

        ep2_fresh_subs = [
            {"start": 3.0, "end": 8.0, "text": "Matsuri pours hot coffee and explains the training plan inside the apartment."},
            {"start": 9.0, "end": 15.0, "text": "Hiryu asks how long it takes to control the new ability safely."},
        ]
        self.assertIsNone(ra._detect_recurring_prologue_window(ep2_fresh_subs, st))

    def test_per_series_pronunciation_lexicon_chunking_cache_invalidation_and_resynth(self):
        from unittest import mock
        import pronunciation as pron
        import recap_agent as ra
        import scene_editor as se
        from vendor.recap_builder import _tts_phonetic

        nh_dir = str(Path(__file__).resolve().parent / "vendor" / "ngoc-huyen-4.0")
        if nh_dir not in sys.path:
            sys.path.insert(0, nh_dir)
        from ke_chuyen import split_meaning_chunks
        from phat_am import prepare_text

        # 1) Series lexicon separates names vs terms, prioritizes longest alias, preserves display text
        lex = pron.build_series_pronunciation_lexicon(
            anime_title="PSYREN",
            anime_info={
                "title": "PSYREN",
                "synopsis": "Yoshina Ageha, Amamiya Sakurako, Hiryu, Yagumo Matsuri, Oboro, Kabuto, Tenjuin Elmore, Psyren, PSI, Tavoo, WISE",
            },
            custom_overrides={"Oboro": "Ô bô rô"},
        )
        self.assertIn("Yoshina Ageha", lex["names"])
        self.assertIn("WISE", lex["names"])
        self.assertIn("PSI", lex["terms"])
        sample = "Yoshina Ageha cùng Amamiya Sakurako, Hiryu, Yagumo Matsuri, Oboro và Kabuto dùng PSI chống Tavoo trong Psyren."
        spoken_core = pron.prepare_spoken_text(sample, lex)
        spoken_nh40 = prepare_text(sample, lex)
        spoken_edge = _tts_phonetic(sample, lexicon=lex)
        self.assertEqual(spoken_core, spoken_nh40)
        self.assertEqual(spoken_core, spoken_edge)
        for raw_tok in ("Yoshina", "Ageha", "Amamiya", "Sakurako", "Hiryu", "Matsuri", "Oboro", "Kabuto", "Psyren", "PSI", "Tavoo"):
            self.assertNotIn(raw_tok, spoken_core, f"Raw token '{raw_tok}' leaked into spoken text: {spoken_core}")
        self.assertIn("Yô shi na A ghê ha", spoken_core)
        self.assertIn("A ma mi ya Sa cu ra cô", spoken_core)
        self.assertIn("Pi Ét Ai", spoken_core)
        self.assertIn("Sai ren", spoken_core)

        # Second unrelated anime names work automatically without hardcoding
        other_sample = "Haru cùng Eury và Amona phối hợp đánh gục Imp trước ánh mắt của Roni."
        other_spoken = pron.prepare_spoken_text(other_sample, None)
        self.assertIn("Ha ru", other_spoken)
        self.assertIn("Iu ri", other_spoken)
        self.assertIn("A mô na", other_spoken)
        self.assertIn("Rô ni", other_spoken)
        self.assertNotIn("Eury", other_spoken)

        # 2) Custom override changes signature (invalidating stale TTS cache cleanly)
        lex_override = pron.build_series_pronunciation_lexicon(
            anime_title="PSYREN",
            existing_lexicon=lex,
            custom_overrides={"Ageha": "A gê ha"},
        )
        self.assertNotEqual(lex["signature"], lex_override["signature"])
        self.assertIn("A gê ha", pron.prepare_spoken_text("Ageha bước tới.", lex_override))

        # 3) Meaning chunking protects multi-word atomic names & avoids <4-word orphan tails
        atomic = pron.extract_atomic_spoken_spans(lex)
        long_spoken = (
            "Giữa lúc tình hình căng thẳng cực độ ở hành lang tối tăm đầy khói bụi, "
            "Yô shi na A ghê ha và A ma mi ya Sa cu ra cô lập tức lao ra chắn trước lối đi chính."
        )
        chunks, _ = split_meaning_chunks(long_spoken, max_chars=90, atomic_spans=atomic)
        self.assertTrue(any("Yô shi na A ghê ha" in c for c in chunks), f"Atomic name split across chunks: {chunks}")
        self.assertTrue(any("A ma mi ya Sa cu ra cô" in c for c in chunks), f"Atomic name split across chunks: {chunks}")

        long_vn = (
            "Trong khi cả nhóm vẫn đang lần mò từng dãy hành lang dài tít tắp giữa màn sương dày đặc không thấy lối ra, "
            "cậu bất ngờ nghe tiếng chuông vang lên phía sau lưng, ở đó."
        )
        phrases = se.narration_phrases(long_vn)
        self.assertTrue(all(len(p.split()) >= 4 for p in phrases), f"Orphan <4-word tail produced: {phrases}")

        # 4) resynth_defective_phrases only re-synthesizes flagged phrase(s), keeps untouched phrase wav, rebuilds master
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            tts_dir = td / "tts"
            tts_dir.mkdir()
            w1 = tts_dir / "p1.wav"
            w2 = tts_dir / "p2.wav"
            for wp, freq in ((w1, 330), (w2, 440)):
                subprocess.run(
                    ["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", f"sine=frequency={freq}:duration=1.5", "-ar", "48000", "-ac", "1", str(wp)],
                    check=True,
                )
            pron.save_series_lexicon(td / "series_lexicon.json", lex)
            timed_sb = {
                "voice": "Edge-TTS",
                "audio_duration": 3.08,
                "beats": [
                    {"phrase_id": "1.1", "text": "Ageha đứng lặng giữa góc phố vắng.", "audio_file": str(w1), "audio_start": 0.0, "audio_dur": 1.5, "audio_end": 1.5},
                    {"phrase_id": "1.2", "text": "Amamiya Sakurako quay lưng bước vội đi.", "audio_file": str(w2), "audio_start": 1.58, "audio_dur": 1.5, "audio_end": 3.08},
                ],
            }

            def _fake_tighten(src_mp3: Path, dst_wav: Path, tempo: float = 1.12):
                subprocess.run(
                    ["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "sine=frequency=520:duration=1.8", "-ar", "48000", "-ac", "1", str(dst_wav)],
                    check=True,
                )

            with (
                mock.patch("asyncio.run", side_effect=lambda coro: coro.close()),
                mock.patch.object(ra, "_tighten_voice_clip", side_effect=_fake_tighten),
            ):
                repaired = ra.resynth_defective_phrases(
                    1, timed_sb, td, [{"phrase_id": "1.2", "beat_index": 1, "overlap": 0.0}],
                    engine="edge", attempt=1,
                )
            self.assertEqual(repaired, ["1.2"])
            self.assertEqual(timed_sb["beats"][0]["audio_file"], str(w1))
            self.assertNotEqual(timed_sb["beats"][1]["audio_file"], str(w2))
            self.assertTrue(Path(timed_sb["beats"][1]["audio_file"]).is_file())
            self.assertIn("A ma mi ya Sa cu ra cô", timed_sb["beats"][1]["spoken_text"])
            self.assertTrue((td / "voice_master.wav").is_file())
            self.assertTrue((td / "storyboard_timed.json").is_file())

    def test_canonical_105x_playback_speed_video_voice_sync_and_real_render(self):
        import types
        import numpy as np
        import recap_agent as ra
        import scene_editor as se
        from video_profile import VIDEO_PLAYBACK_SPEED, probe_stream_signature

        # 1) Single source of truth is 1.05x
        self.assertAlmostEqual(VIDEO_PLAYBACK_SPEED, 1.05, places=4)

        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            # 2) Verify _render_nh40_phrase applies FFmpeg atempo=1.05 cleanly (2.10s raw -> ~2.00s output)
            sr = 24000
            raw_wave = (0.25 * np.sin(2.0 * np.pi * 440.0 * np.arange(int(sr * 2.10)) / sr)).astype(np.float32)

            class _FakeReader:
                def render(self, part, seed=0, turn=0, max_auto_tries=3):
                    return raw_wave, 1, 0

            def _fake_plan(txt, dictionary=None, pacing="chuan", atomic_spans=None):
                return [types.SimpleNamespace(text=txt, pause=0.0)]

            def _fake_join(waves, rate, pauses):
                return waves[0]

            class _FakeSF:
                @staticmethod
                def write(path, data, samplerate, subtype="PCM_16"):
                    import wave
                    pcm = (np.clip(data, -1.0, 1.0) * 32767.0).astype(np.int16)
                    with wave.open(str(path), "wb") as wf:
                        wf.setnchannels(1)
                        wf.setsampwidth(2)
                        wf.setframerate(samplerate)
                        wf.writeframes(pcm.tobytes())

            out_105 = td / "phrase_105.wav"
            ra._render_nh40_phrase(
                _FakeReader(), _fake_plan, _fake_join, sr, _FakeSF,
                ep_num=1, phrase_idx=0, txt="Cậu bước nhanh qua hành lang dài.", tag="", pacing="chuan",
                series_lexicon=None, atomic_spans=[], out_wav=out_105,
            )
            dur_105 = ra.probe_duration(out_105)
            self.assertAlmostEqual(dur_105, 2.10 / 1.05, delta=0.04, msg=f"Expected ~2.00s at 1.05x, got {dur_105}")

            # 3) Real FFmpeg 1080p render at 1.05x with 2 beats, verifying exact shot speed, nb_frames, AV sync & frame alignment
            src_mkv = td / "src.mkv"
            subprocess.run(
                [
                    "ffmpeg", "-y", "-v", "error",
                    "-f", "lavfi", "-i", "testsrc2=size=640x360:rate=30:duration=12",
                    "-f", "lavfi", "-i", "sine=frequency=220:duration=12",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "ultrafast",
                    "-c:a", "aac", "-shortest", str(src_mkv),
                ],
                check=True,
            )
            voice_wav = td / "voice_master.wav"
            subprocess.run(
                [
                    "ffmpeg", "-y", "-v", "error",
                    "-f", "lavfi", "-i", "sine=frequency=440:duration=4.0",
                    "-ar", "48000", "-ac", "2", "-c:a", "pcm_s16le", str(voice_wav),
                ],
                check=True,
            )
            sb = {
                "source_video": str(src_mkv),
                "source_duration": 12.0,
                "audio_duration": 4.0,
                "scene_edit_version": se.EDIT_VERSION,
                "beats": [
                    {
                        "phrase_id": "1.1", "edit_role": "action", "moment": "impact", "is_intro": True,
                        "text": "Nhân vật lao tới rút kiếm chặn đòn tấn công đầu tiên.",
                        "audio_start": 0.0, "audio_dur": 2.0, "audio_end": 2.0,
                        "clips": [{"start": 1.0, "end": 4.0, "focus": 2.2, "key_shot": True}],
                    },
                    {
                        "phrase_id": "2.1", "edit_role": "reaction", "moment": "reveal", "is_intro": True,
                        "text": "Đối thủ khựng lại trước luồng ánh sáng vừa bùng lên.",
                        "audio_start": 2.0, "audio_dur": 2.0, "audio_end": 4.0,
                        "clips": [{"start": 5.0, "end": 8.0, "focus": 6.4, "reaction_shot": True}],
                    },
                ],
            }
            se.pace_sequence(sb)
            plan = ra._build_shot_plan(sb)
            self.assertEqual(len(plan), 2)
            for sh in plan:
                self.assertAlmostEqual(sh["speed"], 1.05, places=3)
            self.assertTrue(ra.audit_timeline_milestones(sb, plan)["passed"])

            (td / "storyboard_timed.json").write_text(json.dumps(sb, ensure_ascii=False), encoding="utf-8")
            out_mp4 = td / "ep01_final.mp4"
            ra.render_episode(1, td, out_mp4, watermark="akame review")
            sig = probe_stream_signature(out_mp4)
            self.assertTrue(sig["ok"], sig)
            self.assertEqual((sig["width"], sig["height"]), (1920, 1080))
            self.assertAlmostEqual(sig["duration_sec"], 4.0, delta=0.08)

            # 4) Tight clip (exact 1.0x span) falls back smoothly to 1.00x without failing; >1.05x still fails QA!
            sb_tight = {
                "source_video": str(src_mkv),
                "audio_duration": 2.0,
                "scene_edit_version": se.EDIT_VERSION,
                "beats": [{
                    "phrase_id": "1.1", "edit_role": "dialogue", "moment": "normal",
                    "audio_start": 0.0, "audio_dur": 2.0, "audio_end": 2.0,
                    "clips": [{"start": 1.0, "end": 3.0, "focus": 2.0}],
                }],
            }
            se.pace_sequence(sb_tight)
            plan_tight = ra._build_shot_plan(sb_tight)
            self.assertAlmostEqual(plan_tight[0]["speed"], 1.0, places=3)
            self.assertTrue(ra.audit_timeline_milestones(sb_tight, plan_tight)["passed"])

            bad_plan = [{**plan[0], "speed": 1.25}, plan[1]]
            bad_ms = ra.audit_timeline_milestones(sb, bad_plan)
            self.assertFalse(bad_ms["passed"])
            self.assertTrue(any(i.get("type") == "speed_out_of_range" for i in bad_ms["issues"]))

    def test_ensure_story_length_salvages_single_id_typo_via_pass_a_and_keeps_strict_bad_shape_guards(self):
        """Repro live run 52488592924 (18/18, missing=[6], extra=[26]): salvage 17 exact IDs and repair only beat 6."""
        import recap_agent as ra

        def _beat(i: int, wc: int = 68, prefix: str = "g") -> dict:
            return {
                "id": i,
                "text": " ".join(f"{prefix}{i}_{j}" for j in range(wc)) + ".",
                "clips": [{"start": i * 60.0, "end": i * 60.0 + 45.0}],
            }

        # Case 1: 18/18 where beat 6 has typo id=26 -> keeps 17 valid IDs, calls Pass A ONLY for beat 6!
        data_ok = {"beats": [_beat(i, 42, "orig") for i in range(1, 19)]}
        pass0_edits = [
            {"id": (26 if i == 6 else i), "text": " ".join(f"p0_{i}_{j}" for j in range(68)) + "."}
            for i in range(1, 19)
        ]
        seen_prompts = []

        def fake_recover(prompt, **kwargs):
            seen_prompts.append(prompt)
            if len(seen_prompts) == 1:
                return {"edits": pass0_edits}, "mock"
            # Pass A must request ONLY beat 6 with missing-ID reason
            self.assertIn("THIẾU ID", prompt)
            self.assertIn('"id": 6', prompt)
            return {"edits": [{"id": 6, "text": " ".join(f"fixed6_{j}" for j in range(68)) + "."}]}, "mock"

        mock_r = unittest.mock.Mock()
        mock_r.generate_json.side_effect = fake_recover
        ra._ensure_story_length(mock_r, data_ok, "[365s] Thoại đoạn 6.", [])
        self.assertEqual(len(seen_prompts), 2)
        self.assertEqual(len(data_ok["beats"]), 18)
        self.assertTrue(data_ok["beats"][5]["text"].startswith("fixed6_0"))
        self.assertTrue(data_ok["beats"][0]["text"].startswith("p0_1_0"))

        # Case 2: If Pass A ALSO fails to return beat 6 -> MUST still raise StoryboardDraftError(bad_shape)!
        data_fail = {"beats": [_beat(i, 42, "orig") for i in range(1, 19)]}
        mock_fail = unittest.mock.Mock()
        mock_fail.generate_json.side_effect = [
            ({"edits": pass0_edits}, "mock"),
            ({"edits": [{"id": 99, "text": "sai id."}]}, "mock"),
        ]
        with self.assertRaises(ra.StoryboardDraftError) as ctx_f:
            ra._ensure_story_length(mock_fail, data_fail, "[365s] Thoại đoạn 6.", [])
        self.assertEqual(ctx_f.exception.reason_code, "bad_shape")
        self.assertEqual(ctx_f.exception.missing_ids, [6])

        # Case 3: Duplicate IDs or corrupted dict metadata in Pass 0 MUST NOT salvage -> immediate bad_shape!
        data_dup = {"beats": [_beat(i, 42, "orig") for i in range(1, 19)]}
        dup_edits = [{"id": (5 if i == 6 else i), "text": " ".join(f"d{i}_{j}" for j in range(68)) + "."} for i in range(1, 19)]
        mock_dup = unittest.mock.Mock()
        mock_dup.generate_json.return_value = ({"edits": dup_edits}, "mock")
        with self.assertRaises(ra.StoryboardDraftError) as ctx_d:
            ra._ensure_story_length(mock_dup, data_dup, "", [])
        self.assertEqual(ctx_d.exception.reason_code, "bad_shape")
        self.assertEqual(mock_dup.generate_json.call_count, 1)

    def test_ensure_story_length_expands_short_20_beat_draft_with_overshoot_and_mixed_chunk(self):
        """Repro live run 52479500861 (795 < 1000 words, 20 beats): keep >85w expansions for Pass C and skip shrunken beats."""
        import recap_agent as ra

        beats20 = [
            {
                "id": i,
                "text": " ".join(f"sh{i}_{j}" for j in range(40)) + ".",
                "clips": [{"start": i * 50.0, "end": i * 50.0 + 40.0}],
            }
            for i in range(1, 21)
        ]  # 800 words
        data = {"beats": beats20}
        calls = []

        def fake_gen(prompt, **kwargs):
            calls.append(prompt)
            if len(calls) == 1:
                # Pass 0 barely echoes 800 words
                return {"edits": [{"id": i, "text": beats20[i - 1]["text"]} for i in range(1, 21)]}, "mock"
            if "mở rộng CHỈ" in prompt:
                j_start = prompt.find("\n[{") + 1
                j_end = prompt.rfind("}]") + 2
                rows = json.loads(prompt[j_start:j_end])
                edits = []
                for idx_r, r in enumerate(rows):
                    if idx_r == 0:
                        # Beat accidentally shortened -> must be skipped individually without aborting the chunk!
                        edits.append({"id": r["id"], "text": " ".join(f"short_{r['id']}_{k}" for k in range(28)) + "."})
                    elif idx_r == 1:
                        # Beat slightly overshoots 85w (90w <= 98w) -> kept in Pass B, trimmed cleanly by Pass C!
                        edits.append({"id": r["id"], "text": " ".join(f"ov_{r['id']}_{k}" for k in range(90)) + "."})
                    else:
                        edits.append({"id": r["id"], "text": " ".join(f"ex_{r['id']}_{k}" for k in range(74)) + "."})
                return {"edits": edits}, "mock"
            if "rút gọn CHỈ" in prompt:
                j_start = prompt.find("\n[{") + 1
                j_end = prompt.rfind("}]") + 2
                rows = json.loads(prompt[j_start:j_end])
                return {"edits": [{"id": r["id"], "text": " ".join(r["text"].split()[:76]) + "."} for r in rows]}, "mock"
            return {"edits": []}, "mock"

        mock_r = unittest.mock.Mock()
        mock_r.generate_json.side_effect = fake_gen
        ra._ensure_story_length(mock_r, data, "[55s] Thoại gốc.", [])
        final_wcs = [len(b["text"].split()) for b in data["beats"]]
        self.assertGreaterEqual(sum(final_wcs), 1000)
        self.assertLessEqual(max(final_wcs), 85)
        self.assertTrue(any("rút gọn CHỈ" in p for p in calls), "Expected Pass C to trim >85w Pass B expansion")

    def test_tighten_beat_narration_for_footage_retries_with_feedback_and_guards_metadata(self):
        """Repro live run 52479513339 ('Lời rút gọn chưa đạt'): retry once with feedback, accept 3w on tight budget, block corrupt."""
        import recap_agent as ra

        beat = {"text": "Nhân vật xoay người vung kiếm đỡ trọn đòn đánh bất ngờ giữa hành lang tối."}
        spans = [(10.0, 14.0)]

        # Case 1: Attempt 0 overshoots max_words -> Attempt 1 receives explicit feedback & succeeds
        seen = []
        r1 = unittest.mock.Mock()
        r1.status.return_value = {"ready": True}

        def fake_t1(prompt, **kwargs):
            seen.append((prompt, kwargs.get("high_iq")))
            if len(seen) == 1:
                return {"text": " ".join(f"dai{i}" for i in range(18)) + "."}, "mock"
            return [{"text": "Cậu xoay người vung kiếm đỡ gọn đòn đánh"}], "mock"

        r1.generate_json.side_effect = fake_t1
        out1 = ra._tighten_beat_narration_for_footage(r1, beat, spans, 2.5, 8, [])
        self.assertEqual(len(seen), 2)
        self.assertIn("vượt quá mức tối đa 8 từ", seen[1][0])
        self.assertTrue(seen[1][1])
        self.assertTrue(out1.endswith("."))
        self.assertLessEqual(len(out1.split()), 12)

        # Case 2: Ultra-tight budget (max_words=5) accepts crisp 3-word sentence
        r2 = unittest.mock.Mock()
        r2.status.return_value = {"ready": True}
        r2.generate_json.return_value = ({"text": "Cậu né đòn."}, "mock")
        self.assertEqual(ra._tighten_beat_narration_for_footage(r2, beat, spans, 1.2, 5, []), "Cậu né đòn.")

        # Case 3: Corrupted dict leak on both attempts -> MUST reject with LLMUnavailableError(state='unverified')
        r3 = unittest.mock.Mock()
        r3.status.return_value = {"ready": True}
        r3.generate_json.return_value = ({"text": "{'featured_adults': ['A']}"}, "mock")
        with self.assertRaises(ra.LLMUnavailableError) as ctx3:
            ra._tighten_beat_narration_for_footage(r3, beat, spans, 2.0, 8, [])
        self.assertEqual(ctx3.exception.state, "unverified")
        self.assertEqual(r3.generate_json.call_count, 2)

    def test_voice_problem_matches_vague_subject_and_rewrite_voice_word_bounds(self):
        """Repro live run 52502525938 Ep 8: report 'cac nhan vat' in forbidden_exact & accept clean 22-85w rewrites."""
        import recap_agent as ra

        matches = ra._voice_problem_matches("Giữa đại sảnh lúc này, các nhân vật đứng lặng nhìn thanh kiếm phát sáng.")
        self.assertTrue(any("cac nhan vat" in m.lower() for m in matches), matches)

        # Beat 1: 78 words (flagged by 'các nhân vật') -> clean 28-word rewrite MUST be accepted (previously < 78*0.45=35!)
        long_bad = " ".join(f"tu{i}" for i in range(74)) + " các nhân vật đứng dậy."
        # Beat 2: 32 words (flagged by 'các nhân vật') -> clean 68-word rewrite MUST be accepted (previously > max(32*1.45+6, 60)=60!)
        short_bad = " ".join(f"ngan{i}" for i in range(28)) + " các nhân vật tiến lên."
        sb = {
            "beats": [
                {"id": 1, "text": long_bad, "clips": [{"start": 10.0, "end": 40.0}]},
                {"id": 2, "text": short_bad, "clips": [{"start": 40.0, "end": 75.0}]},
            ]
        }
        seen_prompts = []
        clean_28 = " ".join(f"sachA{i}" for i in range(28)) + "."
        clean_68 = " ".join(f"sachB{i}" for i in range(68)) + "."

        def fake_rw(prompt, **kwargs):
            seen_prompts.append(prompt)
            return {"edits": [{"id": 1, "text": clean_28}, {"id": 2, "text": clean_68}]}, "mock"

        mock_r = unittest.mock.Mock()
        mock_r.generate_json.side_effect = fake_rw
        ra._rewrite_voice(mock_r, sb, [], [])
        self.assertEqual(len(seen_prompts), 1)
        self.assertIn("cac nhan vat", seen_prompts[0])
        self.assertEqual(sb["beats"][0]["text"], clean_28)
        self.assertEqual(sb["beats"][1]["text"], clean_68)
        self.assertEqual(ra._voice_flags(sb), {})

    def test_strongest_first_gemini_ladder_stepdown_and_thinking_config(self):
        """Both servers default to gemini-helium and step down ONLY inside Gemini Free Tier on 403/404/429-RPD."""
        self.assertEqual(llm.PRODUCTION_MODEL, "gemini-helium")
        self.assertEqual(
            llm.PRODUCTION_MODEL_LADDER,
            ("gemini-helium", "gemini-4-hydrogen", "gemini-3.8-flash", "gemini-3.6-flash", "gemini-3.5-flash-lite"),
        )

        # Case A: Gemini 4 (Helium & Hydrogen) return 403 on a project -> automatically lands on gemini-3.8-flash!
        r_403 = Recovery().router()
        r_403._sleep = lambda _s: None
        seen_a = []

        def fake_403_to_38(key, model, system, prompt, imgs, wj, timeout=120):
            seen_a.append(model)
            if model in ("gemini-helium", "gemini-4-hydrogen"):
                raise urllib.error.HTTPError(
                    "https://api", 403, "Forbidden", {}, io.BytesIO(b'{"error":{"status":"PERMISSION_DENIED"}}')
                )
            return '{"trai":"đỏ","phai":"đen"}'

        with patch.object(r_403, "_call_gemini", side_effect=fake_403_to_38), \
             patch.object(llm.random, "sample", return_value=["đỏ", "đen"]):
            p = r_403.probe_health(live_probe=True, need_vision=True)
            self.assertTrue(p["available"])
            self.assertEqual(p["verified_provider"], "gemini:gemini-3.8-flash#k1")
            self.assertEqual(seen_a, ["gemini-helium", "gemini-4-hydrogen", "gemini-3.8-flash"])
            # Subsequent generate_json skips dead 403 models and goes straight to gemini-3.8-flash!
            seen_a.clear()
            data, prov = r_403.generate_json("test", high_iq=True)
            self.assertEqual(prov, "gemini:gemini-3.8-flash#k1")
            self.assertEqual(seen_a, ["gemini-3.8-flash"])

        # Case B: model_404 on Helium steps down cleanly to gemini-4-hydrogen
        r_404 = Recovery().router()
        seen_b = []

        def fake_404(key, model, system, prompt, imgs, wj, timeout=120):
            seen_b.append(model)
            if model == "gemini-helium":
                raise urllib.error.HTTPError("https://api", 404, "Not Found", {}, io.BytesIO(b'{"error":{"status":"NOT_FOUND"}}'))
            return '{"ok":true}'

        with patch.object(r_404, "_call_gemini", side_effect=fake_404):
            res_b, prov_b = r_404.generate_json("test", high_iq=True)
            self.assertEqual(res_b, {"ok": True})
            self.assertEqual(prov_b, "gemini:gemini-4-hydrogen#k1")
            self.assertEqual(seen_b, ["gemini-helium", "gemini-4-hydrogen"])

        # Case C: 503 overload, 401 auth error, and format_error NEVER step down to weaker models!
        for code, expected_state, body in (
            (503, "overloaded", b'{"error":{"status":"UNAVAILABLE"}}'),
            (401, "auth_error", b'{"error":{"status":"UNAUTHENTICATED"}}'),
        ):
            r_hold = Recovery().router()
            r_hold._sleep = lambda _s: None
            tried = []

            def fake_hold(key, model, system, prompt, imgs, wj, timeout=120, _c=code, _b=body):
                tried.append(model)
                raise urllib.error.HTTPError("https://api", _c, "Err", {"Retry-After": "90"}, io.BytesIO(_b))

            with patch.object(r_hold, "_call_gemini", side_effect=fake_hold):
                with self.assertRaises(llm.LLMUnavailableError) as ctx:
                    r_hold.generate_json("test", high_iq=True)
                self.assertEqual(ctx.exception.state, expected_state)
                self.assertEqual(set(tried), {"gemini-helium"})

        r_fmt = Recovery().router()
        tried_fmt = []

        def fake_fmt(key, model, system, prompt, imgs, wj, timeout=120):
            tried_fmt.append(model)
            return "not-json-at-all"

        with patch.object(r_fmt, "_call_gemini", side_effect=fake_fmt):
            with self.assertRaises(llm.LLMUnavailableError) as ctx_f:
                r_fmt.generate_json("test", high_iq=True)
            self.assertEqual(ctx_f.exception.state, "format_error")
            self.assertEqual(set(tried_fmt), {"gemini-helium"})
            self.assertEqual(len(tried_fmt), 2)

        # Case D: probe_all_slots=True where #k1 passes on Helium while #s2 gets 403 on Gemini 4 and passes on 3.8 Flash!
        env_dual = {"GEMINI_API_KEY": "AIzaKeyPrimaryTest0001", "GEMINI_API_KEY_S2": "AIzaKeyServerTwo0002"}
        with patch.dict(os.environ, env_dual, clear=True):
            rh = llm.FreeLLMRouter(quota_store=llm.SharedQuotaCoordinator(jc.InMemoryCASStore()), server_id="")
            rh._ollama_alive = lambda: False

            def fake_dual(key, model, system, prompt, imgs, wj, timeout=120):
                if key == env_dual["GEMINI_API_KEY_S2"] and model in ("gemini-helium", "gemini-4-hydrogen"):
                    raise urllib.error.HTTPError("https://api", 403, "Forbidden", {}, io.BytesIO(b'{"error":{"status":"PERMISSION_DENIED"}}'))
                return '{"trai":"đỏ","phai":"đen"}'

            with patch.object(rh, "_call_gemini", side_effect=fake_dual), \
                 patch.object(llm.random, "sample", return_value=["đỏ", "đen"]):
                pr = rh.probe_health(live_probe=True, need_vision=True, probe_all_slots=True)
            self.assertTrue(pr["available"])
            self.assertTrue(pr["server_readiness"]["s1"]["available"])
            self.assertTrue(pr["server_readiness"]["s2"]["available"])
            self.assertEqual(pr["key_states"]["gemini#k1"]["state"], "available")
            self.assertEqual(pr["key_states"]["gemini#s2"]["state"], "available")
            self.assertEqual(pr["model_states"]["gemini:gemini-3.8-flash#s2"]["state"], "available")

        # Case E: _call_gemini sends thinkingConfig LOW (probe) / MEDIUM + 32768 maxOutputTokens (production JSON), no temperature
        captured = []

        def fake_http(url, body, headers, timeout):
            captured.append((url, body, timeout))
            return {"candidates": [{"content": {"parts": [{"text": '{"ok":1}'}]}, "finishReason": "STOP"}]}

        r_cfg = Recovery().router()
        with patch.object(llm, "_http_json", side_effect=fake_http):
            r_cfg._call_gemini("k", "gemini-helium", "sys", "p", [], want_json=True, timeout=30)
            r_cfg._call_gemini("k", "gemini-helium", "sys", "p", [], want_json=True, timeout=180)
        gc_probe = captured[0][1]["generationConfig"]
        gc_prod = captured[1][1]["generationConfig"]
        self.assertEqual(gc_probe["thinkingConfig"], {"thinkingLevel": "LOW"})
        self.assertEqual(gc_prod["thinkingConfig"], {"thinkingLevel": "MEDIUM"})
        self.assertEqual(gc_prod["maxOutputTokens"], 32768)
        self.assertNotIn("temperature", gc_probe)
        self.assertNotIn("temperature", gc_prod)

        # Case F: HTTP 429 with Free Tier 'limit: 0' classifies as quota_rpd_429 and steps down to next Gemini tier!
        r_lim0 = Recovery().router()
        r_lim0._sleep = lambda _s: None
        seen_f = []

        def fake_lim0(key, model, system, prompt, imgs, wj, timeout=120):
            seen_f.append(model)
            if model == "gemini-helium":
                body = b'{"error":{"code":429,"status":"RESOURCE_EXHAUSTED","message":"Quota exceeded for metric: generate_content_free_tier_requests, limit: 0"}}'
                raise urllib.error.HTTPError("https://api", 429, "Too Many Requests", {}, io.BytesIO(body))
            return '{"ok":true}'

        with patch.object(r_lim0, "_call_gemini", side_effect=fake_lim0):
            res_f, prov_f = r_lim0.generate_json("test", high_iq=True)
            self.assertEqual(res_f, {"ok": True})
            self.assertEqual(prov_f, "gemini:gemini-4-hydrogen#k1")
            self.assertEqual(seen_f, ["gemini-helium", "gemini-4-hydrogen"])

    def test_checked_vision_and_qa_cache_preserve_legacy_checkpoints_and_record_actual_model(self):
        """Legacy gemini-3.5-flash-lite checkpoints remain valid cache hits; new checks record actual Gemini model used."""
        import hashlib
        import scene_editor as se

        router = Recovery().router()
        with tempfile.TemporaryDirectory() as td:
            work = Path(td)
            video = work / "ep01_final.mp4"
            video.write_bytes(b"verified-legacy-episode")
            digest = hashlib.sha256(video.read_bytes()).hexdigest()
            legacy_vis = {
                "status": "passed",
                "passed": True,
                "issues": [],
                "video_sha256": digest,
                "model": "gemini-3.5-flash-lite",
            }
            (work / "qa_report.json").write_text(json.dumps({
                "passed": True,
                "visual_state": "passed",
                "audio_state": "passed",
                "edit_version": se.EDIT_VERSION,
                "video_sha256": digest,
                "vision": legacy_vis,
                "narration": {"passed": True},
                "audio": {"passed": True},
                "visual": {"passed": True},
            }), encoding="utf-8")

            with patch.object(agent, "build_qa_grids") as bqg, \
                 patch.object(router, "generate_json") as gen:
                got = agent._checked_vision(router, video, work, work, 1, cached=True)
                self.assertEqual(got, legacy_vis)
                bqg.assert_not_called()
                gen.assert_not_called()
                qa_hit = agent._load_verified_cached_qa(work, got, se.EDIT_VERSION)
                self.assertIsNotNone(qa_hit)

            # Fresh check records exact Gemini model returned by router (e.g. gemini-3.8-flash or gemini-helium)
            with patch.object(agent, "build_qa_grids", return_value=[video]), \
                 patch.object(router, "generate_json", return_value=({"passed": True, "issues": []}, "gemini:gemini-3.8-flash#s2")):
                fresh = agent._checked_vision(router, video, work, work, 1, cached=False)
                self.assertEqual(fresh["model"], "gemini-3.8-flash")
            with patch.object(agent, "build_qa_grids", return_value=[video]), \
                 patch.object(router, "generate_json", return_value=({"passed": True, "issues": []}, "gemini:gemini-helium#k1")):
                fresh_h = agent._checked_vision(router, video, work, work, 1, cached=False)
                self.assertEqual(fresh_h["model"], "gemini-helium")

    def test_resumed_draft_empty_tail_clip_runs_voice_rewrite_and_two_run_escape_hatch(self):
        """Repro live Máy 2 run 52516036500: empty-clip tail beat + matching repair_hashes MUST NOT skip _rewrite_voice!"""
        import recap_agent as ra
        import self_heal

        # Also verify self_heal classifies this exact Step 3 error message as retryable storyboard_short (not unknown)
        cls = self_heal.classify_error("Lời kể cần viết lại theo cảnh ở đoạn [1, 3, 24]. Đã giữ bản nháp, chưa duyệt giọng.")
        self.assertEqual(cls["code"], "storyboard_short")
        self.assertTrue(cls["retryable"])

        def _make_clean_beats(n=24):
            step = (1320.0 - 100.0) / float(n)
            return [
                {
                    "id": i + 1,
                    "text": " ".join(f"cau{i}_{j}" for j in range(52)) + ".",
                    "clips": [{"start": round(100.0 + i * step, 2), "end": round(100.0 + (i + 1) * step, 2)}],
                }
                for i in range(n)
            ]

        # Part 1: Resumed draft has voice flags on beats [1, 3, 24] AND a 25th tail beat inside ED blackout (clips=[] after sanitize).
        # Previously all(b.get("clips")) was False -> 0 LLM calls -> failed in 2 seconds!
        with tempfile.TemporaryDirectory() as tmp, contextlib.ExitStack() as stack:
            folder = Path(tmp)
            beats = _make_clean_beats(24)
            beats[0]["text"] = "Các nhân vật đứng giữa sảnh lớn nhìn thanh kiếm phát sáng rồi tiến lên đối mặt kẻ thù."
            beats[2]["text"] = "Bộ phim khắc họa khoảnh khắc nhân vật rút kiếm lao thẳng về phía kẻ thù trong rừng."
            beats[23]["text"] = "Các nhân vật cùng nhau rút lui khỏi pháo đài trước khi cánh cổng sập xuống phía sau."
            # Tail beat 25 sits completely inside the ED blackout (1320..1400) with 0s left after beat 24 -> clips become []!
            beats.append({
                "id": 25,
                "text": "Đoạn dư cuối tập bị cắt hết hình nguồn sau khi loại khung kết.",
                "clips": [{"start": 1330.0, "end": 1390.0}],
            })
            (folder / "storyboard_draft.json").write_text(json.dumps({"beats": beats}), encoding="utf-8")

            for key, value in [
                ("probe_duration", 1400.0),
                ("extract_or_transcribe", []),
                ("detect_op_ed_blackouts", [(0.0, 90.0), (1320.0, 1400.0)]),
            ]:
                stack.enter_context(patch.object(ra, key, return_value=value))
            stack.enter_context(patch("local_vision.build_compact_sheets", return_value={"sheet_paths": ["sheet.jpg"]}))

            model = unittest.mock.Mock()
            fixed_map = {
                1: " ".join(f"mo{j}" for j in range(52)) + ".",
                3: " ".join(f"ba{j}" for j in range(52)) + ".",
                24: " ".join(f"cuoi{j}" for j in range(52)) + ".",
            }

            def fake_gen(prompt, **kwargs):
                return {"edits": [{"id": k, "text": v} for k, v in fixed_map.items()]}, "gemini:gemini-helium#s2"

            model.generate_json.side_effect = fake_gen
            res = ra.generate_episode_storyboard(model, "Test", 8, folder / "ep08.mkv", folder)
            self.assertGreaterEqual(model.generate_json.call_count, 1, "MUST call _rewrite_voice, never 0-call 2s fail!")
            self.assertEqual(len(res["beats"]), 24)
            self.assertEqual(ra._voice_flags(res), {})

        # Part 2: 2-run escape hatch when a resumed draft already has voice_stuck_runs=1 and targeted rewrites keep failing
        with tempfile.TemporaryDirectory() as tmp, contextlib.ExitStack() as stack:
            folder = Path(tmp)
            stuck_beats = _make_clean_beats(24)
            bad_line = "Bộ phim khắc họa hành trình phiêu lưu của các nhân vật trong rừng sâu."
            stuck_beats[2]["text"] = bad_line
            (folder / "storyboard_draft.json").write_text(
                json.dumps({"beats": stuck_beats, "_draft_meta": {"voice_stuck_runs": 1}}),
                encoding="utf-8",
            )
            for key, value in [
                ("probe_duration", 1400.0),
                ("extract_or_transcribe", []),
                ("detect_op_ed_blackouts", [(0.0, 90.0), (1320.0, 1400.0)]),
            ]:
                stack.enter_context(patch.object(ra, key, return_value=value))
            stack.enter_context(patch("local_vision.build_compact_sheets", return_value={"sheet_paths": ["sheet.jpg"]}))

            fresh_clean = _make_clean_beats(24)
            model2 = unittest.mock.Mock()

            def fake_stuck_then_fresh(prompt, **kwargs):
                if "Sửa CHỈ" in prompt or "forbidden_exact" in prompt or "viết lại" in prompt.lower():
                    return {"edits": [{"id": 3, "text": bad_line}]}, "gemini:gemini-helium#s2"
                return {"beats": fresh_clean}, "gemini:gemini-helium#s2"

            model2.generate_json.side_effect = fake_stuck_then_fresh
            res2 = ra.generate_episode_storyboard(model2, "Test", 8, folder / "ep08.mkv", folder)
            self.assertEqual(ra._voice_flags(res2), {})
            self.assertEqual(res2["beats"][2]["text"], fresh_clean[2]["text"])


class TestSelfHealAgentV3Dec29(unittest.TestCase):
    """Regression suite for Self-Heal Doctor Agent v3 + In-Runner LLM Recovery (Dec 29)."""

    def test_timeout_plus_503_rpd_sibling_isolation_tier_stepdown_prune_and_dup_keys(self):
        """Repro live s1 #52550431651 (TimeoutError+503) and s2 #52550438279 (sibling RPD 429 + 503)."""
        now = [1_800_000_000.0]
        slept: list[float] = []

        def fake_sleep(sec: float):
            slept.append(sec)
            now[0] += float(sec)

        # Case 1 (s1 #52550431651): #k1 hits HTTP 503 and #k2 raises TimeoutError ->
        # wait_for_short_overload MUST recover in-process on retry #2 instead of aborting!
        env_2k = {"GEMINI_API_KEY": "AIzaKeyPrimaryS1_0001", "GEMINI_API_KEYS": "AIzaKeyBackupTwo_0002"}
        with patch.dict(os.environ, env_2k, clear=True):
            qs1 = llm.SharedQuotaCoordinator(jc.InMemoryCASStore(), clock=lambda: now[0])
            r1 = llm.FreeLLMRouter(quota_store=qs1, sleep_fn=fake_sleep, clock=lambda: now[0], server_id="s1")
            r1.render_recovery = True
            r1.render_worker = "s1"
            r1._ollama_alive = lambda: False
            calls1: list[tuple[str, str]] = []

            def fake_call_1(key, model, system, prompt, imgs, wj, timeout=120):
                calls1.append((key, model))
                if len(calls1) == 1:
                    raise urllib.error.HTTPError(
                        "https://api", 503, "Unavailable", {"Retry-After": "35"},
                        io.BytesIO(b'{"error":{"status":"UNAVAILABLE"}}'),
                    )
                if len(calls1) == 2:
                    raise TimeoutError("timed out reading response")
                return '{"ok":true}'

            with patch.object(r1, "_call_gemini", side_effect=fake_call_1):
                res1, prov1 = r1.generate_json("test", high_iq=True)
            self.assertEqual(res1, {"ok": True})
            self.assertIn("gemini-helium", prov1)
            self.assertGreaterEqual(len(slept), 1, "Must wait in-process on TimeoutError+503")

        # Case 2 (s2 #52550438279): #k1 is in 14h quota_rpd_429 while #s2 gets one 503 ->
        # earliest_503_at MUST stay decoupled from #k1's RPD cooldown so #s2 waits ~50s and succeeds on Helium!
        slept.clear()
        env_s2 = {"GEMINI_API_KEY_S2": "AIzaKeyServer2_0001", "GEMINI_API_KEY": "AIzaKeyBackupRPD_0002"}
        with patch.dict(os.environ, env_s2, clear=True):
            qs2 = llm.SharedQuotaCoordinator(jc.InMemoryCASStore(), clock=lambda: now[0])
            k1_fp = llm.key_fingerprint(env_s2["GEMINI_API_KEY"])
            qs2.record_failure(
                "gemini:gemini-helium#k1",
                state="quota_exhausted",
                error_code="quota_rpd_429",
                cooldown_sec=50000.0,
                http_code=429,
                reason_code="RPD_EXHAUSTED",
                key_fp=k1_fp,
            )
            r2 = llm.FreeLLMRouter(quota_store=qs2, sleep_fn=fake_sleep, clock=lambda: now[0], server_id="s2")
            r2.render_recovery = True
            r2.render_worker = "s2"
            r2._ollama_alive = lambda: False
            s2_hits = [0]

            def fake_call_2(key, model, system, prompt, imgs, wj, timeout=120):
                s2_hits[0] += 1
                if s2_hits[0] == 1:
                    raise urllib.error.HTTPError(
                        "https://api", 503, "Unavailable", {"Retry-After": "45"},
                        io.BytesIO(b'{"error":{"status":"UNAVAILABLE"}}'),
                    )
                return '{"ok":true}'

            with patch.object(r2, "_call_gemini", side_effect=fake_call_2):
                res2, prov2 = r2.generate_json("test", high_iq=True)
            self.assertEqual(res2, {"ok": True})
            self.assertEqual(prov2, "gemini:gemini-helium#s2")
            self.assertEqual(s2_hits[0], 2)
            self.assertTrue(slept and slept[0] < 120.0, f"Should wait short 503 on #s2, not 14h RPD: {slept}")

        # Case 3: Mixed exhaustion (#k1 RPD 429 + #s2 persistent 503) -> steps down to gemini-4-hydrogen!
        slept.clear()
        with patch.dict(os.environ, env_s2, clear=True):
            qs3 = llm.SharedQuotaCoordinator(jc.InMemoryCASStore(), clock=lambda: now[0])
            qs3.record_failure(
                "gemini:gemini-helium#k1",
                state="quota_exhausted",
                error_code="quota_rpd_429",
                cooldown_sec=50000.0,
                http_code=429,
                reason_code="RPD_EXHAUSTED",
                key_fp=llm.key_fingerprint(env_s2["GEMINI_API_KEY"]),
            )
            r3 = llm.FreeLLMRouter(quota_store=qs3, sleep_fn=fake_sleep, clock=lambda: now[0], server_id="s2")
            r3.render_recovery = False  # 1 short retry then step down
            r3._ollama_alive = lambda: False
            tried_models: list[str] = []

            def fake_call_3(key, model, system, prompt, imgs, wj, timeout=120):
                tried_models.append(model)
                if model == "gemini-helium":
                    raise urllib.error.HTTPError(
                        "https://api", 503, "Unavailable", {"Retry-After": "120"},
                        io.BytesIO(b'{"error":{"status":"UNAVAILABLE"}}'),
                    )
                return '{"ok":true}'

            with patch.object(r3, "_call_gemini", side_effect=fake_call_3):
                res3, prov3 = r3.generate_json("test", high_iq=True)
            self.assertEqual(res3, {"ok": True})
            self.assertEqual(prov3, "gemini:gemini-4-hydrogen#s2")
            self.assertIn("gemini-helium", tried_models)
            self.assertIn("gemini-4-hydrogen", tried_models)

        # Case 4: prune_expired removes expired cooldowns while keeping active cooldowns & auth_error;
        # detect_duplicate_key_fps flags #k2 and #k3 sharing the same fingerprint.
        store4 = jc.InMemoryCASStore()
        store4.cas_write({
            "version": 1,
            "providers": {
                "gemini:gemini-helium#k1": {"state": "overloaded", "cooldown_until": now[0] - 60.0, "key_fp": "1111aaaa"},
                "gemini:gemini-helium#s2": {"state": "quota_exhausted", "cooldown_until": now[0] + 600.0, "key_fp": "2222bbbb"},
                "gemini:gemini-helium#k2": {"state": "auth_error", "cooldown_until": 0.0, "key_fp": "e651411e"},
                "gemini:gemini-helium#k3": {"state": "available", "cooldown_until": 0.0, "key_fp": "e651411e"},
            },
        }, None, "seed")
        qs4 = llm.SharedQuotaCoordinator(store4, clock=lambda: now[0])
        pruned = qs4.prune_expired(now_ts=now[0])
        self.assertEqual(pruned, ["gemini:gemini-helium#k1"])
        st4 = qs4.read_state(force=True)["providers"]
        self.assertNotIn("gemini:gemini-helium#k1", st4)
        self.assertIn("gemini:gemini-helium#s2", st4)
        self.assertIn("gemini:gemini-helium#k2", st4)

        dups = llm.detect_duplicate_key_fps(
            None,
            {"gemini#k1": "1111aaaa", "gemini#k2": "e651411e", "gemini#k3": "e651411e"},
        )
        self.assertEqual(len(dups), 1)
        self.assertEqual(dups[0]["slots"], ["gemini#k2", "gemini#k3"])
        self.assertEqual(dups[0]["key_fp"], "e651411e")

    def test_self_heal_v3_forensics_playbooks_intra_ep_progress_and_e2e_repair(self):
        """Test Self-Heal v3 step forensics, new error classes, playbooks, intra-episode progress, short 429 wait, and QA self-repair."""
        import types
        import self_heal as sh

        # 1) New transient error classes classify as retryable=True while scene_match stays retryable=False
        self.assertEqual(sh.classify_error("apt-get failed: Temporary failure resolving archive.ubuntu.com")["code"], "infra_setup")
        self.assertTrue(sh.classify_error("apt-get failed: dpkg was interrupted")["retryable"])
        self.assertEqual(sh.classify_error("edge_tts.exceptions.NoAudioReceived: no audio was received")["code"], "tts_transient")
        self.assertTrue(sh.classify_error("WSServerHandshakeError during TTS")["retryable"])
        self.assertEqual(sh.classify_error("RemoteDisconnected: Remote end closed connection")["code"], "network_transient")
        self.assertTrue(sh.classify_error("urllib.error.URLError: Temporary failure in name resolution")["retryable"])
        self.assertEqual(sh.classify_error("Cụm 14.1 dùng lại khung hình nguồn.")["code"], "scene_match")
        self.assertFalse(sh.classify_error("Cụm 14.1 dùng lại khung hình nguồn.")["retryable"])

        # 2) inspect_failed_run detects setup_infra crash even when status JSON is stale from a previous run
        gh_fake = sh._GitHubClient("owner/repo", "tok")
        fake_jobs = [{
            "name": "Dựng Anime (ARM64)",
            "conclusion": "failure",
            "steps": [
                {"name": "Tải mã nguồn", "conclusion": "success"},
                {"name": "Cài FFmpeg & công cụ nền", "conclusion": "failure"},
            ],
        }]
        with patch.object(gh_fake, "list_run_jobs", return_value=fake_jobs):
            fx = sh.inspect_failed_run(
                gh_fake,
                {"id": 99999, "conclusion": "failure"},
                {"run_id": "88888", "status": "waiting_llm"},
            )
        self.assertTrue(fx["infra_failure"])
        self.assertTrue(fx["status_stale"])
        self.assertEqual(fx["failure_stage"], "setup_infra")
        self.assertEqual(fx["failed_step"], "Cài FFmpeg & công cụ nền")

        # 3) plan_recovery_playbook picks exact autonomous strategy
        pb_qa = sh.plan_recovery_playbook(
            cur_status="error", err_code="visual_qa", eff_llm_state="available", yt_ok=True,
        )
        self.assertEqual(pb_qa["playbook"], "qa_targeted_episode_rebuild")
        self.assertTrue(pb_qa["retryable"])
        self.assertTrue(pb_qa["repair_failed_ep"])
        self.assertTrue(pb_qa["is_qa_self_repair"])

        pb_inf = sh.plan_recovery_playbook(
            cur_status="error", err_code="infra_setup", eff_llm_state="available", yt_ok=True, infra_failure=True,
        )
        self.assertEqual(pb_inf["playbook"], "infra_fast_retry")
        self.assertTrue(pb_inf["retryable"])

        pb_auth = sh.plan_recovery_playbook(
            cur_status="waiting_llm", err_code="llm_429", eff_llm_state="auth_error", yt_ok=True,
        )
        self.assertEqual(pb_auth["playbook"], "manual_action_required")
        self.assertFalse(pb_auth["retryable"])

        pb_dup = sh.plan_recovery_playbook(
            cur_status="error", err_code="upload_uncertain", eff_llm_state="available", yt_ok=True,
        )
        self.assertEqual(pb_dup["playbook"], "manual_action_required")
        self.assertFalse(pb_dup["retryable"])

        # 4) can_auto_retry intra-episode progress: advancing step/percent within Ep 8 is ALLOWED,
        # while 4 pauses stuck on identical (completed_eps=7, step=5, percent=68) IS BLOCKED!
        now = 1_800_000_000.0
        ledger_progressing = [
            {"server": "s2", "anime": "Long Ep Anime", "ts": now - 7200, "completed_eps": 7, "step": 2, "percent": 60, "reason": "waiting_llm"},
            {"server": "s2", "anime": "Long Ep Anime", "ts": now - 5400, "completed_eps": 7, "step": 3, "percent": 62, "reason": "waiting_llm"},
            {"server": "s2", "anime": "Long Ep Anime", "ts": now - 3600, "completed_eps": 7, "step": 4, "percent": 65, "reason": "waiting_llm"},
            {"server": "s2", "anime": "Long Ep Anime", "ts": now - 1800, "completed_eps": 7, "step": 5, "percent": 68, "reason": "waiting_llm"},
        ]
        ok_prog, _ = sh.can_auto_retry(
            ledger_progressing, "s2", "Long Ep Anime", now_ts=now, min_backoff_sec=0,
            is_paused_resume=True, current_completed_eps=7, current_step=5, current_percent=72,
        )
        self.assertTrue(ok_prog, "Genuine intra-episode progress must NOT trip stalled resume cap")

        ledger_stuck = [
            {"server": "s2", "anime": "Long Ep Anime", "ts": now - 7200 + i * 1200, "completed_eps": 7, "step": 5, "percent": 68, "reason": "waiting_llm"}
            for i in range(4)
        ]
        ok_stuck, _ = sh.can_auto_retry(
            ledger_stuck, "s2", "Long Ep Anime", now_ts=now, min_backoff_sec=0,
            is_paused_resume=True, current_completed_eps=7, current_step=5, current_percent=68,
        )
        self.assertFalse(ok_stuck, "4 pauses stuck at exact same (ep, step, percent) MUST stop")

        # 5) End-to-end cmd_auto_heal mock:
        #    - s1 has visual_qa error -> dispatches qa_targeted_episode_rebuild with repair_failed_ep="true"
        #    - s2 has waiting_llm with 45s short quota_exhausted -> waits & re-probes live AI & dispatches!
        #    - expired lease in active_queue.json is reaped cleanly!
        #    - heal_status.json publishes agent_version="v3", active_llm_model, duplicate_key_slots, recovery_playbook!
        now_iso = sh.datetime.fromtimestamp(now - 60.0, sh.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        dispatched: list[tuple[str, dict]] = []
        written_files: dict[str, dict] = {}
        reaped_ids: list[str] = []
        waited_secs: list[float] = []

        class _FakeGH:
            enabled = True
            last_error = ""
            repo = "owner/repo"
            token = "tok"
            branch = "s2-status"

            def read_json(self, path):
                if path == "heal_status.json":
                    return ({}, "sha_h")
                if path == "s1_status.json":
                    return ({
                        "status": "error", "anime": "Apothecary S3", "run_id": "1001",
                        "selected_start": 1, "selected_end": 12, "completed_eps": 9,
                        "step": 6, "percent": 82, "publish_mode": "private",
                        "error_summary": "Visual QA phát hiện cảnh lệch lời ở tập 10",
                        "error_detail": "vision_qa rejected beat 12",
                        "cache_key": "akame-ckpt-v2-c1-deadbeef-e1-12-1001",
                    }, "sha_s1")
                if path == "s2_status.json":
                    return ({
                        "status": "waiting_llm", "anime": "Cheat Mage", "run_id": "2002",
                        "selected_start": 1, "selected_end": 12, "completed_eps": 7,
                        "step": 5, "percent": 68, "publish_mode": "private",
                        "retry_at_ts": now + 45.0,
                        "llm_state": "quota_exhausted",
                        "error_summary": "Tạm dừng chờ AI (429)",
                        "cache_key": "akame-ckpt-v2-c2-cafebabe-e1-12-2002",
                    }, "sha_s2")
                if path == "llm_quota_state.json":
                    return ({"version": 1, "providers": {}}, "sha_q")
                return (None, None)

            def write_json(self, path, data, msg, sha=None):
                written_files[path] = data
                return True

            def list_runs(self, wf, per_page=10):
                if wf == "cloud_agent_1.yml":
                    return [{"id": 1001, "status": "completed", "conclusion": "failure", "updated_at": now_iso, "head_sha": "aaa"}]
                return [{"id": 2002, "status": "completed", "conclusion": "success", "updated_at": now_iso, "head_sha": "bbb"}]

            def list_run_jobs(self, rid):
                return [{"name": "Run", "conclusion": "failure", "steps": [{"name": "Chạy Agent dựng phim", "conclusion": "failure"}]}]

            def list_caches(self, per_page=100):
                return [
                    {"id": 11, "key": "akame-ckpt-v2-c1-deadbeef-e1-12-1001", "size_in_bytes": 50_000_000, "created_at": now_iso},
                    {"id": 22, "key": "akame-ckpt-v2-c2-cafebabe-e1-12-2002", "size_in_bytes": 40_000_000, "created_at": now_iso},
                ]

            def dispatch_workflow(self, wf, inputs):
                dispatched.append((wf, dict(inputs)))
                return True

        class _FakeCoord:
            def __init__(self, *_a, **_kw):
                self.leases = [{
                    "lease_id": "lease_expired_1", "owner_run_id": "777",
                    "anime": "Old Stuck Anime", "series_key": "old-stuck",
                    "expires_at": now - 600.0, "fencing_token": 1,
                }]
                self.store = types.SimpleNamespace(read=lambda: ({"leases": list(self.leases)}, "sha_aq"))

            def list_active_leases(self, now_ts=None):
                return []

            def release_lease(self, lease_id, **kw):
                reaped_ids.append(lease_id)
                self.leases = [l for l in self.leases if l["lease_id"] != lease_id]
                return True

        llm_calls = [0]

        def fake_llm_health(live_probe=False):
            llm_calls[0] += 1
            if llm_calls[0] == 1:
                return {
                    "ok": False, "state": "quota_exhausted", "verified": True,
                    "quota_scope": "rpd", "verified_provider": "gemini:gemini-helium#k1",
                    "retry_at_ts": now + 45.0, "retry_at_vn": "23:00 29/12/2026",
                    "key_states": {
                        "gemini#k1": {"state": "available"},
                        "gemini#s2": {"state": "quota_exhausted"},
                    },
                    "key_hygiene": [
                        {"slot": "gemini#k1", "enabled": True, "key_fp": "1111aaaa"},
                        {"slot": "gemini#k2", "enabled": True, "key_fp": "e651411e"},
                        {"slot": "gemini#k3", "enabled": True, "key_fp": "e651411e"},
                    ],
                    "model_states": {
                        "gemini:gemini-helium#k1": {"state": "available"},
                    },
                    "server_readiness": {
                        "s1": {"available": True, "state": "available", "slot": "gemini#k1"},
                        "s2": {"available": False, "state": "quota_exhausted", "slot": "gemini#s2", "retry_at_ts": now + 45.0, "retry_at_vn": "23:00 29/12/2026"},
                    },
                    "providers": ["gemini-helium"], "detail": "ok",
                }
            # After 49s short wait, s2 recovers!
            return {
                "ok": True, "state": "available", "verified": True,
                "verified_provider": "gemini:gemini-helium#s2",
                "server_readiness": {
                    "s1": {"available": True, "state": "available", "slot": "gemini#k1"},
                    "s2": {"available": True, "state": "available", "slot": "gemini#s2"},
                },
                "providers": ["gemini-helium"], "detail": "ok",
            }

        cur_t = [now]

        def fake_sleep_heal(sec: float):
            waited_secs.append(sec)
            cur_t[0] += sec

        mem_qs = llm.SharedQuotaCoordinator(jc.InMemoryCASStore(), clock=lambda: cur_t[0])
        args = types.SimpleNamespace(
            repo="owner/repo", branch="s2-status",
            auto_retry=True, dry_run=False, live_llm_probe=True, wait_short_cooldown=True, publish=True,
        )
        with (
            patch.object(sh, "_GitHubClient", return_value=_FakeGH()),
            patch.object(sh, "check_youtube_health", return_value={"ok": True, "channel": "akame review", "error": ""}),
            patch.object(sh, "check_llm_health", side_effect=fake_llm_health),
            patch.object(sh, "SharedQueueCoordinator", _FakeCoord),
            patch.object(sh, "GitHubCASStore", lambda *a, **kw: None),
            patch.object(llm.SharedQuotaCoordinator, "default", return_value=mem_qs),
            patch.object(sh.time, "time", side_effect=lambda: cur_t[0]),
            patch.object(sh.time, "sleep", side_effect=fake_sleep_heal),
        ):
            rc = sh.cmd_auto_heal(args)
        self.assertIn(rc, (0, None))
        self.assertEqual(sh.classify_error("vision_rejected at ep10")["code"], "visual_qa")
        self.assertEqual(reaped_ids, ["lease_expired_1"], "Expired lease must be reaped")
        self.assertTrue(waited_secs and 40.0 <= waited_secs[0] <= 60.0, f"Must wait ~49s for short quota_exhausted: {waited_secs}")

        by_wf = {wf: inp for wf, inp in dispatched}
        self.assertIn("cloud_agent_1.yml", by_wf)
        self.assertEqual(by_wf["cloud_agent_1.yml"].get("repair_failed_ep"), "true")
        self.assertEqual(by_wf["cloud_agent_1.yml"].get("resume"), "true")
        self.assertEqual(by_wf["cloud_agent_1.yml"].get("publish_mode"), "private")
        self.assertIn("auto_anime.yml", by_wf)
        self.assertEqual(by_wf["auto_anime.yml"].get("resume"), "true")
        self.assertEqual(by_wf["auto_anime.yml"].get("publish_mode"), "private")
        self.assertNotIn("repair_failed_ep", by_wf["auto_anime.yml"])

        hs = written_files.get("heal_status.json") or {}
        self.assertIn(hs.get("agent_version"), ("v3", "v4"))
        self.assertEqual(hs.get("active_llm_model"), "gemini-helium")
        self.assertEqual(len(hs.get("duplicate_key_slots") or []), 1)
        self.assertEqual(hs["servers"]["s1"]["recovery_playbook"], "qa_targeted_episode_rebuild")
        self.assertEqual(hs["servers"]["s2"]["recovery_playbook"], "llm_smart_wait_resume")

    def test_clean_failed_episode_artifacts_surgical_preservation(self):
        """_clean_failed_episode_artifacts clears ONLY poisoned intermediate artifacts, preserving finished eps & clean drafts."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "out"
            out.mkdir()
            ep1_done = out / "ep01_final.mp4"
            ep1_done.write_bytes(b"finished-ep1")
            ep8_mp4 = out / "ep08_final.mp4"
            ep8_mp4.write_bytes(b"broken-ep8")

            ep8_work = root / "ep08"
            ep8_work.mkdir()
            for fn in ("source.mkv", "camera_cuts.json", "storyboard.json", "voice_master.wav",
                       "scene_progress.json", "storyboard_timed.json", "edit_0.json", "edit_1.json"):
                (ep8_work / fn).write_bytes(b"x")
            (ep8_work / "qa_report.json").write_text(json.dumps({"audio_state": "passed", "visual_state": "failed"}), encoding="utf-8")
            (ep8_work / "scene_evidence").mkdir()
            (ep8_work / "scene_evidence" / "f1.jpg").write_bytes(b"img")
            (ep8_work / "phrases").mkdir()
            (ep8_work / "phrases" / "p1.wav").write_bytes(b"wav")

            # Visual QA failure -> cleans scene/edit/timed/qa/ep8_mp4, KEEPS source, camera_cuts, storyboard, clean voice_master & ep01_final!
            removed = agent._clean_failed_episode_artifacts(ep8_work, ep8_mp4, reason="all")
            self.assertIn("qa_report.json", removed)
            self.assertIn("scene_progress.json", removed)
            self.assertIn("edit_0.json", removed)
            self.assertIn("scene_evidence/", removed)
            self.assertIn("ep08_final.mp4", removed)
            self.assertFalse(ep8_mp4.exists())
            self.assertTrue(ep1_done.is_file(), "Finished episodes MUST NEVER be touched")
            self.assertTrue((ep8_work / "source.mkv").is_file())
            self.assertTrue((ep8_work / "camera_cuts.json").is_file())
            self.assertTrue((ep8_work / "storyboard.json").is_file())
            self.assertTrue((ep8_work / "voice_master.wav").is_file(), "Healthy voice_master preserved on visual-only failure")

            # Audio QA failure -> ALSO cleans voice_master.wav and phrases/ so TTS regenerates cleanly!
            (ep8_work / "qa_report.json").write_text(json.dumps({"audio_state": "failed", "audio": {"passed": False}}), encoding="utf-8")
            removed_aud = agent._clean_failed_episode_artifacts(ep8_work, None, reason="all")
            self.assertIn("voice_master.wav", removed_aud)
            self.assertIn("phrases/", removed_aud)
            self.assertFalse((ep8_work / "voice_master.wav").exists())
            self.assertFalse((ep8_work / "phrases").exists())
            self.assertTrue((ep8_work / "storyboard.json").is_file())

    def test_per_server_short_cooldown_wait_when_other_server_available(self):
        """Repro live run 52563836486: s2 is globally available (global retry_at_ts=0), while s1 #k1 has 50s 503 -> s1 MUST wait 54s and auto-resume!"""
        import types
        import self_heal as sh

        now = 1_800_000_000.0
        # 1) _compute_server_readiness MUST extract earliest retry_at_ts across all s1 slots (#k1, #k2, #k3)
        ks = {
            "gemini#k1": {"state": "overloaded", "key_fp": "aaaa1111", "models": {"gemini:gemini-helium#k1": {"state": "overloaded", "retry_at_ts": now + 50.0, "retry_at_vn": "23:29:20 29/12/2026"}}},
            "gemini#s2": {"state": "available", "key_fp": "bbbb2222", "models": {"gemini:gemini-helium#s2": {"state": "available"}}},
            "gemini#k2": {"state": "overloaded", "key_fp": "cccc3333", "models": {"gemini:gemini-helium#k2": {"state": "overloaded", "retry_at_ts": now + 58.0, "retry_at_vn": "23:29:28 29/12/2026"}}},
        }
        sr = llm._compute_server_readiness(ks)
        self.assertTrue(sr["s2"]["available"])
        self.assertFalse(sr["s1"]["available"])
        self.assertEqual(sr["s1"]["retry_at_ts"], round(now + 50.0, 1))
        self.assertEqual(sr["s1"]["retry_at_vn"], "23:29:20 29/12/2026")

        # 2) cmd_auto_heal MUST use s1's per-server retry_at_ts (even though global llm_state=='available', retry_at_ts==0, and s1_status retry_at_ts is stale in the past!)
        now_iso = sh.datetime.fromtimestamp(now - 300.0, sh.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        dispatched: list[tuple[str, dict]] = []
        waited: list[float] = []
        cur_t = [now]

        class _GH:
            enabled = True
            last_error = ""
            repo = "owner/repo"
            token = "tok"
            branch = "s2-status"

            def read_json(self, path):
                if path == "s1_status.json":
                    return ({
                        "status": "waiting_llm", "anime": "Apothecary S3", "run_id": "52550431651",
                        "selected_start": 1, "selected_end": 12, "completed_eps": 9,
                        "step": 5, "percent": 74, "publish_mode": "private",
                        "retry_at_ts": now - 3000.0,  # Stale from 1h ago!
                        "llm_state": "overloaded", "error_summary": "Tạm chờ AI (503)",
                        "cache_key": "akame-ckpt-v2-c1-deadbeef-e1-12-52550431651",
                    }, "sha1")
                if path == "s2_status.json":
                    return ({"status": "running", "anime": "Cheat Mage", "run_id": "52563951211"}, "sha2")
                return ({}, "sha0")

            def write_json(self, *a, **kw):
                return True

            def list_runs(self, wf, per_page=10):
                if wf == "cloud_agent_1.yml":
                    return [{"id": 52550431651, "status": "completed", "conclusion": "success", "updated_at": now_iso, "head_sha": "aaa"}]
                return [{"id": 52563951211, "status": "in_progress", "conclusion": None, "updated_at": now_iso, "head_sha": "bbb"}]

            def list_caches(self, per_page=100):
                return [{"id": 1, "key": "akame-ckpt-v2-c1-deadbeef-e1-12-52550431651", "size_in_bytes": 50_000_000, "created_at": now_iso}]

            def dispatch_workflow(self, wf, inputs):
                dispatched.append((wf, dict(inputs)))
                return True

        probes = [0]

        def fake_probe(live_probe=False):
            probes[0] += 1
            if probes[0] == 1:
                return {
                    "ok": True, "state": "available", "verified": True, "retry_at_ts": 0.0, "retry_at_vn": "",
                    "verified_provider": "gemini:gemini-helium#s2",
                    "server_readiness": sr, "providers": ["gemini-helium"], "detail": "ok",
                }
            return {
                "ok": True, "state": "available", "verified": True, "retry_at_ts": 0.0, "retry_at_vn": "",
                "verified_provider": "gemini:gemini-helium#k1",
                "server_readiness": {
                    "s1": {"available": True, "state": "available", "slot": "gemini#k1", "retry_at_ts": 0.0, "retry_at_vn": ""},
                    "s2": {"available": True, "state": "available", "slot": "gemini#s2", "retry_at_ts": 0.0, "retry_at_vn": ""},
                },
                "providers": ["gemini-helium"], "detail": "ok",
            }

        class _NoCoord:
            def __init__(self, *_a, **_kw):
                self.store = types.SimpleNamespace(read=lambda: ({"leases": []}, None))

            def list_active_leases(self, now_ts=None):
                return []

        mem_qs = llm.SharedQuotaCoordinator(jc.InMemoryCASStore(), clock=lambda: cur_t[0])
        args = types.SimpleNamespace(
            repo="owner/repo", branch="s2-status",
            auto_retry=True, dry_run=False, live_llm_probe=True, wait_short_cooldown=True, publish=False,
        )
        with (
            patch.object(sh, "_GitHubClient", return_value=_GH()),
            patch.object(sh, "check_youtube_health", return_value={"ok": True, "channel": "akame review", "error": ""}),
            patch.object(sh, "check_llm_health", side_effect=fake_probe),
            patch.object(sh, "SharedQueueCoordinator", _NoCoord),
            patch.object(sh, "GitHubCASStore", lambda *a, **kw: None),
            patch.object(llm.SharedQuotaCoordinator, "default", return_value=mem_qs),
            patch.object(sh.time, "time", side_effect=lambda: cur_t[0]),
            patch.object(sh.time, "sleep", side_effect=lambda s: (waited.append(s), cur_t.__setitem__(0, cur_t[0] + s))),
        ):
            sh.cmd_auto_heal(args)
        self.assertTrue(waited and 50.0 <= waited[0] <= 58.0, f"s1 must wait ~54s for its own 503 cooldown: {waited}")
        self.assertEqual(len(dispatched), 1)
        self.assertEqual(dispatched[0][0], "cloud_agent_1.yml")
        self.assertEqual(dispatched[0][1]["anime"], "Apothecary S3")
        self.assertEqual(dispatched[0][1]["resume"], "true")


class TestCastBibleCharacterIntroAndPlotClarityDec30(unittest.TestCase):
    """Regression suite for Cast Bible, character introduction, canonical name lock, anti-vague-slop, and plot continuity."""

    def test_cast_bible_strips_spoilers_merges_prequel_and_formats_introduced_vs_new(self):
        import recap_agent as ra

        # 1) _clean_anilist_bio strips ~!...!~ spoiler blocks, markdown links, HTML, and stat lines
        raw_bio = (
            "Height: 153 cm\nAge: 17\n"
            "Maomao works as an apothecary helping [Luomen](https://anilist.co/character/1) in the district.\n"
            "~!Secret spoiler: her biological father is Lakan!~\n"
            "She loves testing poisons."
        )
        cleaned = ra._clean_anilist_bio(raw_bio, max_chars=180)
        self.assertIn("Maomao works as an apothecary helping Luomen", cleaned)
        self.assertIn("She loves testing poisons.", cleaned)
        self.assertNotIn("Secret spoiler", cleaned)
        self.assertNotIn("Lakan", cleaned)
        self.assertNotIn("Height:", cleaned)
        self.assertNotIn("https://", cleaned)

        # 2) _fetch_series_cast_bible merges prequel characters & synopsis when Season 3 has sparse bios
        ra._fetch_series_cast_bible.cache_clear()
        s3_resp = {
            "data": {
                "Media": {
                    "id": 90003,
                    "relations": {
                        "edges": [{
                            "relationType": "PREQUEL",
                            "node": {
                                "id": 90001, "type": "ANIME", "format": "TV",
                                "title": {"english": "Sample Mystery S1"},
                                "description": "A clever apothecary solves palace mysteries. ~!Spoiler ending!~",
                            },
                        }],
                    },
                    "characters": {
                        "edges": [{
                            "role": "MAIN",
                            "node": {"id": 1, "age": "17", "gender": "Female", "name": {"full": "Maomao", "first": "Maomao", "native": "猫猫", "alternative": ["Miêu Miêu"]}, "description": ""},
                        }],
                    },
                }
            }
        }
        s1_resp = {
            "data": {
                "Media": {
                    "id": 90001,
                    "relations": {"edges": []},
                    "characters": {
                        "edges": [
                            {
                                "role": "MAIN",
                                "node": {"id": 1, "age": "17", "gender": "Female", "name": {"full": "Maomao", "first": "Maomao", "native": "猫猫", "alternative": ["Xiaomao"]}, "description": "Apothecary raised in the red light district."},
                            },
                            {
                                "role": "MAIN",
                                "node": {"id": 2, "age": "19", "gender": "Male", "name": {"full": "Jinshi", "first": "Jinshi", "native": "壬氏", "alternative": ["Renshi", "Nhâm Thị"]}, "description": "Eunuch managing the inner palace."},
                            },
                            {
                                "role": "SUPPORTING",
                                "node": {"id": 3, "age": "20", "gender": "Male", "name": {"full": "Lahan", "first": "Lahan", "native": "羅半", "alternative": []}, "description": "Maomao's adoptive older brother obsessed with numbers."},
                            },
                        ],
                    },
                }
            }
        }

        def fake_anilist(_q, variables):
            return s3_resp if variables.get("id") == 90003 else s1_resp

        with patch("anime_finder._anilist_query", side_effect=fake_anilist):
            bundle = ra._fetch_series_cast_bible(90003)
        ra._fetch_series_cast_bible.cache_clear()
        self.assertEqual(bundle["prequel_title"], "Sample Mystery S1")
        self.assertIn("solves palace mysteries", bundle["prequel_synopsis"])
        self.assertNotIn("Spoiler ending", bundle["prequel_synopsis"])
        names = [c["canonical"] for c in bundle["characters"]]
        self.assertEqual(names, ["Maomao", "Jinshi", "Lahan"])
        self.assertIn("Apothecary raised", bundle["characters"][0]["bio"])

        # 3) format_cast_bible separates already-introduced vs NEW characters & lists forbidden aliases
        formatted = ra.format_cast_bible(
            bundle["characters"],
            story_state={"introduced_characters": {"Maomao": "nữ dược sư ở khu phố đèn đỏ"}},
            sub_lines="[120s] Lahan brought the ledger to Jinshi.",
        )
        self.assertIn("ĐÃ giới thiệu", formatted)
        self.assertIn("Maomao (nữ dược sư ở khu phố đèn đỏ)", formatted)
        self.assertIn("Jinshi [CHÍNH · CHƯA GIỚI THIỆU]", formatted)
        self.assertIn("CẤM đổi sang: Renshi, Nhâm Thị", formatted)
        self.assertIn("Lahan [PHỤ · CHƯA GIỚI THIỆU]", formatted)

    def test_unintroduced_character_name_drift_vague_slop_and_2beat_duplicate_guards(self):
        import recap_agent as ra

        cast_profiles = [
            {"canonical": "Maomao", "role": "MAIN", "aliases": ["Miêu Miêu"], "bio": "nữ dược sư"},
            {"canonical": "Jinshi", "role": "MAIN", "aliases": ["Nhâm Thị", "Renshi"], "bio": "quan quản lý hậu cung"},
            {"canonical": "Lahan", "role": "SUPPORTING", "aliases": [], "bio": "anh nuôi mê tính toán của Maomao"},
        ]

        # 1) Bare first-mention recurring character ("Lahan") without role -> flagged; with role -> passes!
        bad_intro_sb = {
            "beats": [
                {"is_intro": True, "text": "Buổi sáng ở Tây Đô, nữ dược sư Maomao đến bàn tiệc ngoài trời theo lời mời của vị quan quản lý hậu cung Jinshi."},
                {"is_intro": True, "text": "Lahan ngồi sẵn ở góc bàn rồi thản nhiên nhận luôn việc kéo Maomao vào vụ điều tra lần này."},
                {"text": "Thấy Maomao nhăn mặt phàn nàn, Lahan liền rút bức vẽ tên phu khuân vác lạ mặt đặt lên bàn."},
            ],
        }
        res_bad_char = ra.audit_narration_quality(bad_intro_sb, is_opening_ep=True, cast_profiles=cast_profiles)
        self.assertFalse(res_bad_char["passed"])
        self.assertTrue(any(i.get("type") == "unintroduced_character" and i.get("beat") == 2 and "Lahan" in i.get("detail", "") for i in res_bad_char["issues"]))

        good_intro_sb = {
            "beats": [
                {"is_intro": True, "text": "Buổi sáng ở Tây Đô, nữ dược sư Maomao đến bàn tiệc ngoài trời theo lời mời của vị quan quản lý hậu cung Jinshi."},
                {"is_intro": True, "text": "Đứng cạnh bàn là anh nuôi Lahan của cô, người lập tức nhận luôn việc kéo Maomao vào vụ điều tra đoàn thương nhân nước Shaoh."},
                {"text": "Thấy Maomao nhăn mặt phàn nàn, Lahan liền rút bức vẽ tên phu khuân vác lạ mặt đặt lên bàn."},
            ],
        }
        res_good_char = ra.audit_narration_quality(good_intro_sb, is_opening_ep=True, cast_profiles=cast_profiles)
        self.assertTrue(res_good_char["passed"], f"Properly introduced cast should pass, got: {res_good_char['issues']}")

        # 2) Character name-drift ("Jinshi" locked in Ep 1, then Ep 2 calls "Nhâm Thị") -> caught!
        ep1_state = ra.build_story_state(None, ep_num=1, sb=good_intro_sb, cast_profiles=cast_profiles)
        self.assertIn("Jinshi", ep1_state["introduced_characters"])
        drift_ep2 = {
            "beats": [
                {"text": "Rời bàn tiệc Tây Đô, Maomao lên xe ngựa cùng Nhâm Thị để truy theo dấu vết của tên phu khuân vác."},
                {"text": "Trên đường đi, Jinshi dặn cô phải cẩn thận trước đám thương nhân khả nghi."},
            ],
        }
        res_drift = ra.audit_narration_quality(drift_ep2, is_opening_ep=False, story_state=ep1_state, cast_profiles=cast_profiles)
        self.assertFalse(res_drift["passed"])
        self.assertTrue(any(i.get("type") == "character_name_drift" and "Jinshi" in i.get("detail", "") for i in res_drift["issues"]))

        # 3) Vague plot-hiding AI clichés from live Apothecary S3 -> ALL caught by _voice_flags!
        for slop_line in (
            "Cô chuẩn bị sẵn sàng tinh thần để bước vào những thử thách mới đầy nguy hiểm và giải quyết dứt điểm các âm mưu phức tạp đang chực chờ bùng nổ ở phía trước.",
            "Từng chi tiết nhỏ giúp vị quan trẻ dần hình dung ra bức tranh toàn cảnh đầy nguy hiểm ẩn giấu đằng sau.",
            "Nối tiếp câu chuyện còn dang dở, cậu nhóc lao tới đòi ăn bánh ngọt.",
            "Maomao chăm chú nhìn theo hướng xa xăm với ánh mắt kiên định và đầy suy tư.",
        ):
            self.assertTrue(ra._voice_problem(slop_line), f"Expected hollow slop to be flagged: {slop_line}")

        # 4) 1-beat-separated duplicate event (repro live Ep 8 double-nap about bandits!) -> caught at gap=2!
        dup_gap2_sb = {
            "beats": [
                {"text": "Sáng sớm trên thảo nguyên, Maomao nằm dài ngủ sâu trong cỗ xe ngựa và tự nhủ lũ cướp chắc chẳng dám xuất hiện."},
                {"text": "Chiếc xe tròng trành lăn bánh qua cung đường đất gập ghềnh dưới nắng sớm."},
                {"text": "Mỏi nhừ cả người trong cỗ xe ngựa, Maomao lại nằm dài đánh một giấc ngủ sâu và thầm nghĩ lũ cướp chắc chẳng dám xuất hiện."},
            ],
        }
        res_dup2 = ra.audit_narration_quality(dup_gap2_sb, is_opening_ep=False)
        self.assertFalse(res_dup2["passed"])
        self.assertTrue(any(i.get("type") == "adjacent_event_duplicate" and i.get("beat") == 3 for i in res_dup2["issues"]))

    def test_generate_episode_storyboard_injects_cast_bible_fixes_unintroduced_and_saves_state_v2(self):
        import recap_agent as ra

        def _make_ep_beats(n=24):
            step = (1320.0 - 100.0) / float(n)
            return [
                {
                    "id": i + 1,
                    "text": f"Ở cảnh số {i+1}, Maomao kiểm tra hồ sơ bệnh án thứ {i+1} rồi ghi chép cẩn thận manh mối về lô thuốc lạ bị thất lạc tại kho phía đông cùng các cộng sự " + " ".join(f"tu{i}_{j}" for j in range(30)) + ".",
                    "clips": [{"start": round(100.0 + i * step, 2), "end": round(100.0 + (i + 1) * step, 2)}],
                }
                for i in range(n)
            ]

        fake_bundle = {
            "characters": [
                {"id": 1, "canonical": "Maomao", "first": "Maomao", "role": "MAIN", "aliases": ["Miêu Miêu"], "bio": "Apothecary raised in the red light district."},
                {"id": 3, "canonical": "Lahan", "first": "Lahan", "role": "SUPPORTING", "aliases": [], "bio": "Maomao's adoptive older brother obsessed with numbers."},
            ],
            "prequel_title": "Sample Mystery S1",
            "prequel_synopsis": "Apothecary Maomao previously served in the imperial rear palace solving poison mysteries.",
        }

        with tempfile.TemporaryDirectory() as tmp, contextlib.ExitStack() as stack:
            folder = Path(tmp)
            for key, value in [
                ("probe_duration", 1400.0),
                ("extract_or_transcribe", [{"start": 105.0, "end": 115.0, "text": "Lahan shows Maomao the ledger."}]),
                ("detect_op_ed_blackouts", [(0.0, 90.0), (1320.0, 1400.0)]),
                ("_fetch_series_cast_bible", fake_bundle),
            ]:
                stack.enter_context(patch.object(ra, key, return_value=value))
            stack.enter_context(patch("local_vision.build_compact_sheets", return_value={"sheet_paths": ["sheet.jpg"]}))

            seen_prompts: list[str] = []
            beats_init = _make_ep_beats(24)
            beats_init[0]["is_intro"] = True
            beats_init[0]["text"] = (
                "Rời hậu cung về lại phố đèn đỏ, nữ dược sư Maomao đang kiểm kê tiệm thuốc buổi sáng thì nghe tin lô thảo dược quý bị tuồn ra chợ đen "
                + " ".join(f"mo{j}" for j in range(28)) + "."
            )
            beats_init[1]["is_intro"] = True
            # Beat 2 drops bare "Lahan" with ZERO role intro!
            beats_init[1]["text"] = (
                "Lahan lập tức đẩy cửa bước vào rồi ném cuốn sổ ghi chép lên bàn khiến Maomao phải dừng tay kiểm tra ngay lập tức "
                + " ".join(f"ha{j}" for j in range(28)) + "."
            )
            beats_init[2]["text"] = (
                "Sau khi đối chiếu chữ ký, Lahan chỉ ra tên thương nhân nước ngoài đã gom toàn bộ số thảo dược đó trong đêm qua "
                + " ".join(f"ba{j}" for j in range(28)) + "."
            )
            # Final beat has hollow AI plot-hiding slop!
            beats_init[23]["text"] = (
                "Đứng trước hiên nhà, Maomao chuẩn bị sẵn sàng tinh thần để bước vào những thử thách mới đầy nguy hiểm và giải quyết dứt điểm các âm mưu phức tạp đang chực chờ bùng nổ "
                + " ".join(f"cu{j}" for j in range(22)) + "."
            )

            def fake_gen(prompt, **kwargs):
                seen_prompts.append(prompt)
                if len(seen_prompts) == 1:
                    return {
                        "episode_blueprint": {
                            "premise_bridge": "Maomao phát hiện lô thảo dược hoàng cung bị tuồn ra chợ đen.",
                            "characters_introduced": [
                                {"name": "Maomao", "role_vi": "nữ dược sư ở khu phố đèn đỏ"},
                                {"name": "Lahan", "role_vi": "anh nuôi mê tính toán của Maomao"},
                            ],
                            "concrete_plot_beats": ["Lahan đưa sổ kiểm kê lô hàng thiếu", "Truy ra thương nhân gom hàng"],
                            "ending_state": "Maomao quyết định lần theo đoàn xe thương nhân tới kho hàng phía đông.",
                        },
                        "beats": beats_init,
                    }, "gemini:gemini-helium#k1"
                # Targeted _rewrite_voice fixes Beat 2 (introduces Lahan) and Beat 24 (replaces hollow slop)
                return {
                    "edits": [
                        {
                            "id": 2,
                            "text": "Đúng lúc đó, anh nuôi mê tính toán của cô là Lahan đẩy cửa bước vào, ném cuốn sổ kiểm kê lô hàng thiếu lên bàn buộc Maomao lập tức xem xét " + " ".join(f"ha{j}" for j in range(24)) + ".",
                        },
                        {
                            "id": 24,
                            "text": "Xếp gọn xấp giấy ghi chép vào tay áo, Maomao quay sang nói với Lahan rằng sáng mai cả hai sẽ bám theo đoàn xe thương nhân ra kho phía đông " + " ".join(f"cu{j}" for j in range(22)) + ".",
                        },
                    ]
                }, "gemini:gemini-helium#k1"

            model = unittest.mock.Mock()
            model.generate_json.side_effect = fake_gen
            res = ra.generate_episode_storyboard(
                model, "Sample Mystery S3", 1, folder / "ep01.mkv", folder,
                anime_info={"anilist_id": 90003, "title": "Sample Mystery S3", "synopsis": "Maomao investigates a market conspiracy."},
                is_opening_ep=True,
            )

            # Verify initial prompt injected Cast Bible + prequel premise + episode_blueprint
            self.assertGreaterEqual(len(seen_prompts), 2)
            self.assertIn("Lahan [PHỤ · CHƯA GIỚI THIỆU]", seen_prompts[0])
            self.assertIn("Bối cảnh phần trước (Sample Mystery S1)", seen_prompts[0])
            self.assertIn("episode_blueprint", seen_prompts[0])
            # Verify targeted rewrite received Cast Bible and fixed BOTH Beat 2 and Beat 24!
            self.assertIn("Hồ sơ nhân vật & tên thống nhất", seen_prompts[1])
            self.assertIn("anh nuôi", res["beats"][1]["text"])
            self.assertNotIn("thử thách mới đầy nguy hiểm", res["beats"][23]["text"])
            # Verify persisted story_state.json (v2) stores introduced_characters, canonical_aliases, and episode_summaries!
            saved_st = json.loads((folder / "story_state.json").read_text(encoding="utf-8"))
            self.assertEqual(saved_st["schema_version"], 2)
            self.assertIn("Maomao", saved_st["introduced_characters"])
            self.assertIn("Lahan", saved_st["introduced_characters"])
            self.assertEqual(saved_st["canonical_aliases"].get("mieu mieu"), "Maomao")
            self.assertTrue(any("Maomao phát hiện lô thảo dược" in s for s in saved_st["episode_summaries"]))


class TestSelfHealAgentV4Dec30(unittest.TestCase):
    """Regression suite for Self-Heal Doctor Agent v4 + production bug fixes discovered 30/12/2026."""

    def test_canonical_gemini_slot_mapping_prevents_s1_s2_fingerprint_pingpong(self):
        import llm_router as lr
        from job_coordinator import InMemoryCASStore

        env = {
            "GEMINI_API_KEY": "AQ.PrimaryKeyServerOne111111111111111",
            "GEMINI_API_KEY_S2": "AQ.DedicatedKeyServerTwo222222222222",
            "GEMINI_BACKUP_KEY_1": "AQ.BackupKeyOne333333333333333333333",
            "GEMINI_BACKUP_KEY_2": "AQ.BackupKeyTwo444444444444444444444",
            "GEMINI_BACKUP_KEY_3": "",
            "GEMINI_API_KEYS": "",
            "GOOGLE_API_KEY": "",
            "AKAME_DISABLED_GEMINI_SLOTS": "",
        }
        with unittest.mock.patch.dict(os.environ, env, clear=False):
            r_s1 = lr.FreeLLMRouter(quota_store=lr.SharedQuotaCoordinator(InMemoryCASStore()), server_id="s1")
            r_s2 = lr.FreeLLMRouter(quota_store=lr.SharedQuotaCoordinator(InMemoryCASStore()), server_id="s2")
            r_sh = lr.FreeLLMRouter(quota_store=lr.SharedQuotaCoordinator(InMemoryCASStore()), server_id="")

            map_s1 = {sl: lr.key_fingerprint(k) for sl, k in r_s1.gemini_key_slots}
            map_s2 = {sl: lr.key_fingerprint(k) for sl, k in r_s2.gemini_key_slots}
            map_sh = {sl: lr.key_fingerprint(k) for sl, k in r_sh.gemini_key_slots}

            # Every server MUST agree 100% on slot -> fingerprint mapping!
            self.assertEqual(map_s1["k1"], lr.key_fingerprint(env["GEMINI_API_KEY"]))
            self.assertEqual(map_s1["k2"], lr.key_fingerprint(env["GEMINI_BACKUP_KEY_1"]))
            self.assertEqual(map_s1["k3"], lr.key_fingerprint(env["GEMINI_BACKUP_KEY_2"]))
            self.assertEqual(map_s2["s2"], lr.key_fingerprint(env["GEMINI_API_KEY_S2"]))
            self.assertEqual(map_s2["k1"], map_s1["k1"])
            self.assertEqual(map_s2["k2"], map_s1["k2"])
            self.assertEqual(map_s2["k3"], map_s1["k3"])
            self.assertEqual(map_sh["k1"], map_s1["k1"])
            self.assertEqual(map_sh["s2"], map_s2["s2"])
            self.assertEqual(map_sh["k2"], map_s1["k2"])
            self.assertEqual(map_sh["k3"], map_s1["k3"])
            # Order on s2 remains s2 -> k2 -> k3 -> k1 (backups before s1's #k1)
            self.assertEqual([sl for sl, _ in r_s2.gemini_key_slots], ["s2", "k2", "k3", "k1"])
            # Zero duplicate fingerprints across slots!
            self.assertEqual(lr.detect_duplicate_key_fps(r_s2.key_hygiene), [])

            # Shared quota store: s1 cools #k1 for RPD, then s2 cools #k2 -> #k1 cooldown MUST stay intact!
            shared = InMemoryCASStore()
            q1 = lr.SharedQuotaCoordinator(shared)
            q2 = lr.SharedQuotaCoordinator(shared)
            q1.record_failure("gemini:gemini-helium#k1", state="quota_exhausted", error_code="quota_rpd_429", cooldown_sec=3600, key_fp=map_s1["k1"])
            q2.record_failure("gemini:gemini-helium#k2", state="quota_exhausted", error_code="quota_rpd_429", cooldown_sec=3600, key_fp=map_s2["k2"])
            cooled, _, reason = q1.is_cooled_down("gemini:gemini-helium#k1", key_fp=map_s1["k1"])
            self.assertTrue(cooled)
            self.assertEqual(reason, "quota_rpd_429")

        # Disabling GEMINI_BACKUP_KEY_1 MUST NOT shift GEMINI_BACKUP_KEY_2 from #k3 into #k2!
        with unittest.mock.patch.dict(os.environ, {**env, "AKAME_DISABLED_GEMINI_SLOTS": "GEMINI_BACKUP_KEY_1"}, clear=False):
            r_dis = lr.FreeLLMRouter(quota_store=lr.SharedQuotaCoordinator(InMemoryCASStore()), server_id="s1")
            slots_dis = {sl: lr.key_fingerprint(k) for sl, k in r_dis.gemini_key_slots}
            self.assertNotIn("k2", slots_dis)
            self.assertEqual(slots_dis["k3"], lr.key_fingerprint(env["GEMINI_BACKUP_KEY_2"]))

    def test_record_success_deduplicates_noop_github_commits(self):
        import llm_router as lr
        from job_coordinator import InMemoryCASStore

        store = InMemoryCASStore()
        writes = []
        orig_write = store.cas_write

        def counting_write(data, expected_token, message=""):
            writes.append(message)
            return orig_write(data, expected_token, message=message)

        store.cas_write = counting_write  # type: ignore[assignment]
        q = lr.SharedQuotaCoordinator(store)
        fp = "1122aabb"
        # First success writes once; 10 consecutive successes on same available slot write ZERO extra commits!
        q.record_success("gemini:gemini-3.5-flash-lite#k1", key_fp=fp)
        for _ in range(10):
            q.record_success("gemini:gemini-3.5-flash-lite#k1", key_fp=fp)
        self.assertEqual(len(writes), 1, f"Expected 1 commit, got {len(writes)}: {writes}")

        # After a failure, recovery DOES commit immediately, and subsequent successes dedup again!
        q.record_failure("gemini:gemini-3.5-flash-lite#k1", state="overloaded", error_code="overloaded_503", cooldown_sec=60, key_fp=fp)
        q.record_success("gemini:gemini-3.5-flash-lite#k1", key_fp=fp)
        q.record_success("gemini:gemini-3.5-flash-lite#k1", key_fp=fp)
        self.assertEqual(len(writes), 3)

    def test_matched_shots_frame_rebalance_and_1frame_quantization_no_false_0716x_fail(self):
        import recap_agent as ra
        from vendor.recap_builder import _build_shot_plan
        from video_profile import VIDEO_MIN_SHOT_SPEED

        # Case 1: Rebalanceable multi-clip rounding (0.7200x feasible via integer frame transfer)
        sb_rebal = {
            "source_video": "ep11.mkv",
            "playback_speed": 1.05,
            "audio_duration": 4.0,
            "beats": [
                {
                    "phrase_id": "7.1",
                    "edit_role": "action",
                    "moment": "normal",
                    "audio_start": 0.0,
                    "audio_end": 4.0,
                    "clips": [
                        {"start": 100.0, "end": 101.08, "focus": 100.5},  # 1.08s -> max 45 frames at 0.72x
                        {"start": 102.0, "end": 103.85, "focus": 103.0},  # 1.85s -> max 77 frames at 0.72x
                    ],
                }
            ],
        }
        shots1 = _build_shot_plan(sb_rebal)
        self.assertTrue(all(s["speed"] >= VIDEO_MIN_SHOT_SPEED - 1e-6 for s in shots1), f"Rebalanced speeds: {[s['speed'] for s in shots1]}")
        aud1 = ra.audit_timeline_milestones(sb_rebal, shots1)
        self.assertTrue(aud1["passed"], f"Rebalanced beat must pass: {aud1['issues']}")

        # Case 2: Irreducible 1-frame 30fps quantization (repro live S2 Run 52665639770 Ep 11 0.716x!)
        # spans=[1.07, 1.55], total=2.62s >= 109/30 * 0.72 = 2.616s; floor(1.07*30/0.72)+floor(1.55*30/0.72)=44+64=108 < 109
        sb_quant = {
            "source_video": "ep11.mkv",
            "playback_speed": 1.05,
            "audio_duration": 109 / 30.0,
            "beats": [
                {
                    "phrase_id": "7.1",
                    "edit_role": "action",
                    "moment": "normal",
                    "audio_start": 0.0,
                    "audio_end": 109 / 30.0,
                    "clips": [
                        {"start": 200.0, "end": 201.07, "focus": 200.5},
                        {"start": 202.0, "end": 203.55, "focus": 202.8},
                    ],
                }
            ],
        }
        shots2 = _build_shot_plan(sb_quant)
        self.assertGreaterEqual(min(s["speed"] for s in shots2), 0.715)
        aud2 = ra.audit_timeline_milestones(sb_quant, shots2)
        self.assertTrue(aud2["passed"], f"Irreducible 1-frame quantization on valid beat must pass: {aud2['issues']}")

        # Case 3: Genuinely slow shot (0.68x) MUST STILL FAIL strictly!
        bad_shots = [
            {
                "beat_index": 0, "phrase_id": "7.1", "source": "ep11.mkv",
                "start": 200.0, "src_end": 202.0, "clip_span": 2.0, "focus": 201.0,
                "speed": 0.68, "frames": 88, "timeline_start": 0.0, "timeline_end": 88 / 30.0, "render_dur": 88 / 30.0,
            }
        ]
        aud3 = ra.audit_timeline_milestones(sb_quant, bad_shots)
        self.assertFalse(aud3["passed"])
        self.assertTrue(any(i.get("type") == "speed_out_of_range" for i in aud3["issues"]))

    def test_log_tail_forensics_secret_redaction_and_code_bug_handling(self):
        import self_heal as sh

        # 1) OOM / exit 137 with leaked secret token in log -> classified as process_killed & token REDACTED!
        oom_log = (
            "2026-12-30T05:10:01Z Running ffmpeg with key AQ.SuperSecretTokenLeak9999999999999\n"
            "2026-12-30T05:10:05Z ##[error]The process '/usr/bin/python3' failed with exit code 137 (OOM) ghp_SecretToken1234567890abcdef\n"
        )
        d_oom = sh.analyze_log_tail_cause(oom_log)
        self.assertEqual(d_oom["error_class"], "process_killed")
        self.assertNotIn("ghp_SecretToken", d_oom["root_cause_excerpt"])
        self.assertNotIn("AQ.SuperSecret", d_oom["root_cause_excerpt"])
        self.assertIn("[REDACTED]", d_oom["root_cause_excerpt"])

        # 2) Edge-TTS outage in log tail -> tts_transient
        d_tts = sh.analyze_log_tail_cause("2026-12-30T05:11:00Z edge_tts.exceptions.NoAudioReceived: No audio was received.")
        self.assertEqual(d_tts["error_class"], "tts_transient")

        # 3) Python SyntaxError -> code_bug (NO blind retry; ONLY resumes when code_fix_retry=True!)
        d_bug = sh.analyze_log_tail_cause("2026-12-30T05:12:00Z SyntaxError: invalid syntax in recap_agent.py")
        self.assertEqual(d_bug["error_class"], "code_bug")
        pb_no_fix = sh.plan_recovery_playbook(cur_status="error", err_code="code_bug", eff_llm_state="available", yt_ok=True, code_fix_retry=False)
        self.assertFalse(pb_no_fix["retryable"])
        self.assertEqual(pb_no_fix["playbook"], "manual_action_required")
        pb_with_fix = sh.plan_recovery_playbook(cur_status="error", err_code="code_bug", eff_llm_state="available", yt_ok=True, code_fix_retry=True)
        self.assertTrue(pb_with_fix["retryable"])
        self.assertEqual(pb_with_fix["playbook"], "code_fix_resume")

    def test_hung_runner_heartbeat_watchdog_warning_and_critical_cancel(self):
        import self_heal as sh

        now = 1_800_000_000.0
        # Queued run is NEVER considered stalled
        q_res = sh.detect_stalled_run({"run_id": "101", "phase": "rendering", "updated_ts": now - 9000}, {"id": "101", "status": "queued"}, now_ts=now)
        self.assertEqual(q_res["level"], "ok")
        self.assertFalse(q_res["should_cancel"])

        # Healthy rendering run (5 min silent) -> ok
        ok_res = sh.detect_stalled_run({"run_id": "102", "phase": "rendering", "updated_ts": now - 300}, {"id": "102", "status": "in_progress"}, now_ts=now)
        self.assertEqual(ok_res["level"], "ok")
        self.assertFalse(ok_res["should_cancel"])

        # Long download (55 min silent) -> warning ONLY (does NOT cancel before 90 min!)
        dl_warn = sh.detect_stalled_run({"run_id": "103", "phase": "downloading", "updated_ts": now - 55 * 60}, {"id": "103", "status": "in_progress"}, now_ts=now)
        self.assertEqual(dl_warn["level"], "warning")
        self.assertFalse(dl_warn["should_cancel"])

        # Stuck download (95 min silent) -> critical & should_cancel=True
        dl_crit = sh.detect_stalled_run({"run_id": "103", "phase": "downloading", "updated_ts": now - 95 * 60}, {"id": "103", "status": "in_progress"}, now_ts=now)
        self.assertEqual(dl_crit["level"], "critical")
        self.assertTrue(dl_crit["should_cancel"])

        # Deadlocked FFmpeg render (75 min silent) -> critical & should_cancel=True
        ren_crit = sh.detect_stalled_run({"run_id": "104", "phase": "rendering", "updated_ts": now - 75 * 60}, {"id": "104", "status": "in_progress"}, now_ts=now)
        self.assertEqual(ren_crit["level"], "critical")
        self.assertTrue(ren_crit["should_cancel"])

    def test_in_runner_disk_self_healer_and_repair_scope_classifier(self):
        import shutil
        import agent
        from llm_router import LLMUnavailableError
        from job_coordinator import LeaseLostError

        # 1) Disk self-healer frees finished ep01 raw + scene_evidence while keeping ep01_final.mp4, storyboard.json, & current ep02 raw!
        with tempfile.TemporaryDirectory() as tmp:
            proj = Path(tmp)
            raw_dir = proj / "raw"
            work_ep1 = proj / "work" / "ep01"
            work_ep2 = proj / "work" / "ep02"
            out_dir = proj / "out"
            for d in (raw_dir, work_ep1 / "scene_evidence", work_ep2 / "scene_evidence", out_dir):
                d.mkdir(parents=True, exist_ok=True)
            ep1_raw = raw_dir / "ep01.mkv"
            ep2_raw = raw_dir / "ep02.mkv"
            ep1_raw.write_bytes(b"A" * (2 * 1024 * 1024))
            ep2_raw.write_bytes(b"B" * (2 * 1024 * 1024))
            (work_ep1 / "scene_evidence" / "sheet1.jpg").write_bytes(b"C" * (1024 * 1024))
            (work_ep1 / "storyboard.json").write_text('{"beats":[]}', encoding="utf-8")
            (work_ep1 / "qa_report.json").write_text('{"passed":true}', encoding="utf-8")
            (out_dir / "ep01_final.mp4").write_bytes(b"FINAL_MP4")

            fake_usage = shutil._ntuple_diskusage(total=20 * 1024**3, used=18 * 1024**3, free=2 * 1024**3)
            with unittest.mock.patch("agent.shutil.disk_usage", return_value=fake_usage), \
                 unittest.mock.patch("self_heal.clean_tmp_disk", return_value=[]):
                rec = agent._reclaim_disk_space_if_needed(
                    proj, raw_dir, {1: ep1_raw, 2: ep2_raw}, done_eps={1}, current_ep=2, min_free_gb=5.5,
                )
            self.assertGreaterEqual(rec["freed_mb"], 2.9)
            self.assertFalse(ep1_raw.exists(), "Finished ep01 raw MKV must be evicted under disk pressure")
            self.assertFalse((work_ep1 / "scene_evidence").exists(), "Finished ep01 scene_evidence/ must be evicted")
            self.assertTrue(ep2_raw.exists(), "Current ep02 raw MKV MUST be preserved!")
            self.assertTrue((out_dir / "ep01_final.mp4").exists(), "Finished ep01_final.mp4 MUST be preserved!")
            self.assertTrue((work_ep1 / "storyboard.json").exists(), "Finished ep01 storyboard.json MUST be preserved!")

        # 2) Repair scope classifier
        self.assertEqual(agent._classify_in_runner_repair_scope(RuntimeError("NoAudioReceived from edge_tts")), "audio")
        self.assertEqual(agent._classify_in_runner_repair_scope(RuntimeError("FrameExtractError: _frames/frame_100.jpg")), "scene")
        self.assertIsNone(agent._classify_in_runner_repair_scope(LLMUnavailableError("429", state="quota_exhausted")))
        self.assertIsNone(agent._classify_in_runner_repair_scope(LeaseLostError("lost")))
        self.assertEqual(agent._classify_in_runner_repair_scope(None, {"audio_state": "failed", "visual_state": "passed", "vision_state": "passed"}, ms_ok=True, nar_ok=True), "audio")
        self.assertEqual(agent._classify_in_runner_repair_scope(None, {"audio_state": "passed", "visual_state": "failed", "vision_state": "passed"}, ms_ok=True, nar_ok=True), "scene")

    def test_cmd_auto_heal_v4_end_to_end_log_forensics_stall_cancel_and_cache_telemetry(self):
        import argparse
        import time
        import self_heal as sh
        from datetime import datetime, timezone

        now = time.time()
        iso_recent = datetime.fromtimestamp(now - 90, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        iso_started_90m = datetime.fromtimestamp(now - 90 * 60, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        iso_old_30h = datetime.fromtimestamp(now - 30 * 3600, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        cancelled_ids: list[str] = []
        dispatched: list[tuple[str, dict]] = []
        deleted_cache_ids: list[int] = []
        written_files: dict[str, dict] = {}

        class FakeGHV4:
            enabled = True
            repo = "owner/repo"
            token = "tok"
            branch = "s2-status"
            last_error = ""

            def read_json(self, path):
                if path == "heal_status.json":
                    return {"retry_ledger": [{"server": "s1", "anime": "Prev", "ts": now - 3600}], "audit_log": []}, "sha0"
                if path == "s1_status.json":
                    # S1 has an active in_progress run stuck for 78 minutes in rendering!
                    return {
                        "status": "running", "phase": "rendering", "anime": "Stuck S1 Show", "run_id": "9001",
                        "updated_ts": now - 78 * 60, "selected_start": 1, "selected_end": 12, "completed_eps": 4,
                        "cache_prefix": "akame-ckpt-v2-c1-1111aaaa-",
                    }, "sha1"
                if path == "s2_status.json":
                    # S2 crashed with OOM (exit 137) before updating s2_status.json (status_stale=True, error_detail blank!)
                    return {
                        "status": "error", "anime": "OOM S2 Show", "run_id": "8999",
                        "selected_start": 1, "selected_end": 12, "completed_eps": 6, "step": 5, "percent": 55,
                        "publish_mode": "private", "source_mode": "search", "resumable": True,
                        "cache_prefix": "akame-ckpt-v2-c2-2222bbbb-", "error_detail": "",
                    }, "sha2"
                return None, None

            def write_json(self, path, payload, msg, sha=None):
                written_files[path] = payload
                return True

            def list_runs(self, wf, per_page=10):
                if wf == "cloud_agent_1.yml":
                    return [{"id": 9001, "status": "in_progress", "conclusion": None, "updated_at": iso_recent, "run_started_at": iso_started_90m, "html_url": "https://gh/9001"}]
                return [{"id": 9002, "status": "completed", "conclusion": "failure", "updated_at": iso_recent, "html_url": "https://gh/9002"}]

            def list_run_jobs(self, run_id):
                if str(run_id) == "9002":
                    return [{"id": 77002, "name": "auto-anime", "conclusion": "failure", "steps": [{"name": "Tự chạy A -> Z", "conclusion": "failure"}]}]
                return []

            def fetch_job_log_tail(self, job_id):
                if str(job_id) == "77002":
                    return "2026-12-30T05:15:00Z ##[error]The process failed with exit code 137 (OOM) key=AQ.SecretLeak123456789012345"
                return ""

            def cancel_run(self, run_id):
                cancelled_ids.append(str(run_id))
                return True

            def list_caches(self):
                # 8.2 GB total (>7.5 GB Stage 4 threshold): active caches protected, inactive 30h-old 3.5 GB cache pruned!
                return [
                    {"id": 1, "key": "akame-ckpt-v2-c1-1111aaaa-e1-12-9001", "size_in_bytes": int(2.2 * 1024**3), "created_at": iso_recent},
                    {"id": 2, "key": "akame-ckpt-v2-c2-2222bbbb-e1-12-8999", "size_in_bytes": int(2.5 * 1024**3), "created_at": iso_recent},
                    {"id": 3, "key": "akame-ckpt-v2-c2-9999dead-e1-12-7000", "size_in_bytes": int(3.5 * 1024**3), "created_at": iso_old_30h},
                ]

            def delete_cache(self, cid):
                deleted_cache_ids.append(int(cid))
                return True

            def dispatch_workflow(self, wf, inputs, ref="main"):
                dispatched.append((wf, dict(inputs)))
                return True

        class FakeCoord:
            def __init__(self, *_a, **_kw):
                self.store = unittest.mock.Mock()
                self.store.read.return_value = ({"leases": []}, "tok")

            def list_active_leases(self, now_ts=None):
                return []

        fake_llm = {
            "ready": True, "state": "available", "configured": True, "available": True,
            "providers": ["gemini"], "quota_scope": "", "error_breakdown": {},
            "key_states": {
                "gemini#k1": {"state": "available", "key_fp": "1111aaaa", "models": {"gemini:gemini-helium#k1": {"state": "available"}}},
                "gemini#s2": {"state": "available", "key_fp": "2222bbbb", "models": {"gemini:gemini-3.8-flash#s2": {"state": "available"}}},
            },
            "model_states": {
                "gemini:gemini-helium#k1": {"state": "available"},
                "gemini:gemini-3.8-flash#s2": {"state": "available"},
            },
            "server_readiness": {
                "s1": {"available": True, "state": "available", "slot": "gemini#k1", "active_model": "gemini-helium", "dedicated": False},
                "s2": {"available": True, "state": "available", "slot": "gemini#s2", "active_model": "gemini-3.8-flash", "dedicated": True},
            },
            "key_hygiene": [
                {"slot": "gemini#k1", "enabled": True, "key_fp": "1111aaaa"},
                {"slot": "gemini#s2", "enabled": True, "key_fp": "2222bbbb"},
            ],
            "retry_at_ts": 0.0, "retry_at_vn": "", "detail": "OK",
        }
        ns = argparse.Namespace(auto_retry=True, dry_run=False, publish=True, wait_short_cooldown=False)
        with unittest.mock.patch.object(sh, "_GitHubClient", return_value=FakeGHV4()), \
             unittest.mock.patch.object(sh, "SharedQueueCoordinator", FakeCoord), \
             unittest.mock.patch.object(sh, "check_youtube_health", return_value={"ok": True, "channel": "akame review", "error": ""}), \
             unittest.mock.patch.object(sh, "check_llm_health", return_value=fake_llm), \
             unittest.mock.patch.object(sh, "repair_json_files", return_value=[]):
            sh.cmd_auto_heal(ns)

        # 1) S1 critically stalled run 9001 cancelled safely!
        self.assertEqual(cancelled_ids, ["9001"])
        # 2) S2 hidden OOM (exit 137) caught via log tail -> classified process_killed & auto-dispatched private+resume!
        self.assertEqual(len(dispatched), 1)
        self.assertEqual(dispatched[0][0], "auto_anime.yml")
        self.assertEqual(dispatched[0][1]["resume"], "true")
        self.assertEqual(dispatched[0][1]["publish_mode"], "private")
        # 3) Stage 4 cache guard pruned ONLY the 3.5 GB inactive 30h-old cache (#3), NEVER active caches (#1, #2)!
        self.assertEqual(deleted_cache_ids, [3])
        # 4) Doctor v4 payload fields verified!
        hs = written_files.get("heal_status.json") or {}
        self.assertEqual(hs.get("agent_version"), "v4")
        self.assertEqual(hs.get("auto_recovered_24h"), 2)
        self.assertIn("9001", hs.get("cancelled_stalled_run_ids") or [])
        self.assertEqual(hs["servers"]["s1"]["llm_active_model"], "gemini-helium")
        self.assertEqual(hs["servers"]["s2"]["llm_active_model"], "gemini-3.8-flash")
        self.assertEqual(hs["servers"]["s2"]["error_class"], "process_killed")
        self.assertNotIn("AQ.SecretLeak", hs["servers"]["s2"]["root_cause_excerpt"])
        self.assertTrue(hs["cache_telemetry"]["available"])
        self.assertEqual(hs["cache_telemetry"]["deleted_count"], 1)
        self.assertGreater(hs["cache_telemetry"]["freed_mb"], 3000.0)

    def test_lease_conflict_classification_and_same_server_zombie_takeover(self):
        import agent
        import self_heal as sh
        from job_coordinator import InMemoryCASStore, SharedQueueCoordinator

        # 1) Exact live S1 error from run 52689174198 classifies cleanly as retryable lease_conflict!
        err_txt = "'Shangri-La Frontier' (tập 1–50) đang được s1 xử lý (run 52685447232, tập 1–50)."
        c1 = sh.classify_error(err_txt)
        self.assertEqual(c1["code"], "lease_conflict")
        self.assertTrue(c1["retryable"])
        lt = sh.analyze_log_tail_cause(f"2026-12-30T05:46:46Z RuntimeError: {err_txt}")
        self.assertEqual(lt["error_class"], "lease_conflict")
        pb = sh.plan_recovery_playbook(cur_status="error", err_code="lease_conflict", eff_llm_state="available", yt_ok=True)
        self.assertTrue(pb["retryable"])
        self.assertEqual(pb["playbook"], "infra_fast_retry")

        # 2) _reclaim_dead_same_server_lease: ONLY reclaims same-server confirmed-completed lease, NEVER cross-server or live!
        coord = SharedQueueCoordinator(InMemoryCASStore())
        old_acq = coord.acquire_lease(anime="Shangri-La Frontier", owner_run_id="52685447232", server_id="s1", ep_start=1, ep_end=50)
        self.assertTrue(old_acq.acquired)
        # Cross-server (s2 trying to steal s1's lease) MUST be refused!
        self.assertFalse(agent._reclaim_dead_same_server_lease(coord, old_acq.lease, server_id="s2", owner_run_id="99999"))

        class _FakeResp:
            def __init__(self, payload: dict):
                self._b = json.dumps(payload).encode("utf-8")
            def read(self):
                return self._b
            def __enter__(self):
                return self
            def __exit__(self, *_a):
                return False

        with unittest.mock.patch.dict(os.environ, {"GITHUB_REPOSITORY": "o/r", "GITHUB_TOKEN": "t"}, clear=False):
            # Still in_progress -> MUST refuse takeover!
            with unittest.mock.patch("urllib.request.urlopen", return_value=_FakeResp({"status": "in_progress"})):
                self.assertFalse(agent._reclaim_dead_same_server_lease(coord, old_acq.lease, server_id="s1", owner_run_id="52689174198"))
            # Confirmed completed -> cleanly releases zombie lease and allows new run to acquire!
            with unittest.mock.patch("urllib.request.urlopen", return_value=_FakeResp({"status": "completed"})):
                self.assertTrue(agent._reclaim_dead_same_server_lease(coord, old_acq.lease, server_id="s1", owner_run_id="52689174198"))
        new_acq = coord.acquire_lease(anime="Shangri-La Frontier", owner_run_id="52689174198", server_id="s1", ep_start=1, ep_end=50)
        self.assertTrue(new_acq.acquired)








