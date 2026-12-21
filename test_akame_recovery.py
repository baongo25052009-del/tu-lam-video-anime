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
            self.assertTrue(chain[0]["name"].startswith("gemini:gemini-3.5-flash-lite#"))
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
            self.assertEqual(attempted, ["gemini-3.5-flash-lite"])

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
            health = r.probe_health(need_vision=True)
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
                "ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=320x180:r=12",
                "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000", "-t", "6",
                "-c:v", "libx264", "-threads", "2", "-preset", "ultrafast", "-c:a", "aac", str(seed)
            ], check=True, timeout=30)
            downloads, rendered, snapshots = [], [], []
            coord = jc.SharedQueueCoordinator(jc.InMemoryCASStore())
            router = self.router()
            happy = {"available": True, "state": "available"}
            blocked = {"available": False, "state": "quota_exhausted", "retry_at_ts": 0}
            router.probe_health = unittest.mock.Mock(side_effect=[blocked, happy, blocked, happy])
            def source(title, episodes, raw, **kwargs):
                downloads.append(episodes)
                paths = []
                for ep in episodes:
                    dest = raw / f"ep{ep:02d}.mp4"
                    shutil.copy2(seed, dest)
                    paths.append(dest)
                return paths

            def storyboard(model, title, ep, source, work, **kw):
                if ep == 7 and len(downloads) == 1:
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
            for name in ["agent.synth_voice", "agent.ai_vision_qa", "agent.build_qa_grids",
                         "thumbnail_studio.generate_pro_thumbnails", "thumbnail_studio.harvest_clean_candidates",
                         "recap_agent.audit_narration_quality", "recap_agent.analyze_episode_audio",
                         "qa_inspector.run_full_qa", "agent.build_youtube_metadata"]:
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
            self.assertEqual(len(downloads), 1)
            final = launch(1, 4, new_cache)
            self.assertEqual(final["status"], "done")
            self.assertEqual(downloads, [list(range(1,12)), list(range(7,12))])
            self.assertEqual(rendered, list(range(1,12)))
            self.assertEqual(final["completed_eps"], 11)
            preview = json.loads((root/"preview"/"preview_result.json").read_text())
            self.assertEqual(preview["episodes"], list(range(1,12)))
            self.assertAlmostEqual(preview["duration_sec"], 66, delta=0.4)
            self.assertTrue(cu.verify_mp4_integrity(root/"preview"/"video.mp4")["ok"])
            upload.assert_not_called()
            print(f"Resume: 6 + 5, {preview['duration_sec']}s, 11 files, verified audio/video preview.")

    def test_mixed_outage_reports_all_sources_without_returning_provider_body(self):
        router = self.router()
        def fail(key, model, *args, **kwargs):
            code = 503 if "preview" in model else 429
            raise urllib.error.HTTPError("mock", code, "", {"Retry-After": "75"},
                                         io.BytesIO(b"private-detail"))
        with patch.object(router, "_call_gemini", side_effect=fail), \
             patch.object(router, "_call_openai_compat", return_value="broken-json"):
            result = router.probe_health()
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
