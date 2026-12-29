"""Regression tests for failed cloud cuts, independent of a vision provider."""
import unittest
from scene_editor import decode_edit
from vendor.recap_builder import _build_shot_plan


class SceneFitTests(unittest.TestCase):
    def plan(self, windows, durations, picks, support=None, context=False, clips=None):
        lines = ["Câu %s." % i for i in range(len(picks))]
        beat = {"clips": clips or [{"start":a, "end":b} for a,b in windows]}
        rows, timed, at = [], {}, 0.0
        for i, (p,d) in enumerate(zip(picks, durations)):
            key = f"1.{i+1}"
            timed[key] = {"audio_dur":d, "audio_start":at, "audio_end":at+d}
            at += d+.08
            rows.append({"id":key, "role":"action", "visible":"Cảnh đã đối chiếu",
                         "support":support[i] if support else [],
                         "shots":[{"row":r,"focus":"middle"} for r in p]})
        edits = decode_edit({"edits":rows}, [(1,beat,lines,windows)], timed, context=context)
        sb = {"source_video":"test.mp4", "audio_duration":at,
              "beats":[{**timed[b["phrase_id"]], **b} for b in edits]}
        shots = _build_shot_plan(sb)
        self.assertEqual(sum(s["frames"] for s in shots), round(at*30))
        self.assertEqual([b["text"] for b in edits], lines)
        for a,b in zip(shots, shots[1:]):
            self.assertLessEqual(a["src_end"], b["start"]+1e-6)
        for s in shots:
            self.assertTrue(any(a-.001 <= s["start"] and s["src_end"] <= b+.001 for a,b in windows))
            self.assertLessEqual(s["start"], s["focus"]+.0001)
            self.assertLessEqual(s["focus"], s["src_end"]+.0001)
            self.assertLessEqual(s["render_dur"], s["clip_span"]/.72+1/30)
        return edits

    def test_same_anchor_three_phrases(self):
        parts = self.plan([(1,7.8)], [2,2,2], [[1],[1],[1]])
        self.assertTrue(all(b["match_method"]=="refit" for b in parts))

    def test_short_second_shot_with_cutaway(self):
        parts = self.plan([(1,4),(6,7.43),(8,10)], [2,2.47], [[1],[2]], [[],[3]])
        self.assertEqual(len(parts[-1]["clips"]),2)

    def test_without_evidence_ask_for_another_look(self):
        with self.assertRaises(ValueError):
            self.plan([(1,2.43),(3,6)], [2.47], [[1]])

    def test_context_flagged_within_original_range(self):
        parts = self.plan([(1,2.43),(3,6),(7,11)], [2.47], [[1]], context=True,
                          clips=[{"start":1,"end":6}])
        self.assertEqual(parts[0]["match_method"],"context")
        self.assertLessEqual(parts[0]["clips"][-1]["end"],6)

    def test_do_not_borrow_footage_outside_beat(self):
        with self.assertRaises(ValueError):
            self.plan([(1,2.43),(3,6)], [2.47], [[1]], context=True,
                      clips=[{"start":1,"end":2.43}])

    def test_valid_selection_is_unchanged(self):
        parts = self.plan([(1,4),(7,10)],[2,2],[[1],[2]])
        self.assertEqual(parts[1]["clips"],[{"start":7,"end":10,"focus":8.5}])

    def test_unknown_row_is_not_a_source(self):
        with self.assertRaises(ValueError):
            self.plan([(1,3.8)], [2], [[2]], context=True)



class BatchRecoveryTests(unittest.TestCase):
    def test_partial_globally_shuffled_retry(self):
        from unittest.mock import patch
        from scene_editor import _choose_batch
        from llm_router import _coerce_json_dict
        def row(key,index):
            return dict(id=key, role="action", visible="Chạy", shots=[dict(row=index,focus="middle")])
        entries=[(5, {"clips":[{"start":0,"end":7}]}, ["A","B"], [(0,3),(4,7)]),
                 (6, {"clips":[{"start":8,"end":10}]}, ["C"], [(8,10)])]
        timed={k:{"audio_dur":1.9} for k in ("5.1","5.2","6.1")}
        calls=[]
        class Model:
            def generate_json(self, prompt, images, high_iq):
                calls.append((prompt,images))
                if len(calls)==1:
                    return _coerce_json_dict([row("6.1",1),row(" 5.2 ",2)]), "fixture"
                return {"edits":[row("5.1",1),row("5.2",1)]}, "fixture"
        with patch("scene_editor.evidence_sheet",side_effect=["A","B"]):
            choices,_ = _choose_batch(Model(),entries,None,None,None,[],timed,"")
        self.assertEqual([c["text"] for c in choices],["A","B","C"])
        self.assertEqual(choices[1]["clips"][0]["start"],4)
        self.assertEqual(len(calls),2)
        self.assertEqual(calls[1][1],["A"])
        self.assertTrue(calls[1][0].endswith("Chỉ trả các mã 5.1"))

    def test_missing_row_retains_voice_with_review_flag(self):
        from unittest.mock import patch,Mock
        from scene_editor import _choose_batch
        entries=[(5, {"clips":[{"start":10,"end":20}]}, ["A","B"], [(10,14),(15,20)])]
        timed={"5.1":{"audio_dur":2},"5.2":{"audio_dur":2}}
        model=Mock()
        model.generate_json.return_value=({"edits":[{
            "id":"5.2","role":"reaction","visible":"Nhìn","shots":[{"row":2,"focus":"late"}]
        }]},"fixture")
        with patch("scene_editor.evidence_sheet",return_value="A"):
            choices,_ = _choose_batch(model, entries,None,None,None,[],timed,"")
        self.assertEqual([c["text"] for c in choices],["A","B"])
        self.assertEqual(choices[0]["match_method"],"context")
        self.assertEqual(choices[1]["match_method"],"refit")
        self.assertEqual(model.generate_json.call_count,3)

    def test_conflicting_ids_not_silently_overwritten(self):
        from scene_editor import _index_rows
        rows=[dict(id="7.2",role="setting",visible="Trời mưa",shots=[dict(row=i,focus="middle")])
              for i in (1,2)]
        self.assertFalse(_index_rows(rows,[(7,{},["A","B"],[(1,3),(4,7)])]))


class InsertReviewTests(unittest.TestCase):
    def test_only_accept_complete_positive_evidence_for_exact_cuts(self):
        import scene_editor as se
        from unittest.mock import Mock, patch
        row = dict(phrase_id="3.2", text="Cô mở cửa.", match_method="context",
                   clips=[dict(start=1, end=2, focus=1.5), dict(start=4, end=6, focus=5)])
        direct = dict(phrase_id="3.1", match_method="direct")
        verdict = dict(id="3.2", matches=True, rows=[1, 2], visible="Cô gái đẩy cánh cửa gỗ.",
                       role="action", moment="reveal", key_row=2, focus="early")
        model = Mock()
        with patch.object(se, "evidence_sheet", return_value="evidence.jpg") as sheet:
            for change in [dict(matches=False), dict(matches=1), dict(rows=[1]), dict(rows=[1,3]),
                           dict(id="3.1"), dict(key_row=3), dict(visible=row["text"]), dict(role=[])]:
                model.generate_json.return_value = ({"checks": [{**verdict, **change}]}, "fake")
                with self.assertRaises(se.LLMUnavailableError):
                    se._verify_rescue_shots([direct, row], model, "video", None, None, [])
            model.generate_json.return_value = ({"checks": [verdict]}, "fake")
            kept, checked = se._verify_rescue_shots([direct, row], model, "video", None, None, [])
            self.assertIs(kept, direct)
            self.assertEqual(sheet.call_args.args[1:3], ([(1,2), (4,6)], "3.2"))
            self.assertEqual(checked["match_method"], "verified_insert")
            self.assertTrue(checked["clips"][1]["key_shot"])
            self.assertAlmostEqual(checked["clips"][1]["focus"], 4.32)
            self.assertEqual(row["clips"][1]["focus"], 5)
            self.assertEqual(se._verify_rescue_shots([checked], None, None, None, None, []), [checked])

    def test_tightened_line_still_needs_images_and_correct_ids(self):
        import scene_editor as se
        from unittest.mock import Mock, patch
        row = dict(phrase_id="1.1", text="Cô chạy.", match_method="tightened_evidence",
                   clips=[dict(start=1, end=3, focus=2)])
        model = Mock()
        check = dict(id="1.1", matches=True, rows=[1], visible="Cô gái chạy ra đường.",
                     key_row=1, focus="late", moment="normal", role="action")
        with patch.object(se, "evidence_sheet", return_value="picked.jpg"):
            model.generate_json.return_value = ({"checks":[check, check]}, "fake")
            with self.assertRaises(se.LLMUnavailableError):
                se._verify_rescue_shots([row, {**row, "phrase_id":"1.2"}], model, "video", None, None, [])
            self.assertEqual(len(model.generate_json.call_args.kwargs["images"]), 2)

    def test_search_more_angles_even_when_unverified_context_is_long_enough(self):
        import scene_editor as se
        from unittest.mock import Mock, patch
        beat = {"text":"Cô chạy.", "clips":[dict(start=1,end=4)]}
        entry = (1, beat, ["Cô chạy."], [(1.,4.)])
        model = Mock()
        record = dict(id="1.1", role="action", visible="Cô gái chạy vào nhà.",
                      key_row=1, shots=[dict(row=1, focus="middle")])
        model.generate_json.side_effect = [({"edits":[]}, "fake")]*3 + [({"edits":[record]}, "fake")]
        with patch.object(se, "evidence_sheet", return_value="picked.jpg"), \
             patch.object(se, "_expanded_event_windows", return_value=[(1.,6.)]):
            out, _ = se._choose_batch(model, [entry], __file__, None, None, [],
                                      {"1.1":{"audio_dur":2.0}}, "test", sb={"beats":[beat]})
        self.assertEqual(out[0]["match_method"], "expanded_vision")
        self.assertTrue(out[0]["clips"][0]["key_shot"])


class ChojoResumeAndVerifyTests(unittest.TestCase):
    def test_scene_resume_survives_tts_duration_drift_and_revalidates_strictly(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        import scene_editor as se

        with tempfile.TemporaryDirectory() as td:
            work = Path(td)
            src = work / "ep01.mkv"
            src.write_bytes(b"0" * 4096)
            sb = {
                "episode": 1,
                "source_duration": 30.0,
                "beats": [
                    {"text": "Chojo vung tay phá tan máy móc.", "clips": [{"start": 1.0, "end": 7.0}]},
                ],
            }
            calls = []

            class FakeRouter:
                def generate_json(self, prompt, images, high_iq):
                    calls.append(prompt)
                    return {
                        "edits": [{
                            "id": "B1.1", "role": "Action", "visible": "Chojo giơ tay làm nổ cỗ máy.",
                            "key_row": "1", "moment": "Impact",
                            "shots": [{"row": "1", "focus": "Middle"}], "support": [],
                        }]
                    }, "fake-gemini"

            with patch.object(se, "evidence_sheet", return_value=work / "ev.jpg"), \
                 patch.object(se, "camera_cuts", return_value=[1.0, 7.0]) as cuts_mock:
                # Run 1: audio_dur = 2.40s -> matches via Gemini, writes scene_progress.json + camera_cuts.json
                timed1 = {"1.1": {"audio_dur": 2.40, "audio_start": 0.0, "audio_end": 2.40}}
                out1 = se.match_storyboard(FakeRouter(), sb, src, work, [], timed1)
                self.assertEqual(len(calls), 1)
                self.assertEqual(cuts_mock.call_count, 1)
                self.assertEqual(out1["beats"][0]["phrase_id"], "1.1")
                self.assertTrue((work / "camera_cuts.json").is_file())

                # Run 2 (fresh runner with ONLY draft files: scene_progress.json + camera_cuts.json,
                # NO scene_evidence folder, and VieNeu-TTS audio_dur drifted by +0.25s!)
                for p in (work / "scene_evidence").glob("*"):
                    if p.is_dir():
                        import shutil
                        shutil.rmtree(p)
                timed2 = {"1.1": {"audio_dur": 2.65, "audio_start": 0.0, "audio_end": 2.65}}
                out2 = se.match_storyboard(FakeRouter(), sb, src, work, [], timed2)
                # ZERO new Gemini calls AND ZERO new camera_cuts scans!
                self.assertEqual(len(calls), 1, "Expected [SCENE_RESUME] to reuse beat 1 without calling Gemini again")
                self.assertEqual(cuts_mock.call_count, 1, "Expected camera_cuts.json reuse without re-running scdet")
                self.assertEqual(out2["beats"][0]["clips"], out1["beats"][0]["clips"])

                # Run 3: if TTS duration grows so large that saved 6s clip violates 0.74 floor (10s * 0.74 = 7.4s > 6s),
                # restore MUST reject and re-query rather than silently accepting too-short footage!
                timed3 = {"1.1": {"audio_dur": 10.0, "audio_start": 0.0, "audio_end": 10.0}}
                memo = se._SceneProgress(work / "scene_progress.json",
                                         se.json.loads((work / "scene_progress.json").read_text())["signature"])
                entry3 = (1, sb["beats"][0], ["Chojo vung tay phá tan máy móc."], [(1.0, 7.0)])
                self.assertIsNone(memo.restore(entry3, timed3))

    def test_verify_rescue_accepts_b_prefix_and_rewrites_on_true_mismatch(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        import scene_editor as se

        with tempfile.TemporaryDirectory() as td:
            work = Path(td)
            src = work / "ep01.mkv"
            src.write_bytes(b"1" * 4096)

            # Part A: B-prefix in verify response ("B15.3") + string row/key_row accepted strictly
            row = dict(phrase_id="15.3", text="Hắn cười khẩy rồi bước ra.", match_method="context",
                       clips=[dict(start=1.0, end=4.0, focus=2.5)])

            class BPrefixRouter:
                def generate_json(self, prompt, images, high_iq):
                    return {"checks": [{
                        "id": "B15.3", "matches": True, "rows": ["1"], "key_row": "1",
                        "role": "Reaction", "focus": "Late", "moment": "Comedy",
                        "visible": "Cảnh sát trưởng nhếch mép cười rồi quay lưng đi.",
                    }]}, "fake"

            with patch.object(se, "evidence_sheet", return_value=work / "ev.jpg"):
                res = se._verify_rescue_shots([row], BPrefixRouter(), src, work, None, [])
            self.assertEqual(res[0]["match_method"], "verified_insert")
            self.assertEqual(res[0]["edit_role"], "reaction")

            # Part B: Genuine mismatch (matches=False on 1.1) triggers visual-grounded resynth_beat + strict re-match
            sb = {
                "episode": 1,
                "source_duration": 20.0,
                "beats": [
                    {"text": "Chi tiết không có trong ảnh.", "clips": [{"start": 1.0, "end": 6.0}]},
                ],
            }
            timed = {"1.1": {"audio_dur": 2.5, "audio_start": 0.0, "audio_end": 2.5}}
            rewrote = []

            def fake_resynth(n, beat, spans, target_sec, max_words, subs, evidence_img=None):
                rewrote.append((n, evidence_img))
                txt = "Cảnh sát Chojo đứng khoanh tay nhìn bảng truy nã."
                return [txt], [{"phrase_id": f"{n}.1", "text": txt, "audio_dur": 2.3, "audio_start": 0.0, "audio_end": 2.3}]

            stage = {"verify_seen": 0, "rewritten": False}

            class MismatchThenMatchRouter:
                def generate_json(self, prompt, images, high_iq):
                    if '"checks"' in prompt:
                        stage["verify_seen"] += 1
                        return {"checks": [{
                            "id": "1.1", "matches": False, "rows": [1], "key_row": 1,
                            "role": "setting", "focus": "middle", "moment": "normal",
                            "visible": "Trong ảnh chỉ có Chojo nhìn bảng truy nã.",
                        }]}, "fake"
                    if not rewrote:
                        return {"edits": [{"id": "1.1", "role": "action", "visible": "Không khớp", "shots": []}]}, "fake"
                    # After visual-grounded rewrite, strict _choose_batch matches row 2 (1.0-6.0s) cleanly on attempt 1!
                    return {"edits": [{
                        "id": "1.1", "role": "reaction", "visible": "Chojo đứng khoanh tay nhìn bảng truy nã.",
                        "key_row": 2, "moment": "comedy", "shots": [{"row": 2, "focus": "middle"}], "support": [],
                    }]}, "fake"

            with patch.object(se, "evidence_sheet", return_value=work / "ev.jpg"), \
                 patch.object(se, "camera_cuts", return_value=[1.0, 6.0]):
                matched = se.match_storyboard(
                    MismatchThenMatchRouter(), sb, src, work, [], timed, resynth_beat=fake_resynth,
                )
            self.assertEqual(stage["verify_seen"], 1)
            self.assertEqual(len(rewrote), 1)
            self.assertEqual(rewrote[0][0], 1)
            self.assertTrue(matched["beats"][0].get("beat_rewritten_for_footage"))
            self.assertIn("khoanh tay", matched["beats"][0]["text"])

    def test_role_synonyms_and_verify_single_object_strict(self):
        import scene_editor as se
        from unittest.mock import Mock, patch

        entries = [(19, {}, ["Câu một.", "Câu hai."], [(1.0, 3.5), (3.5, 6.0)])]
        indexed = se._index_rows({
            "edits": [
                {"id": "19.1", "role": "reveal", "visible": "Chojo giơ huy hiệu cảnh sát.", "shots": [{"row": 1, "focus": "middle"}]},
                {"id": "19.2", "role": "emotion", "visible": "Nữ cảnh sát trợn mắt ngạc nhiên.", "shots": [{"row": 2, "focus": "late"}]},
            ]
        }, entries)
        self.assertEqual(indexed["19.1"]["role"], "action")
        self.assertEqual(indexed["19.2"]["role"], "reaction")
        # Invalid/non-string roles must still be strictly rejected
        self.assertEqual(se._index_rows({"edits": [
            {"id": "19.1", "role": "bogus", "visible": "Chi tiết.", "shots": [{"row": 1, "focus": "middle"}]},
            {"id": "19.2", "role": [], "visible": "Chi tiết.", "shots": [{"row": 2, "focus": "middle"}]},
        ]}, entries), {})

        # Single-object verify payload (observed in #51259066998 matches=None) with synonym role must verify cleanly
        row = {"phrase_id": "19.2", "text": "Cô trợn mắt kinh ngạc.", "match_method": "context",
               "clips": [{"start": 3.5, "end": 6.0, "focus": 4.7}]}
        model = Mock()
        model.generate_json.return_value = ({
            "id": "B19.2", "matches": True, "rows": [1], "key_row": 1,
            "role": "emotion", "focus": "late", "moment": "emotion",
            "visible": "Nữ cảnh sát trợn tròn mắt há miệng trước bàn làm việc.",
        }, "fake")
        with patch.object(se, "evidence_sheet", return_value="ev.jpg"):
            out = se._verify_rescue_shots([row], model, "video", None, None, [])
        self.assertEqual(out[0]["match_method"], "verified_insert")
        self.assertEqual(out[0]["edit_role"], "reaction")
class RomanceTimingTests(unittest.TestCase):
    def cast(self, ages=("25","24"), more=None):
        return [dict(id=i, name=dict(first=name, full=name+" Phan"), age=age)
                for i, (name,age) in enumerate(zip(["Mai","An"], ages), 1)] + (more or [])

    def beat(self, cast, pair=None, **more):
        import recap_agent as r
        from unittest.mock import patch
        b = dict(romance_pair=pair or ["An","Mai"], adult_pair=["fake"], **more)
        with patch.object(r, "_romance_cast", return_value=cast):
            r._mark_romance_pairs({"beats":[b]}, {"anilist_id":3})
        return b

    def choice(self, **kw):
        return dict(dict(id="1.1", shots=[dict(row=i,focus="middle") for i in (1,2,3)],
                         role="dialogue", visible="Hai người nhìn nhau rồi mỉm cười.",
                         moment="adult_romance", key_row=2, reaction_row=3,
                         safe_mutual=True, confirmed_pair=["An","Mai"]), **kw)

    def test_no_bold_priority_without_two_unambiguous_adult_records(self):
        self.assertEqual(self.beat(self.cast())["adult_pair"], ["An","Mai"])
        for age in ("17", "", None, "16-22", "unknown", "16, 23"):
            self.assertNotIn("adult_pair", self.beat(self.cast([age, "20"])))
        self.assertNotIn("adult_pair", self.beat(self.cast(), flashback=True))
        self.assertNotIn("adult_pair", self.beat(self.cast(), ["An", "An Phan"]))
        self.assertNotIn("adult_pair", self.beat(self.cast(more=[dict(id=55,name={"first":"An"},age="24")])))
        self.assertNotIn("adult_pair", self.beat([]))

    def test_no_bold_priority_on_unknown_pair_or_unconfirmed_images(self):
        import scene_editor as e
        entry = (1,self.beat(self.cast()),["A"],[(1,2),(3,6),(8,10)])
        for change in [dict(safe_mutual="true"),dict(safe_mutual=False),dict(confirmed_pair=["An","Kim"]),
                       dict(key_row=9)]:
            self.assertFalse(e._index_rows([self.choice(**change)], [entry]))
        self.assertFalse(e._index_rows([self.choice()], [(1,{},*entry[2:])]))
        neutral = self.choice(moment="romance", confirmed_pair=None, safe_mutual=False)
        self.assertTrue(e._index_rows([neutral], [(1,{},*entry[2:])]))

    def test_key_and_reaction_survive_when_the_cut_is_crowded(self):
        import scene_editor as e
        entry = (1,self.beat(self.cast()),["Mai mỉm cười."],[(1,5),(6,12),(13,15)])
        result = e.decode_edit([self.choice()], [entry], {"1.1":dict(audio_dur=2.92)})[0]
        result.update(audio_dur=2.92, audio_start=0., audio_end=2.92)
        self.assertTrue(e.add_reaction_time([result]))
        self.assertEqual(result["hold_extra"], .6)
        sb = dict(source_video="test", beats=[result], audio_duration=3.6)
        e.pace_sequence(sb)
        cuts = _build_shot_plan(sb)
        self.assertEqual(len(cuts),2)
        self.assertEqual(sum(c["frames"] for c in cuts),108)
        self.assertGreaterEqual(cuts[0]["frames"], 69)
        self.assertGreaterEqual(cuts[1]["frames"], 32)
        self.assertTrue(6 <= cuts[0]["start"] < cuts[0]["src_end"] <= 12)
        self.assertTrue(13 <= cuts[1]["start"] < cuts[1]["src_end"] <= 15)
        from video_profile import VIDEO_PLAYBACK_SPEED
        self.assertTrue(all(c["speed"] <= VIDEO_PLAYBACK_SPEED + 1e-3 for c in cuts))

    def test_no_extra_hold_without_spare_footage_or_if_episode_is_full(self):
        import scene_editor as e
        row = dict(moment="romance", audio_dur=2.92, text="Mai mỉm cười.", clips=[dict(start=2,end=5)])
        self.assertFalse(e.add_reaction_time([row]))
        row["clips"][0]["end"] = 7
        self.assertFalse(e.add_reaction_time([row]*121))
        self.assertFalse(e.add_reaction_time([{**row, "text":"Mai nhìn anh,"}]))


if __name__ == "__main__":
    unittest.main()

