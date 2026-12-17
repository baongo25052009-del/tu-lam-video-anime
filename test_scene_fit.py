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


if __name__ == "__main__":
    unittest.main()
