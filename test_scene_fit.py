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


if __name__ == "__main__":
    unittest.main()
