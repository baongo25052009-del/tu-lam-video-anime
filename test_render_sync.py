"""Offline tests of the production MP4 muxer. No API keys, publishing or episode downloads."""
import json
import random
import subprocess
import tempfile
import unittest
from pathlib import Path

from vendor.recap_builder import _mux_timed_shots


def encode(*args):
    subprocess.run(["ffmpeg","-nostdin","-v","error","-y",*map(str,args)], check=True, timeout=150)


def probe(path, *args):
    return json.loads(subprocess.check_output(["ffprobe","-v","error",*args,"-of","json",str(path)],
                                             timeout=100))


class RenderSync(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def verify(self, target, total):
        streams = probe(target, "-show_streams")["streams"]
        v = next(s for s in streams if s["codec_type"] == "video")
        a = next(s for s in streams if s["codec_type"] == "audio")
        self.assertEqual((v["width"], v["height"]), (1920, 1080))
        self.assertEqual(v["pix_fmt"], "yuv420p")
        self.assertEqual(sum(1 for s in streams if s["codec_type"] == "subtitle"), 0)
        self.assertEqual(int(v["nb_frames"]), total)
        self.assertEqual(v["avg_frame_rate"], "30/1")
        # Check every presentation time, including both sides of each cut.
        pts = sorted(int(p["pts"]) for p in probe(target, "-select_streams","v:0",
                     "-show_entries","packet=pts")["packets"])
        self.assertEqual(v["time_base"],"1/30000")
        self.assertEqual(pts, list(range(0, total*1000, 1000)))
        drift = abs(float(v["duration"])-float(a["duration"]))
        self.assertLessEqual(drift, 1/30)
        # Full-file decode verification
        dec = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", str(target), "-f", "null", "-"], capture_output=True, text=True, timeout=120)
        self.assertEqual(dec.returncode, 0, dec.stderr)
        self.assertEqual((dec.stderr or "").strip(), "")
        print(f"PASS 1920x1080 @30 | {total}/{total} frames | A/V delta {drift*1000:.2f} ms | full decode OK", flush=True)

    def test_long_timeline(self):
        rng = random.Random(11)
        for lengths in ([rng.choice([30,31,32,65,67,68,74]) for _ in range(236)],
                        [rng.choice([7,8,9,10,11,12,13]) for _ in range(151)]):
            # Deliberately keep millisecond MP4 headers to reproduce accumulated rounding.
            for n in sorted(set(lengths)):
                path=self.root/f"part {n}.mp4"
                encode("-f","lavfi","-i",f"smptebars=size=1920x1080:rate=30","-frames:v",n,
                       "-c:v","libx264","-preset","veryfast","-tune","animation","-pix_fmt","yuv420p","-threads",2,
                       "-bf",2,"-video_track_timescale",30000,"-movie_timescale",1000,path)
            total = sum(lengths)
            audio = self.root/"voice.m4a"
            encode("-f","lavfi","-i","sine=f=330:r=48000","-t",f"{total/30:.8f}","-c:a","aac",audio)
            out = self.root/"long.mp4"
            _mux_timed_shots([self.root/f"part {n}.mp4" for n in lengths],
                             [dict(frames=n) for n in lengths],audio,out,self.root/"shots.txt")
            print(f"{len(lengths)} shots, {total/30:.3f} s",flush=True)
            self.verify(out,total)

    def test_full_render(self):
        from recap_agent import render_episode
        src = self.root/"source.mp4"
        encode("-f","lavfi","-i","testsrc2=size=384x216:rate=24","-t",10,"-c:v","libx264",
               "-threads",2,src)
        lengths = [26,37,31,29,32]
        total = sum(lengths)
        # Narration finishes just before the final frame boundary.
        duration = total/30 - .012
        encode("-f","lavfi","-i","sine=f=400:r=48000","-t",f"{duration:.8f}","-c:a","pcm_s16le",
               self.root/"voice_master.wav")
        beats = []
        cursor = 0
        for i,n in enumerate(lengths):
            start = .19+1.75*i
            beats.append(dict(text="Fixture",phrase_id=f"1.{i+1}",edit_role="detail",
                              audio_start=cursor/30,audio_end=(cursor+n)/30-.08,
                              clips=[dict(start=start,end=start+1.45,focus=start+.74)]))
            cursor += n
        sb=dict(source_video=str(src),source_duration=10,scene_edit_version=7,
                beats=beats,audio_duration=duration)
        (self.root/"storyboard_timed.json").write_text(json.dumps(sb))
        out=self.root/"preview.mp4"
        render_episode(1,self.root,out,watermark="")
        self.verify(out,total)
        self.assertEqual(json.loads((self.root/"frame_alignment.json").read_text())["checked"],5)


if __name__=="__main__":
    unittest.main()
