import os, tempfile, time, subprocess, threading, unittest
from pathlib import Path

os.environ["QT_QPA_PLATFORM"] = "offscreen"
import app
from engine import Export, Cancelled, probe, tool
from PySide6.QtTest import QTest

qt = app.QApplication([])


def wait(predicate):
    for _ in range(250):
        qt.processEvents()
        if predicate():
            return True
        time.sleep(0.02)
    return False


class Tests(unittest.TestCase):
    def setUp(self):
        import faulthandler
        from unittest.mock import patch

        faulthandler.dump_traceback_later(120, exit=True)
        self.addCleanup(faulthandler.cancel_dump_traceback_later)
        warnings = patch.object(
            app.QMessageBox,
            "warning",
            side_effect=lambda _, title, msg: self.fail(str(msg)),
        )
        warnings.start()
        self.addCleanup(warnings.stop)
        self.addCleanup(self.release_players)

    def release_players(self):
        # Windows keeps media locked while a decoder or thumbnail worker owns it.
        for w in qt.topLevelWidgets():
            if isinstance(w, app.Window):
                w.close()
                w.player.setSource(app.QUrl())
                for pool in (w.pool, w.scanner, w.wave_pool):
                    pool.shutdown(wait=True, cancel_futures=True)
        qt.processEvents()

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.dir = d = Path(cls.tmp.name)
        app.AUTO = d / "auto.json"
        app.CACHE = d
        app.CONFIG = d / "prefs.json"
        cls.a = str(d / "one é.mp4")
        cls.b = str(d / "two.mkv")
        for path, size, fps, audio in [
            (cls.a, "320x180", 25, True),
            (cls.b, "180x240", 30, False),
        ]:
            subprocess.check_call(
                [
                    tool("ffmpeg"),
                    "-loglevel",
                    "error",
                    "-f",
                    "lavfi",
                    "-i",
                    f"testsrc2=size={size}:rate={fps}:duration=3",
                    *(["-f", "lavfi", "-i", "sine=duration=3"] if audio else []),
                    "-c:v",
                    "libx264",
                    path,
                ]
            )
        cls.clips = [[cls.a, 400, 2000], [cls.b, 100, 2100]]
        cls.opts = dict(
            height=180,
            fps=30,
            codec="h264",
            preset="Balanced",
            gpu=True,
            fade=True,
            normalize=True,
            cross=False,
        )

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_enhancement(self):
        from effects import ai_mode
        from unittest.mock import patch

        out = self.dir / "fast-enhanced.mp4"
        opts = dict(
            self.opts,
            gpu=False,
            normalize=False,
            fade=False,
            height=360,
            upscale="fast",
        )
        with patch("effects.process_frames", side_effect=AssertionError):
            Export(self.clips, out, opts, lambda *_: None).export()
        video, audio, duration = probe(out)
        self.assertEqual(video["height"], 360)
        self.assertTrue(audio)
        self.assertAlmostEqual(duration, 3.6, delta=0.1)
        opts.update(upscale="balanced", height=2160)
        self.assertIsNone(ai_mode(opts, dict(width=1920, height=1080)))
        self.assertEqual(ai_mode(opts, dict(width=1280, height=720)), "balanced")
        opts.update(upscale="ultra")
        self.assertEqual(ai_mode(opts, dict(width=1920, height=1080)), "ultra")

    def test_fusion_runtime(self):
        from unittest.mock import patch
        import effects

        if not (os.environ.get("GITHUB_ACTIONS") or os.environ.get("CM_TEST_FUSION")):
            self.skipTest("Set CM_TEST_FUSION=1 to download and check FaceFusion")
        job = Export([], self.dir / "test.mp4", {}, lambda *_: None)
        args, home, env = effects.fusion_setup(job)
        self.assertEqual(home.name, "facefusion-3.7.1")
        self.assertTrue((home / "facefusion" / "translator.py").is_file())
        result = subprocess.run(
            args + ["--help"], cwd=home, env=env, capture_output=True, timeout=90
        )
        self.assertIn(b"--face-swapper-model", result.stdout, result.stderr[-1400:])
        # Exercise the 3.7.1 session API on the embedded runtime with a tiny local model.
        script = """
import sys, tempfile
from pathlib import Path
sys.path[:0]=[sys.argv.pop(1) for _ in range(3)]
from facefusion import core, inference_manager, metadata
from facefusion.workflows import image_to_video
import fusion_runtime, numpy as np, onnx
from onnx import helper as h
assert metadata.get('version')=='3.7.1' and core.common_pre_check()
fusion_runtime.watch()
assert image_to_video.tqdm.phase=='Face swap'
v=lambda name:h.make_tensor_value_info(name,onnx.TensorProto.FLOAT,[1])
g=h.make_graph([h.make_node('Identity',['x'],['y'])],'check',[v('x')],[v('y')])
with tempfile.TemporaryDirectory() as tmp:
    path=str(Path(tmp)/'smoke.onnx')
    onnx.save(h.make_model(g,ir_version=8,opset_imports=[h.make_opsetid('',13)]),path)
    session=inference_manager.create_inference_session(path,['CPUExecutionProvider'])
    assert session.run(None,{'x':np.array([3],dtype=np.float32)})[0][0]==3
    import subprocess
    from engine import tool,probe
    from facefusion import ffmpeg,process_manager,state_manager,temp_helper
    src=str(Path(tmp)/'test input.mp4')
    dst=str(Path(tmp)/'test output.mp4')
    command=[tool('ffmpeg'),'-v','error','-f','lavfi','-i','testsrc2=s=1920x1080:r=30:d=0.2','-f','lavfi','-i','sine=d=0.2','-c:v','libx264','-preset','ultrafast',src]
    subprocess.run(command,check=True)
    old=subprocess.run([tool('ffmpeg'),'-v','error','-i',src,'-vsync','0','-f','null','-'],capture_output=True)
    print("Legacy vsync test",old.returncode,old.stderr[:180],flush=True)
    for k,value in dict(temp_path=tmp,temp_frame_format="png",log_level="info",output_video_encoder="libx264",output_video_preset="ultrafast",output_video_quality=70,output_audio_encoder="aac",output_audio_quality=80,output_audio_volume=100).items():
        state_manager.init_item(k,value)
    process_manager.start()
    temp_helper.create_temp_directory(src)
    fps=30.00028063873376
    assert ffmpeg.extract_frames(src,(1920,1080),fps,0,6)
    assert len(temp_helper.resolve_temp_frame_set(src))==6
    assert ffmpeg.merge_video(src,fps,(1920,1080),fps,0,6)
    assert ffmpeg.restore_audio(src,dst,0,6)
    from facefusion import video_manager
    video_manager.clear_video_pool()
    v,a,duration=probe(dst)
    assert v['width']==1920 and a and abs(duration-.2)<.06
    process_manager.end()
"""
        cmd = args.copy()
        cmd[cmd.index("-c") + 1] = script
        check = subprocess.run(cmd, cwd=home, env=env, capture_output=True, timeout=90)
        print(check.stdout[-1400:], check.stderr[-1200:], flush=True)
        self.assertEqual(check.returncode, 0, check.stderr[-1400:])
        with patch("effects.subprocess.Popen", side_effect=AssertionError):
            self.assertEqual(effects.fusion_setup(job)[0], args)

    def test_download_progress(self):
        import fusion_runtime as runtime
        from unittest.mock import patch

        n, text = runtime.transfer_label("test", 1000000, 4000000, 5, 65)
        self.assertEqual(n, 25)
        for part in ["01:10 total", "00:05 file", "0.2 MB/s", "ETA 00:15"]:
            self.assertIn(part, text)
        self.assertIn("unknown size", runtime.transfer_label("test", 1, 0, 1, 1)[1])
        with (
            patch.object(runtime, "device", return_value="GPU"),
            patch.object(runtime, "install", side_effect=OSError("test")),
        ):
            self.assertIsNone(runtime.prepare(None)[0])

    def test_fusion_fallback(self):
        import effects
        from unittest.mock import patch

        job = Export(
            [], self.dir / "kept2.mp4", dict(swap="photo.jpg"), lambda *_: None
        )
        with (
            patch("effects.fusion_setup", return_value=([], self.dir, {})),
            patch("effects.runtime.prepare", return_value=(self.dir, "RTX")),
            patch(
                "effects.swap_attempt",
                side_effect=[effects.GPUFailure("CUDA failed"), "cpu result"],
            ) as attempt,
        ):
            self.assertEqual(effects.swap_copy(job), "cpu result")
            self.assertIsNone(attempt.call_args.args[4])
        with (
            patch("effects.fusion_setup", return_value=([], self.dir, {})),
            patch("effects.runtime.prepare", return_value=(self.dir, "RTX")),
            patch(
                "effects.swap_attempt", side_effect=ValueError("Content filter")
            ) as attempt,
        ):
            with self.assertRaises(ValueError):
                effects.swap_copy(job)
            self.assertEqual(attempt.call_count, 1)

    def test_fusion_filter_message(self):
        import effects, sys

        events = []
        job = Export(
            [],
            self.dir / "saved.mp4",
            dict(swap="photo.jpg"),
            lambda n, msg: events.append(msg),
        )
        code = "print('CMSTATUS 50 Content analysis');print('CM_CONTENT_STOP');exit(1)"
        with self.assertRaisesRegex(ValueError, "content filter"):
            effects.swap_attempt(
                job,
                [sys.executable, "-c", code],
                self.dir,
                os.environ.copy(),
                None,
                "CPU",
                self.a,
                job.target,
                self.dir / "not-created.mp4",
            )
        self.assertIn("Content analysis", events[-1])

    def test_swap_copy(self):
        import effects, shutil
        from unittest.mock import patch

        target = self.dir / "kept.mp4"
        shutil.copyfile(self.a, target)
        original = target.read_bytes()
        job = Export(
            [],
            target,
            dict(swap="photo.jpg"),
            lambda *_: None,
        )
        real = subprocess.Popen

        def fake(args, **kw):
            if args[0] != "python.exe":
                return real(args, **kw)
            self.assertEqual(args[2], "headless-run")
            shutil.copyfile(args[args.index("-t") + 1], args[args.index("-o") + 1])
            return real([tool("ffmpeg"), "-version"], stdout=subprocess.DEVNULL)

        with (
            patch(
                "effects.fusion_setup",
                return_value=(
                    ["python.exe", "facefusion.py", "headless-run"],
                    self.dir,
                    os.environ,
                ),
            ),
            patch("effects.runtime.device", return_value=None),
            patch("effects.subprocess.Popen", side_effect=fake),
        ):
            copy = effects.swap_copy(job)
            self.assertEqual(copy.read_bytes(), original)
            with self.assertRaises(ValueError):
                effects.swap_copy(job)
            copy.unlink()
        with (
            patch("effects.fusion_setup", side_effect=OSError),
            self.assertRaises(OSError),
        ):
            effects.swap_copy(job)
        self.assertEqual(target.read_bytes(), original)

    def test_restore(self):
        import numpy as np

        src = str(self.dir / "blocks.mkv")
        x = np.arange(320)
        base = 70 + 120 * (x >= 160) + 6 * ((x // 8) % 2)
        pixels = base + np.random.default_rng(42).normal(0, 3, (30, 180, 320))
        ff = [tool("ffmpeg"), "-loglevel", "error"]
        subprocess.run(
            ff
            + [
                "-f",
                "rawvideo",
                "-pix_fmt",
                "gray",
                "-s",
                "320x180",
                "-r",
                "30",
                "-i",
                "-",
                "-c:v",
                "ffv1",
                src,
            ],
            input=pixels.astype("uint8").tobytes(),
            check=True,
        )

        def measure(enabled):
            out = self.dir / f"clean{enabled}.mp4"
            opts = dict(
                self.opts, gpu=False, normalize=False, fade=False, restore=enabled
            )
            Export([[src, 0, 1000]], out, opts, lambda *_: None).export()
            raw = subprocess.check_output(
                ff + ["-i", str(out), "-pix_fmt", "gray", "-f", "rawvideo", "-"]
            )
            y = np.frombuffer(raw, np.uint8).reshape(30, 180, 320).astype(float)
            diff = np.diff(y, axis=2)
            return (
                y[:, :, :152].std(),
                abs(diff[:, :, 7:151:8]).mean(),
                diff[:, :, 159].mean(),
            )

        before, after = measure(False), measure(True)
        self.assertLess(after[0], before[0])
        self.assertLess(after[1], before[1])
        self.assertGreater(after[2], before[2] * 0.9)

    def test_smart(self):
        clips = [[k, i, i + 1] for i, k in enumerate("AAABBCC")]
        result = app.smart_order(clips)
        self.assertEqual(sorted(clips), sorted(result))
        self.assertTrue(all(a[0] != b[0] for a, b in zip(result, result[1:])))
        self.assertEqual(app.next_peak(bytes([0, 2, 70, 2, 0]), 5000, 0), 2000)
        self.assertGreater(app.find_motion(self.a, 0, lambda: True), 0)

    def test_bulk_save(self):
        from unittest.mock import patch

        app.AUTO.unlink(missing_ok=True)
        w = app.Window()
        w.show()
        w.imported(w.epoch, [self.a])
        self.assertTrue(wait(lambda: w.duration > 0))
        w.player.pause()
        w.auto_ab.setChecked(True)
        w.center.setChecked(True)
        w.seconds.setValue(1)
        w.player.play()
        self.assertTrue(wait(lambda: w.video.videoSink().videoFrame().isValid()))
        w.player.pause()
        w.player.setPosition(1500)
        self.assertTrue(
            wait(lambda: w.video.videoSink().videoFrame().startTime() >= 1440000)
        )
        w.quick.click()
        w.add(False)
        w.mark("a", 500)
        w.mark("b", 900)
        w.add(False)
        path = self.dir / "save.cmaker"
        with patch.object(
            app.QFileDialog, "getSaveFileName", return_value=(str(path), "")
        ) as picker:
            QTest.keyClick(w, app.Qt.Key_S, app.Qt.ControlModifier)
            self.assertTrue(path.exists())
            w.bulk(False, 1, 1000)
            self.assertEqual(w.clips, [[self.a, 500, 2500], [self.a, 500, 900]])
            QTest.keyClick(w, app.Qt.Key_S, app.Qt.ControlModifier)
            self.assertEqual(picker.call_count, 1)
        w.open_project(path)
        self.assertEqual(w.clips[0][1:], [500, 2500])
        w.bulk(False, 2, 1000)
        self.assertEqual(w.clips[0][1:], [1000, 2000])
        w.history(False)
        self.assertEqual(w.clips[0][1:], [500, 2500])
        w.bulk(True, 0, 5000)
        self.assertEqual(w.clips[1][1:], [500, 3000])
        w.close()
        w = app.Window()
        self.assertEqual(w.project_path, path)
        w.close()
        app.AUTO.unlink(missing_ok=True)
        app.CONFIG.unlink(missing_ok=True)

    def test_no_transition(self):
        clips = []
        for color in ("red", "blue"):
            p = str(self.dir / (color + ".mp4"))
            subprocess.check_call(
                [
                    tool("ffmpeg"),
                    "-v",
                    "error",
                    "-f",
                    "lavfi",
                    "-i",
                    f"color={color}:s=320x180:r=30:d=1",
                    "-c:v",
                    "libx264",
                    p,
                ]
            )
            clips.append([p, 0, 1000])
        target = self.dir / "none.mp4"
        Export(
            clips,
            target,
            dict(self.opts, gpu=False, normalize=False, cross=False, fade=False),
            lambda *_: None,
        ).export()
        raw = subprocess.check_output(
            [
                tool("ffmpeg"),
                "-v",
                "error",
                "-i",
                str(target),
                "-vf",
                "scale=1:1",
                "-pix_fmt",
                "rgb24",
                "-f",
                "rawvideo",
                "pipe:1",
            ]
        )
        self.assertEqual(len(raw), 180)
        for i in range(60):
            self.assertGreater(raw[3 * i + (0 if i < 30 else 2)], 200)

    def test_slow(self):
        app.AUTO.unlink(missing_ok=True)
        w = app.Window()
        w.show()
        w.imported(w.epoch, [self.a, self.b])
        self.assertTrue(wait(lambda: w.duration > 0))
        w.clips = self.clips.copy()
        w.redraw()
        w.change_rate(0, 0.5)
        self.assertEqual(app.playback_ms(w.clips[0]), 3200)
        self.assertEqual(app.playback_ms(w.clips[1]), 2000)
        w.history(False)
        self.assertEqual(app.clip_rate(w.clips[0]), 1)
        w.history(True)
        w.preview(True)
        self.assertTrue(wait(lambda: w.duration > 0))
        self.assertAlmostEqual(w.player.playbackRate(), 0.5)
        w.resume()
        w.change_rate(1, 0.25, True)
        path = self.dir / "slomo.cmaker"
        w.write_project(path)
        w.open_project(path)
        self.assertEqual([app.clip_rate(c) for c in w.clips], [0.25, 0.25])
        w.close()
        for rate in [0.75, 0.5, 0.25]:
            dest = self.dir / f"slow{rate}.mp4"
            clips = [
                app.Clip([self.a, 300, 1200], None, rate),
                app.Clip([self.b, 200, 1200]),
            ]
            cross = rate == 0.5
            Export(
                clips,
                dest,
                dict(self.opts, normalize=False, fade=False, cross=cross, gpu=False),
                lambda *_: None,
            ).export()
            v, a, d = probe(str(dest))
            self.assertAlmostEqual(
                d, 0.9 / rate + 1 - (7 / 30 if cross else 0), delta=0.06
            )
            self.assertLess(abs(float(a["duration"]) - float(v["duration"])), 0.05)
            import array

            raw = subprocess.check_output(
                [
                    tool("ffmpeg"),
                    "-v",
                    "error",
                    "-i",
                    str(dest),
                    "-t",
                    "1",
                    "-ac",
                    "1",
                    "-ar",
                    "8000",
                    "-f",
                    "s16le",
                    "pipe:1",
                ]
            )
            pcm = array.array("h", raw)
            self.assertAlmostEqual(
                sum(x <= 0 < y for x, y in zip(pcm, pcm[1:])), 440, delta=8
            )

    def test_analysis(self):
        import analysis_tools as ai

        stop = threading.Event()
        src = str(self.dir / "cuts.mkv")
        subprocess.check_call(
            [
                tool("ffmpeg"),
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "color=black:s=128x72:r=24:d=2",
                "-f",
                "lavfi",
                "-i",
                "color=white:s=128x72:r=24:d=2",
                "-filter_complex",
                "[0:v][1:v]concat=n=2:v=1:a=0",
                "-c:v",
                "libx264",
                src,
            ]
        )
        data = ai.analyze(src, stop)
        self.assertIn(8, data["cuts"])
        self.assertGreater(data["motion"][8], 0.9)
        self.assertFalse(data["audio"].any())
        self.assertGreater(ai.analyze(self.a, stop)["audio"].max(), 0)
        app.AUTO.unlink(missing_ok=True)
        w = app.Window()
        w.show()
        w.imported(w.epoch, [src, self.b])
        self.assertTrue(wait(lambda: w.duration > 0))
        w.player.pause()
        w.activity.setChecked(True)
        self.assertTrue(wait(lambda: w.strip.stats is not None))
        w.next_scene()
        self.assertEqual(w.player.position(), 2000)
        w.zoom_combo.setCurrentIndex(2)
        QTest.mouseClick(w.strip, app.Qt.LeftButton, pos=w.strip.rect().center())
        self.assertLess(abs(w.player.position() - 2000), 10)
        w.player.setPosition(0)
        w.quiet.setChecked(True)
        w.player.play()
        self.assertTrue(wait(lambda: w.player.position() >= 1700))
        QTest.mouseClick(w.video, app.Qt.RightButton)
        self.assertEqual(w.index, 1)
        w.close()

    def test_multi(self):
        app.AUTO.unlink(missing_ok=True)
        w = app.Window()
        w.clips = [
            app.Clip([self.a, 0, 1800]),
            app.Clip([self.b, 200, 2000]),
            app.Clip([self.a, 500, 1300]),
        ]
        w.redraw()
        w.queue.item(1).setSelected(True)
        self.assertEqual(w.selected_rows(), [0, 1])
        w.duplicate()
        self.assertEqual(len(w.clips), 5)
        w.history(False)
        w.queue.item(1).setSelected(True)
        w.remove()
        self.assertEqual(len(w.clips), 1)
        w.history(False)
        w.queue.setCurrentRow(0)
        w.ramp()
        self.assertEqual(len(w.clips), 9)
        self.assertEqual(app.clip_rate(w.clips[3]), 0.25)
        self.assertEqual(w.clips[6][2], 1800)
        w.close()

    def test_sync(self):
        import analysis_tools as ai

        music = str(self.dir / "beat.wav")
        subprocess.check_call(
            [
                tool("ffmpeg"),
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "aevalsrc=if(lt(mod(t\\,0.5)\\,0.05)\\,0.7*sin(2*PI*440*t)\\,0):d=5:s=16000",
                music,
            ]
        )
        points = ai.beats(music, threading.Event())
        self.assertTrue(any(abs(t - 1500) < 50 for t in points))
        synced = app.sync_clips(self.clips, points, 30)
        self.assertAlmostEqual(app.playback_ms(synced[0]), 1500, delta=50)
        dest = self.dir / "music.mp4"
        Export(
            synced,
            dest,
            dict(
                self.opts,
                music=music,
                normalize=False,
                fade=False,
                crop=True,
                gpu=False,
            ),
            lambda *_: None,
        ).export()
        v, a, d = probe(str(dest))
        self.assertAlmostEqual(d, 3.5, delta=0.09)
        self.assertLess(abs(float(a["duration"]) - float(v["duration"])), 0.06)

    @unittest.skipUnless(
        (app.analysis_tools.MODELS / "tokenizer.json").exists(), "CLIP data missing"
    )
    def test_local_ai(self):
        import analysis_tools as ai

        opts = dict(
            target=4000,
            min=1000,
            max=2000,
            limit=2,
            dedup=True,
            slow=20,
            shuffle=True,
            motion=80,
            sound=65,
        )
        stop = threading.Event()
        ranked, failed = ai.rank([self.a, self.b], opts, stop, lambda *_: None)
        self.assertFalse(failed)
        picks = ai.generate(ranked, opts)
        self.assertGreater(len(picks), 0)
        self.assertLessEqual(sum((b - a) / r for p, a, b, t, r in picks), 4000)
        dup = ai.duplicates([self.clips[0], self.clips[0]], stop, lambda *_: None)
        self.assertEqual(dup[0][:2], (0, 1))
        colors = []
        for color in ("red", "blue"):
            src = str(self.dir / ("ai" + color + ".mp4"))
            colors.append(src)
            subprocess.check_call(
                [
                    tool("ffmpeg"),
                    "-v",
                    "error",
                    "-f",
                    "lavfi",
                    "-i",
                    f"color={color}:s=96x64:r=10:d=2",
                    "-c:v",
                    "libx264",
                    src,
                ]
            )
        ranked, _ = ai.rank(
            colors, dict(opts, query="a solid blue image"), stop, lambda *_: None
        )
        self.assertEqual(ranked[0][1], colors[1])

    def test_match_ranges(self):
        import moments

        hits = list(
            moments.intervals(
                [0, 0.6, 0.8, 0, 0.7, 0, 0, 0.95],
                1000,
                500,
                5000,
                0.4,
                500,
                500,
                800,
                400,
            )
        )
        self.assertEqual(hits, [(0.8, 2000, 700, 3900), (0.95, 4500, 3700, 5000)])
        self.assertFalse(
            list(moments.intervals([0.5, 0, 0.6], 0, 250, 750, 0.4, 500, 0, 0, 0))
        )
        self.assertFalse(
            list(moments.intervals([0.3, 0.1], 0, 250, 500, 0.4, 0, 0, 0, 0))
        )
        bad = self.dir / "invalid.onnx"
        bad.write_bytes(b"bad")
        with self.assertRaises(ValueError):
            moments.verify(bad)

    def test_match_queue(self):
        import moments
        from unittest.mock import patch

        opts = dict(
            fps=2, tail=1500, threshold=0.4, minimum=500, gap=0, before=500, after=500
        )
        stop = threading.Event()
        with (
            patch.object(moments, "model"),
            patch.object(moments, "predict", side_effect=[0.1, 0.9, 0.1]) as predict,
            patch.object(app.analysis_tools, "CACHE", self.dir),
        ):
            matches, failed = moments.scan([self.a], opts, stop, lambda *_: None)
            self.assertFalse(failed)
            self.assertEqual(matches[0][2:], (2000, 1500, 3000))
            opts["threshold"] = 0.95
            self.assertFalse(moments.scan([self.a], opts, stop, lambda *_: None)[0])
            self.assertEqual(predict.call_count, 3)
            stop.set()
            with self.assertRaises(Cancelled):
                moments.scan([self.a], opts, stop, lambda *_: None)
        app.AUTO.unlink(missing_ok=True)
        w = app.Window()
        w.fileset = [self.a]
        w.matches = matches
        for _ in range(2):
            app.QTimer.singleShot(30, lambda: qt.activeModalWidget().done(2))
            w.review_matches()
        self.assertEqual(w.clips, [[self.a, 1500, 3000]])
        w.history(False)
        self.assertFalse(w.clips)
        w.close()

    def test_quick(self):
        app.AUTO.unlink(missing_ok=True)
        w = app.Window()
        w.show()
        w.imported(w.epoch, [self.a, self.b])
        self.assertTrue(wait(lambda: w.duration > 0))
        w.player.pause()
        self.assertTrue(wait(lambda: w.strip.wave and max(w.strip.wave) > 0))
        self.assertEqual(w.player.activeAudioTrack(), 0)
        QTest.mouseClick(w.video, app.Qt.LeftButton)
        self.assertTrue(wait(w.player.isPlaying))
        self.assertTrue(
            wait(
                lambda: (
                    w.video.videoSink().videoFrame().isValid()
                    and w.player.position() > 0
                )
            )
        )
        QTest.mouseClick(w.video, app.Qt.LeftButton)
        self.assertFalse(w.player.isPlaying())

        # Position changes are synchronous, decoding is not. Verify each
        # actual video frame before requesting the next seek on Windows.
        def decoded(ms):
            frame = w.video.videoSink().videoFrame()
            return frame.isValid() and frame.startTime() <= ms * 1000 <= frame.endTime()

        QTest.qWait(100)
        w.player.setPosition(400)
        self.assertTrue(wait(lambda: decoded(400)))
        QTest.qWait(80)
        QTest.keyClick(w, app.Qt.Key_Right)
        self.assertEqual(w.player.position(), 440)
        self.assertTrue(wait(lambda: decoded(440)))
        QTest.qWait(80)
        QTest.keyClick(w, app.Qt.Key_Left)
        self.assertEqual(w.player.position(), 400)
        self.assertTrue(wait(lambda: decoded(400)))
        QTest.qWait(80)
        QTest.mouseClick(w.quick, app.Qt.LeftButton)
        w.player.setPosition(1200)
        QTest.mouseClick(w.quick, app.Qt.LeftButton)
        QTest.mouseClick(w.quick, app.Qt.LeftButton)
        self.assertTrue(wait(lambda: w.duration and w.index == 1))
        self.assertEqual(w.clips, [[self.a, 400, 1200]])
        self.assertEqual(w.strip.message, "No audio track")
        self.assertFalse(w.strip.wave)
        w.advance(-1)
        self.assertTrue(wait(lambda: w.duration > 0))
        QTest.mouseClick(w.skip_button, app.Qt.LeftButton)
        self.assertEqual(w.index, 1)
        self.assertEqual(len(w.clips), 1)
        self.assertTrue(wait(lambda: w.duration > 0))
        w.player.pause()
        w.auto_ab.setChecked(True)
        w.seconds.setValue(1)
        w.player.setPosition(300)
        w.quick.click()
        self.assertEqual((w.a, w.b, w.phase), (300, 1300, 2))
        from PySide6.QtGui import QWheelEvent
        from PySide6.QtCore import QPointF, QPoint, Qt

        w.player.setPosition(1000)
        qt.sendEvent(
            w.video,
            QWheelEvent(
                QPointF(),
                QPointF(),
                QPoint(),
                QPoint(0, 120),
                Qt.NoButton,
                Qt.NoModifier,
                Qt.ScrollUpdate,
                False,
            ),
        )
        self.assertEqual(w.player.position(), 1033)
        w.center.setChecked(True)
        w.player.setPosition(1200)
        w.quick.click()
        self.assertEqual((w.a, w.b), (700, 1700))
        w.center.setChecked(False)
        w.seconds.setValue(5)
        w.quick.click()
        self.assertEqual(w.b, w.duration)
        w.auto_ab.setChecked(False)
        w.duplicate()
        w.preview(True)
        self.assertTrue(wait(lambda: w.duration > 0))
        w.skip_clip()
        self.assertEqual(w.selected, 1)
        w.close()

    def test_review(self):
        app.AUTO.unlink(missing_ok=True)
        w = app.Window()
        w.show()
        for i in range(350):
            os.link(self.a, self.dir / f"{i}.mp4")
        w.import_paths([str(self.dir)])
        self.assertTrue(wait(lambda: w.duration > 0))
        self.assertGreaterEqual(len(w.fileset), 352)
        for i in range(24):
            w.advance(1)
        self.assertTrue(wait(lambda: w.duration > 0))
        w.player.pause()
        w.player.setPosition(400)
        QTest.keyClick(w, app.Qt.Key_A)
        w.player.setPosition(1600)
        QTest.keyClick(w, app.Qt.Key_B)
        self.assertEqual((w.a, w.b), (400, 1600))
        QTest.keyClick(w, app.Qt.Key_Return, app.Qt.ShiftModifier)
        w.mark("a", 1800)
        w.mark("b", 2400)
        w.add(True)
        self.assertEqual(len(w.clips), 2)
        self.assertEqual(w.index, 25)
        self.assertEqual(w.clips[0][0], w.clips[1][0])
        w.history(False)
        w.history(True)
        w.duplicate()
        w.remove()
        w.advance(-1)
        self.assertTrue(wait(lambda: w.duration > 0))
        w.player.pause()
        w.player.setPosition(1900)
        w.close()
        v = app.Window()
        self.assertTrue(wait(lambda: v.duration > 0))
        v.player.pause()
        self.assertEqual(v.index, 24)
        self.assertEqual((v.a, v.b), (1800, 2400))
        self.assertLess(abs(v.player.position() - 1900), 180)
        self.assertEqual(v.clips, w.clips)
        v.frame(1)
        v.edit()
        self.assertTrue(wait(lambda: v.duration > 0))
        v.mark("b", 1300)
        v.update_clip()
        self.assertEqual(v.clips[0][2], 1300)
        v.load(str(self.dir / "missing.mp4"), "review", [0, 0, None])
        self.assertIn("Missing", v.status.text())
        v.close()

    def test_mixed(self):
        for effect in ["", "fade", "fadeblack", "wipeleft", "slideleft"]:
            cross = bool(effect)
            target = self.dir / (effect + ".mkv" if cross else "cuts.mp4")
            job = Export(
                self.clips,
                target,
                dict(
                    self.opts,
                    transition=effect,
                    cross=cross,
                    codec="hevc" if cross else "h264",
                ),
                lambda *_: None,
            )
            job.export()
            v, a, d = probe(str(target))
            self.assertLess(abs(d - (3.367 if cross else 3.6)), 0.08)
            self.assertEqual(v["height"], 180)
            self.assertEqual(a["sample_rate"], "48000")
            self.assertEqual(v["codec_name"], job.o["codec"])
            if not cross:
                self.assertLess(abs(float(a["duration"]) - float(v["duration"])), 0.05)

    def test_cancel(self):
        target = self.dir / "cancel.mp4"
        j = Export(self.clips * 10, target, dict(self.opts, gpu=False), lambda *_: None)
        t = threading.Timer(0.25, j.cancel)
        t.start()
        with self.assertRaises(Cancelled):
            j.export()
        self.assertFalse(target.exists())
        t.join()

    def test_errors(self):
        bad = self.dir / "bad.mp4"
        bad.write_bytes(b"bad")
        for f in [str(bad), str(self.dir / "absent.mp4")]:
            with self.assertRaises(ValueError):
                probe(f)
        with self.assertRaises(ValueError):
            Export(self.clips, self.a, self.opts, lambda *_: None).export()

    def test_copy(self):
        target = self.dir / "fast.mp4"
        j = Export(
            [[self.a, 0, 3000]] * 2,
            target,
            dict(self.opts, preset="Fast", fps=25, fade=False, normalize=False),
            lambda *_: None,
        )
        j.export()
        self.assertTrue(j.copy_possible())
        self.assertAlmostEqual(probe(str(target))[2], 6, delta=0.05)

    def test_long(self):
        target = self.dir / "long.mp4"
        j = Export(
            self.clips * 30,
            target,
            dict(self.opts, normalize=False, gpu=False),
            lambda *_: None,
        )
        j.export()
        v, a, d = probe(str(target))
        self.assertAlmostEqual(d, 108, delta=0.06)
        self.assertLess(abs(float(a["duration"]) - float(v["duration"])), 0.05)


if __name__ == "__main__":
    unittest.main(verbosity=2)
