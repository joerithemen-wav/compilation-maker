"""Optional local Stashtag inference. Only the explicit installer uses the network."""

import hashlib
import logging
import os
import tempfile
from pathlib import Path
import numpy as np
from analysis_tools import stream, cached, cachefile, MODELS
from engine import probe, Cancelled

URL = "https://huggingface.co/spaces/cc1234/stashtag_onnx/resolve/405e5142560cf62b40fff29bea25f7dd1a823e9f/stashtag_model.onnx"
SHA = "816b51e331bb734aedc117b2e6e485843a6656e64469d7432552c5ba53fa1c08"
SIZE = 351548136
MODEL = MODELS / "stashtag_model.onnx"
_session = None


def verify(path):
    if path.stat().st_size == SIZE:
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() == SHA:
                return
    raise ValueError(
        "Stashtag model checksum mismatch. Remove the invalid file and try again."
    )


def install(stop, progress):
    import urllib.request

    MODEL.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=MODEL.parent) as temp:
        tmp = Path(temp) / MODEL.name
        with urllib.request.urlopen(URL, timeout=45) as src, tmp.open("wb") as dst:
            if not src.geturl().startswith("https://"):
                raise ValueError("Unexpected download redirect")
            while True:
                if stop.is_set():
                    raise Cancelled()
                chunk = src.read(1024 * 512)
                if not chunk:
                    break
                dst.write(chunk)
                if dst.tell() > SIZE:
                    raise ValueError("Unexpected model size")
                progress(min(dst.tell() // 1048576, 335), 336, "MB")
        verify(tmp)
        if stop.is_set():
            raise Cancelled()
        tmp.replace(MODEL)
    return True


def model():
    global _session
    if _session is None:
        import onnxruntime as rt

        verify(MODEL)
        opt = rt.SessionOptions()
        opt.intra_op_num_threads = min(6, os.cpu_count() or 2)
        _session = rt.InferenceSession(
            str(MODEL), opt, providers=["CPUExecutionProvider"]
        )
    return _session


def predict(raw):
    x = np.frombuffer(raw, np.uint8).reshape(224, 224, 3).astype(np.float32) / 255
    x -= [0.485, 0.456, 0.406]
    x /= [0.229, 0.224, 0.225]
    logits = model().run(["output"], {"input": x.transpose(2, 0, 1)[None]})[0]
    # model_vocab.json from the pinned revision, zero-based class 7.
    return float(1 / (1 + np.exp(-np.clip(logits[0, 7], -60, 60))))


def intervals(scores, offset, step, duration, threshold, minimum, gap, before, after):
    groups = []
    for i, score in enumerate(scores):
        if score < threshold:
            continue
        if not groups or (i - groups[-1][-1] - 1) * step > gap:
            groups.append([])
        groups[-1].append(i)
    for group in groups:
        start = offset + group[0] * step
        end = min(duration, offset + (group[-1] + 1) * step)
        if start >= duration or min(end - start, len(group) * step) < minimum:
            continue
        peak = max(group, key=lambda k: scores[k])
        yield (
            float(scores[peak]),
            min(duration - 1, offset + peak * step),
            max(0, start - before),
            min(duration, end + after),
        )


def scan(paths, settings, stop, progress):
    if stop.is_set():
        raise Cancelled()
    model()
    results = []
    failed = []
    fps = settings["fps"]
    step = 1000 // fps
    for i, path in enumerate(paths):
        if stop.is_set():
            raise Cancelled()

        def progress_at(pct):
            progress(i * 100 + min(99, pct), len(paths) * 100, Path(path).name)

        progress_at(0)
        try:
            duration = round(probe(path)[2] * 1000)
            if duration <= 0:
                raise ValueError("Unknown duration")
            start = max(0, duration - settings["tail"]) if settings["tail"] else 0
            key = f"marks-{SHA[:12]}-{fps}-{start}"

            def compute():
                scores = []
                size = 224 * 224 * 3
                options = [
                    "-an",
                    "-vf",
                    f"fps={fps}:round=up,scale=224:224:flags=bilinear,format=rgb24",
                    "-f",
                    "rawvideo",
                ]
                for frame in stream(path, options, size, stop, start):
                    if len(frame) == size:
                        scores.append(predict(frame))
                        progress_at(len(scores) * step * 100 // (duration - start))
                if not scores:
                    raise ValueError("No readable frames")
                return dict(scores=np.array(scores, np.float32))

            scores = cached(cachefile(path, key), compute)["scores"]
            for score, t, a, b in intervals(
                scores,
                start,
                step,
                duration,
                settings["threshold"],
                settings["minimum"],
                settings["gap"],
                settings["before"],
                settings["after"],
            ):
                results.append((score, path, t, a, b))
        except (ValueError, OSError) as exc:
            failed.append(path)
            logging.warning("Skipped %s: %s", path, exc)
    return sorted(results, key=lambda x: -x[0]), failed
