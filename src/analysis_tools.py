"""Offline video analysis. FFmpeg streams small samples, not source videos."""

from pathlib import Path
import numpy as np
import hashlib, os, random, subprocess, logging, threading
from engine import ROOT, FLAGS, tool, probe, Cancelled

MODELS = Path(os.environ.get("CM_MODELS", ROOT / "models"))
CACHE = ROOT / "data" / "index"
_lock = threading.Lock()
_sessions = {}


def stream(path, options, block, stop, seek=0):
    args = [
        tool("ffmpeg"),
        "-v",
        "error",
        "-nostdin",
        "-threads",
        "2",
        "-ss",
        str(seek / 1000),
        "-protocol_whitelist",
        "file",
        "-i",
        path,
        *options,
        "pipe:1",
    ]
    with subprocess.Popen(
        args, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, creationflags=FLAGS
    ) as p:
        try:
            while not stop.is_set():
                b = p.stdout.read(block)
                if not b:
                    break
                yield b
            if stop.is_set():
                raise Cancelled()
            if p.wait():
                raise ValueError("Cannot decode " + path)
        finally:
            if p.poll() is None:
                p.kill()


def cachefile(path, kind):
    st = Path(path).stat()
    CACHE.mkdir(parents=True, exist_ok=True)
    return CACHE / (
        hashlib.sha256(
            f"{path}:{st.st_size}:{st.st_mtime_ns}:{kind}".encode()
        ).hexdigest()
        + ".npz"
    )


def cached(file, compute):
    if file.exists():
        try:
            with np.load(file, allow_pickle=False) as z:
                return dict(z)
        except Exception:
            logging.warning("Rebuilding damaged index %s", file)
    result = compute()
    tmp = file.with_suffix(f".{threading.get_ident()}.tmp")
    with tmp.open("wb") as fd:
        np.savez_compressed(fd, **result)
    tmp.replace(file)
    return result


def analyze(path, stop):
    def compute():
        v, s, d = probe(path)
        frames = []
        prev = None
        for raw in stream(
            path,
            ["-an", "-vf", "fps=4:round=up,scale=64:36,format=gray", "-f", "rawvideo"],
            64 * 36,
            stop,
        ):
            if len(raw) != 2304:
                break
            im = np.frombuffer(raw, np.uint8).reshape(36, 64).astype(np.float32)
            delta = np.abs(im - prev) if prev is not None else np.zeros_like(im)
            prev = im
            weights = np.maximum(delta - 8, 0)
            mass = weights.sum()
            x = (
                float(weights.sum(axis=0) @ np.linspace(0, 1, 64) / mass)
                if mass
                else 0.5
            )
            y = (
                float(weights.sum(axis=1) @ np.linspace(0, 1, 36) / mass)
                if mass
                else 0.5
            )
            frames.append((delta.mean(), x, y, im.std()))
        if not frames:
            raise ValueError("No readable frames in " + path)
        motion, x, y, contrast = np.asarray(frames, dtype=np.float32).T
        audio = np.zeros(len(frames), np.float32)
        if s:
            for i, b in enumerate(
                stream(
                    path,
                    [
                        "-vn",
                        "-af",
                        "aresample=8000:async=1:first_pts=0",
                        "-ac",
                        "1",
                        "-ar",
                        "8000",
                        "-f",
                        "s16le",
                    ],
                    4000,
                    stop,
                )
            ):
                if i >= len(frames):
                    break
                audio[i] = np.sqrt(
                    np.mean(np.frombuffer(b, "<i2").astype(np.float32) ** 2)
                )
        cuts = np.where(motion > max(27, 3 * np.median(motion)))[0]
        cuts = cuts[np.diff(np.r_[-5, cuts]) > 1]
        audio = np.clip(audio / max(500, np.percentile(audio, 95)), 0, 1)
        motion = np.clip(motion / max(8, np.percentile(motion, 95)), 0, 1)
        return dict(
            motion=motion,
            audio=audio,
            cuts=cuts,
            x=x,
            y=y,
            duration=round(d * 1000),
            contrast=contrast,
        )

    return cached(cachefile(path, "motion3"), compute)


def session(name):
    with _lock:
        if name not in _sessions:
            import onnxruntime as rt

            opt = rt.SessionOptions()
            opt.intra_op_num_threads = 3
            _sessions[name] = rt.InferenceSession(
                str(MODELS / (name + "_model_quantized.onnx")),
                opt,
                providers=["CPUExecutionProvider"],
            )
        return _sessions[name]


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-8)


def words(q):
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(MODELS / "tokenizer.json"))
    tok.enable_truncation(max_length=77)
    ids = np.asarray([tok.encode(q).ids], dtype=np.int64)
    return unit(session("text").run(None, {"input_ids": ids})[0])[0]


def embed(raw):
    im = np.frombuffer(raw, np.uint8).reshape(224, 224, 3) / 255.0
    im = (im - [0.48145466, 0.4578275, 0.40821073]) / [
        0.26862954,
        0.26130258,
        0.27577711,
    ]
    return unit(
        session("vision").run(
            None, {"pixel_values": im.transpose(2, 0, 1)[None].astype("float32")}
        )[0]
    )[0]


def visuals(path, stop):
    def compute():
        vec = []
        size = 224 * 224 * 3
        for raw in stream(
            path,
            [
                "-an",
                "-vf",
                "fps=1/2:round=up,scale=224:224,format=rgb24",
                "-f",
                "rawvideo",
            ],
            size,
            stop,
        ):
            if len(raw) == size:
                vec.append(embed(raw))
        if not vec:
            raise ValueError("No visual samples for " + path)
        return dict(vec=np.asarray(vec))

    return cached(cachefile(path, "clip2"), compute)["vec"]


def beats(path, stop):
    # Positive spectral flux in 10 ms windows. Detect onsets rather than forcing a tempo.
    last = 0
    flux = []
    for b in stream(
        path, ["-vn", "-ac", "1", "-ar", "16000", "-f", "s16le"], 320, stop
    ):
        if len(b) < 320:
            break
        spec = np.abs(np.fft.rfft(np.frombuffer(b, "<i2") * np.hanning(160)))
        flux.append(np.maximum(0, spec - last).sum())
        last = spec
    arr = np.array(flux)
    if not len(arr):
        raise ValueError("No music detected")
    out = []
    for i, val in enumerate(arr):
        region = arr[max(0, i - 24) : i + 25]
        if (
            val > max(1000, np.median(region) * 2.1)
            and val == max(arr[max(0, i - 10) : i + 11])
            and (not out or i * 10 - out[-1] >= 180)
        ):
            out.append(i * 10)
    if len(out) < 2:
        raise ValueError("No clear beat detected. Choose music with a stronger rhythm.")
    return out


def rank(paths, opts, stop, progress):
    query = opts.get("query", "").strip()
    q = words(
        query or "a striking exciting action scene with movement and clear detail"
    )
    results = []
    failed = []
    for i, path in enumerate(paths):
        if stop.is_set():
            raise Cancelled()
        progress(i, len(paths), Path(path).name)
        try:
            data = analyze(path, stop)
            vec = visuals(path, stop)
        except (OSError, ValueError) as e:
            failed.append(str(e))
            logging.exception("Skipping %s", path)
            continue
        sim = vec @ q
        motion = data["motion"]
        audio = data["audio"]
        activity = (motion * opts["motion"] + audio * opts["sound"]) / max(
            1, opts["motion"] + opts["sound"]
        )
        for j, score in enumerate(sim):
            lo = j * 8
            region = activity[lo : lo + 8]
            if not len(region):
                continue
            k = lo + int(region.argmax())
            point = min(int(data["duration"]) - 1, k * 250 + 125)
            priority = (
                float(score)
                if query
                else float(score)
                + 0.32 * float(region.mean())
                + 0.20 * float(region.max())
            )
            results.append((priority, path, point, int(data["duration"]), vec[j]))
    if not results:
        raise ValueError("No usable sources. " + str(failed[:1]))
    return sorted(results, key=lambda r: -r[0]), failed


def generate(ranked, o, seed=0):
    rng = random.Random(seed)
    candidates = sorted(
        ranked, key=lambda r: -(r[0] + (rng.random() * 0.12 if seed else 0))
    )
    selected = []
    seen = []
    used = {}
    total = 0
    for score, path, t, d, vec in candidates:
        remain = o["target"] - total
        if remain < o["min"]:
            break
        if len(used.get(path, [])) >= o["limit"] or d < o["min"]:
            continue
        length = rng.randint(o["min"], min(o["max"], d, remain))
        rate = 0.5 if rng.random() * 100 < o["slow"] and length * 2 <= remain else 1.0
        a = max(0, min(t - length // 2, d - length))
        b = a + length
        if any(a < y and b > x for x, y in used.get(path, [])):
            continue
        if o["dedup"] and any(float(vec @ old) > 0.969 for old in seen):
            continue
        selected.append((path, a, b, t, rate))
        seen.append(vec)
        used.setdefault(path, []).append((a, b))
        total += round(length / rate)
    if o["shuffle"]:
        rng.shuffle(selected)
    else:
        selected.sort(key=lambda c: (c[0], c[1]))
    return selected


def duplicates(clips, stop, progress):
    vectors = []
    matches = []
    for i, (p, a, b) in enumerate(clips):
        progress(i, len(clips), Path(p).name)
        if stop.is_set():
            raise Cancelled()
        samples = []
        for frac in (0.25, 0.5, 0.75):
            raw = next(
                stream(
                    p,
                    [
                        "-frames:v",
                        "1",
                        "-vf",
                        "scale=224:224,format=rgb24",
                        "-f",
                        "rawvideo",
                    ],
                    224 * 224 * 3,
                    stop,
                    a + int((b - a) * frac),
                ),
                None,
            )
            if raw:
                samples.append(embed(raw))
        if not samples:
            raise ValueError("No image for clip " + str(i + 1))
        v = unit(np.mean(samples, axis=0))
        if vectors:
            scores = np.asarray(vectors) @ v
            if max(scores) > 0.965:
                matches.append((int(scores.argmax()), i, float(max(scores))))
        vectors.append(v)
    return matches
