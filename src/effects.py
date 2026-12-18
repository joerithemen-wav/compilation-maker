"""Local Vulkan frame processing confined to the current export scratch folder."""

import os, subprocess, tempfile, shutil, logging
from pathlib import Path
from engine import FLAGS, ROOT, tool

AI = Path(os.environ.get("CM_AI", ROOT / "ai"))


def execute(job, args):
    job.check()
    logging.info("AI export %s", args)
    with (
        tempfile.TemporaryFile() as logs,
        subprocess.Popen(
            args, stdout=logs, stderr=logs, creationflags=FLAGS, cwd=AI
        ) as p,
    ):
        job.process = p
        try:
            if job.stop.is_set():
                p.kill()
            rc = p.wait()
        finally:
            job.process = None
        job.check()
        if rc:
            logs.seek(0)
            raise ValueError(
                f"{Path(args[0]).name} failed ({rc}). Check Vulkan drivers and free space. "
                + logs.read().decode(errors="replace")[-500:]
            )


def executable(name):
    exe = AI / (name + (".exe" if os.name == "nt" else ""))
    if not exe.exists():
        raise ValueError("Missing AI runtime: " + str(exe))
    return str(exe)


def ai_mode(options, video):
    mode = options.get("upscale")
    if mode == "balanced":
        if (
            min(video["height"], video["width"]) < 1080
            and video["height"] < options["height"]
            and video["width"] < round(options["height"] * 16 / 9)
        ):
            return "balanced"
    elif mode in ("ultra", True) and video["height"] < options["height"]:
        return "ultra"
    return None


def swap_copy(job):
    from engine import probe

    script, python, photo = map(Path, job.o["swap"])
    target = job.target.resolve()
    dest = target.with_name(target.stem + "-faceswap.mp4")
    if dest.exists():
        raise ValueError(f"Already exists: {dest}")
    job.check()
    job.report(99, "FaceFusion • creating separate copy…")
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        output = Path(tmp) / "swap.mp4"
        args = [
            str(python),
            str(script),
            "headless-run",
            "-s",
            str(photo),
            "-t",
            str(target),
            "-o",
            str(output),
            "--processors",
            "face_swapper",
            "--face-selector-mode",
            "one",
            "--face-selector-order",
            "large-small",
            "--temp-path",
            tmp,
            "--jobs-path",
            str(Path(tmp) / "jobs"),
        ]
        env = os.environ.copy()
        env["PATH"] = os.pathsep.join(
            [
                str(python.parent),
                str(python.parent / "Library" / "bin"),
                str(ROOT),
                env.get("PATH", ""),
            ]
        )
        with (
            tempfile.TemporaryFile() as logs,
            subprocess.Popen(
                args,
                cwd=script.parent,
                env=env,
                stdout=logs,
                stderr=logs,
                creationflags=FLAGS,
            ) as proc,
        ):
            job.process = proc
            try:
                if job.stop.is_set():
                    proc.kill()
                code = proc.wait()
            finally:
                job.process = None
            job.check()
            if code or not output.is_file():
                logs.seek(max(0, logs.tell() - 500))
                raise ValueError(
                    "Check your FaceFusion installation and models. "
                    + logs.read().decode(errors="replace")
                )
        _, audio, duration = probe(target)
        _, new_audio, new_duration = probe(output)
        if abs(new_duration - duration) > 0.25 or (audio and not new_audio):
            raise ValueError("FaceFusion returned incomplete video or missing audio.")
        job.check()
        if os.name == "nt":
            os.rename(output, dest)
        else:
            os.link(output, dest)
    return dest


def process_frames(job, path, start, duration, frames, rate, index, crop):
    root = job.tmp / ("ai" + str(index))
    if root.exists():
        shutil.rmtree(root)
    folder = root / "raw"
    folder.mkdir(parents=True)
    job.report(job.stage, "Preparing frames • " + Path(path).name)
    v = job.meta[path][0]
    upscale = ai_mode(job.o, v)
    smooth = job.o.get("rife") and rate < 1
    vf = crop.rstrip(",") or "null"
    if not smooth:
        vf += f",fps={job.o['fps']}"
    execute(
        job,
        [
            tool("ffmpeg"),
            "-v",
            "error",
            "-nostdin",
            "-ss",
            str(start),
            "-t",
            str(duration),
            "-protocol_whitelist",
            "file",
            "-i",
            path,
            "-map",
            f"0:{v['index']}",
            "-vf",
            vf,
            "-fps_mode",
            "passthrough",
            "-threads",
            "2",
            str(folder / "%08d.png"),
        ],
    )
    count = len(list(folder.glob("*.png")))
    if not count:
        raise ValueError("No frames to enhance in " + path)

    def stage(name, command, expected):
        nonlocal folder
        output = root / name
        output.mkdir()
        job.report(job.stage, name + " • " + Path(path).name)
        execute(
            job,
            [
                executable(command[0]),
                "-i",
                str(folder),
                "-o",
                str(output),
                *command[1:],
            ],
        )
        if len(list(output.glob("*.png"))) != expected or any(
            not (output / f"{i:08d}.png").is_file() for i in range(1, expected + 1)
        ):
            raise ValueError(name + " returned incomplete frames")
        shutil.rmtree(folder)
        folder = output

    if smooth and frames > count and count >= 2:
        stage(
            "RIFE",
            [
                "rife-ncnn-vulkan",
                "-m",
                "rife-v4.6",
                "-n",
                str(frames),
                "-f",
                "%08d.png",
                "-j",
                "1:1:1",
            ],
            frames,
        )
        count = frames
    if upscale:
        light = upscale == "balanced"
        stage(
            "AnimeVideo 2x" if light else "RealESRGAN",
            [
                "realesrgan-ncnn-vulkan",
                "-m",
                "models",
                "-n",
                "realesr-animevideov3" if light else "realesrgan-x4plus",
                "-s",
                "2" if light else "4",
                "-t",
                "128",
                "-j",
                "1:1:1",
                "-f",
                "png",
            ],
            count,
        )
    return str(folder / "%08d.png"), count


def crop_filter(job, path, start, duration, w, h):
    if not job.o.get("crop"):
        return ""
    from analysis_tools import analyze
    import numpy as np

    stats = analyze(path, job.stop)
    # Smooth motion centroids and interpolate a bounded set of pan positions.
    count = min(16, max(2, round(duration * 2)))

    def axis(key, dim, out):
        points = []
        for t in np.linspace(start, start + duration, count):
            idx = round(t * 4)
            points.append(
                float(np.mean(stats[key][max(0, idx - 2) : idx + 3]))
                if idx < len(stats[key])
                else 0.5
            )
        expr = str(round(points[0], 4))
        for i in range(1, count):
            expr += f"+({round(points[i] - points[i - 1], 4)})*clip(t*{(count - 1) / duration}-{i - 1},0,1)"
        return f"clip(({expr})*{dim}-{out}/2,0,{dim}-{out})"

    return f"crop=w='min(iw,ih*{w}/{h})':h='min(ih,iw*{h}/{w})':x='{axis('x', 'iw', 'ow')}':y='{axis('y', 'ih', 'oh')}',"
