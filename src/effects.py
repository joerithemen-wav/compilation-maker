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


FUSION_URL = "https://codeload.github.com/facefusion/facefusion/zip/refs/tags/3.3.2"
FUSION_SHA = "13f22b254b69f859b4c7837009295b07bc6a6568966531c6b3abf28ff59e1bcb"


def fusion_download(directory, urls):
    """Use bounded HTTPS transfers even when the host omits Content-Length."""
    from urllib.parse import urlparse

    folder = Path(directory)
    folder.mkdir(exist_ok=True, parents=True)
    for url in urls:
        name = Path(urlparse(url).path).name
        print("Downloading " + name, flush=True)
        with tempfile.TemporaryDirectory(dir=folder) as temp:
            path = Path(temp) / name
            subprocess.run(
                [
                    "curl",
                    "-q",
                    "--proto",
                    "=https",
                    "-fsSL",
                    "--retry",
                    "2",
                    "--connect-timeout",
                    "20",
                    "--max-time",
                    "1800",
                    "-o",
                    str(path),
                    url,
                ],
                check=True,
            )
            path.replace(folder / name)


def fusion_main():
    os.environ["OMP_NUM_THREADS"] = "1"
    from facefusion import core, download

    download.conditional_download = fusion_download
    core.cli()


def fusion_setup(job, base=ROOT):
    import hashlib, zipfile, sys

    home = base / "data" / "facefusion-3.3.2"
    python = (
        base / "runtime" / "python.exe" if os.name == "nt" else Path(sys.executable)
    )
    if not python.is_file():
        raise ValueError("Extract the entire portable ZIP including runtime.")
    if not (home / "facefusion.py").is_file():
        job.report(99, "Face swap • downloading FaceFusion from GitHub…")
        home.parent.mkdir(exist_ok=True, parents=True)
        with tempfile.TemporaryDirectory(dir=home.parent) as temp:
            archive = Path(temp) / "source.zip"
            curl = (
                str(Path(os.environ["SystemRoot"]) / "System32" / "curl.exe")
                if os.name == "nt"
                else "curl"
            )
            job.check()
            with subprocess.Popen(
                [
                    curl,
                    "-q",
                    "-fsSL",
                    "--max-time",
                    "120",
                    "--retry",
                    "2",
                    FUSION_URL,
                    "-o",
                    str(archive),
                ],
                creationflags=FLAGS,
            ) as p:
                job.process = p
                try:
                    if job.stop.is_set():
                        p.kill()
                    rc = p.wait()
                finally:
                    job.process = None
            job.check()
            if rc or hashlib.sha256(archive.read_bytes()).hexdigest() != FUSION_SHA:
                raise ValueError(
                    "Cannot download or verify FaceFusion. Check your internet connection and retry."
                )
            with zipfile.ZipFile(archive) as z:
                z.extractall(temp)
            source = Path(temp) / home.name
            curl_builder = source / "facefusion" / "curl_builder.py"
            curl_builder.write_text(
                curl_builder.read_text(encoding="utf8").replace("'--insecure', ", ""),
                encoding="utf8",
            )
            source.rename(home)
    env = os.environ.copy()
    env["PATH"] = os.pathsep.join([str(base), str(python.parent), env.get("PATH", "")])
    env["PYTHONIOENCODING"] = "utf-8"
    # The embedded interpreter ignores PYTHONPATH. Keep third-party imports isolated.
    code = "import sys; sys.path[:0]=[sys.argv.pop(1) for _ in range(3)]; from effects import fusion_main; fusion_main()"
    return (
        [
            str(python),
            "-B",
            "-X",
            "utf8",
            "-c",
            code,
            str(base / "src"),
            str(home),
            str(base / "fusion_libs"),
            "headless-run",
        ],
        home,
        env,
    )


def swap_copy(job):
    from engine import probe

    photo = Path(job.o["swap"]).resolve()
    target = job.target.resolve()
    dest = target.with_name(target.stem + "-faceswap.mp4")
    if dest.exists():
        raise ValueError(f"Already exists: {dest}")
    job.check()
    command, home, env = fusion_setup(job)
    job.report(99, "Face swap • preparing models and processing on CPU…")
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        output = Path(tmp) / "swap.mp4"
        args = [
            *command,
            "--execution-providers",
            "cpu",
            "--output-video-encoder",
            "libx264",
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
        with (
            tempfile.TemporaryFile() as logs,
            subprocess.Popen(
                args,
                cwd=home,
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
                    "FaceFusion stopped. Check internet access for model downloads and use a clear single face. "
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
