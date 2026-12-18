"""Private, optional CUDA libraries for the FaceFusion subprocess."""

import hashlib, logging, os, re, subprocess, sys, tempfile, time, zipfile
from pathlib import Path
from engine import FLAGS, ROOT, Cancelled

PACKAGES = [
    [
        "onnxruntime-gpu",
        "https://files.pythonhosted.org/packages/48/9e/f95af15627c8b9f866f2e372e467a9f1e14e7ebec224ed4b8e71ce970c81/onnxruntime_gpu-1.22.0-cp312-cp312-win_amd64.whl",
        "89cfd71e1ba17a4668e8770e344f22cde64bfd70b2ad3d03b8a390d4414b5995",
        214923964,
    ],
    [
        "nvidia-cuda-runtime-cu12",
        "https://files.pythonhosted.org/packages/30/a5/a515b7600ad361ea14bfa13fb4d6687abf500adc270f19e89849c0590492/nvidia_cuda_runtime_cu12-12.8.90-py3-none-win_amd64.whl",
        "c0c6027f01505bfed6c3b21ec546f69c687689aad5f1a377554bc6ca4aa993a8",
        944318,
    ],
    [
        "nvidia-cublas-cu12",
        "https://files.pythonhosted.org/packages/70/61/7d7b3c70186fb651d0fbd35b01dbfc8e755f69fd58f817f3d0f642df20c3/nvidia_cublas_cu12-12.8.4.1-py3-none-win_amd64.whl",
        "47e9b82132fa8d2b4944e708049229601448aaad7e6f296f630f2d1a32de35af",
        567544208,
    ],
    [
        "nvidia-cudnn-cu12",
        "https://files.pythonhosted.org/packages/39/6a/5e9910b2b2c9dcddee9aaef372b3db0f08b9f7eaf1d462f859461a79caf9/nvidia_cudnn_cu12-9.8.0.87-py3-none-win_amd64.whl",
        "b4b5cfddc32aa4180f9d390ee99e9a9f55a89e7087329b41aba4319327e22466",
        684630375,
    ],
    [
        "nvidia-cufft-cu12",
        "https://files.pythonhosted.org/packages/7d/ec/ce1629f1e478bb5ccd208986b5f9e0316a78538dd6ab1d0484f012f8e2a1/nvidia_cufft_cu12-11.3.3.83-py3-none-win_amd64.whl",
        "7a64a98ef2a7c47f905aaf8931b69a3a43f27c55530c698bb2ed7c75c0b42cb7",
        192216559,
    ],
    [
        "nvidia-cuda-nvrtc-cu12",
        "https://files.pythonhosted.org/packages/45/51/52a3d84baa2136cc8df15500ad731d74d3a1114d4c123e043cb608d4a32b/nvidia_cuda_nvrtc_cu12-12.8.93-py3-none-win_amd64.whl",
        "7a4b6b2904850fe78e0bd179c4b655c404d4bb799ef03ddc60804247099ae909",
        73586838,
    ],
]


def clock(seconds):
    m, s = divmod(max(0, int(seconds)), 60)
    return f"{m:02}:{s:02}"


def status(n, label):
    print(f"\nCMSTATUS {n} {label}", flush=True)


def transfer_label(name, n, total, elapsed, previous):
    speed = n / max(0.01, elapsed)
    label = f"Downloading {name} • {clock(previous + elapsed)} total • {clock(elapsed)} file | {n / 1e6:.1f} MB"
    if total:
        label += f" / {total / 1e6:.1f} MB"
    eta = (
        clock((total - n) / speed)
        if speed and total
        else "calculating"
        if total
        else "unknown size"
    )
    return (
        min(100, int(100 * n / total)) if total else 0,
        f"{label} • {speed / 1e6:.1f} MB/s • ETA {eta}",
    )


def fetch(path, url, name, size=0, job=None):
    global model_seconds
    start = time.monotonic()
    previous = getattr(job, "download_seconds", 0) if job else model_seconds
    report = job.report if job else status
    headers = path.with_suffix(".headers")
    curl = (
        str(Path(os.environ["SystemRoot"]) / "System32" / "curl.exe")
        if os.name == "nt"
        else "curl"
    )
    if job:
        job.check()
    with subprocess.Popen(
        [
            curl,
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
            "-D",
            str(headers),
            "-o",
            str(path),
            url,
        ],
        creationflags=FLAGS,
    ) as proc:
        if job:
            job.process = proc
        try:
            while True:
                if job and job.stop.is_set():
                    proc.kill()
                if not size and headers.exists():
                    blocks = headers.read_bytes().strip().split(b"\r\n\r\n")
                    lengths = re.findall(rb"(?im)^content-length:\s*(\d+)", blocks[-1])
                    if lengths and re.match(rb"HTTP/\S+ 200", blocks[-1]):
                        size = int(lengths[-1])
                n = path.stat().st_size if path.exists() else 0
                report(
                    *transfer_label(name, n, size, time.monotonic() - start, previous)
                )
                try:
                    code = proc.wait(timeout=0.5)
                    break
                except subprocess.TimeoutExpired:
                    pass
        finally:
            if proc.poll() is None:
                proc.kill()
            seconds = previous + time.monotonic() - start
            if job:
                job.process = None
                job.download_seconds = seconds
            else:
                model_seconds = seconds
        if job:
            job.check()
        if code or not path.exists() or (size and path.stat().st_size != size):
            raise OSError(f"Download failed for {name} (curl {code})")
    headers.unlink(missing_ok=True)


model_seconds = float(os.environ.get("CM_DOWNLOAD_SECONDS", "0"))


def device():
    if os.name != "nt":
        return None
    import ctypes as c

    try:
        driver = c.WinDLL("nvcuda.dll", winmode=0x800)
        v = c.c_int()
        if driver.cuInit(0) or driver.cuDriverGetVersion(c.byref(v)) or v.value < 12000:
            return None
        name = c.create_string_buffer(256)
        if driver.cuDeviceGetName(name, len(name), 0):
            return None
        return name.value.decode(errors="replace")
    except (OSError, AttributeError):
        return None


def install(job, root=ROOT):
    cache = root / "data" / "cuda-ort-1.22.0"
    cache.mkdir(parents=True, exist_ok=True)
    for i, (name, url, digest, size) in enumerate(PACKAGES, 1):
        job.check()
        dest = cache / name
        if (dest / "complete").is_file():
            continue
        with tempfile.TemporaryDirectory(dir=cache) as tmp:
            archive = Path(tmp) / "package.whl"
            fetch(archive, url, f"GPU {i}/{len(PACKAGES)} {name}", size, job)
            job.report(100, "Verifying and unpacking " + name)
            with archive.open("rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                    raise ValueError("Invalid checksum for " + name)
            folder = Path(tmp) / "lib"
            with zipfile.ZipFile(archive) as wheel:
                for file in wheel.namelist():
                    job.check()
                    wheel.extract(file, folder)
            (folder / "complete").touch()
            folder.rename(dest)
    return cache


def prepare(job):
    name = device()
    if not name:
        return None, "CPU • CUDA 12 driver or device unavailable"
    try:
        return install(job), name
    except Cancelled:
        raise
    except Exception as e:
        logging.exception("GPU setup failed")
        return None, "CPU • GPU setup failed: " + str(e)[:95]


def configure():
    path = os.environ.get("CM_CUDA_DIR")
    if not path:
        return
    cache = Path(path)
    sys.path.insert(0, str(cache / "onnxruntime-gpu"))
    dirs = list(cache.glob("nvidia-*/nvidia/*/bin"))
    os.environ["PATH"] = os.pathsep.join([str(p) for p in dirs] + [os.environ["PATH"]])
    handles.extend(os.add_dll_directory(str(d)) for d in dirs)
    import onnxruntime as ort

    if "CUDAExecutionProvider" not in ort.get_available_providers():
        raise RuntimeError("CUDA provider missing")
    import ctypes

    for dll in (
        "cublasLt64_12.dll",
        "cublas64_12.dll",
        "cufft64_11.dll",
        "cudart64_12.dll",
        "cudnn64_9.dll",
    ):
        handles.append(
            ctypes.WinDLL(str(next(d / dll for d in dirs if (d / dll).exists())))
        )


handles = []


def media_progress(commands, update_progress):
    """Drain FFmpeg progress separately from errors, including Windows pipe failures."""
    from engine import tool
    from facefusion import process_manager

    args = [
        tool("ffmpeg"),
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-progress",
        "pipe:1",
        *commands,
    ]
    with (
        tempfile.TemporaryFile() as errors,
        subprocess.Popen(
            args, stdout=subprocess.PIPE, stderr=errors, creationflags=FLAGS
        ) as proc,
    ):
        for line in proc.stdout:
            if process_manager.is_stopping():
                proc.terminate()
                break
            if line.startswith(b"frame="):
                update_progress(int(line.split(b"=", 1)[1]))
        if proc.wait():
            errors.seek(max(0, errors.tell() - 1600))
            reason = " ".join(errors.read().decode(errors="replace").split())
            print(f"\nCM_MEDIA_ERROR FFmpeg ({proc.returncode}): {reason}", flush=True)
        return proc


def watch():
    from facefusion import inference_manager, ffmpeg, ffmpeg_builder

    # FaceFusion 3.7.1 still uses -vsync 0, removed in current FFmpeg.
    ffmpeg_builder.prevent_frame_drop = lambda: ["-fps_mode", "passthrough"]
    ffmpeg.run_ffmpeg_with_progress = media_progress
    from facefusion.workflows import image_to_video as core
    from facefusion import content_analyser, core as pipeline

    process = pipeline.conditional_process

    def report_result():
        code = process()
        if code == 3:
            print("CM_CONTENT_STOP", flush=True)
        return code

    pipeline.conditional_process = report_result
    original = inference_manager.InferenceSession

    def create(path, providers):
        cuda = any(
            (item[0] if isinstance(item, tuple) else item) == "CUDAExecutionProvider"
            for item in providers
        )
        try:
            session = original(path, providers=providers)
            if cuda:
                if "CUDAExecutionProvider" not in session.get_providers():
                    raise RuntimeError("CUDA initialization failed")
                session.disable_fallback()
                status(0, "CUDA session active • " + Path(path).name)
            return session
        except Exception:
            if cuda:
                print("CM_SESSION_FAILED", flush=True)
            raise

    inference_manager.InferenceSession = create

    class Frames(core.tqdm):
        phase = "Face swap"

        def update(self, n=1):
            if super().update(n) and self.total and self.n:
                elapsed = self.format_dict["elapsed"]
                fps = self.n / max(0.001, elapsed)
                status(
                    int(self.n * 100 / self.total),
                    f"{self.phase} • {self.n}/{self.total} frames • {fps:.1f} fps • ETA {clock((self.total - self.n) / fps)}",
                )

    class Analysis(Frames):
        phase = "Content analysis"

    class Media(Frames):
        @property
        def phase(self):
            return self.desc.capitalize()

    ffmpeg.tqdm = Media
    core.tqdm = Frames
    content_analyser.tqdm = Analysis


def monitor(job, proc, logfile, backend):
    job.process = proc
    start = time.monotonic()
    confirmed = False
    partial = ""
    n, label = 0, "Preparing models"
    try:
        with logfile.open("rb") as reader:
            while True:
                if job.stop.is_set() and proc.poll() is None:
                    proc.kill()
                try:
                    code = proc.wait(timeout=0.5)
                except subprocess.TimeoutExpired:
                    code = None
                *lines, partial = (
                    partial + reader.read().decode(errors="replace").replace("\r", "\n")
                ).split("\n")
                for line in lines:
                    if line.startswith("CMSTATUS "):
                        _, value, label = line.split(" ", 2)
                        n = int(value)
                        confirmed |= label.startswith("CUDA session active")
                state = backend
                if not backend.startswith("CPU"):
                    state = (
                        "CUDA active • " if confirmed else "Checking CUDA • "
                    ) + backend
                job.report(
                    n,
                    state
                    + " • "
                    + clock(time.monotonic() - start)
                    + "\n"
                    + label.replace(" | ", "\n"),
                )
                if code is not None:
                    return code
    finally:
        job.process = None
