"""Build-time downloads only. No network calls from the app."""

from pathlib import Path
import hashlib, subprocess, sys, shutil, zipfile

out = Path(sys.argv[1])
rt = out / "runtime"
for lib in (rt / "PySide6").glob("msvcp140*.dll"):
    shutil.copy(lib, rt)
subprocess.run(
    [
        sys.executable,
        "-m",
        "pip",
        "install",
        "--no-deps",
        "--no-compile",
        "--target",
        str(rt),
        "numpy==2.2.6",
        "tokenizers==0.21.4",
        "onnxruntime==1.22.1",
    ],
    check=True,
)


def fetch(url, dest, digest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["curl", "-fLsS", "--retry", "3", url, "-o", str(dest)], check=True)
    with dest.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != digest:
            raise ValueError("Unexpected checksum for " + url)


base = "https://huggingface.co/Xenova/clip-vit-base-patch32/resolve/main/"
for name, digest in [
    (
        "onnx/text_model_quantized.onnx",
        "73baab855d406190da9faa498cfedf65f15cf309f4cc7385b7b032e6d08e5c3a",
    ),
    (
        "onnx/vision_model_quantized.onnx",
        "583fd1110a514667812fee7d684952aaf82a99b959760c8d7dca7e0ab9839299",
    ),
    (
        "tokenizer.json",
        "f7f3b7af117d467b58374797691a6438d3e6b9e9cef800dfd5dced7f697a90cd",
    ),
]:
    fetch(base + name, out / "models" / Path(name).name, digest)
fetch(
    "https://raw.githubusercontent.com/openai/CLIP/main/LICENSE",
    out / "models/LICENSE-CLIP",
    "987e63b32f6c89ff5160e429458a872ff048e6860b590a3912e938f9da8f14db",
)
fetch(
    "https://raw.githubusercontent.com/xinntao/Real-ESRGAN/master/LICENSE",
    out / "ai/LICENSE-RealESRGAN",
    "4a699ec4863d96a91fc265948a0c90033f7e8735d515524dcf3444736406e0c2",
)
for url, digest in [
    (
        "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesrgan-ncnn-vulkan-20220424-windows.zip",
        "abc02804e17982a3be33675e4d471e91ea374e65b70167abc09e31acb412802d",
    ),
    (
        "https://github.com/nihui/rife-ncnn-vulkan/releases/download/20221029/rife-ncnn-vulkan-20221029-windows.zip",
        "d8e4d772d26cd8006ef0ad0bc82eb191b53c68677d1ae2f42506d74cbbbea606",
    ),
]:
    archive = Path(url.split("/")[-1])
    fetch(url, archive, digest)
    with zipfile.ZipFile(archive) as z:
        for name in z.namelist():
            file = Path(name)
            if file.name in (
                "realesrgan-ncnn-vulkan.exe",
                "rife-ncnn-vulkan.exe",
                "vcomp140.dll",
                "README_windows.md",
                "README.md",
                "LICENSE",
            ):
                dest = out / "ai" / file.name
            elif (
                file.name in ("flownet.bin", "flownet.param")
                and file.parent.name == "rife-v4.6"
            ):
                dest = out / "ai/rife-v4.6" / file.name
            elif file.name in (
                "realesr-animevideov3-x2.bin",
                "realesr-animevideov3-x2.param",
                "realesrgan-x4plus.bin",
                "realesrgan-x4plus.param",
            ):
                dest = out / "ai/models" / file.name
            else:
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(z.read(name))

# Libraries used only by the optional headless FaceFusion process.
subprocess.run(
    [
        sys.executable,
        "-m",
        "pip",
        "install",
        "--only-binary=:all:",
        "--no-deps",
        "--no-compile",
        "--target",
        str(out / "fusion_libs"),
        "onnx==1.17.0",
        "protobuf==5.29.6",
        "opencv-python==4.11.0.86",
        "psutil==7.0.0",
        "tqdm==4.67.1",
        "scipy==1.15.2",
        "colorama==0.4.6",
    ],
    check=True,
)
