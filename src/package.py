"""Assemble the x64 runtime from unpacked PySide6 wheels and official archives."""

import sys, shutil, zipfile, pefile
from pathlib import Path

qt, py, ff, out = map(Path, sys.argv[1:])
rt = out / "runtime"
with zipfile.ZipFile(py) as z:
    z.extractall(rt)
with (rt / "python312._pth").open("a") as f:
    f.write("\n..\\src\n")
with zipfile.ZipFile(ff) as z:
    for name in z.namelist():
        if Path(name).name in ("ffmpeg.exe", "ffprobe.exe", "LICENSE", "LICENSE.txt"):
            (out / Path(name).name).write_bytes(z.read(name))
shutil.copytree(qt / "shiboken6", rt / "shiboken6", dirs_exist_ok=True)
q = qt / "PySide6"
files = list(q.glob("*.py")) + [
    q / (mod + ".pyd")
    for mod in [
        "QtCore",
        "QtGui",
        "QtWidgets",
        "QtMultimedia",
        "QtMultimediaWidgets",
        "QtNetwork",
        "QtTest",
    ]
]
files.extend(q.glob("plugins/multimedia/*.dll"))
files.extend(q.glob("plugins/imageformats/qjpeg.dll"))
files.extend(q.glob("plugins/platforms/qwindows.dll"))
files.extend(q.glob("plugins/platforms/qoffscreen.dll"))
files.extend(q.glob("plugins/styles/*.dll"))
files.extend(q.glob("*140*.dll"))
files.extend(q.glob("av*.dll"))
files.extend(q.glob("sw*.dll"))
dll = {p.name.lower(): p for p in q.glob("*.dll")}
seen = set()
while files:
    p = files.pop()
    if p in seen:
        continue
    seen.add(p)
    dest = rt / p.relative_to(qt)
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(p, dest)
    if p.suffix == ".py":
        continue
    pe = pefile.PE(str(p), fast_load=True)
    pe.parse_data_directories(directories=[1, 13])
    for table in ("DIRECTORY_ENTRY_IMPORT", "DIRECTORY_ENTRY_DELAY_IMPORT"):
        for dep in getattr(pe, table, []):
            key = dep.dll.decode().lower()
            if key in dll:
                files.append(dll[key])
            elif key.startswith(("qt", "pyside", "av", "swres", "swsc")):
                print("Check", key)
shutil.copytree(
    Path(__file__).parent,
    out / "src",
    ignore=shutil.ignore_patterns("__pycache__"),
    dirs_exist_ok=True,
)
