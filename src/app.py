import os, sys, json, logging, logging.handlers, hashlib, random, threading
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import subprocess, time, tempfile
import analysis_tools
import moments
import numpy as np
from engine import probe, FLAGS, ROOT, Export, Cancelled, run, tool

DATA = ROOT / "data"
CACHE = DATA / "thumbs"
CACHE.mkdir(exist_ok=True, parents=True)
logging.basicConfig(
    level=logging.INFO,
    handlers=[
        logging.handlers.RotatingFileHandler(
            DATA / "debug.log", maxBytes=2000000, backupCount=3, encoding="utf8"
        )
    ],
    format="%(asctime)s %(levelname)s %(message)s",
)
sys.excepthook = lambda *exc: logging.error("Application failure", exc_info=exc)
if os.name == "nt":
    os.environ["QT_PLUGIN_PATH"] = str(ROOT / "runtime/PySide6/plugins")
    os.environ["QT_MEDIA_BACKEND"] = "ffmpeg"
from PySide6.QtCore import (
    Qt,
    QEvent,
    QTimer,
    QUrl,
    QObject,
    Signal,
    QSize,
    QRect,
    qInstallMessageHandler,
)
from PySide6.QtGui import QPainter, QColor, QPixmap, QIcon, QShortcut, QKeySequence
from PySide6.QtWidgets import (
    QApplication,
    QWidget,
    QLabel,
    QHBoxLayout,
    QVBoxLayout,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QSlider,
    QSpinBox,
    QInputDialog,
    QDoubleSpinBox,
    QComboBox,
    QCheckBox,
    QFileDialog,
    QMessageBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QKeySequenceEdit,
    QProgressDialog,
    QAbstractItemView,
    QMenu,
)
from PySide6.QtMultimedia import (
    QMediaDevices,
    QMediaPlayer,
    QAudioOutput,
    QMediaMetaData,
)
from PySide6.QtMultimediaWidgets import QVideoWidget

FORMATS = {
    ".mp4",
    ".m4v",
    ".mov",
    ".wmv",
    ".avi",
    ".mkv",
    ".webm",
    ".mts",
    ".m2ts",
    ".mpg",
    ".mpeg",
}
AUTO = DATA / "recovery.json"
CONFIG = DATA / "preferences.json"


def save(file, value):
    tmp = file.with_suffix(file.suffix + ".tmp")
    with tmp.open("w", encoding="utf8") as f:
        json.dump(value, f, ensure_ascii=False)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(file)


def read(file, default):
    try:
        return json.loads(file.read_text("utf8"))
    except (OSError, ValueError):
        return default


def stamp(n):
    n = int(n)
    return f"{n // 3600000:02}:{n // 60000 % 60:02}:{n // 1000 % 60:02}.{n % 1000:03}"


def combo(items, index=0):
    c = QComboBox()
    c.addItems(items)
    c.setCurrentIndex(index)
    return c


def button(text, callback, hot=False):
    b = QPushButton(text)
    b.clicked.connect(lambda: callback())
    if hot:
        b.setObjectName("accent")
    return b


def row(parent, *items):
    layout = QHBoxLayout()
    parent.addLayout(layout)
    for item in items:
        if item is None:
            layout.addStretch()
        else:
            layout.addWidget(item)
    return layout


def confirm(d, layout):
    buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
    buttons.accepted.connect(d.accept)
    buttons.rejected.connect(d.reject)
    layout.addRow(buttons)
    return d.exec()


def scan(paths):
    out = []
    for p in map(Path, paths):
        for f in sorted(p.rglob("*")) if p.is_dir() else [p]:
            if f.suffix.lower() in FORMATS and f.is_file():
                out.append(str(f.absolute()))
    return out


def smart_order(clips):
    import heapq

    groups = {}
    for clip in clips:
        groups.setdefault(clip[0], []).append(clip)
    heap = []
    for path, group in groups.items():
        random.shuffle(group)
        heapq.heappush(heap, (-len(group), random.random(), path))
    result = []
    previous = None
    while heap:
        remaining, _, path = heapq.heappop(heap)
        result.append(groups[path].pop())
        if previous:
            heapq.heappush(heap, previous)
        previous = (remaining + 1, random.random(), path) if remaining < -1 else None
    if previous:
        result.extend(groups[previous[2]])
    return result


def next_peak(samples, duration, position):
    if not samples or not duration:
        return None
    step = duration / len(samples)
    threshold = max(3, max(samples) * 0.60)
    start = max(1, int((position + 300) / step) + 1)
    for i in range(start, len(samples) - 1):
        if (
            samples[i] >= threshold
            and samples[i] >= samples[i - 1]
            and samples[i] > samples[i + 1]
        ):
            return round(i * step)
    return None


def find_motion(path, start, valid):
    cmd = [
        tool("ffmpeg"),
        "-nostdin",
        "-v",
        "error",
        "-ss",
        str(start / 1000),
        "-protocol_whitelist",
        "file",
        "-threads",
        "2",
        "-i",
        path,
        "-an",
        "-vf",
        "fps=4,scale=48:27,format=gray",
        "-f",
        "rawvideo",
        "pipe:1",
    ]
    with subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, creationflags=FLAGS
    ) as proc:
        try:
            prev = proc.stdout.read(1296)
            while valid():
                frame = proc.stdout.read(1296)
                if len(frame) != 1296:
                    break
                start += 250
                if sum(abs(a - b) for a, b in zip(frame, prev)) > 1296 * 5:
                    return start
                prev = frame
        finally:
            if proc.poll() is None:
                proc.kill()
    return -1


RATES = (1.0, 0.75, 0.5, 0.25)


def clip_rate(c):
    return getattr(c, "rate", 1.0)


def playback_ms(c):
    return round((c[2] - c[1]) / clip_rate(c))


class Clip(list):
    def __init__(self, values, anchor=None, rate=1.0):
        self.rate = rate
        super().__init__(values)
        self.anchor = anchor

    def copy(self):
        return Clip(self, self.anchor, self.rate)


TRANSITIONS = [
    "None (hard cut)",
    "Crossfade",
    "Fade through black",
    "Wipe left",
    "Slide left",
]


def sync_clips(clips, points, fps):
    import bisect

    out = []
    elapsed = 0
    for i, c in enumerate(clips):
        path, a, b = c
        target = elapsed + playback_ms(c)
        idx = bisect.bisect_right(points, target) - 1
        if (
            i < len(clips) - 1
            and idx >= 0
            and points[idx] > elapsed + 150
            and target - points[idx] <= 1000
        ):
            b = min(b, a + round((points[idx] - elapsed) * clip_rate(c)))
        out.append(Clip([path, a, b], None, clip_rate(c)))
        elapsed += max(1, round(playback_ms(out[-1]) * fps / 1000)) * 1000 / fps
    return out


class Events(QObject):
    analysis = Signal(int, object)
    motion = Signal(int, int)
    imported = Signal(int, list)
    peaks = Signal(int, bytes)
    thumb = Signal(str, int, bytes)
    progress = Signal(int, str)
    finished = Signal(str)


def thumbnail(events, path, ms, valid):
    try:
        if not valid():
            return
        key = hashlib.sha256(
            f"{path}:{Path(path).stat().st_mtime_ns}:{ms}".encode()
        ).hexdigest()
        file = CACHE / (key + ".jpg")
        if file.exists():
            data = file.read_bytes()
        else:
            data = run(
                [
                    tool("ffmpeg"),
                    "-v",
                    "error",
                    "-ss",
                    str(ms / 1000),
                    "-protocol_whitelist",
                    "file",
                    "-threads",
                    "2",
                    "-i",
                    path,
                    "-frames:v",
                    "1",
                    "-vf",
                    "scale=144:80:force_original_aspect_ratio=decrease,pad=144:80:(ow-iw)/2:(oh-ih)/2",
                    "-f",
                    "image2pipe",
                    "-c:v",
                    "mjpeg",
                    "pipe:1",
                ],
                10,
            )
            if data:
                file.write_bytes(data)
        if data and valid():
            events.thumb.emit(path, ms, data)
    except Exception:
        logging.warning("Thumbnail failed %s at %s", path, ms, exc_info=True)


def waveform(path, duration, generation, events, valid):
    """Stream mono samples into fixed-size peak bins, never retain a full track."""
    if not valid():
        return
    try:
        key = hashlib.sha256(
            f"{path}:{Path(path).stat().st_mtime_ns}:{duration}:wave1".encode()
        ).hexdigest()
        cache = CACHE / (key + ".peaks")
        if cache.exists() and cache.stat().st_size == 1600:
            events.peaks.emit(generation, cache.read_bytes())
            return
        cmd = [
            tool("ffmpeg"),
            "-nostdin",
            "-v",
            "error",
            "-protocol_whitelist",
            "file",
            "-i",
            path,
            "-map",
            "0:a:0",
            "-vn",
            "-af",
            "aresample=8000:async=1:first_pts=0",
            "-ac",
            "1",
            "-ar",
            "8000",
            "-f",
            "u8",
            "pipe:1",
        ]
        result = bytearray(1600)
        block = max(1, duration * 8 / 1600)
        with subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, creationflags=FLAGS
        ) as proc:
            try:
                for i in range(1600):
                    if not valid():
                        return
                    samples = proc.stdout.read(
                        round((i + 1) * block) - round(i * block)
                    )
                    if not samples:
                        break
                    result[i] = max(max(samples) - 128, 128 - min(samples))
                    if i % 160 == 159:
                        events.peaks.emit(generation, bytes(result))
                if i == 0 and not samples:
                    events.peaks.emit(generation, b"")
                    return
            finally:
                if proc.poll() is None:
                    proc.kill()
        if valid():
            cache.write_bytes(result)
            events.peaks.emit(generation, bytes(result))
    except Exception:
        logging.exception("Waveform %s", path)
        if valid():
            events.peaks.emit(generation, b"")


class Strip(QWidget):
    def __init__(self, owner):
        super().__init__()
        self.o = owner
        self.setFixedHeight(150)
        self.stats = None
        self.zoom = 1
        self.left = 0
        self.wave = b""
        self.message = ""
        self.pics = {}
        self.drag = None

    def zoom_to(self, factor):
        self.zoom = factor
        self.left = max(
            0,
            min(
                self.o.duration * (1 - 1 / factor),
                self.o.player.position() - self.o.duration / (2 * factor),
            ),
        )
        self.update()

    def paintEvent(self, e):
        p = QPainter(self)
        w = self.width() * self.zoom
        o = self.o
        d = max(o.duration, 1)
        p.fillRect(self.rect(), QColor("#101215"))
        offset = int(self.left * w / d)
        p.translate(-offset, 0)
        for i, key in enumerate(o.times):
            if key in self.pics:
                p.drawPixmap(QRect(i * w // 12, 12, w // 12 + 1, 60), self.pics[key])
        a, b, pos = [int(x * w / d) for x in (o.a, o.b, o.player.position())]
        for x, width in ((0, a), (b, w - b)):
            p.fillRect(x, 12, width, 60, QColor(0, 0, 0, 165))
        c = QColor("#64e3bb")
        p.fillRect(a, 9, b - a, 3, c)
        p.fillRect(a, 72, b - a, 3, c)
        for x, t in ((a, "A"), (b, "B")):
            x = max(0, min(w - 4, x - 2))
            p.fillRect(x, 6, 4, 73, c)
            left = min(w - 18, max(0, x - 7))
            p.fillRect(left, 0, 18, 18, c)
            p.setPen(Qt.black)
            p.drawText(left + 4, 14, t)
        if self.wave:
            for x in range(offset, offset + self.width()):
                lo = x * len(self.wave) // w
                hi = max(lo + 1, (x + 1) * len(self.wave) // w)
                amp = int(22 * (max(self.wave[lo:hi]) / 128) ** 0.65)
                p.setPen(QColor("#69e6bf" if a <= x <= b else "#54666a"))
                p.drawLine(x, 104 - amp, x, 104 + amp)
        else:
            p.setPen(QColor("#aab7bf"))
            p.drawText(10, 109, self.message)
        if self.stats is not None:
            data = self.stats
            for col in range(offset, offset + self.width()):
                idx = min(len(data["motion"]) - 1, int(col * d / w / 250))
                intensity = max(float(data["motion"][idx]), float(data["audio"][idx]))
                p.fillRect(
                    col,
                    131,
                    1,
                    11,
                    QColor.fromHsv(
                        round(178 * (1 - intensity)), 190, round(75 + 175 * intensity)
                    ),
                )
            for cut in data["cuts"]:
                p.fillRect(int(cut * 250 * w / d), 75, 2, 68, QColor("#ffac52"))
        for path, start, end in o.clips:
            if path == o.path:
                p.fillRect(
                    int(start * w / d),
                    144,
                    max(2, int((end - start) * w / d)),
                    5,
                    QColor("#71a7ff"),
                )
        p.fillRect(pos, 18, 2, 132, QColor("white"))
        p.end()

    def mousePressEvent(self, e):
        o = self.o
        scale = self.width() * self.zoom / max(o.duration, 1)
        x = e.position().x() + self.left * scale
        self.drag = (
            "seek"
            if e.position().y() > 79
            else (
                "a"
                if abs(x - o.a * scale) < 10
                else "b"
                if abs(x - o.b * scale) < 10
                else "seek"
            )
        )
        self.mouseMoveEvent(e)

    def mouseMoveEvent(self, e):
        if not self.drag:
            return
        o = self.o
        t = max(
            0,
            min(
                o.duration,
                round(
                    self.left
                    + e.position().x() * o.duration / (self.width() * self.zoom)
                ),
            ),
        )
        if self.drag != "seek":
            o.mark(self.drag, t)
        o.player.setPosition(t)

    def mouseReleaseEvent(self, e):
        self.drag = None


class Window(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Compilation Maker 0.10")
        self.resize(1280, 790)
        self.setAcceptDrops(True)
        self.analysis_stop = threading.Event()
        self.events = Events()
        self.events.analysis.connect(self.show_analysis)
        self.events.peaks.connect(self.draw_wave)
        self.wave_pool = ThreadPoolExecutor(1)
        self.events.imported.connect(self.imported)
        self.events.thumb.connect(self.picture)
        self.events.progress.connect(self.progress)
        self.events.finished.connect(self.finished)
        self.pool = ThreadPoolExecutor(3)
        self.scanner = ThreadPoolExecutor(1)
        self.cfg = read(CONFIG, {})
        self.job = None
        self.generation = 0
        self.epoch = 0
        self.shortcuts = []
        self.player = QMediaPlayer(self)
        self.audio = QAudioOutput(self)
        self.scan_id = 0
        self.scanning = False
        self.events.motion.connect(self.motion_ready)
        self.video = QVideoWidget()
        self.devices = QMediaDevices(self)
        self.devices.audioOutputsChanged.connect(self.route_audio)
        self.sound = button("Audio", self.choose_audio)
        self.route_audio()
        self.player.setAudioOutput(self.audio)
        self.player.setVideoOutput(self.video)
        self.video.setMinimumSize(360, 190)
        self.title = QLabel()
        self.status = QLabel()
        self.clock = QLabel()
        self.total = QLabel()
        self.strip = Strip(self)
        self.strip.installEventFilter(self)
        self.video.installEventFilter(self)
        self.scroll_delta = 0
        self.queue = QListWidget()
        self.queue.setToolTip(
            "Ctrl or Shift selects multiple clips. Blue bars show saved ranges."
        )
        self.queue.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.queue.setFocusPolicy(Qt.NoFocus)
        self.queue.setIconSize(QSize(76, 44))
        self.queue.setDragDropMode(QAbstractItemView.InternalMove)
        self.queue.model().rowsMoved.connect(self.moved)
        self.queue.itemDoubleClicked.connect(lambda *_: self.preview(False))
        self.loop = QCheckBox("Loop A/B")
        self.speed = combo(["0.5×", "1×", "1.5×", "2×", "4×"], 1)
        self.speed.currentIndexChanged.connect(
            lambda i: self.player.setPlaybackRate([0.5, 1, 1.5, 2, 4][i])
        )
        vol = QSlider(Qt.Horizontal)
        vol.setRange(0, 100)
        vol.setFixedWidth(92)
        vol.valueChanged.connect(lambda x: self.audio.setVolume(x / 100))
        vol.setValue(100)
        vol.setFocusPolicy(Qt.NoFocus)
        self.speed.setFocusPolicy(Qt.NoFocus)
        self.play = button("Play", self.toggle)
        self.player.playbackStateChanged.connect(
            lambda *_: self.play.setText("Pause" if self.player.isPlaying() else "Play")
        )
        self.quick = button("1   Set A", self.quick_click, True)
        self.quick.setFixedWidth(156)
        self.skip_button = button("Skip Clip  (S)", self.skip_clip)
        self.apply = button("Update clip", self.update_clip, True)
        self.back = button("Return to review", self.resume)
        base = QVBoxLayout(self)
        base.setContentsMargins(18, 14, 18, 14)
        brand = QLabel("COMPILATION  /  MAKER")
        brand.setObjectName("brand")
        row(
            base,
            brand,
            None,
            button("New", self.new),
            button("Open", self.open_dialog),
            button("Recent", self.recent),
            button("Save", self.quick_save),
            button("Save As", self.save_as),
            button("Keys", self.keys),
            button("+ Files", self.files),
            button("+ Folder", self.folder),
        )
        body = QHBoxLayout()
        base.addLayout(body, 1)
        left = QVBoxLayout()
        body.addLayout(left, 1)
        row(left, self.title, None, self.back)
        left.addWidget(self.video, 1)
        row(
            left,
            self.play,
            button("−5s", lambda: self.seek(-5000)),
            button("+5s", lambda: self.seek(5000)),
            self.speed,
            self.loop,
            None,
            self.sound,
            vol,
            button("Full", self.full),
        )
        self.activity = QCheckBox("Activity")
        self.quiet = QCheckBox("Skip quiet")
        self.activity.toggled.connect(
            lambda on: self.analyze_current() if on else self.show_empty()
        )
        self.quiet.toggled.connect(
            lambda on: self.activity.setChecked(True) if on else None
        )
        self.zoom_combo = combo(["1×", "2×", "4×", "8×", "16×"])
        self.zoom_combo.currentIndexChanged.connect(lambda i: self.strip.zoom_to(2**i))
        row(
            left,
            button("AI tools", self.ai_menu, True),
            self.activity,
            self.quiet,
            button("Next scene", self.next_scene),
            None,
            QLabel("Timeline"),
            self.zoom_combo,
        )
        left.addWidget(self.strip)
        self.auto_ab = QCheckBox("Auto A/B")
        self.auto_ab.setChecked(self.cfg.get("auto_ab", False))
        self.seconds = QDoubleSpinBox()
        self.seconds.setRange(0.1, 3600)
        self.seconds.setDecimals(1)
        self.seconds.setSuffix(" s")
        self.seconds.setValue(self.cfg.get("seconds", 5))
        self.seconds.setKeyboardTracking(False)
        self.seconds.setFocusPolicy(Qt.ClickFocus)
        self.auto_ab.toggled.connect(self.auto_changed)
        self.seconds.valueChanged.connect(self.auto_changed)
        left.addWidget(self.clock)
        self.center = QCheckBox("Center")
        self.center.setChecked(self.cfg.get("center", False))
        self.center.setEnabled(self.auto_ab.isChecked())
        self.center.toggled.connect(self.auto_changed)
        self.motion_button = button("Next Motion", self.motion_jump)
        row(
            left,
            button("Next Peak", self.peak_jump),
            self.motion_button,
            None,
            self.auto_ab,
            self.seconds,
            self.center,
        )
        row(
            left,
            button("Previous", lambda: self.advance(-1)),
            None,
            button("Set A", lambda: self.mark("a")),
            button("Set B", lambda: self.mark("b")),
            self.apply,
            button("Add Segment", lambda: self.add(False)),
            button("Add & Next", lambda: self.add(True)),
            self.skip_button,
            self.quick,
        )
        self.panel = QWidget()
        self.panel.setFixedWidth(310)
        right = QVBoxLayout(self.panel)
        right.setContentsMargins(10, 0, 0, 0)
        body.addWidget(self.panel)
        row(
            right,
            QLabel("QUEUE"),
            None,
            button("Undo", lambda: self.history(False)),
            button("Redo", lambda: self.history(True)),
        )
        right.addWidget(self.queue, 1)
        right.addWidget(self.total)
        right.addWidget(button("Slow motion", self.slow_dialog))
        right.addWidget(button("Bulk edit A/B", self.bulk_dialog))
        row(
            right,
            button("Edit", self.edit),
            button("Duplicate", self.duplicate),
            button("Remove", self.remove),
        )
        row(
            right,
            button("Smart Shuffle", self.shuffle),
            button("Preview all", lambda: self.preview(True)),
        )
        right.addWidget(button("Export compilation", self.export_dialog, True))
        row(base, self.status, None, button("Relink source", self.relink))
        self.player.mediaStatusChanged.connect(self.loaded)
        self.player.errorOccurred.connect(self.error)
        self.player.positionChanged.connect(self.tick)
        self.actions = {
            "Play / pause": ("Space", self.toggle),
            "Start": ("A", lambda: self.mark("a")),
            "End": ("B", lambda: self.mark("b")),
            "Add & next": ("Return", lambda: self.add(True)),
            "Add": ("Shift+Return", lambda: self.add(False)),
            "Skip": ("S", self.skip_clip),
            "Previous": ("P", lambda: self.advance(-1)),
            "Undo": ("Ctrl+Z", lambda: self.history(False)),
            "Redo": ("Ctrl+Shift+Z", lambda: self.history(True)),
            "Fullscreen": ("F", self.full),
            "Back": ("Ctrl+Left", lambda: self.seek(-5000)),
            "Forward": ("Ctrl+Right", lambda: self.seek(5000)),
            "Fine back": ("Shift+Left", lambda: self.seek(-1000)),
            "Fine forward": ("Shift+Right", lambda: self.seek(1000)),
            "Previous frame": ("Left", lambda: self.frame(-1)),
            "Next frame": ("Right", lambda: self.frame(1)),
            "Return to review": ("Esc", self.escape),
            "Open": ("Ctrl+O", self.open_dialog),
            "Save": ("Ctrl+S", self.quick_save),
            "Save As": ("Ctrl+Shift+S", self.save_as),
            "Import": ("Ctrl+I", self.files),
            "Export": ("Ctrl+E", self.export_dialog),
        }
        keys = self.cfg.get("keys", {})
        if [
            keys.get(n) for n in ("Back", "Forward", "Previous frame", "Next frame")
        ] == ["Left", "Right", ",", "."]:
            for n in ("Back", "Forward", "Previous frame", "Next frame"):
                keys[n] = self.actions[n][0]
        self.bind()
        self.reset()
        if AUTO.exists():
            self.open_project(AUTO)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.autosave)
        self.timer.start(2500)
        self.boundary_timer = QTimer(self)
        self.boundary_timer.timeout.connect(self.check_bounds)
        self.boundary_timer.start(15)

    def route_audio(self):
        default = QMediaDevices.defaultAudioOutput()
        dev = next(
            (
                x
                for x in QMediaDevices.audioOutputs()
                if bytes(x.id()).hex() == self.cfg.get("output")
            ),
            default,
        )
        self.audio.setDevice(dev)
        self.audio.setMuted(False)
        self.sound.setText("Audio" if not dev.isNull() else "No output")
        self.sound.setToolTip(dev.description() or "No audio device detected")
        logging.info("Audio output %s", dev.description())

    def choose_audio(self):
        menu = QMenu(self)
        choices = {}
        for name, uid in [("Windows default", "")] + [
            (x.description(), bytes(x.id()).hex()) for x in QMediaDevices.audioOutputs()
        ]:
            action = menu.addAction(name)
            action.setCheckable(True)
            action.setChecked(self.cfg.get("output", "") == uid)
            choices[action] = uid
        choice = menu.exec(self.sound.mapToGlobal(self.sound.rect().bottomLeft()))
        if choice in choices:
            self.cfg["output"] = choices[choice]
            save(CONFIG, self.cfg)
            self.route_audio()

    def draw_wave(self, generation, peaks):
        if self.generation == generation:
            self.strip.wave = peaks
            self.strip.message = "" if peaks else "Waveform unavailable"
            self.strip.update()

    def auto_changed(self, *_):
        self.center.setEnabled(self.auto_ab.isChecked())
        self.cfg.update(
            center=self.center.isChecked(),
            auto_ab=self.auto_ab.isChecked(),
            seconds=self.seconds.value(),
        )
        save(CONFIG, self.cfg)
        self.phase_to(0)
        self.quick.setFocus()

    def quick_click(self):
        if self.mode != "review" or not self.duration:
            return
        if self.phase == 2:
            self.add(True)
        else:
            self.mark("a" if self.phase == 0 else "b")

    def phase_to(self, n):
        self.phase = n
        if self.auto_ab.isChecked():
            self.quick.setText(
                [f"Set {self.seconds.value():g}s clip", "Set B", "Add & Next"][n]
            )
        else:
            self.quick.setText(["1   Set A", "2   Set B", "3   Add & Next"][n])

    def skip_clip(self):
        if self.mode == "preview":
            if self.selected + 1 < len(self.clips):
                self.last = max(self.last, self.selected + 1)
                self.show_clip(self.selected + 1, "preview")
            else:
                self.resume()
        elif self.mode == "edit":
            self.resume()
        else:
            self.advance(1)

    def show_empty(self):
        self.analysis_stop.set()
        self.analysis_stop = threading.Event()
        self.strip.stats = None
        self.strip.update()
        self.quiet.setChecked(False)

    def check_bounds(self):
        self.quiet_skip()
        if (
            self.duration
            and self.player.isPlaying()
            and (self.mode == "preview" or self.loop.isChecked())
            and self.player.position() >= self.b
        ):
            self.boundary()

    def bind(self):
        for s in self.shortcuts:
            s.setEnabled(False)
            s.deleteLater()
        self.shortcuts = []
        for name, (key, fn) in self.actions.items():
            key = self.cfg.get("keys", {}).get(name, key)
            for seq in (
                [key, key.replace("Return", "Enter")] if "Return" in key else [key]
            ):
                s = QShortcut(QKeySequence(seq), self)
                s.activated.connect(fn)
                self.shortcuts.append(s)

    def keys(self):
        d = QDialog(self)
        d.setWindowTitle("Keyboard shortcuts")
        layout = QHBoxLayout(d)
        fields = {}
        for i, (name, (key, _)) in enumerate(self.actions.items()):
            if i % 11 == 0:
                form = QFormLayout()
                layout.addLayout(form)
            f = QKeySequenceEdit(QKeySequence(self.cfg.get("keys", {}).get(name, key)))
            f.setMaximumSequenceLength(1)
            fields[name] = f
            form.addRow(name, f)
        if confirm(d, form):
            keys = {k: f.keySequence().toString() for k, f in fields.items()}
            if "" in keys.values() or len(
                set(k.replace("Enter", "Return") for k in keys.values())
            ) != len(keys):
                return self.warn("Choose distinct, non-empty shortcuts.")
            self.cfg["keys"] = keys
            save(CONFIG, self.cfg)
            self.bind()

    def warn(self, s):
        logging.warning(s)
        QMessageBox.warning(self, "Compilation Maker", str(s))

    def full(self):
        if self.isFullScreen():
            self.showNormal()
            self.panel.show()
        else:
            self.showFullScreen()
            self.panel.hide()

    def escape(self):
        if self.isFullScreen():
            self.full()
        elif self.mode != "review":
            self.resume()

    def reset(self):
        self.epoch += 1
        self.cancel_motion()
        self.analysis_stop.set()
        self.analysis_stop = threading.Event()
        self.strip.stats = None
        self.zoom_combo.setCurrentIndex(0)
        self.generation += 1
        self.transition_index = 0
        self.project_path = None
        self.lengths = {}
        self.current_anchor = None
        self.matches = []
        self.fileset = []
        self.index = 0
        self.clips = []
        self.states = {}
        self.undo = []
        self.redo = []
        self.mode = "review"
        self.path = ""
        self.pending = None
        self.a = self.b = self.duration = 0
        self.times = []
        self.done = False
        self.player.setSource(QUrl())
        self.back.hide()
        self.apply.hide()
        self.phase_to(0)
        self.quick.setVisible(self.mode == "review")
        self.strip.wave = b""
        self.strip.message = ""
        self.strip.pics.clear()
        self.strip.update()
        self.redraw()
        self.title.setText("Drop videos or folders here")
        self.status.setText("Import files to begin")
        self.clock.clear()

    def new(self):
        if (
            self.fileset
            and QMessageBox.question(
                self,
                "New project",
                "Replace the current recovery session? Save first to keep it.",
            )
            != QMessageBox.Yes
        ):
            return
        self.reset()
        self.autosave()

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):
        self.import_paths(
            [u.toLocalFile() for u in e.mimeData().urls() if u.isLocalFile()]
        )
        e.acceptProposedAction()

    def files(self):
        self.import_paths(
            QFileDialog.getOpenFileNames(
                self,
                "Import videos",
                "",
                "Videos (" + " ".join("*" + x for x in FORMATS) + ")",
            )[0]
        )

    def folder(self):
        f = QFileDialog.getExistingDirectory(self, "Import folder")
        if f:
            self.import_paths([f])

    def import_paths(self, paths):
        if not paths:
            return
        self.status.setText("Scanning…")
        epoch = self.epoch

        def task():
            try:
                result = scan(paths)
            except OSError:
                logging.exception("Cannot scan folder")
                result = []
            self.events.imported.emit(epoch, result)

        self.scanner.submit(task)

    def imported(self, epoch, paths):
        if epoch != self.epoch:
            return
        old = len(self.fileset)
        self.fileset = list(dict.fromkeys(self.fileset + paths))
        if len(self.fileset) == old:
            self.status.setText("No new supported videos")
            return
        if not old or self.done:
            self.index = old
            self.resume()
        else:
            self.heading()
        self.autosave()

    def heading(self):
        prefix = (
            f"Video {self.index + 1} of {len(self.fileset)}"
            if self.mode == "review"
            else f"{self.mode.title()} {self.selected + 1} of {len(self.clips)}"
        )
        self.title.setText(
            prefix
            + "    "
            + self.fontMetrics().elidedText(Path(self.path).name, Qt.ElideMiddle, 415)
        )
        self.title.setToolTip(self.path)

    def remember(self):
        if (
            self.mode == "review"
            and self.path
            and self.duration
            and self.pending is None
        ):
            self.states[self.path] = [self.player.position(), self.a, self.b]

    def resume(self):
        if self.fileset:
            self.done = False
            path = self.fileset[self.index]
            self.load(path, "review", self.states.get(path, [0, 0, None]))

    def load(self, path, mode, state):
        self.cancel_motion()
        self.analysis_stop.set()
        self.analysis_stop = threading.Event()
        self.strip.stats = None
        self.zoom_combo.setCurrentIndex(0)
        self.generation += 1
        self.current_anchor = None
        self.pending = None
        self.duration = self.a = self.b = 0
        self.times = []
        self.phase_to(0)
        self.quick.setVisible(self.mode == "review")
        self.strip.wave = b""
        self.strip.message = ""
        self.strip.pics.clear()
        self.strip.update()
        self.mode = mode
        self.speed.setEnabled(mode == "review")
        self.player.setPlaybackRate(
            [0.5, 1, 1.5, 2, 4][self.speed.currentIndex()]
            if mode == "review"
            else clip_rate(self.clips[self.selected])
        )
        self.quick.setVisible(mode == "review")
        self.path = path
        self.heading()
        self.back.setVisible(mode != "review")
        self.apply.setVisible(mode == "edit")
        self.player.setSource(QUrl())
        self.clock.clear()
        self.status.setText("Loading…")
        logging.info("Load %s %s", mode, path)
        if not Path(path).is_file():
            self.status.setText("Missing file. Relink source or press S to skip.")
            return
        self.pending = state
        self.player.setSource(QUrl.fromLocalFile(path))

    def loaded(self, status):
        M = QMediaPlayer.MediaStatus
        if status == M.EndOfMedia:
            if self.mode == "preview" or self.loop.isChecked():
                self.boundary()
            return
        if (
            status not in (M.LoadedMedia, M.BufferedMedia)
            or self.pending is None
            or self.player.duration() <= 0
        ):
            return
        self.duration = self.player.duration()
        self.lengths[self.path] = self.duration
        pos, a, b = self.pending
        self.pending = None
        self.a = min(a, self.duration - 1)
        self.b = min(b or self.duration, self.duration)
        self.player.setPosition(min(pos, self.duration))
        self.status.setText(
            "A / B   Mark      Enter   Add & Next      Shift+Enter   Add      S   Skip Clip      ← / →   Frame"
        )
        self.times = [int(i * self.duration / 12) for i in range(12)]
        gen = self.generation
        if self.activity.isChecked() and self.mode == "review":
            self.analyze_current()
        if self.player.audioTracks():
            self.player.setActiveAudioTrack(0)
            self.strip.message = "Reading audio…"
            self.wave_pool.submit(
                waveform,
                self.path,
                self.duration,
                gen,
                self.events,
                lambda: self.generation == gen,
            )
        else:
            self.strip.message = "No audio track"
        logging.info(
            "Audio tracks %s, selected %s",
            len(self.player.audioTracks()),
            self.player.activeAudioTrack(),
        )
        for t in self.times:
            self.pool.submit(
                thumbnail, self.events, self.path, t, lambda: self.generation == gen
            )
        if self.index + 1 < len(self.fileset) and self.mode == "review":
            self.pool.submit(
                thumbnail,
                self.events,
                self.fileset[self.index + 1],
                0,
                lambda: self.generation == gen,
            )
        self.tick()
        if self.mode != "edit" and not self.done:
            self.player.play()

    def error(self, err, msg):
        logging.error("%s %s", self.path, msg)
        self.status.setText("Playback failed. Press S to skip. " + msg[:80])
        self.duration = 0

    def picture(self, path, t, data):
        pic = QPixmap()
        if not pic.loadFromData(data):
            return
        if path == self.path and t in self.times:
            self.strip.pics[t] = pic
            self.strip.update()
        for i, (f, a, b) in enumerate(self.clips):
            if path == f and a == t:
                self.queue.item(i).setIcon(QIcon(pic))

    def tick(self, *_):
        if not self.duration:
            return
        pos = self.player.position()
        if (
            self.strip.zoom > 1
            and not self.strip.drag
            and not self.strip.left
            <= pos
            <= self.strip.left + self.duration / self.strip.zoom
        ):
            self.strip.zoom_to(self.strip.zoom)
        self.strip.update()
        self.clock.setText(
            f"{stamp(pos)}  /  {stamp(self.duration)}       A  {stamp(self.a)}     B  {stamp(self.b)}      Selected  {stamp(self.b - self.a)}"
        )
        if (
            self.player.isPlaying()
            and pos >= self.b
            and (self.mode == "preview" or self.loop.isChecked())
        ):
            self.boundary()

    def boundary(self):
        if self.pending is not None or not self.duration:
            return
        if self.mode == "preview":
            self.player.pause()
            if self.selected < self.last:
                self.show_clip(self.selected + 1, "preview")
            else:
                self.player.setPosition(self.a)
                self.status.setText("Preview finished. Esc returns to review.")
        elif self.loop.isChecked():
            self.player.setPosition(self.a)
            self.player.play()

    def toggle(self):
        if self.player.isPlaying():
            self.player.pause()
        elif self.duration:
            if (
                self.loop.isChecked() or self.mode == "preview"
            ) and not self.a <= self.player.position() < self.b:
                self.player.setPosition(self.a)
            self.player.play()

    def eventFilter(self, obj, event):
        if (
            obj is self.video
            and event.type() == QEvent.MouseButtonRelease
            and event.button() == Qt.RightButton
        ):
            self.skip_clip()
            return True
        if (
            obj is self.video
            and event.type() == QEvent.MouseButtonRelease
            and event.button() == Qt.LeftButton
        ):
            self.toggle()
            return True
        if event.type() == QEvent.Wheel and self.duration:
            self.scroll_delta += event.angleDelta().y()
            steps = int(self.scroll_delta / 120)
            self.scroll_delta -= steps * 120
            if steps:
                self.frame(steps)
            return True
        return super().eventFilter(obj, event)

    def peak_jump(self):
        if not self.duration:
            return
        target = next_peak(self.strip.wave, self.duration, self.player.position())
        if target is None:
            self.status.setText(self.strip.message or "No further audio peak detected")
            return
        self.player.pause()
        self.player.setPosition(target)
        self.status.setText("Audio peak   " + stamp(target))

    def cancel_motion(self):
        self.scan_id += 1
        self.scanning = False
        self.motion_button.setText("Next Motion")

    def motion_jump(self):
        if self.scanning:
            self.cancel_motion()
            self.status.setText("Scan cancelled")
            return
        if not self.duration:
            return
        self.player.pause()
        self.scanning = True
        self.motion_button.setText("Cancel scan")
        self.status.setText("Scanning for movement…")
        token, path, start = self.scan_id, self.path, self.player.position()

        def work():
            try:
                target = find_motion(path, start, lambda: self.scan_id == token)
            except Exception:
                logging.exception("Motion scan")
                target = -2
            if self.scan_id == token:
                self.events.motion.emit(token, target)

        self.scanner.submit(work)

    def motion_ready(self, token, target):
        if token != self.scan_id:
            return
        self.cancel_motion()
        if target < 0:
            self.status.setText(
                "No further movement detected" if target == -1 else "Motion scan failed"
            )
            return
        self.player.pause()
        self.player.setPosition(min(self.duration, target))
        self.status.setText("Movement   " + stamp(target))

    def frame(self, step):
        self.player.pause()
        fps = self.player.metaData().value(QMediaMetaData.VideoFrameRate) or 30
        current = round(self.player.position() * fps / 1000)
        self.player.setPosition(
            max(0, min(self.duration, round((current + step) * 1000 / fps)))
        )

    def seek(self, ms):
        self.player.setPosition(max(0, min(self.duration, self.player.position() + ms)))

    def mark(self, key, t=None):
        if not self.duration or self.mode == "preview":
            return
        auto = (
            t is None
            and key == "a"
            and self.auto_ab.isChecked()
            and self.mode == "review"
        )
        if t is None:
            t = self.player.position()
        if key == "a":
            if t >= self.duration:
                return
            self.a = t
            if self.a >= self.b:
                self.b = self.duration
        elif t > self.a:
            self.b = t
        else:
            self.status.setText("B must be after A")
            return
        self.current_anchor = None
        if auto:
            self.current_anchor = ("center" if self.center.isChecked() else "start", t)
            length = round(self.seconds.value() * 1000)
            if self.center.isChecked():
                self.a = max(0, min(t - length // 2, self.duration - length))
            self.b = min(self.duration, self.a + length)
        self.phase_to(1 if key == "a" and not auto else 2)
        self.tick()

    def advance(self, step):
        if not self.fileset:
            return
        self.remember()
        if self.done and step < 0:
            self.resume()
            return
        if self.index + step >= len(self.fileset):
            self.player.pause()
            self.phase_to(0)
            self.done = True
            self.status.setText("Review complete. Preview or export your compilation.")
            self.autosave()
            return
        self.index = max(0, self.index + step)
        self.resume()

    def checkpoint(self):
        self.undo = (self.undo + [self.clips.copy()])[-80:]
        self.redo = []

    def history(self, redo):
        src, dest = (self.redo, self.undo) if redo else (self.undo, self.redo)
        if not src:
            return
        if self.mode != "review":
            self.resume()
        dest.append(self.clips)
        self.clips = src.pop()
        self.redraw()
        self.autosave()

    def add(self, next_video):
        if self.mode == "edit":
            return self.update_clip()
        if not self.duration or self.mode != "review" or not self.a < self.b:
            return
        self.checkpoint()
        self.clips.append(Clip([self.path, self.a, self.b], self.current_anchor))
        self.current_anchor = None
        self.append_item(self.clips[-1])
        self.summary()
        self.queue.setCurrentRow(len(self.clips) - 1)
        if next_video:
            self.advance(1)
        else:
            self.phase_to(0)
            self.a = min(self.b, self.duration - 1)
            self.b = self.duration
            self.tick()
        self.autosave()

    def append_item(self, clip):
        path, a, b = clip
        label = self.fontMetrics().elidedText(Path(path).name, Qt.ElideMiddle, 163)
        item = QListWidgetItem(
            label
            + "\n"
            + ("Auto   " if getattr(clip, "anchor", None) else "")
            + stamp(playback_ms(clip))
            + (f"   {clip_rate(clip):g}×" if clip_rate(clip) != 1 else "")
        )
        item.setToolTip(path + "\n" + stamp(a) + "  →  " + stamp(b))
        item.setSizeHint(QSize(250, 56))
        self.queue.addItem(item)
        epoch = self.epoch
        self.pool.submit(thumbnail, self.events, path, a, lambda: self.epoch == epoch)

    def summary(self):
        self.strip.update()
        self.total.setText(
            f"{len(self.clips)} clips     {stamp(sum(playback_ms(c) for c in self.clips))}"
        )

    def redraw(self, index=0):
        self.queue.clear()
        for clip in self.clips:
            self.append_item(clip)
        self.queue.setCurrentRow(min(index, len(self.clips) - 1))
        self.summary()

    def moved(self, parent, start, end, dest, row):
        if self.mode != "review":
            self.resume()
        self.checkpoint()
        group = self.clips[start : end + 1]
        del self.clips[start : end + 1]
        target = row - len(group) if row > start else row
        self.clips[target:target] = group
        self.autosave()

    def modify(self, fn):
        i = self.queue.currentRow()
        if i < 0:
            return
        if self.mode != "review":
            self.resume()
        self.checkpoint()
        fn(i)
        self.redraw(i)
        self.autosave()

    def remove(self):
        rows = self.selected_rows()
        if rows:
            self.replace_queue(
                [c for i, c in enumerate(self.clips) if i not in rows], rows[0]
            )

    def duplicate(self):
        rows = self.selected_rows()
        if rows:
            j = rows[-1] + 1
            self.replace_queue(
                self.clips[:j] + [self.clips[i].copy() for i in rows] + self.clips[j:],
                j,
            )

    def selected_rows(self):
        return sorted(i.row() for i in self.queue.selectedIndexes()) or (
            [self.queue.currentRow()] if self.queue.currentRow() >= 0 else []
        )

    def replace_queue(self, clips, index=0):
        if self.mode != "review":
            self.resume()
        self.checkpoint()
        self.clips = clips
        self.redraw(index)
        self.autosave()
        self.strip.update()

    def ramp(self):
        rows = self.selected_rows()
        if not rows:
            return self.status.setText("Select one or more clips first")
        output = []
        for i, c in enumerate(self.clips):
            path, a, b = c
            if i not in rows or b - a < 700:
                output.append(c)
                continue
            rates = [1, 0.75, 0.5, 0.25, 0.5, 0.75, 1]
            for j, r in enumerate(rates):
                output.append(
                    Clip(
                        [path, a + (b - a) * j // 7, a + (b - a) * (j + 1) // 7],
                        None,
                        r,
                    )
                )
        if len(output) == len(self.clips):
            return self.status.setText("Select clips at least 0.7 seconds long")
        self.replace_queue(output, rows[0])
        self.status.setText(
            "Speed ramp • 7 editable stages per clip. Export with hard cuts."
        )

    def task(self, title, operation):
        self.player.pause()
        self.cancel_motion()
        stop = threading.Event()
        dialog = QProgressDialog(title, "Cancel", 0, 0, self)
        dialog.setWindowModality(Qt.WindowModal)
        dialog.setMinimumDuration(0)
        dialog.setAutoClose(False)
        dialog.canceled.connect(stop.set)
        dialog.show()
        state = []

        def update(i, n, label):
            state[:] = [i, n, label]

        future = self.scanner.submit(operation, stop, update)
        try:
            while not future.done():
                QApplication.processEvents()
                if dialog.wasCanceled():
                    stop.set()
                if state and not stop.is_set():
                    i, n, label = state[:]
                    dialog.setRange(0, n)
                    dialog.setValue(i)
                    dialog.setLabelText(f"{title}   {i + 1}/{n}   {label}")
                time.sleep(0.025)
            if stop.is_set():
                return None
            return future.result()
        except Cancelled:
            return None
        except Exception as e:
            logging.exception("Analysis")
            self.warn(str(e))
        finally:
            dialog.close()
            dialog.deleteLater()

    def ai_menu(self):
        if not self.fileset:
            return self.status.setText("Import videos first")
        menu = QMenu(self)
        for label, fn in [
            ("Auto Pilot", self.autopilot),
            ("Cumshot finder", self.find_moments),
            *([("Last matches", self.review_matches)] if self.matches else []),
            ("Find highlights in this video", lambda: self.search(True)),
            ("Search videos by description", lambda: self.search(False)),
            ("Check queue for duplicates", self.check_duplicates),
            ("Save shuffled project variants", self.variants),
            ("Speed ramp selected clips", self.ramp),
        ]:
            menu.addAction(label, fn)
        menu.exec(self.cursor().pos())

    def find_moments(self):
        if not self.path:
            return
        d = QDialog(self)
        d.setWindowTitle("Cumshot finder • Stashtag")
        form = QFormLayout(d)
        source = combo(["Current video", "All imported videos"])
        tail = combo(
            [
                "Full video",
                "Last 30 seconds",
                "Last minute",
                "Last 3 minutes",
                "Last 5 minutes",
            ]
        )
        fps = combo(["1 frame/s", "2 frames/s", "4 frames/s"], 1)
        form.addRow("Source", source)
        form.addRow("Scan range", tail)
        form.addRow("Sampling", fps)
        fields = {}
        for key, label, default, maximum, step in [
            ("threshold", "Minimum score", 0.4, 0.99, 0.05),
            ("minimum", "Minimum match (s)", 0.5, 30, 0.25),
            ("gap", "Merge gaps up to (s)", 1, 30, 0.25),
            ("before", "Seconds before", 3, 120, 0.5),
            ("after", "Seconds after", 2, 120, 0.5),
        ]:
            field = QDoubleSpinBox()
            field.setRange(0.01 if key == "threshold" else 0, maximum)
            field.setSingleStep(step)
            field.setValue(default)
            fields[key] = field
            form.addRow(label, field)
        form.addRow(
            QLabel(
                "Local CPU scan • scores are suggestions, not certainty.\nHigher thresholds return fewer candidates."
            )
        )
        if not confirm(d, form):
            return
        if not moments.MODEL.is_file():
            if (
                QMessageBox.question(
                    self,
                    "Download Stashtag?",
                    "Download the optional 352 MB ONNX model from Hugging Face (cc1234/stashtag_onnx)? Only the model is downloaded. Videos stay local. Future scans work offline.",
                    QMessageBox.Yes | QMessageBox.No,
                    QMessageBox.No,
                )
                != QMessageBox.Yes
            ):
                return
            if not self.task("Downloading Stashtag", moments.install):
                return
        opts = {k: round(v.value() * 1000) for k, v in fields.items()}
        opts.update(
            threshold=fields["threshold"].value(),
            fps=[1, 2, 4][fps.currentIndex()],
            tail=[0, 30000, 60000, 180000, 300000][tail.currentIndex()],
        )
        paths = self.fileset.copy() if source.currentIndex() else [self.path]
        result = self.task(
            "Scan progress (%)",
            lambda stop, progress: moments.scan(paths, opts, stop, progress),
        )
        if not result:
            return
        self.matches, failed = result
        if not self.matches:
            return QMessageBox.information(
                self,
                "Scan complete",
                f"No matches at this score. Skipped files: {len(failed)}. Try a lower threshold or more frames per second.",
            )
        self.review_matches(len(failed))

    def review_matches(self, failed=0):
        d = QDialog(self)
        d.setWindowTitle("Review matches")
        layout = QVBoxLayout(d)
        layout.addWidget(
            QLabel(
                f"{len(self.matches)} candidates • {failed} skipped files • Ctrl / Shift to select"
            )
        )
        items = QListWidget()
        items.setSelectionMode(QAbstractItemView.ExtendedSelection)
        for score, path, t, a, b in self.matches:
            items.addItem(
                f"{score:.3f}    {stamp(t)}    {Path(path).name}    [{stamp(a)} – {stamp(b)}]"
            )
        items.setCurrentRow(0)
        items.itemDoubleClicked.connect(lambda *_: d.accept())
        layout.addWidget(items)
        row(
            layout,
            button("Close", d.reject),
            None,
            button("Jump to match", d.accept),
            button("Add selected", lambda: d.done(2), True),
        )
        d.resize(710, 410)
        action = d.exec()
        if action == 1 and items.currentRow() >= 0:
            _, path, t, a, b = self.matches[items.currentRow()]
            self.remember()
            self.index = self.fileset.index(path)
            self.done = False
            self.load(path, "review", [a, a, b])
        elif action == 2:
            selected = [
                self.matches[i.row()]
                for i in sorted(items.selectedIndexes(), key=lambda i: i.row())
            ]
            seen = {tuple(c) for c in self.clips}
            extra = []
            for _, p, t, a, b in selected:
                if (p, a, b) not in seen:
                    extra.append(Clip([p, a, b], ("center", t)))
                    seen.add((p, a, b))
            if extra:
                self.replace_queue(self.clips + extra, len(self.clips))
            self.status.setText(f"{len(extra)} ranges added. Existing ranges kept.")

    def search(self, highlight):
        query = ""
        if not highlight:
            query, ok = QInputDialog.getText(
                self,
                "Visual search",
                "Describe an image in English, e.g. crowd at night",
            )
            if not ok or not query.strip():
                return
        paths = [self.path] if highlight else self.fileset.copy()
        result = self.task(
            "Finding moments",
            lambda stop, progress: analysis_tools.rank(
                paths, dict(query=query, motion=80, sound=65), stop, progress
            ),
        )
        if not result:
            return
        ranked, failed = result
        picks = []
        for item in ranked:
            if all(p[1] != item[1] or abs(p[2] - item[2]) > 2000 for p in picks):
                picks.append(item)
            if len(picks) == 40:
                break
        names = [
            f"{i + 1}   {Path(p).name}    {stamp(t)}"
            for i, (_, p, t, _, _) in enumerate(picks)
        ]
        choice, ok = QInputDialog.getItem(
            self,
            "Ranked matches",
            f"Jump to a result • {len(failed)} skipped",
            names,
            0,
            False,
        )
        if ok:
            _, path, t, d, _ = picks[names.index(choice)]
            self.remember()
            self.index = self.fileset.index(path)
            self.done = False
            self.load(path, "review", [t, max(0, t - 1500), min(t + 1500, d)])

    def autopilot(self):
        d = QDialog(self)
        d.setWindowTitle("Auto Pilot")
        form = QFormLayout(d)
        fields = {}
        for key, label, default, low, high in [
            ("target", "Target seconds", 600, 1, 86400),
            ("min", "Minimum source seconds", 3, 1, 600),
            ("max", "Maximum source seconds", 6, 1, 600),
            ("limit", "Clips per source", 3, 1, 500),
            ("motion", "Motion weight", 80, 0, 100),
            ("sound", "Audio weight", 65, 0, 100),
            ("slow", "Chance of 0.5× (%)", 0, 0, 100),
            ("variants", "Versions", 1, 1, 10),
        ]:
            field = QSpinBox()
            field.setRange(low, high)
            field.setValue(default)
            fields[key] = field
            form.addRow(label, field)
        for key, label in [
            ("dedup", "Avoid similar shots"),
            ("shuffle", "Smart shuffle"),
        ]:
            field = QCheckBox(label)
            field.setChecked(True)
            fields[key] = field
            form.addRow(field)
        transition = combo(TRANSITIONS)
        form.addRow("Export transition", transition)
        if not confirm(d, form):
            return
        opts = {
            k: (v.value() if isinstance(v, QSpinBox) else v.isChecked())
            for k, v in fields.items()
        }
        for k in ("target", "min", "max"):
            opts[k] *= 1000
        if opts["min"] > min(opts["target"], opts["max"]):
            return self.warn("Check minimum and target durations.")
        paths = self.fileset.copy()
        result = self.task(
            "Auto Pilot",
            lambda stop, progress: analysis_tools.rank(paths, opts, stop, progress),
        )
        if not result:
            return
        ranked, failed = result
        versions = []
        for i in range(opts["variants"]):
            batch = [
                Clip([p, a, b], ("center", t), rate)
                for p, a, b, t, rate in analysis_tools.generate(ranked, opts, i)
            ]
            if batch:
                versions.append(smart_order(batch) if opts["shuffle"] else batch)
        if not versions:
            return self.warn("No clips fit. Reduce the minimum length.")
        first = versions[0]
        if (
            QMessageBox.question(
                self,
                "Auto Pilot",
                f"Replace the queue with {len(first)} clips ({stamp(sum(map(playback_ms, first)))})? {len(failed)} sources skipped. Ctrl+Z restores the queue.",
            )
            != QMessageBox.Yes
        ):
            return
        self.transition_index = transition.currentIndex()
        self.replace_queue(first)
        if len(versions) > 1:
            self.save_variants(versions)

    def variants(self):
        if len(self.clips) < 2:
            return self.status.setText("Add two or more clips first.")
        n, ok = QInputDialog.getInt(
            self, "Project variants", "Number of shuffled copies", 3, 1, 20
        )
        if ok:
            versions = []
            for _ in range(n * 10):
                items = smart_order(self.clips)
                if items not in versions:
                    versions.append(items)
                if len(versions) == n:
                    break
            self.save_variants(versions)

    def save_variants(self, versions):
        directory = QFileDialog.getExistingDirectory(self, "Save project copies")
        if not directory:
            return
        try:
            folder = Path(tempfile.mkdtemp(prefix="Compilation-", dir=directory))
            for i, clips in enumerate(versions):
                data = self.project()
                data.update(
                    clips=clips,
                    rates=list(map(clip_rate, clips)),
                    anchors=[getattr(c, "anchor", None) for c in clips],
                )
                save(folder / f"Version-{i + 1}.cmaker", data)
            self.status.setText(f"Saved {len(versions)} projects in {folder.name}")
        except OSError as e:
            self.warn(str(e))

    def check_duplicates(self):
        if len(self.clips) < 2:
            return self.status.setText("Add two or more clips first")
        clips = self.clips.copy()
        pairs = self.task(
            "Comparing clips",
            lambda stop, progress: analysis_tools.duplicates(clips, stop, progress),
        )
        if pairs is None:
            return
        if not pairs:
            return self.status.setText("No likely duplicates found")
        self.queue.clearSelection()
        for a, b, score in pairs:
            self.queue.item(b).setSelected(True)
        QMessageBox.information(
            self,
            "Review possible duplicates",
            "Later matches selected. Review before removing.\n"
            + "\n".join(
                f"#{a + 1} and #{b + 1}   {score:.1%} similarity"
                for a, b, score in pairs[:20]
            ),
        )

    def analyze_current(self):
        if not self.duration:
            return
        gen = self.generation
        path = self.path
        flag = self.analysis_stop

        def analyze():
            try:
                result = analysis_tools.analyze(path, flag)
                if not flag.is_set():
                    self.events.analysis.emit(gen, result)
            except Cancelled:
                pass
            except Exception:
                logging.exception("Analysis failed")
                if not flag.is_set():
                    self.events.analysis.emit(gen, None)

        self.pool.submit(analyze)

    def show_analysis(self, gen, data):
        if gen != self.generation:
            return
        self.strip.stats = data
        if data is not None:
            self.strip.active = np.flatnonzero(
                (data["motion"] > 0.13) | (data["audio"] > 0.12)
            )
        self.strip.update()
        if data is None:
            self.status.setText("Cannot read activity for this source")
        else:
            self.status.setText(
                f"{len(data['cuts'])} scene cuts • orange ticks   /   blue bars = queued ranges"
            )

    def next_scene(self):
        if self.strip.stats is None:
            if not self.activity.isChecked():
                self.activity.setChecked(True)
            else:
                self.analyze_current()
            return self.status.setText("Analyzing scenes…")
        target = next(
            (
                int(i) * 250
                for i in self.strip.stats["cuts"]
                if i * 250 > self.player.position() + 100
            ),
            None,
        )
        if target is None:
            return self.status.setText("No further cuts detected")
        self.player.setPosition(target)

    def quiet_skip(self):
        data = self.strip.stats
        if (
            data is None
            or self.mode != "review"
            or self.loop.isChecked()
            or not self.quiet.isChecked()
            or not self.player.isPlaying()
        ):
            return
        i = self.player.position() // 250
        if i < 0 or i + 5 >= len(data["audio"]):
            return
        if data["motion"][i] > 0.13 or data["audio"][i] > 0.12:
            return
        idx = self.strip.active
        j = int(idx.searchsorted(i))
        if j < len(idx) and idx[j] - i >= 5:
            self.player.setPosition(int(idx[j] - 1) * 250)

    def slow_dialog(self):
        i = self.queue.currentRow()
        if i < 0:
            return self.status.setText("Select a queued clip first.")
        if self.mode == "edit":
            return self.status.setText("Update the clip or return to review first.")
        self.player.pause()
        d = QDialog(self)
        d.setWindowTitle("Slow motion")
        form = QFormLayout(d)
        scope = combo([f"Selected clips ({len(self.selected_rows())})", "All clips"])
        speed = combo(
            ["1×   Normal", "0.75×", "0.5×", "0.25×"],
            RATES.index(clip_rate(self.clips[i])),
        )
        form.addRow("Apply to", scope)
        form.addRow("Speed", speed)
        form.addRow(QLabel("Applies to queue preview and export."))
        if confirm(d, form):
            self.change_rate(
                i,
                RATES[speed.currentIndex()],
                scope.currentIndex() == 1,
                self.selected_rows(),
            )

    def change_rate(self, index, rate, all_clips=False, rows=None):
        if rate not in RATES:
            return
        if self.mode != "review":
            self.resume()
        self.checkpoint()
        for i, c in enumerate(self.clips):
            if all_clips or i in (rows or [index]):
                self.clips[i] = Clip(c, getattr(c, "anchor", None), rate)
        self.redraw(index)
        self.autosave()
        self.status.setText(f"Clip speed saved in queue   {rate:g}×")

    def bulk_dialog(self):
        if not self.clips:
            return self.status.setText("Add clips first")
        if self.mode == "edit":
            return self.status.setText("Update the clip or return to review first.")
        self.player.pause()
        count = sum(bool(getattr(c, "anchor", None)) for c in self.clips)
        d = QDialog(self)
        d.setWindowTitle("Bulk edit A/B")
        f = QFormLayout(d)
        scope = combo(
            [
                f"Auto A/B only ({count})",
                f"All clips ({len(self.clips)})",
                "Selected clips",
            ]
        )
        operation = combo(["Set duration", "Extend by", "Shorten by"])
        seconds = QDoubleSpinBox()
        seconds.setRange(0.1, 3600)
        seconds.setDecimals(1)
        seconds.setValue(self.seconds.value())
        seconds.setSuffix(" s")
        f.addRow("Apply to", scope)
        f.addRow("Action", operation)
        f.addRow("Time", seconds)
        f.addRow(
            QLabel(
                "All clips includes manual selections and older projects.\nCentered clips keep their anchor. Others keep A.\nCtrl+Z undoes the entire change."
            )
        )
        if confirm(d, f):
            self.bulk(
                scope.currentIndex() != 0,
                operation.currentIndex(),
                round(seconds.value() * 1000),
                self.selected_rows() if scope.currentIndex() == 2 else None,
            )

    def bulk(self, include_all, op, ms, rows=None):
        updated = self.clips.copy()
        changed = skipped = 0
        unknown = list(
            dict.fromkeys(
                c[0]
                for c in self.clips
                if (include_all or getattr(c, "anchor", None))
                and c[0] not in self.lengths
            )
        )
        if unknown:
            progress = QProgressDialog(
                "Checking source lengths…", "Cancel", 0, len(unknown), self
            )
            progress.setWindowModality(Qt.WindowModal)
            progress.setMinimumDuration(0)
            try:
                for i, path in enumerate(unknown):
                    progress.setValue(i)
                    future = self.pool.submit(probe, path)
                    while not future.done():
                        QApplication.processEvents()
                        if progress.wasCanceled():
                            return
                        threading.Event().wait(0.02)
                    try:
                        self.lengths[path] = round(future.result()[2] * 1000)
                    except Exception:
                        logging.warning("Cannot check %s", path)
                    if progress.wasCanceled():
                        return
            finally:
                progress.close()
        for i, c in enumerate(self.clips):
            path, a, b = c
            anchor = getattr(c, "anchor", None)
            if rows is not None and i not in rows:
                continue
            if not include_all and not anchor:
                continue
            end = self.lengths.get(path, 0)
            size = [ms, b - a + ms, b - a - ms][op]
            if size <= 0 or end <= a or not Path(path).is_file():
                skipped += 1
                continue
            start = (
                max(0, min(anchor[1] - size // 2, end - size))
                if anchor and anchor[0] == "center"
                else a
            )
            stop = min(end, start + size)
            if (start, stop) != (a, b):
                updated[i] = Clip([path, start, stop], anchor, clip_rate(c))
                changed += 1
        if changed:
            if self.mode == "preview":
                self.resume()
            self.checkpoint()
            self.clips = updated
            self.redraw(self.queue.currentRow())
            self.autosave()
        self.status.setText(
            f"{changed} clips changed, {skipped} skipped. Ctrl+Z to undo."
            if changed
            else f"No clips changed. {skipped} skipped. Check scope and duration."
        )

    def shuffle(self):
        self.modify(
            lambda _: self.clips.__setitem__(slice(None), smart_order(self.clips))
        )

    def show_clip(self, i, mode):
        self.remember()
        self.selected = i
        self.queue.setCurrentRow(i)
        path, a, b = self.clips[i]
        self.load(path, mode, [a, a, b])

    def preview(self, all_clips):
        i = 0 if all_clips else self.queue.currentRow()
        if 0 <= i < len(self.clips):
            self.last = len(self.clips) - 1 if all_clips else i
            self.show_clip(i, "preview")

    def edit(self):
        i = self.queue.currentRow()
        if i >= 0:
            self.show_clip(i, "edit")

    def update_clip(self):
        if self.mode != "edit" or not self.duration:
            return
        self.checkpoint()
        self.clips[self.selected] = Clip(
            [self.path, self.a, self.b], None, clip_rate(self.clips[self.selected])
        )
        self.redraw(self.selected)
        self.resume()
        self.autosave()

    def project(self):
        self.remember()
        return dict(
            version=1,
            transition_index=self.transition_index,
            files=self.fileset,
            index=self.index,
            clips=self.clips,
            rates=[clip_rate(c) for c in self.clips],
            anchors=[getattr(c, "anchor", None) for c in self.clips],
            states=self.states,
            done=self.done,
        )

    def autosave(self):
        try:
            save(
                AUTO,
                dict(
                    self.project(),
                    saved_path=str(self.project_path) if self.project_path else None,
                ),
            )
        except OSError as e:
            self.status.setText("Recovery save failed: " + str(e))

    def track(self, path):
        self.cfg["recent"] = (
            [str(path)] + [p for p in self.cfg.get("recent", []) if p != str(path)]
        )[:8]
        save(CONFIG, self.cfg)

    def recent(self):
        menu = QMenu(self)
        for path in self.cfg.get("recent", []):
            menu.addAction(path, lambda p=path: self.open_project(Path(p)))
        if menu.isEmpty():
            self.status.setText("No saved projects yet")
        else:
            menu.exec(self.cursor().pos())

    def quick_save(self):
        if self.project_path is None:
            return self.save_as()
        self.write_project(self.project_path)

    def write_project(self, p):
        try:
            save(p, self.project())
            self.project_path = p
            self.status.setText("Saved " + p.name)
            self.track(p)
            self.autosave()
        except OSError as e:
            self.warn(str(e))

    def save_as(self):
        path = QFileDialog.getSaveFileName(
            self, "Save project", "Compilation.cmaker", "Project (*.cmaker)"
        )[0]
        if path:
            p = Path(path)
            if p.suffix.lower() != ".cmaker":
                return self.warn("Use a .cmaker filename.")
            self.write_project(p)

    def open_dialog(self):
        p = QFileDialog.getOpenFileName(self, "Open project", "", "Project (*.cmaker)")[
            0
        ]
        if p:
            self.open_project(Path(p))

    def open_project(self, p):
        try:
            obj = json.loads(p.read_text("utf8"))
            files = obj["files"]
            i = obj["index"]
            states = obj["states"]
            clips = obj["clips"]
            if (
                obj["version"] != 1
                or not isinstance(files, list)
                or not isinstance(clips, list)
                or not isinstance(i, int)
                or not 0 <= i < max(1, len(files))
            ):
                raise ValueError("Invalid project")
            paths = set(files)
            if any(
                not Path(f).is_absolute() or Path(f).suffix.lower() not in FORMATS
                for f in files
            ):
                raise ValueError("Invalid source")
            for path, a, b in clips:
                if (
                    path not in paths
                    or type(a) != int
                    or type(b) != int
                    or not 0 <= a < b
                ):
                    raise ValueError("Invalid clip")
            for path, (pos, a, b) in states.items():
                if (
                    path not in paths
                    or any(type(t) != int or t < 0 for t in (pos, a, b))
                    or a >= b
                ):
                    raise ValueError("Invalid markers")
            anchors = obj.get("anchors", [None] * len(clips))
            if len(anchors) != len(clips):
                raise ValueError("Invalid Auto A/B data")
            for anchor in anchors:
                if anchor is not None and (
                    len(anchor) != 2
                    or anchor[0] not in ("center", "start")
                    or type(anchor[1]) != int
                    or anchor[1] < 0
                ):
                    raise ValueError("Invalid anchor")
            rates = obj.get("rates", [1.0] * len(clips))
            if (
                not isinstance(rates, list)
                or len(rates) != len(clips)
                or any(type(r) not in (int, float) or r not in RATES for r in rates)
            ):
                raise ValueError("Invalid clip speed")
            clips = [
                Clip(c, anchor, rate) for c, anchor, rate in zip(clips, anchors, rates)
            ]
            self.reset()
            target = Path(obj.get("saved_path") or "") if p == AUTO else p
            if (
                target.is_absolute()
                and target.suffix.lower() == ".cmaker"
                and target.is_file()
            ):
                self.project_path = target
            self.transition_index = (
                obj.get("transition_index", 0)
                if obj.get("transition_index", 0) in range(5)
                else 0
            )
            self.fileset = files
            self.index = i
            self.states = states
            self.clips = clips
            self.redraw()
            self.resume()
            self.done = obj.get("done", False)
            if p != AUTO:
                self.track(p)
            missing = sum(not Path(f).is_file() for f in files)
            if missing:
                self.status.setText(f"{missing} sources missing. Use Relink source.")
        except Exception as e:
            self.warn("Cannot open project: " + str(e))

    def relink(self):
        old = next((x for x in self.fileset if not Path(x).is_file()), None)
        if not old:
            return self.status.setText("All sources found.")
        new = QFileDialog.getOpenFileName(
            self,
            "Locate " + Path(old).name,
            "",
            "Videos (" + " ".join("*" + x for x in FORMATS) + ")",
        )[0]
        if not new:
            return
        self.remember()
        self.matches = []
        self.fileset[self.fileset.index(old)] = new
        if old in self.states:
            self.states[new] = self.states.pop(old)
        self.clips = [
            Clip([new, c[1], c[2]], getattr(c, "anchor", None), clip_rate(c))
            if c[0] == old
            else c
            for c in self.clips
        ]
        self.lengths.pop(old, None)
        self.undo.clear()
        self.redo.clear()
        self.redraw()
        self.resume()
        self.autosave()

    def export_dialog(self):
        if not self.clips or self.job:
            return
        self.player.pause()
        d = QDialog(self)
        d.setWindowTitle("Export compilation")
        f = QFormLayout(d)
        f.setVerticalSpacing(4)
        preset = combo(["Fast", "Balanced", "High Quality"], 1)
        codec = combo(["H.264", "H.265"])
        height = combo(["720", "1080", "1440", "2160"], 1)
        fps = combo(["24", "25", "30", "50", "60"], 2)
        ext = combo(["mp4", "mkv"])
        for label, c in [
            ("Preset", preset),
            ("Codec", codec),
            ("Container", ext),
            ("Height • 16:9", height),
            ("Frames/sec", fps),
        ]:
            f.addRow(label, c)
        checks = {}
        for k, label in [
            ("gpu", "Use NVIDIA NVENC if available"),
            ("normalize", "Normalize audio"),
            ("fade", "Short audio fades"),
        ]:
            checks[k] = QCheckBox(label)
            f.addRow(checks[k])
        checks["gpu"].setChecked(True)
        transition = combo(TRANSITIONS, self.transition_index)
        for k, label in [
            ("crop", "Smart crop • follow motion (16:9)"),
            ("rife", "RIFE • smooth slow clips (Vulkan)"),
            ("restore", "Restore old clips (≤720p)"),
            ("swap", "Face swap • separate copy (external FaceFusion)"),
            ("sync", "Beat Sync • replace audio with music"),
        ]:
            checks[k] = QCheckBox(label)
            f.addRow(checks[k])
        enhance = combo(
            [
                "Off",
                "Fast • Lanczos",
                "Balanced • AnimeVideo 2×",
                "Ultra • Real-ESRGAN 4×",
            ]
        )
        enhance.setToolTip(
            "Fast cleans sources below 1080p without AI. Balanced uses a lighter animation model and may soften faces. Ultra uses x4plus. AI runs only when enlarging."
        )
        f.addRow("Enhancement", enhance)
        checks["restore"].setToolTip(
            "Reduce compression blocks and noise, then lightly sharpen before scaling. "
            "Applies to sources with a short side of 720 pixels or less. Requires re-encoding."
        )
        checks["sync"].toggled.connect(
            lambda on: transition.setCurrentIndex(0) if on else None
        )
        checks["sync"].toggled.connect(transition.setDisabled)
        length = combo(["0.1", "0.25", "0.5", "1"], 1)
        length.setEnabled(transition.currentIndex() > 0)
        checks["fade"].setDisabled(transition.currentIndex() > 0)
        transition.currentIndexChanged.connect(lambda i: length.setEnabled(i > 0))
        transition.currentIndexChanged.connect(
            lambda i: checks["fade"].setDisabled(i > 0)
        )
        f.addRow(
            QLabel(
                "AI uses temporary PNG frames. Check free disk space.\nBeat Sync trims cuts and replaces the original sound."
            )
        )
        f.addRow("Transition", transition)
        f.addRow("Duration (s)", length)
        if not confirm(d, f):
            return
        suffix = "." + ext.currentText()
        path = QFileDialog.getSaveFileName(
            self,
            "Export to new file",
            "Compilation" + suffix,
            "Video (*" + suffix + ")",
        )[0]
        if not path:
            return
        if not path.lower().endswith(suffix):
            path += suffix
        if Path(path).exists():
            return self.warn("Select a new filename. Existing files are protected.")
        options = dict(
            cross=transition.currentIndex() > 0,
            transition=["fade", "fade", "fadeblack", "wipeleft", "slideleft"][
                transition.currentIndex()
            ],
            overlap=float(length.currentText()),
            upscale=[None, "fast", "balanced", "ultra"][enhance.currentIndex()],
            preset=preset.currentText(),
            height=int(height.currentText()),
            fps=int(fps.currentText()),
            codec=["h264", "hevc"][codec.currentIndex()],
            **{k: c.isChecked() for k, c in checks.items()},
        )
        clips = self.clips.copy()
        if options["sync"]:
            music = QFileDialog.getOpenFileName(
                self, "Select music", "", "Music (*.mp3 *.wav *.flac *.m4a *.ogg *.aac)"
            )[0]
            if not music:
                return
            points = self.task(
                "Detecting beats",
                lambda stop, progress: analysis_tools.beats(music, stop),
            )
            if not points:
                return
            clips = sync_clips(clips, points, options["fps"])
            options["music"] = music
        if options["swap"]:
            if (
                QMessageBox.question(
                    self,
                    "FaceFusion • external installation required",
                    "Use only with consent from everyone involved. FaceFusion processes the largest face in each frame, which can change between people. Use single-person clips only.\n\nSelect a trusted FaceFusion installation, its Python interpreter and a source photo. Models may download on first use. Continue?",
                )
                != QMessageBox.Yes
            ):
                return
            files = []
            for title, mask in [
                ("Select FaceFusion script", "facefusion.py"),
                ("Select Python from your FaceFusion environment", "python.exe"),
                ("Select source photo", "*.png *.jpg *.jpeg"),
            ]:
                selected = QFileDialog.getOpenFileName(
                    self, title, "", f"File ({mask})"
                )[0]
                if not selected:
                    return
                files.append(selected)
            options["swap"] = files
        self.job = Export(clips, path, options, self.events.progress.emit)
        self.dialog = QProgressDialog("Checking sources…", "Cancel", 0, 100, self)
        self.dialog.setWindowTitle("Export")
        self.dialog.setWindowModality(Qt.WindowModal)
        self.dialog.setAutoClose(False)
        self.dialog.setMinimumDuration(0)
        self.dialog.canceled.connect(self.job.cancel)
        self.dialog.show()
        threading.Thread(target=self.worker).start()

    def worker(self):
        try:
            self.job.export()
            result = "Saved " + str(self.job.target)
            if self.job.o.get("swap"):
                from effects import swap_copy

                try:
                    result += " + " + swap_copy(self.job).name
                except Cancelled:
                    result += " • Face swap cancelled"
                except Exception as error:
                    logging.exception("FaceFusion failed")
                    result = (
                        "Export failed at FaceFusion. Original compilation saved at "
                        + str(self.job.target)
                        + "\n"
                        + str(error)
                    )
        except Cancelled:
            result = "Export cancelled"
        except Exception as e:
            logging.exception("Export failed")
            result = "Export failed: " + str(e)
        self.events.finished.emit(result)

    def progress(self, n, msg):
        if self.job and not self.job.stop.is_set():
            self.dialog.setLabelText(msg)
            self.dialog.setValue(n)

    def finished(self, msg):
        self.dialog.close()
        self.dialog.deleteLater()
        self.job = None
        if msg.startswith("Export failed"):
            self.warn(msg)
        else:
            self.status.setText(msg)

    def closeEvent(self, e):
        if self.job:
            self.job.cancel()
            e.ignore()
            return
        self.autosave()
        self.cancel_motion()
        self.analysis_stop.set()
        self.analysis_stop = threading.Event()
        self.strip.stats = None
        self.zoom_combo.setCurrentIndex(0)
        self.generation += 1
        self.epoch += 1
        self.player.stop()
        for executor in (self.pool, self.scanner, self.wave_pool):
            executor.shutdown(wait=False, cancel_futures=True)
        e.accept()


STYLE = """
QWidget{background:#15171b;color:#e5e9ef;font:13px 'Segoe UI'}
QLabel#brand{color:#70edc4;font-weight:700;letter-spacing:2px}
QPushButton,QComboBox,QKeySequenceEdit{background:#282c33;border:1px solid #373c45;border-radius:6px;padding:8px 10px}
QPushButton:hover{background:#39404b}
QPushButton:pressed{background:#47515b}
QPushButton#accent{background:#70edc4;color:#09241e;font-weight:700;border:none;padding:10px 14px}
QPushButton#accent:hover{background:#98ffdd}
QListWidget{background:#1b1e23;border:1px solid #31363e;border-radius:8px;outline:none}
QListWidget::item{padding:3px;border-bottom:1px solid #292e34}
QListWidget::item:selected{background:#25483f;color:#adffe5}
QSlider::groove:horizontal{background:#454b52;height:4px}
QSlider::handle:horizontal{background:#73ebc6;width:12px;margin:-4px 0;border-radius:6px}
"""
if __name__ == "__main__":
    logging.info("Starting Compilation Maker")
    qInstallMessageHandler(lambda level, ctx, message: logging.info("Qt %s", message))
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setStyleSheet(STYLE)
    window = Window()
    window.show()
    logging.info("Window ready")
    sys.exit(app.exec())
