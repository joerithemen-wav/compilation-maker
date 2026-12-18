import os, sys, json, logging, logging.handlers, hashlib, random, threading
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import subprocess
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


class Events(QObject):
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
        self.setFixedHeight(130)
        self.wave = b""
        self.message = ""
        self.pics = {}
        self.drag = None

    def paintEvent(self, e):
        p = QPainter(self)
        w = self.width()
        o = self.o
        d = max(o.duration, 1)
        p.fillRect(self.rect(), QColor("#101215"))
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
            for x in range(w):
                lo = x * len(self.wave) // w
                hi = max(lo + 1, (x + 1) * len(self.wave) // w)
                amp = int(22 * (max(self.wave[lo:hi]) / 128) ** 0.65)
                p.setPen(QColor("#69e6bf" if a <= x <= b else "#54666a"))
                p.drawLine(x, 104 - amp, x, 104 + amp)
        else:
            p.setPen(QColor("#aab7bf"))
            p.drawText(10, 109, self.message)
        p.fillRect(pos, 18, 2, 110, QColor("white"))
        p.end()

    def mousePressEvent(self, e):
        o = self.o
        x = e.position().x()
        scale = self.width() / max(o.duration, 1)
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
        t = max(0, min(o.duration, round(e.position().x() * o.duration / self.width())))
        if self.drag != "seek":
            o.mark(self.drag, t)
        o.player.setPosition(t)

    def mouseReleaseEvent(self, e):
        self.drag = None


class Window(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Compilation Maker 0.6")
        self.resize(1280, 790)
        self.setAcceptDrops(True)
        self.events = Events()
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

    def check_bounds(self):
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
        self.generation += 1
        self.project_path = None
        self.lengths = {}
        self.current_anchor = None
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
        self.clips.insert(row - int(row > start), self.clips.pop(start))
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
        self.modify(lambda i: self.clips.pop(i))

    def duplicate(self):
        self.modify(lambda i: self.clips.insert(i, self.clips[i].copy()))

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
        scope = combo([f"Selected clip {i + 1}", "All clips"])
        speed = combo(
            ["1×   Normal", "0.75×", "0.5×", "0.25×"],
            RATES.index(clip_rate(self.clips[i])),
        )
        form.addRow("Apply to", scope)
        form.addRow("Speed", speed)
        form.addRow(QLabel("Applies to queue preview and export."))
        if confirm(d, form):
            self.change_rate(i, RATES[speed.currentIndex()], scope.currentIndex() == 1)

    def change_rate(self, index, rate, all_clips=False):
        if rate not in RATES:
            return
        if self.mode != "review":
            self.resume()
        self.checkpoint()
        for i, c in enumerate(self.clips):
            if all_clips or index == i:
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
        scope = combo([f"Auto A/B only ({count})", f"All clips ({len(self.clips)})"])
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
                scope.currentIndex() == 1,
                operation.currentIndex(),
                round(seconds.value() * 1000),
            )

    def bulk(self, include_all, op, ms):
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
        transition = combo(
            [
                "None (hard cut)",
                "Crossfade",
                "Fade through black",
                "Wipe left",
                "Slide left",
            ]
        )
        length = combo(["0.1", "0.25", "0.5", "1"], 1)
        length.setEnabled(False)
        transition.currentIndexChanged.connect(lambda i: length.setEnabled(i > 0))
        transition.currentIndexChanged.connect(
            lambda i: checks["fade"].setDisabled(i > 0)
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
            preset=preset.currentText(),
            height=int(height.currentText()),
            fps=int(fps.currentText()),
            codec=["h264", "hevc"][codec.currentIndex()],
            **{k: c.isChecked() for k, c in checks.items()},
        )
        self.job = Export(self.clips.copy(), path, options, self.events.progress.emit)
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
