import os, json, subprocess as sp, tempfile, logging, time, threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FLAGS = getattr(sp, "CREATE_NO_WINDOW", 0)


def tool(name):
    return str(ROOT / (name + ".exe")) if os.name == "nt" else name


def run(args, timeout=20):
    p = sp.run(
        args, stdout=sp.PIPE, stderr=sp.PIPE, creationflags=FLAGS, timeout=timeout
    )
    if p.returncode:
        raise ValueError(p.stderr.decode(errors="replace")[-600:])
    return p.stdout


def probe(path):
    if not Path(path).is_file():
        raise ValueError("Missing source: " + path)
    data = json.loads(
        run(
            [
                tool("ffprobe"),
                "-v",
                "error",
                "-protocol_whitelist",
                "file",
                "-show_streams",
                "-show_format",
                "-show_data_hash",
                "sha256",
                "-of",
                "json",
                path,
            ]
        )
    )
    streams = data["streams"]
    video = next(
        (
            x
            for x in streams
            if x["codec_type"] == "video"
            and not x.get("disposition", {}).get("attached_pic")
        ),
        None,
    )
    if not video:
        raise ValueError("No video: " + path)
    audio = next((x for x in streams if x["codec_type"] == "audio"), None)
    return video, audio, float(data["format"].get("duration", 0))


class Cancelled(Exception):
    pass


class Export:
    def __init__(self, clips, target, options, report):
        self.clips = clips
        self.target = Path(target)
        self.o = options
        self.report = report
        self.stop = threading.Event()
        self.process = None

    def cancel(self):
        self.stop.set()
        if self.process and self.process.poll() is None:
            self.process.kill()

    def check(self):
        if self.stop.is_set():
            raise Cancelled()

    def encode(self, args, name, start, span, duration):
        self.check()
        cmd = [
            tool("ffmpeg"),
            "-hide_banner",
            "-nostdin",
            "-v",
            "error",
            "-xerror",
            "-y",
            "-progress",
            "pipe:1",
            "-filter_complex_threads",
            "2",
            *args,
            name,
        ]
        logging.info("Export %s", cmd)
        with (
            tempfile.TemporaryFile() as err,
            sp.Popen(
                cmd, cwd=self.tmp, stdout=sp.PIPE, stderr=err, creationflags=FLAGS
            ) as p,
        ):
            self.process = p
            if self.stop.is_set():
                p.kill()
            for line in p.stdout:
                if line.startswith(b"out_time_us="):
                    try:
                        f = min(1, max(0, int(line.split(b"=")[1]) / 1e6 / duration))
                    except ValueError:
                        continue
                    value = start + span * f
                    self.report(
                        int(value * 100),
                        f"{name}    ETA {int((time.monotonic() - self.begin) * (1 - value) / max(0.001, value))}s",
                    )
            rc = p.wait()
            self.process = None
            self.check()
            if rc:
                err.seek(0)
                raise ValueError(
                    err.read().decode(errors="replace")[-1000:] or f"FFmpeg exited {rc}"
                )

    def publish(self, name):
        self.check()
        src = self.tmp / name
        if os.name == "nt":
            os.rename(src, self.target)
        else:
            os.link(src, self.target)

    def export(self):
        if self.target.exists():
            raise ValueError("Choose a new filename. Existing files are protected.")
        self.begin = time.monotonic()
        self.meta = {}
        for path, a, b in self.clips:
            self.check()
            if path not in self.meta:
                self.meta[path] = probe(path)
            if not 0 <= a < b or b > self.meta[path][2] * 1000 + 120:
                raise ValueError("Invalid range: " + path)
        with tempfile.TemporaryDirectory(dir=self.target.parent) as tmp:
            self.tmp = Path(tmp)
            self.out = "compiled" + self.target.suffix
            if self.copy_possible():
                try:
                    path, a, b = self.clips[0]
                    inputs = ["-i", path]
                    if len(self.clips) > 1:
                        # Only local paths, one escaped line per full source file.
                        lines = []
                        for f, _, _ in self.clips:
                            escaped = Path(f).resolve().as_posix().replace("'", "'\\''")
                            lines.append("file '" + escaped + "'")
                        (self.tmp / "copy.txt").write_text(
                            "\n".join(lines) + "\n", encoding="utf8"
                        )
                        inputs = [
                            "-protocol_whitelist",
                            "file",
                            "-f",
                            "concat",
                            "-safe",
                            "0",
                            "-i",
                            "copy.txt",
                        ]
                    self.encode(
                        [*inputs, "-map", "0:V:0", "-map", "0:a:0?", "-c", "copy"],
                        self.out,
                        0,
                        1,
                        sum(c[2] for c in self.clips) / 1000,
                    )
                    return self.publish(self.out)
                except ValueError:
                    logging.exception("Remux failed")
            self.render()
            self.publish(self.out)

    def copy_possible(self):
        if any(self.o.get(k) for k in ("crop", "rife", "upscale", "restore", "music")):
            return False
        if any(getattr(c, "rate", 1) != 1 for c in self.clips):
            return False
        o = self.o
        if o["preset"] != "Fast" or any(o[k] for k in ("fade", "normalize", "cross")):
            return False
        for path, a, b in self.clips:
            v, s, d = self.meta[path]
            if (
                a
                or abs(b - d * 1000) > 1
                or v["codec_name"] != o["codec"]
                or v["height"] != o["height"]
                or v["width"] != o["height"] * 16 // 9
                or v["avg_frame_rate"] != str(o["fps"]) + "/1"
                or not s
                or s["codec_name"] != "aac"
            ):
                return False
        signatures = set()
        for path, (v, s, d) in self.meta.items():
            if any(c in path for c in "\n\r"):
                return False
            if len(self.clips) > 1 and (
                not v.get("extradata_hash") or not s.get("extradata_hash")
            ):
                return False
            signatures.add(
                tuple(
                    track.get(k)
                    for track in (v, s)
                    for k in (
                        "index",
                        "time_base",
                        "extradata_hash",
                        "profile",
                        "pix_fmt",
                        "sample_rate",
                        "channels",
                        "start_time",
                    )
                )
            )
        return len(signatures) == 1

    def render(self):
        o = self.o
        fps = o["fps"]
        h = o["height"]
        w = h * 16 // 9
        rates = [getattr(c, "rate", 1) for c in self.clips]
        sizes = [
            max(1, round((b - a) * fps / (1000 * rate)))
            for (_, a, b), rate in zip(self.clips, rates)
        ]
        overlaps = [
            min(int(o.get("overlap", 0.25) * fps), a // 3, b // 3) if o["cross"] else 0
            for a, b in zip(sizes, sizes[1:])
        ] + [0]
        total = (sum(sizes) - sum(overlaps)) / fps
        done = 0
        manifest = []
        gpu = o["gpu"]
        quality = {"Fast": 25, "Balanced": 20, "High Quality": 16}[o["preset"]]
        for i, (path, a, b) in enumerate(self.clips):
            self.check()
            args = []
            filters = []
            before = overlaps[i - 1]
            after = overlaps[i]
            length = (sizes[i] - before) / fps

            self.stage = int(92 * done / total)
            input_count = 0

            def source(j, skip, frames, k):
                nonlocal input_count
                from effects import crop_filter, process_frames, ai_mode

                path, a, b = self.clips[j]
                v, s, _ = self.meta[path]
                d = frames / fps
                rate = rates[j]
                base = input_count
                input_count += 1
                start = a / 1000 + skip * rate / fps
                crop = crop_filter(self, path, start, d * rate, w, h)
                short = min(v["width"], v["height"])
                fast = o.get("upscale") == "fast" and short < 1080
                scaler = ":flags=lanczos" if fast else ""
                if fast or (o.get("restore") and short <= 720):
                    # Clean the original block grid before crop, AI processing or scaling.
                    crop = (
                        "deblock=filter=weak:block=8:alpha=0.07:beta=0.045:gamma=0.045:delta=0.045,"
                        "hqdn3d=3:2:4:3,unsharp=5:5:0.25:5:5:0," + crop
                    )
                vin = f"{base}:{v['index']}"
                scale_time = rate
                if (o.get("rife") and rate < 1) or (ai_mode(o, v)):
                    sequence, n = process_frames(
                        self, path, start, d * rate, frames, rate, k, crop
                    )
                    vin = f"{input_count}:v:0"
                    input_count += 1
                    crop = ""
                    scale_time = 1

                args.extend(
                    [
                        "-ss",
                        str(a / 1000 + skip * rate / fps),
                        "-t",
                        str(d * rate),
                        "-protocol_whitelist",
                        "file",
                        "-i",
                        path,
                    ]
                )
                if vin.endswith(":v:0"):
                    args.extend(
                        ["-framerate", str(n / d), "-start_number", "1", "-i", sequence]
                    )
                filters.append(
                    f"[{vin}]{crop}settb=AVTB,setpts=(PTS-STARTPTS)/{scale_time},scale=w='if(gt(dar,{w}/{h}),{w},max(2,trunc({h}*dar/2)*2))':h='if(gt(dar,{w}/{h}),max(2,trunc({w}/dar/2)*2),{h})'{scaler},setsar=1,pad={w}:{h}:(ow-iw)/2:(oh-ih)/2:black,fps={fps},tpad=stop_mode=clone:stop_duration=1,trim=end_frame={frames},format=yuv420p,settb=1/{fps},setpts=N,fps={fps}[v{k}]"
                )
                af = (
                    f"[{base}:{s['index']}]aresample=48000:async=1:first_pts=0"
                    if s
                    else "anullsrc=r=48000:cl=stereo"
                )
                if s and rate != 1:
                    af += (
                        ",atempo=0.5,atempo=0.5" if rate == 0.25 else f",atempo={rate}"
                    )
                if o["normalize"] and s:
                    af += ",loudnorm=I=-16:TP=-1.5:LRA=11"
                af += f",aformat=sample_rates=48000:channel_layouts=stereo,apad,atrim=end_sample={round(d * 48000)},asetpts=N/SR/TB"
                if o["fade"] and not o["cross"]:
                    fade = min(0.06, d / 3)
                    af += f",afade=t=in:d={fade},afade=t=out:st={d - fade}:d={fade}"
                filters.append(af + f"[a{k}]")

            source(i, before, sizes[i] - before, 0)
            if after:
                source(i + 1, 0, after, 1)
                filters.extend(
                    [
                        f"[v0][v1]xfade=transition={o.get('transition', 'fade')}:duration={after / fps}:offset={length - after / fps},format=yuv420p[v]",
                        f"[a0][a1]acrossfade=ns={round(after / fps * 48000)}[a]",
                    ]
                )
            tag = "" if after else "0"
            args += [
                "-filter_complex",
                ";".join(filters),
                "-map",
                f"[v{tag}]",
                "-map",
                f"[a{tag}]",
                "-t",
                str(length),
                "-c:a",
                "pcm_s16le",
                "-pix_fmt",
                "yuv420p",
                "-bf",
                "0",
            ]
            name = f"{i}.mkv"
            while True:
                codec = o["codec"]
                enc = (
                    [codec + "_nvenc", "-rc", "vbr", "-cq", str(quality), "-b:v", "0"]
                    if gpu
                    else [
                        ("libx264" if codec == "h264" else "libx265"),
                        "-preset",
                        "veryfast",
                        "-crf",
                        str(quality),
                        "-threads",
                        "4",
                    ]
                )
                try:
                    self.encode(
                        args + ["-c:v", *enc],
                        name,
                        0.92 * done / total,
                        0.92 * length / total,
                        length,
                    )
                    break
                except ValueError:
                    if not gpu:
                        raise
                    logging.exception("NVENC failed. Restarting on CPU")
                    gpu = False
                    self.o["gpu"] = False
                    return self.render()
            import shutil

            for folder in ("ai0", "ai1"):
                if (self.tmp / folder).exists():
                    shutil.rmtree(self.tmp / folder)
            manifest.append(f"file {name}\nduration {length:.9f}\n")
            done += length
        (self.tmp / "list.txt").write_text("".join(manifest), encoding="ascii")
        self.encode(
            [
                "-f",
                "concat",
                "-i",
                "list.txt",
                *(
                    [
                        "-protocol_whitelist",
                        "file",
                        "-i",
                        o["music"],
                        "-map",
                        "0:v",
                        "-map",
                        "1:a:0",
                        "-t",
                        str(total),
                    ]
                    if o.get("music")
                    else []
                ),
                "-c:v",
                "copy",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-af",
                "aresample=async=1:first_pts=0" + (",apad" if o.get("music") else ""),
            ],
            self.out,
            0.92,
            0.08,
            total,
        )
