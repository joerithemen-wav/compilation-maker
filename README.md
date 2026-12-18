# Compilation Maker • 0.6 • Windows x64 preview

Extract the entire ZIP into a writable local folder and double-click CompilationMaker.exe. Keep the runtime and src folders beside the launcher. No installation or network connection is needed. This build is unsigned. Windows launch, hardware acceleration and real-time playback on an RTX 4080 still need confirmation.

## Review
 
Next Peak pauses at the next strong peak in the available waveform. Next Motion scans forward on demand at four samples per second for significant image changes, including cuts and camera movement. Click again to cancel. Scroll over the video or timeline for nominal frame steps. Enable Center with Auto A/B to place the selected duration around the current position. Smart Shuffle separates clips from the same source whenever possible.
 
Enable Auto A/B and choose a duration (0.1 to 3600 seconds). Click the green button or press A at the start. B is set automatically, stopping at the source end. Click again to add and advance. Drag either marker to fine tune. The setting is remembered.

Export supports hard cuts, crossfade, fade through black, wipe left and slide left. Lengths are rounded down to whole frames and limited to one third of the shorter adjoining clip. Effects appear only in the export.

Use the green button three times at the same spot. Click to set A, click again to set B and click once more to add the range and advance. Skip Clip skips a source without adding it, or jumps to the next range during queue playback.

Click the waveform under the thumbnails to seek to a sound peak. The waveform shows relative amplitude of the first audio track, generated locally in the background. Audio lets you pick an output device. No output means there is no detected playback device. No audio track means the source has no detected audio.

Drop files or a folder into the window. Folder scanning includes subfolders. Use Space to pause, click the filmstrip to seek, or drag either green handle. Press A and B to mark a range, then Enter to add it and advance. Shift+Enter stays on the same video and starts a fresh range at the last B. S skips, P goes back. Ctrl+Left or Right seeks five seconds. Shift+Left or Right seeks one second. Left and Right alone pause playback and step by a nominal frame using the reported frame rate. Variable-rate material and decoder seeking can differ from exact frame boundaries. F toggles fullscreen. Keys changes shortcuts.

Double-click a queue entry to play it. Edit and Update clip change a range. Drag entries to reorder. Ctrl+Z and Ctrl+Shift+Z undo and redo queue edits. Preview all plays the source ranges in sequence. Esc returns to review. Preview can pause briefly between files and does not simulate export effects.

## Projects and privacy
 
Ctrl+S asks for a filename once and then saves the project directly. Ctrl+Shift+S saves a new copy. Bulk edit A/B sets, extends or shortens queued ranges. Auto A/B only protects manual clips. Projects saved before 0.5 lack this information, so choose All clips to include them. Centered clips retain their anchor. Ranges stop at the source boundary and nonpositive durations are skipped. Ctrl+Z reverses the batch. Manual marker edits remove the Auto label. Export defaults to None (hard cut) with no inserted frames.

Save creates a .cmaker project containing absolute paths and times. Recovery automatically reopens the most recent session from data/recovery.json. Save before starting or opening another project. Relink source locates missing media one at a time. Use only one instance per extracted folder. The data folder holds recovery data, recent paths, debug.log and cached stills. Close the app before clearing this folder. Save a separate project first. Do not share the data folder with others.

## Export
 
Select a queue entry and click Slow motion. Pick 0.75×, 0.5× or 0.25× for that clip or the entire queue. Choose 1× to reset. The queue preview uses the saved speed. The player speed control only affects source review. Export stretches audio with pitch preservation and repeats frames where needed. A/B and bulk edits use source time. Queue duration includes speed changes before transition overlaps.

Choose a new output filename. Existing files are protected. Balanced, 1080p and 30 fps are the defaults. The output is 16:9 with padding for other aspect ratios, stereo AAC and H.264 or H.265. Missing audio becomes silence. NVIDIA encoding retries on CPU if encoding fails. Fast attempts stream copy on matching whole clips with compatible AAC and no effects. Trimmed ranges use re-encoding and are rounded to the output frame grid. Audio fades and short crossfades are optional. Crossfades shorten the final duration. Normalization uses a single pass per input range. Allow free disk space for temporary encoded video, uncompressed stereo audio and the final output. Cancellation cleans up temporary output after the active process stops. A running source probe may take up to 20 seconds to finish.

## Components and source

The launcher starts the bundled CPython 3.12.10 interpreter. The desktop UI uses native Qt 6.8.3 widgets through PySide6, with Qt Multimedia's FFmpeg backend for playback. Qt chooses available decode acceleration. The standalone FFmpeg and FFprobe processes handle export, probing and stills. Only a thumbnail of the next source is prefetched.

Application source and tests are in src. The GitHub workflow in .github/workflows/windows.yml documents assembly from upstream packages. Python is covered by runtime/LICENSE.txt. FFmpeg tools are from Gyan's 9.1 essentials build under GPLv3 (LICENSE). Qt, PySide6, Shiboken and Qt's separate dynamically loaded FFmpeg libraries retain their upstream licensing. See the included GPL and LGPL texts. Components may be replaced for modification and debugging.

* https://www.python.org/downloads/release/python-31210/
* https://download.qt.io/archive/qt/6.8/6.8.3/single/
* https://download.qt.io/official_releases/QtForPython/pyside6/PySide6-6.8.3-src/
* https://www.gyan.dev/ffmpeg/builds/
* https://ffmpeg.org/releases/
* https://github.com/joerithemen-wav/compilation-maker

## Validation

Linux offscreen tests use synthetic sources, including 350 hard links, rapid navigation, marker shortcuts, undo/redo, editing, reload, missing and corrupt files, export cancellation, CPU fallback, mixed orientations and frame rates, silent clips, crossfades, copy mode and 60-clip output. Duration comparisons do not verify lip sync or long 4K sessions. No successful Windows test is asserted here.
