# Compilation Maker 0.13.1 • Windows x64

Export > Enhancement is independent of the encoding preset. Off keeps the previous defaults. Fast reduces noise and block edges, sharpens lightly and uses Lanczos on sources with a short side below 1080 pixels. It needs no AI frame files. Restore and Fast never apply the cleanup twice. Balanced uses Real-ESRGAN AnimeVideo v3 2× only for sources below 1080p that fit inside the output at native size with room to enlarge. This animation model may smooth live footage. Ultra keeps x4plus for sources below the output height. Both AI options use Vulkan and temporary PNG files. Try Fast first for live footage.

In Export, enable Face swap, choose an export name, confirm and pick a PNG or JPEG portrait. The embedded Python runtime and fusion_libs run FaceFusion locally. Windows uses NVIDIA CUDA automatically with a suitable driver. If GPU setup or inference fails, it retries on CPU. NVENC is independent. CUDA libraries download from PyPI into data/cuda-ort-1.22.0 (1.73 GB download, keep at least 7 GB free plus video scratch space). Each package is SHA-256 checked. NVIDIA library terms are included with the downloaded packages. Extract into a new writable folder. To reuse downloaded models, copy only data/facefusion-3.3.2/.assets/models into the same relative location and optionally data/cuda-ort-1.22.0 from 0.12. FaceFusion checks older weights against the new release’s model hashes. Keep the two source folders separate. Download times are cumulative for this export. The bar and ETA refer to the current file or phase. Unknown file sizes show elapsed time and bytes. Content filter stops leave your normal compilation intact. No separate installation is needed. The first run downloads FaceFusion 3.7.1 from GitHub (SHA-256 verified) and its models into data/facefusion-3.7.1. Allow internet access, several GB free and time for processing. Model transfers use HTTPS. The portable build retains its existing ONNX Runtime 1.22.x and CUDA 12 packages. Start with a few seconds. See https://github.com/facefusion/facefusion and https://docs.facefusion.io/introduction/licenses for OpenRAIL-AS and individual model terms. Only use with everyone's consent. It selects the largest face per frame and can switch identities, so use single-person footage only. Review the separate -faceswap.mp4 file before sharing. The normal export is saved first and survives a failed swap. FaceFusion and its models are not bundled. Follow the upstream terms.

In Export, enable **Restore old clips (≤720p)** for noisy or blocky footage. This optional filter reduces block edges and noise, then sharpens gently before resizing or Real-ESRGAN. It skips sources whose shorter side exceeds 720 pixels. It forces re-encoding, leaves the preview and original files untouched and cannot recover missing detail.

Extract the full ZIP to a writable folder and double-click CompilationMaker.exe. Keep ai, models, fusion_libs, runtime and src together. The core application works offline. The optional detector requires a one-time download. Save a .cmaker project before moving from an older version, then open it here.

## Optional moment detection

Import a video and choose AI tools > Cumshot finder. Pick the current file or all imported videos. The first run asks before downloading the 352 MB Stashtag model from Hugging Face. The model stays in models/stashtag_model.onnx. The download is checked against SHA-256. No video, image, path or prompt is sent. Scans run locally on CPU with ONNX Runtime. No Stash installation or account is required.

Start with Last minute, 2 frames/s and a minimum score of 0.40. A score is a ranking signal, not a measured probability. For short events try 4 frames/s and a minimum match of 0.25 seconds. Results include three seconds before and two seconds after by default. Change these handles, the minimum duration and merge gap in the dialog. Jump to match loads the suggested A/B range from its start. Select multiple results with Ctrl or Shift and click Add selected. Ctrl+Z reverses the batch. AI tools > Last matches reopens the latest results during this session.

Scores are cached in data/index. Close the app and clear that folder to remove them. Accuracy on real target footage has not been benchmarked. False positives and missed events are possible. The optional model is a separate third-party download from https://huggingface.co/spaces/cc1234/stashtag_onnx at revision 405e5142560cf62b40fff29bea25f7dd1a823e9f. See src/moments.py for the pinned URL and checksum.

## Find clips quickly

Click the video to pause or play. Right-click skips. Use Activity to analyze the current video. Warm colors indicate louder audio or more movement. Orange marks indicate probable cuts and blue bars show saved clips. Next scene jumps to the following cut after analysis. Skip quiet jumps over low-motion, low-volume stretches in source review. It does not change saved clips. Timeline zoom goes up to 16× around the playhead.

Open AI tools for these actions.

* Auto Pilot scores moments locally with CLIP, motion and audio. Set target duration, source range length, per-video limit, motion and audio weights, optional duplicate filtering, shuffle, slow-motion probability, transition and version count. Accept the summary to replace the queue, then preview and edit. Ctrl+Z restores the previous queue. The target is a maximum before overlap and frame rounding. Too few distinct moments can produce a shorter result. Versions are project files, not rendered videos.
* Find highlights ranks moments in the current video. Visual search scans imported videos. Use short English descriptions such as “people dancing under blue lights”. Both functions sample images roughly every two seconds. Results are suggestions. Indexing uses the CPU and can take time on a large folder. Keep data/index to reuse results or delete it with the app closed.
* Check queue for duplicates compares three frames per clip and selects possible repeats for manual review. Similarity scores are not probabilities. Nothing is deleted automatically.
* Save shuffled project variants creates separate .cmaker files in a new folder. There can be fewer than requested when few distinct orders are possible.
* Speed ramp turns each selected range of at least 0.7 s into seven editable steps from 1× down to 0.25× and back. Use hard cuts. Ctrl+Z reverses this as one edit.

Use Ctrl-click or Shift-click in the queue for multiple clips. Remove, Duplicate, Slow motion and Bulk edit A/B support multi-selection. In Bulk edit choose Selected clips.

## Optional export processing

* Smart crop fills 16:9 using the center of motion. It can follow camera movement and does not identify a specific person. Check framing before exporting a large queue.
* RIFE 4.6 creates intermediate frames when a slowed clip needs more output frames than the source contains. Real-ESRGAN x4plus enhances sources lower than the target height before final scaling. Both require a working Vulkan driver and use temporary PNGs for the active clip. They are off by default. Start with a short clip and leave plenty of free disk space. Upscaling a long HD source can consume tens of gigabytes. Turn the options off if the driver or free space is insufficient.
* Beat Sync replaces the original audio with a local music file. It shortens cuts to nearby detected attacks, if available, using hard cuts. It leaves the queue unchanged. Pick music at least as long as your compilation. Short tracks are padded with silence. Preview plays the original clip audio and does not simulate export processing.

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


## Offline AI components

Rebuild instructions and pinned hashes are in src/package_ai.py and .github/workflows/windows.yml. The build downloads assets. The optional detector fetches its own model only after confirmation. The portable package also includes NumPy, ONNX Runtime and Hugging Face Tokenizers. See their licensing notices under runtime. The AI executables and models come from these projects.

* https://huggingface.co/Xenova/clip-vit-base-patch32
* https://github.com/openai/CLIP
* https://github.com/nihui/rife-ncnn-vulkan/releases/tag/20221029
* https://github.com/xinntao/Real-ESRGAN/releases/tag/v0.2.5.0

## Testing

The synthetic source suite in src/test_app.py checks playback controls, bulk edits, saving, recovery, motion analysis, multiple selection, beat sync, CLIP search, duplicate detection, Auto Pilot, cancellation, mixed video exports, silent sources and audio duration. Automated checks do not certify GPU acceleration, subjective quality or performance on long 4K videos.
