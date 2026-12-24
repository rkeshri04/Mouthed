<div align="center">

  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="./assets/logo-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="./assets/logo-light.svg">
    <img src="./assets/logo-dark.svg" alt="Mouthed logo" width="112" height="112">
  </picture>

  <h1>Mouthed</h1>

  <p>
    <strong>Say it without a sound.</strong><br>
    A local, browser-based lip reader that turns silently mouthed English into text — zero training samples required.
  </p>

  <p>
    <a href="./LICENSE"><img src="https://img.shields.io/badge/License-PolyForm_Noncommercial_1.0.0-a5dcff?style=flat-square&labelColor=18181b" alt="License: PolyForm Noncommercial 1.0.0"></a>
    <img src="https://img.shields.io/badge/Use-Research_Only-ffc26b?style=flat-square&labelColor=18181b" alt="Research Only — No Commercial Use">
    <img src="https://img.shields.io/badge/Privacy-100%25_On--Device-f5f5f6?style=flat-square&labelColor=18181b" alt="100% On-Device">
    <img src="https://img.shields.io/badge/Language-English-d4d4d8?style=flat-square&labelColor=18181b" alt="Language: English">
    <img src="https://img.shields.io/badge/Runtime-ONNX_Runtime_Web-d4d4d8?style=flat-square&labelColor=18181b" alt="Runtime: ONNX Runtime Web">
  </p>

  <p>
    <a href="#demo">Demo</a>
    ·
    <a href="#features">Features</a>
    ·
    <a href="#quick-start">Quick Start</a>
    ·
    <a href="#benchmarks">Benchmarks</a>
    ·
    <a href="#credits-and-limits">Credits</a>
    ·
    <a href="#license">License</a>
  </p>

</div>

---

<div align="center">
  <img src="./assets/demo-home.png" alt="Mouthed landing screen with live lip mesh" width="100%">
  <p><sub>Idle view featuring the live wireframe lip mesh, minimal dark stage, and conversation sidebar.</sub></p>
</div>

## Demo

Every screenshot below was captured directly from Mouthed running locally in headless Chrome against the bundled [CREMA-D](https://github.com/CheyneyComputerScience/CREMA-D) sample clip — no mockups.

| Live lip tracking | Transcript output |
| :---: | :---: |
| <img src="./assets/demo-reading.png" alt="Mouthed zoomed in on lips with live mesh tracking" width="100%"> | <img src="./assets/demo-transcript.png" alt="Mouthed displaying transcribed sentence from the sample clip" width="100%"> |
| Zooms into the mouth region and highlights active landmarks while reading. | Types the decoded sentence (`I think I have a doctor's appointment`) with one-click copy. |

| Built-in benchmark view | Mobile layout |
| :---: | :---: |
| <img src="./assets/demo-accuracy.png" alt="Mouthed accuracy benchmarks panel" width="100%"> | <img src="./assets/demo-mobile.png" alt="Mouthed responsive mobile interface" width="220"> |
| Expandable **How well it works** panel inside the app sidebar. | Adapts cleanly to narrow viewports with the lip stage stacked above **Typed**. |

## Features

- **Speaker-independent:** Works on anyone in English with no enrollment or calibration samples.
- **100% on-device video:** Camera frames and video clips never leave your computer. Runs offline after the initial load (aside from the Geist web font and optional Claude reranking, which sends text only).
- **Live visual tracking:** Uses MediaPipe face landmarks to lock onto the mouth region and animate a real-time wireframe mesh and lip-aperture trace.
- **Interactive transcripts:** Tap any word in a decoded line to fix it, remove it, or save the corrected sentence into **My phrases**.
- **Custom phrase biasing:** Add frequent sentences or names in **My phrases** (no recording needed) to boost recognition accuracy.
- **Sample clip & local video support:** Test right away with the included CREMA-D clip or drop in any local video file (audio is ignored).
- **Optional Claude reranking:** Connect an Anthropic API key or your own Claude Code sign-in, and Claude picks the sentence that makes the most sense from the reader's guesses.
- **Zero-dependency launcher:** Starts from a single Python script (`start.py`) — no npm build step, and nothing to install unless you turn on Claude.

## Quick Start

> **Note:** Do not open `page/index.html` directly by double-clicking it — browsers block camera access and WebAssembly workers on `file://` URLs. Serve it locally with `start.py`.

### Prerequisites

- **Python 3** (3.9 or later; no `pip install` needed unless you turn on Claude)
- A modern desktop browser (**Chrome** or **Edge** recommended)

### Run locally

```bash
# Start the local server (opens your browser automatically)
python3 start.py
```

- **macOS:** Run `python3 start.py` in Terminal (or type `python3 `, drag `start.py` into Terminal, and press Enter).
- **Linux:** Run `python3 start.py`.
- **Windows:** Run `py start.py` or `python start.py`.

The app opens at `http://localhost:8765/`. Allow camera access to use live reading, or click **Try a sample clip** / **Use a video** to test without a webcam. Press `Ctrl+C` in the terminal to stop the server.

> First run loads and unpacks the ~250 MB local model files from `page/` into IndexedDB so subsequent starts are faster.

### Turn on Claude (optional)

Copy the settings file, then choose one of the two options below. `start.py` prints whether Claude is on.

```bash
cp .env.example .env
```

**Option A: API key.** Billed per use to your [Claude Console](https://platform.claude.com/settings/keys) account. Usually the faster option.

```bash
python3 -m pip install anthropic
# in .env:  CLAUDE_VIA=api  and  ANTHROPIC_API_KEY=your key
python3 start.py
```

**Option B: your own Claude Code sign-in.** Uses the [Claude Agent SDK](https://code.claude.com/docs/en/agent-sdk/overview) and counts towards your Claude plan's usage limits ([details](https://support.claude.com/en/articles/15036540-use-the-claude-agent-sdk-with-your-claude-plan)). Needs Python 3.10 or later.

```bash
python3 -m pip install claude-agent-sdk
claude auth login      # skip if Claude Code is already signed in
# in .env:  CLAUDE_VIA=claude-code
python3 start.py
```

Each sentence starts Claude Code afresh, which adds a second or more. Any `ANTHROPIC_API_KEY` is ignored in this mode. Claude Code runs with no tools, so it can't read files or run commands. This option is for running Mouthed yourself with your own account: Anthropic [doesn't allow](https://code.claude.com/docs/en/legal-and-compliance) apps to offer Claude sign-in or route other people's requests through a plan, so use an API key if you host or build on Mouthed.

Set `CLAUDE_MODEL` in `.env` to use another model (default: `claude-opus-5-6`).

With Claude on, the guessed sentences, your saved phrases, and the last few lines of conversation are sent to Claude as text. Video never is. Your key or sign-in is never sent to the browser. You can switch Claude off at any time under **Settings**.

## Benchmarks

Tested on **238 silent webcam clips** from three people the model had never seen, measuring exact full-sentence accuracy at normal speaking speed:

| Mode | Exact sentence accuracy |
| :--- | :---: |
| From **My phrases** (list of 50) | **96%** |
| Any sentence — right one in Claude's top 3 | **67%** |
| Any sentence — with Claude reranking | **56%** |
| Any sentence — standalone built-in reader | **37%** |

> **Note:** Without Claude, Mouthed runs the built-in reader alone (37% exact full-sentence accuracy in testing, vs. 56% with Claude reranking). The Claude figures were measured outside the app, so results may differ with the model you use. Browser speech recognition (**Listen to them**) may also be unavailable depending on your browser; you can always type what the other person said. One of the three test speakers was noticeably harder to read (39% with Claude vs. 68% and 62%).

## Tech Stack

<div align="left">
  <img src="https://img.shields.io/badge/JavaScript-ES_Modules-f7df1e?style=flat-square&logo=javascript&logoColor=black" alt="JavaScript">
  <img src="https://img.shields.io/badge/WebAssembly-ONNX_Runtime_Web-654ff0?style=flat-square&logo=webassembly&logoColor=white" alt="WebAssembly / ONNX Runtime Web">
  <img src="https://img.shields.io/badge/MediaPipe-Face_Landmarker-0097a7?style=flat-square" alt="MediaPipe Face Landmarker">
  <img src="https://img.shields.io/badge/Model-Auto--AVSR_(LRS3)-18181b?style=flat-square" alt="Auto-AVSR">
  <img src="https://img.shields.io/badge/Python_3-Local_Server-3776ab?style=flat-square&logo=python&logoColor=white" alt="Python 3">
</div>

## Project Structure

```text
Mouthed/
├── start.py          # Local HTTP server (http://localhost:8765) and Claude connection
├── .env.example      # Template for your Claude settings
├── README.md         # Project documentation
├── LICENSE           # PolyForm Noncommercial License 1.0.0 (research only)
├── assets/           # Theme-adaptive SVG logos and demo screenshots
└── page/
    ├── index.html    # App UI, lip-mesh renderer, and main controller
    ├── engine.js     # Face feature extraction and binary helpers
    ├── live.js       # Segment watcher and frame worker pool
    ├── reader.js     # Text cleanup, word scoring, and hypothesis merging
    ├── front.js      # Visual frontend Web Worker
    ├── worker.js     # Decoder Web Worker
    ├── sample.mp4    # Bundled CREMA-D sample video clip
    └── *.json / *.mjs / *.js  # Sharded model weights, vocab, MediaPipe & ONNX runtimes
```

## Credits and Limits

- **Lip-reading model:** [Auto-AVSR](https://github.com/mpc001/auto_avsr) trained on LRS3 (Ma et al., 2023) — **for non-commercial research use only**.
- **Everyday English priors:** SODA (Kim et al., 2023) — CC BY 4.0.
- **Sample clip:** CREMA-D (Cao et al., 2014) — Open Database License (ODbL).
- **Face tracking:** MediaPipe Face Landmarker.
- **In-browser inference:** ONNX Runtime Web.

> **Important:** English only. Good lighting and a steady head make a large difference. This is a learning and research project, **not a medical device** — never rely on it to call for help.

## License

Released under the **[PolyForm Noncommercial License 1.0.0](./LICENSE)** — source-available for **research, education, and noncommercial use only**. Commercial use is not permitted.

Third-party models, datasets, and runtimes remain subject to their respective licenses (see [LICENSE](./LICENSE#third-party-components)).

> Because this license prohibits commercial use, it is **source-available** rather than OSI-approved open source.
