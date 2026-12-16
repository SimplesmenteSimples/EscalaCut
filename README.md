# EscalaCut

**Automatic, script-guided footage breakdown for Adobe Premiere Pro.**

EscalaCut analyzes your raw takes, transcribes the speech, matches it against your script, and builds the breakdown directly in your current sequence — keeping the last valid take of each line, cutting silences, and flagging the exact moments where the spoken words diverge from the script.

> Built by a video editor, for video editors: the workflow rules come from real editing work, not from a spec sheet.

---

## Why

Breaking down footage (*decupagem*) is one of the slowest parts of editing. You watch every take, hunt for the version of each line that matches the script, discard false starts and repeated attempts, cut the silences, and only then does the real edit begin.

EscalaCut automates that first pass, guided by the script you already have.

## Features

- **Script-guided take organization (multi-clip, out of order)** — Analyze one or several clips/takes at once; EscalaCut discards tests and old retakes and assembles the cuts in the exact order of the script.
- **In-place breakdown** — Works directly in your current sequence, replacing only the raw clips on the main track and preserving everything else: standardized sequences, V2/V3 tracks, audio tracks, templates, and adjustment layers.
- **Silence-only mode** — A fast mode that only cuts silences, for when you don't have a script.
- **Mandatory silence cutting** — High-resolution RMS scan (10 ms) directly on the waveform, cutting silences below −38 dB lasting 0.30 s or more.
- **"Last valid take" rule** — Discards warm-ups, mid-sentence mistakes, repeated sub-phrases, and lines cut off by silence, always keeping the last valid version of each line.
- **Isolated transcription per speech island** — Each speech block is transcribed independently with Whisper `large-v3-turbo` (GPU FP16 when available), avoiding the suppression of final repetitions.
- **Script-divergence markers** — Red markers pinpoint the exact second in the timeline where the final speech diverges from the script; click in the panel to jump straight to that moment.
- **Self-explaining UI** — Every option and button has a built-in explanation (`?`) inside the panel.

## Installation (Windows)

EscalaCut is distributed as an official Adobe extension package (`.zxp`) — no `.bat` or `.ps1` scripts.

1. Download the latest `EscalaCut_x.x.zxp` from the [Releases](../../releases) page.
2. Install it with a free ZXP installer, such as the [aescripts + aeplugins ZXP Installer](https://aescripts.com/learn/zxp-installer/) or Anastasiy's Extension Manager, by dragging the `.zxp` file into it.
3. Restart Adobe Premiere Pro and open **Window > Extensions > EscalaCut**.
4. **First run on a new PC only:** click **"Install AI Engine"** at the top of the panel. It automatically sets up official signed Python 3.12, the integrated PyAV decoder, NVIDIA CUDA 12 acceleration (when an NVIDIA GPU is present), and the Whisper `large-v3-turbo` model in your local user folder (`%LOCALAPPDATA%\EscalaCut\runtime`) — no administrator privileges required. Optionally, you can point the panel to your own verified `ffmpeg.exe`. After this one-time setup, the configuration card disappears and the plugin is ready to use.

## How it works

```
Premiere Pro
└── CEP panel (HTML / CSS / JavaScript)        ← user interface
    └── ExtendScript host (index.jsx)          ← reads and edits the sequence
        └── Python engine (decupador_engine.py)
            ├── faster-whisper (large-v3-turbo) ← speech transcription
            ├── PyAV                            ← audio decoding
            └── RMS waveform scan               ← silence detection
```

1. You provide the script and select the raw clips in your sequence.
2. The Python engine transcribes each speech block and scans the waveform for silences.
3. The transcription is matched against the script to decide which take of each line survives — always the last valid one.
4. The ExtendScript host applies the cuts in place in your sequence and adds divergence markers where the speech doesn't match the script.

## Built with

- **Adobe CEP** panel — HTML, CSS, JavaScript
- **ExtendScript** — Premiere Pro host scripting
- **Python** — breakdown engine
- **[faster-whisper](https://github.com/SYSTRAN/faster-whisper)** — Whisper `large-v3-turbo` transcription, with NVIDIA CUDA acceleration when available
- **PyAV** — media decoding
- **NumPy** — waveform analysis

## Version history

Actively iterated based on real editing workflow needs:

- **v2.1** — Current release.
- **v1.6 – v2.0** — Earlier iterations, available in [Releases](../../releases).

## About the author

I'm **Lorenzo**, a video editor and Information & Communication Technologies undergraduate at the Federal University of Santa Catarina (UFSC), Brazil. I build tools for creative workflows — EscalaCut exists because I needed it in my own editing work.

- GitHub: [@SimplesmenteSimples](https://github.com/SimplesmenteSimples)


The plugin is full open source, modify as you want.
BUT
DO NOT Sell or Monetize in any way, the plugin is meant to be free.

## A note on AI

EscalaCut was designed, specified, tested, and iterated by me, based on my experience as a video editor. The code was generated with AI assistance under my direction. I'm currently studying and refactoring the codebase to deepen my own programming fundamentals — the product decisions, workflow rules, and quality bar are mine.
