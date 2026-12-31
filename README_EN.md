<div align="center">

# ComfyUI-MiniMaxH3-PrefixStream

**Turn short MiniMax H3 clips into an editable long video with sound in ComfyUI.**

Extend picture and sound together. Use the storyboard to branch, retake, and loop clips, with presets that help keep texture, brightness, and voices consistent across long sequences.

[![License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Version](https://img.shields.io/badge/version-2.11.0-blue.svg)](https://github.com/knoic/ComfyUI-MiniMaxH3-PrefixStream/releases/tag/v2.11.0)

[What's new in v2.11.0](#whats-new) · [Anti-degradation](#anti-degradation) · [Sample exports](#demo) · [Quick start](#installation) · [简体中文](README.md)

![Generate an opening clip, continue, branch, and export a selected route on the PrefixStream storyboard](assets/readme/overview-en.gif)

*Storyboard walkthrough with simulated sailboat clips and progress indicators.*

</div>

---

<a id="whats-new"></a>

## What's new in v2.11.0

- **Seamless loop upgrades.** Same-scene loops use single-pass sampling guidance. Use `MiniMaxLoopTakeSelector` to rank loop takes and `MiniMaxClipBinLoopRefineDecode` to refine both sides of the seam. Export also smooths the audio at the loop point. [Loop and bridge controls](#tail-context)
- **Attention backend compatibility and performance.** Supports Comfy Kitchen INT8, SageAttention / SageAttention3, Sol-Attn, and H3-FastStream, among others. Two FlashAttention2 LSE kernel benchmarks ran **1.69×–1.73×** faster on an RTX 4080. [Backend matrix and benchmark setup](docs/ATTENTION_COMPAT_EN.md)
- **Timeline preview and export.** Fixes a playback freeze when seeking, writes MP4 exports atomically, and adds an FFmpeg fallback for disk-streamed exports on Windows. [Full changelog](CHANGELOG.md) · [Releases](https://github.com/knoic/ComfyUI-MiniMaxH3-PrefixStream/releases)

![Set tail context on the storyboard to close a loop or bridge across branches](assets/readme/tail-context-en.gif)

*Connect to the start of a target clip to set tail context for a loop or bridge.*

---

<a id="anti-degradation"></a>

## Anti-degradation for long continuations

Native Masked AV uses audio and video latents from the previous clip to generate the next one. Over repeated continuations, **Talking Head** anchors voice and appearance to references from the opening shot. **One-Take** adapts anchoring to camera moves and scene changes to reduce pullback toward earlier framing. Export joins the chosen route's audio and video latents before decoding them continuously with the VAEs, reducing seams from per-clip decoding. [Continuation presets](#presets)

**Benchmarks with matched prompts and seeds, v2.9.0 → v2.10.0**

| Run | Picture | Sound |
| :--- | :--- | :--- |
| **50-second talking head · 10 clips** | Mean luma `Y` measured **139.94** (opening clip **140.72**) | Quiet-pause whine metric `qTonHi` fell from **179.3 to 8.9 (−95.0%)** |
| **61.1-second One-Take · 12 clips** | Mean sharpness metric `LapPx` for clips 2–12 rose from **157.9 to 179.6 (+13.7%)** | Full-export whine metric `qTonHi` fell from **449.6 to 21.8 (−95.2%)** |

v2.11.0 uses this anti-degradation pipeline and completed a **51.21-second, 10-clip** talking-head regression run with H3-FastStream and a maximum prefix error of **0.0**. [Anti-degradation architecture and benchmarks](docs/ANTI_DEGRADATION_V210_EN.md) · [v2.11.0 regression results](CHANGELOG.md)

<a id="demo"></a>

### Sample exports

#### 50-second talking head across 10 clips (v2.9.0)

https://github.com/user-attachments/assets/c8e98a86-edb9-492b-bb87-0dc872cac9cd

One opening clip extended to **10 clips and 1,200 frames**. At **41 seconds**, watch the speaker bring her hand to her cheek across a clip boundary and listen to how the dialogue carries through. [v2.9.0 benchmark report](docs/ANTI_DEGRADATION_V29_EN.md)

<details>
<summary>Keyframe timeline for the 3-minute, 36-clip talking head (v2.8.0)</summary>

![Timeline of keyframes from all 36 clips in the three-minute talking-head export](assets/ref2v/talk3min-v28-timeline.jpg)

The full **4,320-frame** export starts with one clip followed by 35 continuations. The report includes every prompt and a two-sided retake experiment for a motion jump in Shot 18. [Download the original export (MP4, 90.5 MiB)](https://github.com/knoic/ComfyUI-MiniMaxH3-PrefixStream/releases/download/v2.8.0/HuangRong_3min.mp4) · [Case study](docs/TALK3MIN_V28_EN.md)

</details>

<details>
<summary>Historical benchmark data (v2.7.0 → v2.10.0)</summary>

#### 50-Second Talking Head Historical Progression (Shots 2–10 averages, same Shot 1, prompts & seeds)

The v2.9.0 sample recorded `prefix_max_err = 0.0` across the full chain.

| Version | `21D Exc` ↓ | Luma `Y` (Shot 1: 140.72) | Channel Drift `ch16` →0 | Vocal `HNR` ↑ | Pause Floor `nf10` ↓ | Clip `c99` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `v2.7.0` | 22.03% | 132.90 | +0.2017 | — | — | — |
| `v2.8.0` | 17.21% | 140.22 | +0.0061 | 6.36 dB | 0.00183 | 0 |
| **`v2.9.0`** | **15.91%** | **139.91** | **+0.0003** | **7.04 dB** | **0.00096** | **0** |

In **v2.10.0**, controlled 50s Talking Head runs (`Prod_v210r2_TH50`) further lower `corrD` from `0.0731` to `0.0701`, `mean_L2` from `0.0473` to `0.0465`, bring `seam_lat` from `1.0143` to `1.0107`, raise `HNR` to `7.28 dB`, lower `nf10` to `0.00074` (`-22.9%`), and cut quiet-pause tonal whine `qTonHi` by `95.0%` (`179.3 → 8.9`). On the full 1467-frame 61.1s 12-shot Steadicam One-Take run (`Prod_v210r2_OneTake_60s`), `S2–S12` mean `LapPx` rises from `157.9` to `179.6` (`+13.7%`; `S08 +48.0%`, `S10 +53.8%`), full-export `qTonHi` drops `95.2%` (`449.6 → 21.8`), and speaking-shot mean `qTonHi` drops `91.3%` (`2219.9 → 192.3`).

</details>

---

<a id="installation"></a><a id="-installation"></a>

## Quick Start

PrefixStream supports Windows and Linux. Install dependencies in the Python environment that runs ComfyUI.

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/knoic/ComfyUI-MiniMaxH3-PrefixStream.git
cd ComfyUI-MiniMaxH3-PrefixStream
pip install -r requirements.txt
```

1. Restart ComfyUI, drag in the [continuation workflow](examples/MiniMaxH3_PrefixStream_v1.0.json), and select your H3 model, text encoder, video VAE, and audio VAE. The example also uses VideoHelperSuite, KJNodes, and LayerStyle.
2. Create a storyboard project, select **Auto Continue**, and queue an opening prompt. When the first card appears, select it, describe the next action, and queue again.
3. Select the last clip, check that the blue line follows the intended route, and click **Export Only**. [First-clip setup and wiring](docs/USER_GUIDE_EN.md#first-clip)

<details>
<summary>More example workflows and wiring diagrams</summary>

| Workflow | Purpose |
| :--- | :--- |
| [`MiniMaxH3_PrefixStream_TwoPass.json`](examples/MiniMaxH3_PrefixStream_TwoPass.json) | Two-pass Mode 1 (recommended): full Pass 1 (`1→0`) + latent upscale + re-noised Pass 2 with auto-checkpointing & 3-stage switcher |
| [`MiniMaxH3_PrefixStream_TwoPass_TruncatedX0.json`](examples/MiniMaxH3_PrefixStream_TwoPass_TruncatedX0.json) | Two-pass Mode 2 (LBH / Spark-H3): `SplitSigmas(4)` `denoised_output` upscale + `ManualSigmas (0.9035→0.0)` joint AV refine |
| [`MiniMaxH3_PrefixStream_TwoPass_SplitWarmup.json`](examples/MiniMaxH3_PrefixStream_TwoPass_SplitWarmup.json) | Two-pass Mode 3 (continuous split / warmup swap): `SplitSigmas` + `DisableNoise` at `1.0×` with optional `pass2_model` swap |
| [`MiniMaxH3_Mask_Edit_SAM31.json`](examples/MiniMaxH3_Mask_Edit_SAM31.json) | SAM 3.1 mask inpainting + automatic switch back to continuation |
| [`MiniMaxH3_LatentChain_ContinuousDecode.json`](examples/MiniMaxH3_LatentChain_ContinuousDecode.json) | Standalone full-chain export (no DiT loaded) |
| [`MiniMaxH3_LongVideo_Slicer_Reassembler_Template.json`](examples/MiniMaxH3_LongVideo_Slicer_Reassembler_Template.json) | Long-video slicing and timeline reassembly workflow |

![Generate and export workflows](assets/readme/workflow-en.svg)

![Six core nodes overview](assets/readme/core-nodes-en.svg)

See the [Node Guide](docs/USER_GUIDE_EN.md#core-nodes-and-wiring) for full port tables and wiring details.

</details>

<details>
<summary>Core nodes, custom media library directory, and local tests</summary>

| Node | Category | Purpose |
| :--- | :--- | :--- |
| **`MiniMax H3 Continuation Config`** | `MiniMaxH3/PrefixStream` | Choose a continuation preset and overlap length |
| **`MiniMax H3 Continuation Applier`** | `MiniMaxH3/PrefixStream` | Inject parent context and anti-degradation anchors |
| **`MiniMax H3 Second Pass (Upscale & Refine)`** | `MiniMaxH3/PrefixStream` | Bridge Pass 1 and Pass 2 with exact HD prefix restoration |
| **`MiniMax H3 Context AV VAE Decode`** | `MiniMaxH3/PrefixStream` | Preview newly generated video and audio |
| **`MiniMax H3 Clip Bin Tree Picker`** | `MiniMaxH3/ClipBin` | Manage storyboard, import clips, choose routes |
| **`MiniMax H3 Clip Bin Saver (PrefixStream)`** | `MiniMaxH3/ClipBin` | Archive generated clips into the project library |
| **`MiniMax H3 Clip Bin Lineage Decode`** | `MiniMaxH3/ClipBin` | Continuously decode and export a selected chain |
| **`MiniMaxClipBinLoopRefineDecode`** | `MiniMaxH3/ClipBin` | Closed-loop export with optional dual-end ring seam refinement |
| **`MiniMaxLoopTakeSelector`** | `MiniMaxH3/ClipBin` | Rank and pick the cleanest seam among multiple loop takes |

- **Custom library directory**: defaults to `Output/minimax_h3_bins`. Set `clip_bin_dir` in [`clip_bin_config.json`](clip_bin_config.json) (absolute or relative path) or use the `MINIMAX_CLIP_BIN_DIR` environment variable.
- **Local unit tests**:
  ```bash
  python -m unittest discover -s tests -p "test_*.py" -v
  node tests/test_clip_bin_frontend.cjs
  node tests/test_continuation_ui.mjs
  ```

</details>

---

<a id="presets"></a><a id="architecture"></a>

## Choosing a Continuation Preset

Pick a preset in **`MiniMax H3 Continuation Config`** based on your shot type (the UI switches between English and Chinese automatically with ComfyUI):

| Preset | Best For | Behavior & Cost |
| :--- | :--- | :--- |
| **One-Take (Default)** | Moving camera, multi-scene long takes, ref-guided clips | Tracks framing and scene changes automatically: stabilizes steady shots, backs off during wide moves, and rolls the local anchor once a new scene settles |
| **Talking Head** | Single-speaker close-ups (39f overlap recommended) | Full A/V anchoring stack (including native root-voice `Ref2A` and mid-block attention anchoring) for facial detail, exposure stability, and clear speech over long chains |
| **No-Ref 60s+ (Deep Sink)** | Pure T2V long chains without `ref_img` / `ref_video` | Constant relative position anchoring with orthogonal closed-loop drift control for reference-free multi-clip runs |
| **Off (Light Guard)** | Pure parent history, minimal overhead | `+0.0s` orthogonal closed-loop and exposure protection only, with no extra reference tokens |

> See [Anti-Degradation Architecture & Benchmarks](docs/ANTI_DEGRADATION_V29_EN.md) for the four-layer pipeline, gating thresholds, and auto-skip rules.

---

<a id="storyboard"></a>

## Storyboard & Editing

[Branch and retake](#two-sided-retake) · [Two-pass HD](#two-pass) · [Mask edit](#mask-edit) · [Loops and bridges](#tail-context) · [Import video](#import-video)

![PrefixStream storyboard with multiple branches and a blue line marking the selected export route, Shot 2 → Shot 8](assets/readme/storyboard-tree-en.jpg)

Select a card to continue from that clip. For export, the blue line shows the route between the selected start and end clips. [Export steps](docs/USER_GUIDE_EN.md#export)

<a id="two-sided-retake"></a>

### Branch mid-clip or retake a single clip

- **Try a different direction.** Move the continuation start slider to the moment you want to keep. Update the prompt and queue. The branch starts there and the original clip stays available. [Trim and continue](docs/USER_GUIDE_EN.md#trim-and-continue)
- **Replace a middle clip.** Hover over the clip and click **Regenerate**. Confirm that the two links lead to the end of the previous clip and the start of the next one. After saving, switch between the original and the retake to choose which version the blue export route uses. [Two-sided retake steps](docs/USER_GUIDE_EN.md#retake-a-middle-clip)

![Two dashed links connect the Shot 9 retake to the end of Shot 8 and the start of Shot 10](assets/readme/two-sided-retake.png)

<a id="two-pass"></a>

### Two-Pass HD Refine & Quick Upgrade

Full support for all **3 mainstream MiniMax H3 two-pass schedules** and storyboard **stack flipping, wipe compare, and one-click `↑ P2` card badges**.

![MiniMax H3 Two-Pass modes, disk isolation, stack flip compare, and one-click upgrade](assets/readme/two-pass-en.gif)

| Mode | Workflow | Sigma Path | Audio & Archiving |
| :--- | :--- | :--- | :--- |
| **Mode 1 · Full Pass 1 + Upscale (Recommended)** | [`TwoPass.json`](examples/MiniMaxH3_PrefixStream_TwoPass.json) | `1→0` clean `x0` → Upscale → Re-noise `0.x→0` | Auto-checkpoints clean Pass 1; `Auto` locks P1 audio |
| **Mode 2 · Truncated `x0` Upscale (LBH / Spark-H3)** | [`TwoPass_TruncatedX0.json`](examples/MiniMaxH3_PrefixStream_TwoPass_TruncatedX0.json) | `SplitSigmas(4)` `denoised_output` → Upscale → `0.9035→0` | Skips draft save; writes HD + derived converged low-res |
| **Mode 3 · Continuous Split / Warmup Swap** | [`TwoPass_SplitWarmup.json`](examples/MiniMaxH3_PrefixStream_TwoPass_SplitWarmup.json) | `SplitSigmas` `1→0.x` → `DisableNoise` `0.x→0` (`1.0×`) | Optional `pass2_model` swap; guards against mid-noise decode |

- **Disk isolation & bit-exact continuations**: `latent.safetensors` stays strictly low-res Pass 1 while `pass2_latent.safetensors` stores HD Pass 2. Continuations reuse parent low-res for Pass 1 and restore the exact parent HD prefix (`prefix_max_err = 0.0`) for Pass 2; dual ports (`Latent` slot 0 / `Pass 2 Latent` slot 7·8) keep third-party nodes compatible.
- **Card shortcuts**: Click `⇄` or the peeking rim on `P2 HD` stacks to flip to the Pass-1 draft, decode on demand in the modal for wipe/side-by-side comparison, or **hover any `P1` badge to reveal the teal `↑ P2` shortcut and arm in-place Pass-2 upgrade with one click (click again to cancel)**.

<a id="mask-edit"></a>

### Mask Edit (Experimental)

With an existing continuation and mask workflow, add just two wires: **Tree Picker `video_frames` → mask node `images`**, and **mask output `MASK` → Applier `mask`**. Select a shot, switch to **Mask Edit**, update the prompt, and run; switch back to **Auto Continue** when done.

![Two added wires, local sail edit, and switching back to Auto Continue](assets/readme/mask-edit-en.gif)

[Two-wire diagram](assets/readme/mask-wiring-en.png) · [SAM 3.1 example workflow](examples/MiniMaxH3_Mask_Edit_SAM31.json)

<details>
<summary>Full SAM 3.1 wiring steps</summary>

1. Connect Tree Picker `video_frames` to **Run SAM3 Video Track → `images`**, and Tree Picker `latent` to Applier `context_latent`.
2. Load SAM 3.1 via **Load Checkpoint**, route through `Run SAM3 Video Track` → `SAM3 Track to Mask`, and connect `masks` to Applier `mask` (white = repaint, black = keep).
3. Keep **Native Masked AV** and your sampler wiring, routing sampler `output` to both `Context AV VAE Decode` and `Clip Bin Saver`; cropped inpainting composites back into full frame automatically.

</details>

<a id="tail-context"></a>

### Tail Context (Seamless Loops & Cross-Branch Bridges)

Drag from a shot's right port onto any target shot's head (or choose it in the sidebar) to lock the clip ending in a single **Native Masked AV** pass—supporting **seamless loops**, **cross-branch bridges**, and **tail-locked openings**.

Use `Seamless Loop` for same-scene loops, with optional seam repair at export. [Animated walkthrough](#whats-new) · [Loop modes and nodes](docs/USER_GUIDE_EN.md#seamless-loops--v2110-compatibility-notes)

<a id="import-video"></a>

### Import External Video as Clips

Click **Import** on the dashed card (requires connected Video/Audio VAEs and local `ffmpeg/ffprobe`): supports **IN / OUT** trimming, multi-file batch import in natural filename order, drag-to-connect/disconnect cut links via the orange arrow, and full-range H3 grid alignment by default.

![Import video and select IN/OUT range](assets/readme/import-video-en.gif)

---

<a id="docs"></a>

## Documentation & Updates

<a id="changelog"></a>

[Changelog](CHANGELOG.md) · [GitHub Releases](https://github.com/knoic/ComfyUI-MiniMaxH3-PrefixStream/releases)

| Document | English | 中文 | Topics |
| :--- | :---: | :---: | :--- |
| Node & Operations Guide | [USER_GUIDE_EN.md](docs/USER_GUIDE_EN.md) | [USER_GUIDE_CN.md](docs/USER_GUIDE_CN.md) | Continuation, presets, import, retakes, export & wiring |
| Continuation Prompt Guide | [PROMPT_GUIDE_EN.md](docs/PROMPT_GUIDE_EN.md) | [PROMPT_GUIDE_CN.md](docs/PROMPT_GUIDE_CN.md) | Timeline offset, line budget, multi-shot/bridge/loop templates |
| Anti-Degradation & Benchmarks (v2.10.0) | [ANTI_DEGRADATION_V210_EN.md](docs/ANTI_DEGRADATION_V210_EN.md) | [ANTI_DEGRADATION_V210_CN.md](docs/ANTI_DEGRADATION_V210_CN.md) | Split-Anchor, v7 closure, tonal notch, One-Take 61s & theory audit |
| Attention Backend Compatibility | [ATTENTION_COMPAT_EN.md](docs/ATTENTION_COMPAT_EN.md) | [ATTENTION_COMPAT_CN.md](docs/ATTENTION_COMPAT_CN.md) | Comfy Kitchen, Sage, Sol-Attn, FastStream interop & FlashAttn2 LSE speedup |
| Anti-Degradation & Benchmarks (v2.9.0) | [ANTI_DEGRADATION_V29_EN.md](docs/ANTI_DEGRADATION_V29_EN.md) | [ANTI_DEGRADATION_V29_CN.md](docs/ANTI_DEGRADATION_V29_CN.md) | Four-layer pipeline, preset matrix, 50s / 3-min tail & rolling results |
| 3-Minute 36-Shot Report | [TALK3MIN_V28_EN.md](docs/TALK3MIN_V28_EN.md) | [TALK3MIN_V28_CN.md](docs/TALK3MIN_V28_CN.md) | Per-minute stability, full 36-shot prompts & bridge fix |
| Ref2V-Latent & Closed-Loop 21D | [REF2V_LATENT_REFRESH_EN.md](docs/REF2V_LATENT_REFRESH_EN.md) | [REF2V_LATENT_REFRESH_CN.md](docs/REF2V_LATENT_REFRESH_CN.md) | Earlier ablations and 5-way face timeline details |
| Degradation Overview & Refresh V2 | [DEGRADATION_ANALYSIS_EN.md](docs/DEGRADATION_ANALYSIS_EN.md) | [DEGRADATION_ANALYSIS_CN.md](docs/DEGRADATION_ANALYSIS_CN.md) | Continuous decode & drift diagnostics (see also [Refresh V2](docs/REFRESH_V2_EN.md)) |

<details>
<summary>Earlier research archive (7 bilingual experiment notes)</summary>

- [10+2 Root History Refresh (v1)](docs/ROOT_HISTORY_REFRESH_EN.md) ([中文](docs/ROOT_HISTORY_REFRESH_CN.md))
- [Handover-Tail Texture Control Proposal](docs/ADAPTIVE_CONTINUATION_EN.md) ([中文](docs/ADAPTIVE_CONTINUATION_CN.md))
- [Real-Weight H3 Single-Step Propagation](docs/H3_PROPAGATION_STUDY_EN.md) ([中文](docs/H3_PROPAGATION_STUDY_CN.md))
- [Motion vs. Appearance Dual-Path Prototype](docs/DUAL_PATH_EN.md) ([中文](docs/DUAL_PATH_CN.md))
- [Sequential Denoising-Trajectory Study](docs/SEQUENTIAL_HISTORY_EN.md) ([中文](docs/SEQUENTIAL_HISTORY_CN.md))
- [VAE Round-Trip Mean Correction & Backtest](docs/H3_CYCLE_STUDY_EN.md) ([中文](docs/H3_CYCLE_STUDY_CN.md))
- [H3 Paper Review & Covariance Replay](docs/H3_PAPERS_TAIL_PC_EN.md) ([中文](docs/H3_PAPERS_TAIL_PC_CN.md))

</details>

---

<a id="acknowledgements"></a><a id="-acknowledgements--license"></a>

## Acknowledgements & License

Thanks to the contributors and open-source projects that inspired this work:

- [@FrancescoSaverioZuppichini](https://github.com/FrancescoSaverioZuppichini) — for [Issue #3](https://github.com/knoic/ComfyUI-MiniMaxH3-PrefixStream/issues/3) identifying per-clip VAE seams and proposing multi-window latent stitching with single continuous decoding
- [ComfyUI-H3-Motion-Context](https://github.com/NikoDemon80/ComfyUI-H3-Motion-Context) (H3 temporal grid phase alignment & 5/3 AV scaling)
- [Herrgotts-H3-Infinite-Continuation-Suite](https://github.com/HerrgottMargott/Herrgotts-H3-Infinite-Continuation-Suite) (Native Masked AV per-stream masking)
- [sfumato-ai/tela](https://github.com/sfumato-ai/tela) (Continuous multi-window decoding & chunked BigVGAN audio decoding with Halo)
- [ComfyUI-NKD-Basic-Tools](https://github.com/Nekodificador/ComfyUI-NKD-Basic-Tools) (Masked AV latent packaging, local crop-and-stitch inpainting, and `NKDAVLatent` audio format compatibility)

Licensed under the [MIT License](LICENSE).
