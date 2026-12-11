# ComfyUI-MiniMaxH3-PrefixStream

[![License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Version](https://img.shields.io/badge/version-2.0.2-blue.svg)]()
[![Platform](https://img.shields.io/badge/platform-Windows%20%7C%20Linux-green.svg)]()
[![Model](https://img.shields.io/badge/model-MiniMax--H3-orange.svg)]()

English | [简体中文](README.md)

A ComfyUI long-video continuation and media-pool studio for **MiniMax H3**. It combines low-intrusion **Native Masked AV** continuation with a **2D Canvas Storyboard Tree** and **combined multi-window continuous AV VAE decoding** to solve most long-form continuation degradation at the root.

---

## Why Combined Latent Continuous Decoding Solves Most Degradation

> Special thanks to [@FrancescoSaverioZuppichini](https://github.com/FrancescoSaverioZuppichini) for the thorough codebase review and architectural insight in [Issue #3](https://github.com/knoic/ComfyUI-MiniMaxH3-PrefixStream/issues/3), which directly inspired our v2.0 continuous latent decoding overhaul.

In traditional clip-by-clip video continuation, **most visible degradation (soft/blurry clip starts, luminance/color flicker, detail drift, and audio seam pops) does not come solely from the DiT sampler—it comes from decoding each clip independently through the VAE**:

- **Causal 3D Video VAE Cold-Start Boundaries**: MiniMax H3's video VAE relies on causal temporal convolution state from preceding frames. Decoding each clip from a zero state starves the opening frames of temporal context, producing softer details and subtle exposure/color shifts that accumulate across stitched clips.
- **BigVGAN Audio VAE Seam Discontinuities**: Decoding audio clips independently introduces phase discontinuities, level steps, or audible clicks at clip boundaries.

**How v2.0 fixes this — combine in Latent space first, then decode continuously:**

1. **Full-Lineage / Range Continuous Export (`Clip Bin Lineage Decode`)**: Automatically detects per-clip overlaps (including mixed `5 / 22 / 39f` chains), stitches the entire storyline or selected sub-range in **AV Latent space**, and runs **one continuous Video VAE pass** + **chunked BigVGAN Audio VAE decoding with Halo** (`256 core + 32 halo` ticks + global peak normalization). The causal VAE maintains continuous temporal state end-to-end with zero cold-start seams.
2. **Full-Previous-Clip Context Decode (`Context AV VAE Decode`)**: Even during live single-clip preview, the full previous clip latent is prepended before decoding and cleanly cropped afterward—eliminating cold-start degradation during iterative generation as well.

---

## What's New in v2.0

- **Combined Latent Continuous Decoding**: `Clip Bin Lineage Decode` (full-chain / sub-range export) and `Context AV VAE Decode` (live single-clip decode with full previous context) eliminate most boundary blur, luminance jumps, detail drift, and audio clicks.
- **2D Canvas Storyboard Tree Picker**: Crisp flat two-column studio UI with HiDPI 2D `<canvas>`, dt-independent iOS-style pan/zoom physics, branch selection pulse, hover lineage preview, in-place muted hover video playback, auto-appearing minimap, keyboard navigation (`← / → / ↑ / ↓ / Space / F`), and an isolated **Export-Only** button that never triggers the sampler.
- **Streamlined `clip_context` Bus & Auto Locale (`zh` / `en`)**: Single-wire sync for active project, parent clip ID, and previous latent, plus full ComfyUI locale auto-switching across all node definitions and frontend studio UI.

---

## Workflow Overview

```text
Clip Bin Tree Picker (2D Storyboard: project / branch / export range)
   ├──► Continuation Config + Applier ──► Native H3 Sampler
   │                                           │
   │                                           ▼
   ├──► Context AV VAE Decode (full-prev context decode) ──► VHS Preview & Clip Bin Saver
   │
   └──► [Click "Export Only"] ──► Clip Bin Lineage Decode (continuous AV decode) ──► Final MP4
```

---

## Core Nodes

| Node | Category | Purpose |
| :--- | :--- | :--- |
| **`MiniMax H3 Continuation Config`** | `MiniMaxH3/PrefixStream` | Select `Native Masked AV` (recommended) or `Safe Native` and choose H3 grid overlap (`5 / 22 / 39 / ... / 192` frames). |
| **`MiniMax H3 Continuation Applier`** | `MiniMaxH3/PrefixStream` | Injects clean previous AV prefix, builds native video/audio `noise_mask`, and preserves identity references & temporal state. |
| **`MiniMax H3 Context AV VAE Decode`** | `MiniMaxH3/PrefixStream` | Live single-clip AV decoder that merges the full previous clip latent before decoding and crops out the new clip body. |
| **`MiniMax H3 Clip Bin Tree Picker`** | `MiniMaxH3/ClipBin` | 2D Canvas storyboard tree / card-deck selector outputting `latent`, `lineage`, and `clip_context`, with built-in **Export-Only**. |
| **`MiniMax H3 Clip Bin Saver (PrefixStream)`** | `MiniMaxH3/ClipBin` | Minimal 5-port archiver that syncs project & parent lineage via `clip_context` and stores latents, tail frames, and MP4s. |
| **`MiniMax H3 Clip Bin Lineage Decode`** | `MiniMaxH3/ClipBin` | One-click seamless exporter for full lineages, custom sub-ranges, or single clips (with automatic leading/trailing context Halo). |
| **`MiniMax Video Chunk Slicer` / `Patch Reassembler`** | `MiniMaxH3/VideoEdit` | Zero-VRAM long-video chunk slicing and seamless timeline patch reassembly. |

> Legacy nodes (`MiniMax Trim Prefix`, `MiniMax Long Video Stitcher`, `MiniMax Disk Video Stream`, and standalone `Save/Load AV Latent`) remain available for backward compatibility.

---

## Example Workflows

- **Full Continuation + One-Click Export (Recommended)**: [`examples/MiniMaxH3_PrefixStream_v1.0.json`](examples/MiniMaxH3_PrefixStream_v1.0.json)
- **Lightweight Continuous Export Only (No DiT)**: [`examples/MiniMaxH3_LatentChain_ContinuousDecode.json`](examples/MiniMaxH3_LatentChain_ContinuousDecode.json)
- **Long-Video Slicer & Reassembler**: [`examples/MiniMaxH3_LongVideo_Slicer_Reassembler_Template.json`](examples/MiniMaxH3_LongVideo_Slicer_Reassembler_Template.json)
- **Detailed Guide (CN)**: [`docs/USER_GUIDE_CN.md`](docs/USER_GUIDE_CN.md)

---

## Installation & Tests

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/knoic/ComfyUI-MiniMaxH3-PrefixStream.git
cd ComfyUI-MiniMaxH3-PrefixStream
pip install -r requirements.txt
```

Restart ComfyUI to load the nodes. Run local verification tests:

```bash
python -m unittest tests/test_latent_stitcher.py tests/test_nodes_and_pipeline.py tests/test_clip_bin.py tests/test_clip_bin_api.py -v
node tests/test_clip_bin_frontend.cjs
```

---

## Acknowledgements & License

Special thanks to the contributors and open-source projects that inspired this work:
- [@FrancescoSaverioZuppichini](https://github.com/FrancescoSaverioZuppichini) — for the insightful review in [Issue #3](https://github.com/knoic/ComfyUI-MiniMaxH3-PrefixStream/issues/3) identifying per-clip VAE seam degradation and proposing **combined multi-window latent stitching + single continuous decoding**
- [ComfyUI-H3-Motion-Context](https://github.com/NikoDemon80/ComfyUI-H3-Motion-Context) (H3 temporal grid phase alignment & 5/3 AV scaling)
- [Herrgotts-H3-Infinite-Continuation-Suite](https://github.com/HerrgottMargott/Herrgotts-H3-Infinite-Continuation-Suite) (Native Masked AV per-stream masking)
- [sfumato-ai/tela](https://github.com/sfumato-ai/tela) (Continuous multi-window decoding & chunked BigVGAN audio decoding with Halo)

Licensed under the [MIT License](LICENSE).
