# ComfyUI-MiniMaxH3-PrefixStream

[![License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Version](https://img.shields.io/badge/version-2.0.5-blue.svg)]()
[![Platform](https://img.shields.io/badge/platform-Windows%20%7C%20Linux-green.svg)]()
[![Model](https://img.shields.io/badge/model-MiniMax--H3-orange.svg)]()

English | [简体中文](README.md)

A ComfyUI long-video continuation and media-pool studio for **MiniMax H3**. It combines low-intrusion **Native Masked AV** continuation with a **2D Canvas Storyboard Tree** and **combined multi-window continuous AV VAE decoding** to solve most long-form continuation degradation at the root.

![MiniMax H3 2D Canvas Storyboard Tree](assets/readme/storyboard-tree-en.jpg)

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

## What's New in v2.0.5

- **Native CFG=1 Anti-Degradation Trio (Enabled Out-of-the-Box for Both Fixed & Moving Cameras)**:
  - **In-Loop One-Sided $\hat{x}_0$ Spectral Clamping (`spectral_clamp_strength`, default `0.55`)**: Zero extra NFE; compares generated $\hat{x}_0$ against Segment-1's phase-separated 5-step baseline, applies C1 soft-knee pullback only to flat-region (skin/background) high-frequency overshoot during mid denoising steps, and skips the final step so DiT regenerates crisp detail;
  - **DiT Feature Guard (`dit_feature_guard`, default `0.55`)**: Applies tapered spatial high-frequency damping on inherited prefix hidden tokens across mid-late `double_block` layers (blocks 26–47, plus one-sided contrast capping on locked-camera `slot 0`), adding zero extra SDPA and avoiding cross-framing color cast;
  - **`q_gen`-Only `ref_img` Lighting-Block Attention Tilt (`ref_lighting_balance`, default `x1.5`)**: Rebalances attention in H3 lighting/skin blocks (31–47) strictly on newly generated video queries (`q_gen`) from drifted prefix tokens back to crisp `ref_img` (or `Origin 1f` `cond` fallback), keeping `text`/`audio` queries bit-exact untouched and supporting full camera movement;
  - Built into all three Studio presets (`Fixed Shot / Moving RoPE / Standard`) and node defaults so new and existing workflows inherit it on update (can be turned off anytime with `0.0 / 0.0 / 1.0`).
- **Root Anchor Sink Suite (v2.0.4)**:
  - **Fixed Shot Keystone (Strongest Anti-Degradation for Locked/Low-Motion Shots)**: Temporarily swaps prefix Slot 0 to Segment-1 Frame-0 during sampling (cleanly restored afterward), attaches a **Late Lock Tail Capstone** in the second half of denoising (trimmed after sampling), applies H3 lighting/skin-tone attention bias, and runs a 5-step phase Join Match after denoising—directly curbing skin texture decay, blotches, and warm color drift across multi-clip chains;
  - **Origin 1f (Global RoPE)**: Built for dynamic camera motion or scene-wide pans, anchoring the Segment-1 keyframe across H3's native 15s (362-frame) RoPE window to reduce gradual subject/background drift;
  - **Tail Conditioning Light Noise (`tail_noise_aug`)**: Injects tapered flow-matching noise along the prefix slots (`0.08` in the Fixed Shot preset, skipping Slot 0) to diffuse accumulated tail artifacts while keeping motion transitions sticky.
- **2D Canvas Storyboard Studio**:
  - **✂️ New Scene Cut**: Arm a fresh zero-carryover scene cleanly ordered right after the active clip (automatically resumes **Auto Continue** once the new root lands); supports post-hoc timeline reparenting in the detail modal, per-scene continuous VAE decoding during full-film export, and 0-frame hard cut + 2ms audio de-click joins;
  - **🌿 Mid-Clip Branching**: Scrub the left-rail slider or modal time marker to truncate any clip on the H3 phase grid and branch out alternate storylines while preserving the full parent clip;
  - **⏳ Virtual Next-Shot Ghost Placeholder**: Live dashed preview node and connector in both Storyboard Tree and Card Deck views (`Continue / Branch / Scene Cut / Independent Root / Blocked`), automatically focusing the viewport onto the ghost node when switching modes.
- **Compact Studio Config Card (`MiniMax H3 Continuation Config`)**: Pill presets (`Fixed Shot / Anchor Sink / Native Standard`), overlap frame chips, and collapsible advanced AV drawer with full ComfyUI `zh` / `en` auto-localization.
- **Combined Latent Continuous Decoding (v2.0 Foundation)**: `Clip Bin Lineage Decode` (full-chain / sub-range export) and `Context AV VAE Decode` (live single-clip decode with full previous context) eliminate cold-start boundary blur, luminance jumps, detail drift, and audio clicks.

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
| **`MiniMax H3 Continuation Config`** | `MiniMaxH3/PrefixStream` | Visual Studio card: one-click `Fixed Shot / Anchor Sink / Native Standard` presets, `5~192f` overlap chips, `tail_noise_aug`, and AV continuation settings. |
| **`MiniMax H3 Continuation Applier`** | `MiniMaxH3/PrefixStream` | Injects clean previous AV prefix, builds native video/audio `noise_mask`, and preserves identity references & temporal state. |
| **`MiniMax H3 Context AV VAE Decode`** | `MiniMaxH3/PrefixStream` | Live single-clip AV decoder that merges the full previous clip latent before decoding and crops out the new clip body. |
| **`MiniMax H3 Clip Bin Tree Picker`** | `MiniMaxH3/ClipBin` | 2D Canvas storyboard tree / card-deck studio with mid-clip branching, scene cuts, virtual next-shot ghost preview, and **Export-Only**. |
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
python -m unittest tests/test_anchor_sink.py tests/test_h3_grid.py tests/test_latent_stitcher.py tests/test_nodes_and_pipeline.py tests/test_clip_bin.py tests/test_clip_bin_api.py tests/test_regressions.py -v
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
