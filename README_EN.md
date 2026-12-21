<div align="center">

# ComfyUI-MiniMaxH3-PrefixStream

**Long-video continuation & media-library studio for MiniMax H3**

Generate the first shot, then extend the video and audio one clip at a time. Branch mid-clip to try a different take while keeping the original. Select a route in the storyboard tree and export it in one continuous decode pass.

[![License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Version](https://img.shields.io/badge/version-2.5.2-blue.svg)]()
[![Platform](https://img.shields.io/badge/platform-Windows%20%7C%20Linux-green.svg)]()
[![Model](https://img.shields.io/badge/model-MiniMax--H3-orange.svg)]()

[简体中文](README.md) · **[English Node Guide](docs/USER_GUIDE_EN.md)** · [中文节点指南](docs/USER_GUIDE_CN.md)

[Demo](#-demo-video) · [Import video](#import-video) · [Features](#-features) · [Latest Updates](#-latest-updates) · [Core Nodes](#-core-nodes) · [Installation](#-installation)

![PrefixStream overview showing first-shot generation, continuation settings, successive clips, a mid-clip branch and export of the selected route](assets/readme/overview-en.gif)

*The GIF shows the plugin interface with a sample sailboat animation and storyboard. Generation and export are simulated. [Watch a real export](#-demo-video)*

</div>

---

## 🎬 Demo Video

▶ Seamless one-take continuation export:

https://github.com/user-attachments/assets/6366a7d1-8607-4f9c-bf29-95c7ac4cd92b

![MiniMax H3 2D Canvas Storyboard Tree](assets/readme/storyboard-tree-en.jpg)

---

## ✨ Features

| ⚡ One-Take 60s+ | 🌿 2D Canvas Storyboard |
| :--- | :--- |
| Out-of-the-box anti-degradation engine: shift-invariant spectral clamp, 3D RGB white-point/shadow anchoring, lighting-block attention tilt, and DiT feature guard — ~6× lower seam jump vs external anchoring, zero cut risk, zero extra NFE. | Tree and card-deck views with scene cuts, mid-clip branching, virtual next-shot placeholders, two-sided regeneration, and tail-context continuation (head-to-tail, loops, and tail-locked openings). |
| **🧩 Combined Latent Continuous Decoding** | **🎛️ Studio Continuation Config** |
| Stitch in AV latent space first, then run a single continuous Video VAE pass + chunked BigVGAN audio decoding with Halo — no cold-start blur, luminance jumps, detail drift, or audio clicks. | Compact `MiniMax H3 Continuation Config` card: preset pills, frame-count chips, and a collapsible AV drawer with automatic ComfyUI zh / en localization. |

---

## 📦 Latest Updates

<a id="import-video"></a>

### v2.5.2 · Auto center-crop import, reduced cycle flicker, and cleaner bridge seams

- Clip Bin video import now auto-fits by aspect difference: small mismatches (`<= 10%` crop loss, such as 32-pixel alignment) cover-scale and center-crop without black bars, while large aspect gaps still pad to preserve framing.
- Bridge / tail-connect calibration now runs exact per-phase (`0..4`) 9-channel photometric alignment, late-approach full-24ch manifold alignment, wide 2D macro lighting alignment, and structure/motion-gated medium-scale local photometric convergence, paired with left-seam guards (disabling prefix noise aug on `< 5`-step prefixes and ramping attention/AdaIN from the left boundary).
- Root-anchored per-cycle photometric calibration now linearly interpolates deltas across valid cycles and blends single-step `p0` adjustments toward adjacent `p1..4` shifts, reducing 17-frame luminance ripple when `spectral_clamp_strength` is enabled.
- When `Deep Sink` is used on `ref2va` continuations that already supply an external `ref_video`, FL2VA `cond` keyframe injection is automatically skipped (while keeping spectral clamp, DiT feature guard, and tail noise aug active) to prevent end-frame pose snapping back to the root anchor.

### v2.5.1 · Fix continuation color/brightness drift and loop seams

- Updated H3 video RGB channel weights using measured `minimax_h3_video_vae_fp16` responses, and removed global background mean tinting when only a cross-scene reference image is used.
- Tail-context / bridge continuations now run anti-degradation, target-side lighting rebalance, and endpoint RGB ramp calibration; `Fixed Shot Keystone` now also runs post-sample root photometric calibration.
- Increased the right-side locked tail context cap from 22 to 39 frames (bounded by target clip length), and closed-loop exports now decode with wrap-around edge frames before cropping.
- `spectral_clamp_strength` now defaults to `0.0` (optional).

### v2.5.0 · Import an existing video as a clip

Choose a video in **MiniMax H3 Clip Bin Tree Picker** and click **Import**. The full video is selected by default. The plugin encodes video and audio in chunks, saves them as **one clip**, and selects it for continuation.

![Import a video from the left sidebar, drag IN to trim it, then double-click the new clip to check its resolution](assets/readme/import-video-en.gif)

*The GIF shows the Clip Bin interface with a sample project and simulated encoding progress.*

**One-time setup** — Connect an H3 video VAE with an encoder to `video_vae` and an H3 audio VAE to `audio_vae`. You can reuse the loaders in your workflow. Both connections are required even for silent footage. Make sure `ffmpeg` and `ffprobe` are available.

1. **Choose where the clip goes.** Scroll to the bottom of the left sidebar and click **+ Import video** for a standalone clip. To insert a scene cut after an existing clip, right-click that clip in the tree.
2. **Choose a file and range.** Drop a file or use the file picker. If your browser can preview the video, drag **IN / OUT** to select a shorter range. Check the estimated range, edit the shot name or clear **Keep audio**. Muted clips and videos without audio get a silent track.
3. **Import and inspect.** Click **Import**. The job runs separately in the queue without triggering the sampler. Double-click the new clip’s thumbnail in the tree to see **Video resolution** in the right panel.

**Why can the saved clip be slightly shorter?** After conversion to 24 fps, the plugin trims up to 16 frames from the start of the selection to fit the H3 frame grid while preserving the ending. In the walkthrough, the last 10 seconds of a 12-second video yield 240 frames. After alignment, the clip contains 226 frames, or about 9.42 seconds. Select at least 5 frames.

**Resolution** defaults to Auto, which matches the parent or an existing H3 clip when available. You can also choose Original size, a preset long edge or a custom length. The short edge follows the source aspect ratio. Black padding keeps the entire picture visible. For example, a 16:9 video with a 1280 px long edge has a 1280 × 720 picture on a 1280 × 736 canvas. For full-lineage export, keep the canvas size consistent across clips.

ComfyUI keeps the original upload in `input/minimax_import`. The Clip Bin stores a preview of the selected range and its video and audio latents.

### v2.4.0 · Tail-Context Continuation (Head-to-Tail, Loops & Tail-Locked Openings)

While continuing, branching, or starting a standalone opening shot, you can now **lock the tail of the next clip to the head of any archived clip** in the library and sample seamlessly under **Native Masked AV**:

![Tail-Context Continuation: cross-branch head-to-tail bridge, seamless loop, and tail-locked opening](assets/readme/tail-context-en.gif)

- **Practical Use Cases**:
  1. **Seamless Looping Videos**: Drag the right port back to the head of the same clip so the generated segment flows smoothly back into frame 1 — ideal for **live wallpapers, stream/stage loops, product turntables, and ambient visuals** (keep `VHS_VideoCombine`'s `loop_count = 0` when exporting the base loop).
  2. **Bridge Two Great Shots Across Branches**: Already have two favorite clips on separate branches (e.g. Shot 201 and Shot 17)? Link the pending continuation to Shot 17 to generate a natural camera/motion transition between them, then export the full joined storyline in one continuous pass.
  3. **Generate Prequels & Openings (Tail-Locked Root / Scene Cut)**: Already nailed a climactic shot and want a build-up opening before it? Switch to **Standalone Opening** or **Scene Cut** and link its right port to that clip's head to generate a fresh opening that lands seamlessly on the existing shot.
  4. **Mid-Clip Shortcut**: Combines with **Mid-Clip Branch Cut** — cut out the second half of a shot and bridge directly into another clip's head.
- **Flexible Interaction**: Drag a magnetic wire directly on the tree canvas (with edge auto-pan), click the port for **click-to-pick mode** (`Esc` to cancel), or choose/clear the target from the sidebar **🔗 Tail Context (Head-to-Tail)** selector in either Tree or Deck view.

### v2.3.1 · Clip names and timeline order

- Click a clip name in the card deck or storyboard tree to rename it in place. Search accepts both names, and existing workflows can still find clips by their original tags.
- Clip details show video on the left and the prompt and clip information on the right. Timeline order stays at the top of the right panel, with a reset action that restores the original scene-cut order. Seamless continuation clips show their original predecessor.

### v2.3.0 · Configurable Media Library Directory

- The library root can be configured in [`clip_bin_config.json`](clip_bin_config.json) next to the custom node: leave it empty for the default `Output/minimax_h3_bins`; absolute/relative paths are supported, Windows single backslashes are parsed leniently, and Linux uses POSIX paths;
- The directory is changed only through the local config file — no web/HTTP setter is exposed — and asset reads, clip deletion, and timeline video access are tightened accordingly;
- Fixed overflowing long project names, oversized project popovers, and the missing style on the "+ New" button.

### v2.2.0 · Two-Sided Regeneration

Retake a clip in the middle of a sequence and keep the original. Both versions rejoin the same downstream clip.

![Shot 9 retake shortcut with dashed links to the tail of Shot 8 and the head of Shot 10](assets/readme/two-sided-retake.png)

1. In the Storyboard Tree, hover over **Shot 9** and click **Retake**. If several next clips are available, choose the one to rejoin in the sidebar and confirm.
2. The dashed lines show the audio and video context locked during sampling: the **tail of Shot 8** and the **head of Shot 10**. Use **Native Masked AV**, edit the prompt for Shot 9, and queue generation.
3. Once the take is saved, click the **Original** or **Retake** card. The blue route runs through that version, rejoins at the same Shot 10, and continues to the endpoint. Click **Export Only** when the route is ready.

---

## 🧠 How It Works

<details>
<summary><b>Why Combined Latent Continuous Decoding Solves Most Degradation</b></summary>

> Special thanks to [@FrancescoSaverioZuppichini](https://github.com/FrancescoSaverioZuppichini) for the thorough codebase review and architectural insight in [Issue #3](https://github.com/knoic/ComfyUI-MiniMaxH3-PrefixStream/issues/3), which directly inspired our v2.0 continuous latent decoding overhaul.

In traditional clip-by-clip video continuation, **most visible degradation (soft/blurry clip starts, luminance/color flicker, detail drift, and audio seam pops) does not come solely from the DiT sampler—it comes from decoding each clip independently through the VAE**:

- **Causal 3D Video VAE Cold-Start Boundaries**: MiniMax H3's video VAE relies on causal temporal convolution state from preceding frames. Decoding each clip from a zero state starves the opening frames of temporal context, producing softer details and subtle exposure/color shifts that accumulate across stitched clips.
- **BigVGAN Audio VAE Seam Discontinuities**: Decoding audio clips independently introduces phase discontinuities, level steps, or audible clicks at clip boundaries.

**How v2.0 fixes this — combine in Latent space first, then decode continuously:**

1. **Full-Lineage / Range Continuous Export (`Clip Bin Lineage Decode`)**: Automatically detects per-clip overlaps (including mixed `5 / 22 / 39f` chains), stitches the entire storyline or selected sub-range in **AV Latent space**, and runs **one continuous Video VAE pass** + **chunked BigVGAN Audio VAE decoding with Halo** (`256 core + 32 halo` ticks + global peak normalization). The causal VAE maintains continuous temporal state end-to-end with zero cold-start seams.
2. **Full-Previous-Clip Context Decode (`Context AV VAE Decode`)**: Even during live single-clip preview, the full previous clip latent is prepended before decoding and cleanly cropped afterward—eliminating cold-start degradation during iterative generation as well.

</details>

<details>
<summary><b>v2.1.0 Highlights: 60s+ Anti-Degradation Engine & Anchor Presets</b></summary>

- **60s+ Zero-Cut One-Take Anti-Degradation Stack (Enabled Out-of-the-Box, Zero Extra NFE)**:
  - **Shift-Invariant Dual-Scale Spectral Clamp + 3D RGB `p95/p15` White-Point & Shadow Lock (`spectral_clamp_strength`, default `0.0`)**: Replaces the raw-sigma window with a normalized step-progress bell invariant to `sigma_shift_video` (e.g. `12.0`, strictly skipping the final step), adds `3×3 + 5×5` flat-region HF overshoot capping, and uses the regularized pseudoinverse of H3's measured `minimax_h3_video_vae_fp16` 24ch→3D RGB response to anchor highlights (`p95`) and one-sided shadow floor (`y_p15`) in-loop and in `OUTER_SAMPLE`—leaving the 21 orthogonal geometry/texture channels and fine edges untouched while auto-bypassing real scene cuts;
  - **Seam-Guarded Lighting-Block Attention Tilt (`ref_lighting_balance`, default `x1.6`)**: Excludes the first generated latent step (`seam_guard=1`, 4 frames right across the seam) from tilting away from the prefix to eliminate seam jump-cuts, while rebalancing remaining generated video queries in blocks 31–47 toward crisp `ref_img` (and `Deep Sink` anchors) without diluting text or audio;
  - **DiT Feature Guard (`dit_feature_guard`, default `0.55`)**: Applies tapered spatial HF damping to inherited prefix hidden tokens across blocks 26–47 with zero extra SDPA and no cross-framing color cast;
  - **Measured 12-Clip (61.1s / 1,467-Frame) One-Take Benchmark (`shift=12`, `CFG=1`)**: The tested configuration (`Off + aug 0.0 + 0.55 / 0.55 / x1.6`) cut seam jump by 6× vs external `cond` anchoring (`seam ≈ 0.010–0.017`), ran ~15% faster, and held Clip 12 (61.1s) white-point `BG_RGB=(0.917,0.917,0.909)` and background mottling `0.00155` at or better than Clip 1. Legacy Clip Bins automatically backfill Segment-1 baselines on load.
- **Root Anchor Modes & Three Studio Presets**:
  - **⚡ One-Take ★ (Default Recommended)**: `Off` + `aug 0.0` + `0.0 / 0.55 / x1.6` for zero-cut 60s+ continuation with `ref_img`;
  - **🌊 No-Ref 60s+ (`Deep Sink (60s+ Relative)`)**: For pure T2V long chains without `ref_img`—extracts a 4-point clean framing bank from Segment 1, selects the closest framing scale via `8×8` low-frequency RGB similarity, pins a constant `51f` relative RoPE gap (never saturating past 362f), and uses step-varying tapered `tail_noise_aug=0.05`;
  - **🎯 Fixed Shot (`Fixed Shot Keystone`)**: Locked-tripod continuation (Slot-0 swap + Late Lock Tail Capstone + lighting balance + 5-step Join Match + `aug 0.08`); `Origin 1f (Global RoPE)` remains available for ≤15s global-RoPE moves.
- **2D Canvas Storyboard Studio**:
  - **✂️ New Scene Cut**: Arm a fresh zero-carryover scene cleanly ordered right after the active clip (automatically resumes **Auto Continue** once the new root lands); supports post-hoc timeline reparenting in the detail modal, per-scene continuous VAE decoding during full-film export, and 0-frame hard cut + 2ms audio de-click joins;
  - **[Trim and continue](docs/USER_GUIDE_EN.md#trim-and-continue)**. Pick a cut point with the sidebar slider or in the preview. Generate a new ending while keeping the original clip intact.
  - **⏳ Virtual Next-Shot Ghost Placeholder**: Live dashed preview node and connector in both Storyboard Tree and Card Deck views (`Continue / Branch / Scene Cut / Independent Root / Blocked`), automatically focusing the viewport onto the ghost node when switching modes.
- **Compact Studio Config Card (`MiniMax H3 Continuation Config`)**: Pill presets (`Fixed Shot / Anchor Sink / Native Standard`), overlap frame chips, and collapsible advanced AV drawer with full ComfyUI `zh` / `en` auto-localization.
- **Combined Latent Continuous Decoding (v2.0 Foundation)**: `Clip Bin Lineage Decode` (full-chain / sub-range export) and `Context AV VAE Decode` (live single-clip decode with full previous context) eliminate cold-start boundary blur, luminance jumps, detail drift, and audio clicks.

</details>

---

## 🔀 Workflow Overview

![Generate a new clip or export saved clips](assets/readme/workflow-en.svg)

---

## 🧩 Core Nodes

In this example, Shot 10 continues Shot 9. The **preview** shows the 85 new frames. The **Saver** keeps all 124 frames, including the 39 shared with Shot 9.

![Inputs and outputs of the six core nodes, from selecting a clip and setting the overlap to preview, storage and export](assets/readme/core-nodes-en.svg)

[See the wiring guide and port connections](docs/USER_GUIDE_EN.md#core-nodes-and-wiring)

<details>
<summary>Show node names and categories</summary>

| Node | Category | Purpose |
| :--- | :--- | :--- |
| **`MiniMax H3 Continuation Config`** | `MiniMaxH3/PrefixStream` | Choose a preset and how many frames to reuse. |
| **`MiniMax H3 Continuation Applier`** | `MiniMaxH3/PrefixStream` | Use the previous clip’s ending to guide the next one. |
| **`MiniMax H3 Context AV VAE Decode`** | `MiniMaxH3/PrefixStream` | Preview the new frames and audio. |
| **`MiniMax H3 Clip Bin Tree Picker`** | `MiniMaxH3/ClipBin` | [Import a video](#import-video) or pick a clip to continue, retake or export. |
| **`MiniMax H3 Clip Bin Saver (PrefixStream)`** | `MiniMaxH3/ClipBin` | Save the clip and its place in the project. |
| **`MiniMax H3 Clip Bin Lineage Decode`** | `MiniMaxH3/ClipBin` | Join the selected clips and send video and audio to the output node. |

</details>

### Custom Media Library Directory (config file)

Media library data (projects, latents, keyframes, videos and timeline state) defaults to `Output/minimax_h3_bins`. To move it, edit [`clip_bin_config.json`](clip_bin_config.json) in the custom node root:

```json
{
  "clip_bin_dir": "D:\\MiniMaxMedia"
}
```

- Leave `clip_bin_dir` empty to use the default directory. Absolute paths and paths relative to the ComfyUI root are accepted; missing directories are created automatically.
- For Windows paths, forward slashes (`D:/MiniMaxMedia`) are recommended; single backslashes (`D:\MiniMaxMedia`) are also parsed leniently when the config is read.
- On Linux use a POSIX path (e.g. `/data/MiniMaxMedia`). An absolute path written for the other OS is ignored and the default directory is used instead.
- To share one config between Windows and Linux, use a relative path (e.g. `media_library`, resolved against the ComfyUI root on both platforms).
- The file is re-read on access: refresh the page or restart ComfyUI after editing (prefer doing this while no job is running).
- The `MINIMAX_CLIP_BIN_DIR` environment variable also works and takes precedence over the config file.
- Directory changes are intentionally file-only — there is no web/HTTP endpoint for changing the library root.

---

## 📂 Example Workflows

| Workflow | Description |
| :--- | :--- |
| [`MiniMaxH3_PrefixStream_v1.0.json`](examples/MiniMaxH3_PrefixStream_v1.0.json) | **Full Continuation + One-Click Export (Recommended)** |
| [`MiniMaxH3_LatentChain_ContinuousDecode.json`](examples/MiniMaxH3_LatentChain_ContinuousDecode.json) | Lightweight Continuous Export Only (No DiT) |
| [English Node Guide](docs/USER_GUIDE_EN.md) · [中文节点指南](docs/USER_GUIDE_CN.md) | Visual guide to continuation, retakes, export and wiring |

---

## 🚀 Installation

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/knoic/ComfyUI-MiniMaxH3-PrefixStream.git
cd ComfyUI-MiniMaxH3-PrefixStream
pip install -r requirements.txt
```

Restart ComfyUI to load the nodes.

<details>
<summary><b>Local verification tests</b></summary>

```bash
python -m unittest tests/test_anchor_sink.py tests/test_h3_grid.py tests/test_latent_stitcher.py tests/test_nodes_and_pipeline.py tests/test_clip_bin.py tests/test_clip_bin_api.py tests/test_clip_bin_storage.py tests/test_regressions.py -v
node tests/test_clip_bin_frontend.cjs
```

</details>

---

## 🙏 Acknowledgements & License

Special thanks to the contributors and open-source projects that inspired this work:

- [@FrancescoSaverioZuppichini](https://github.com/FrancescoSaverioZuppichini) — for the insightful review in [Issue #3](https://github.com/knoic/ComfyUI-MiniMaxH3-PrefixStream/issues/3) identifying per-clip VAE seam degradation and proposing **combined multi-window latent stitching + single continuous decoding**
- [ComfyUI-H3-Motion-Context](https://github.com/NikoDemon80/ComfyUI-H3-Motion-Context) (H3 temporal grid phase alignment & 5/3 AV scaling)
- [Herrgotts-H3-Infinite-Continuation-Suite](https://github.com/HerrgottMargott/Herrgotts-H3-Infinite-Continuation-Suite) (Native Masked AV per-stream masking)
- [sfumato-ai/tela](https://github.com/sfumato-ai/tela) (Continuous multi-window decoding & chunked BigVGAN audio decoding with Halo)

Licensed under the [MIT License](LICENSE).
