<div align="center">

# ComfyUI-MiniMaxH3-PrefixStream

**Long-video continuation & media-library studio for MiniMax H3**

Generate the first shot, then extend the video and audio one clip at a time. Branch mid-clip to try a different take while keeping the original. Select a route in the storyboard tree and export it in one continuous decode pass.

[![License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Version](https://img.shields.io/badge/version-2.7.2-blue.svg)](https://github.com/knoic/ComfyUI-MiniMaxH3-PrefixStream/releases/tag/v2.7.2)
[![Platform](https://img.shields.io/badge/platform-Windows%20%7C%20Linux-green.svg)]()
[![Model](https://img.shields.io/badge/model-MiniMax--H3-orange.svg)]()

[简体中文](README.md) · **[English Node Guide](docs/USER_GUIDE_EN.md)** · [中文节点指南](docs/USER_GUIDE_CN.md)

[Demo](#-demo-video) · [Core Features](#-core-features) · [Mask Edit](#mask-edit) · [Loops & Bridges](#tail-context) · [Import Video](#import-video) · [Two-Sided Retake](#two-sided-retake) · [Core Nodes](#-core-nodes) · [Installation](#-installation) · [Changelog](#-changelog)

</div>

## 🎬 Demo Video

### Huang Rong tells a story about Peach Blossom Island · 50 seconds with Mandarin audio

https://github.com/user-attachments/assets/52a7095d-1d66-4232-9cb3-2bd0e4bc36d7

[Download the original MP4 (24.8 MB)](https://github.com/knoic/ComfyUI-MiniMaxH3-PrefixStream/releases/download/v2.7.0/HuangRong_50s.mp4) · [View sample frames](assets/readme/talking-head-50s.jpg)

This AI-generated take spans ten clips. Watch the head shake at **31s**, the hand rising at **36s**, the cheek resting in the palm across the **41s** join, and the turn back to camera at **46s**.

**Settings** · 608 × 832 at 24 fps, DMAD LoRA 0.8, Euler / simple 6+1 steps, 158 frames per window and 39 frames of overlap. The demo uses the first 1,200 frames of the continuous lineage decode. [Talking Head setup and limits](docs/USER_GUIDE_EN.md#talking-head)

<details>
<summary>Workflow preview and earlier one-take demo</summary>

![Generate clips, branch mid-shot and export a selected route](assets/readme/overview-en.gif)

The GIF shows the plugin interface with simulated sailboat generation and export. The following video is an earlier export.

https://github.com/user-attachments/assets/6366a7d1-8607-4f9c-bf29-95c7ac4cd92b

![MiniMax H3 2D Canvas Storyboard Tree](assets/readme/storyboard-tree-en.jpg)

</details>

<details>
<summary>v2.7.0 / v2.7.1 / v2.7.2 (pure 3D-RGB photometric root anchor) 50-second face comparison</summary>

![50-second 10-shot face timeline comparison (v2.7.0 vs v2.7.1 vs v2.7.2)](assets/ref2v/talk50-3way-faces.jpg)

Same Shot 1, prompts and seeds (mid-points of Shots 2, 4, 6, 8 and 10). In `v2.7.2`, global luma `Y` across Shots 2–10 stays within `137.47–138.29` (vs `128.83` at Shot 10 in `v2.7.1`). See [Ref2V-Latent & photometric root anchor benchmarks (CN)](docs/REF2V_LATENT_REFRESH_CN.md) for full metrics and seam comparisons.

</details>

---

## ✨ Core Features

| ⚡ Long-Chain Continuation & Anti-Degradation | 🌿 2D Canvas Storyboard |
| :--- | :--- |
| Native Masked AV clip-by-clip video+audio continuation: non-Off modes append a short scene-root video latent to the tail of `minimax_refs` (`Ref2V-Latent`) as a non-timeline appearance reference, paired with lighting-block weighting and DiT feature guard to reduce drift. | Tree and card-deck views with scene cuts, mid-clip branching, virtual next-shot placeholders, in-place clip renaming, two-sided regeneration, tail-context continuation, and mask editing. |
| **🧩 Combined Latent Continuous Decoding** | **🎛️ Studio Continuation Config** |
| Stitch in AV latent space first, then run a single continuous Video VAE pass + chunked BigVGAN audio decoding with Halo — avoiding per-clip cold-start blur, brightness steps, and audio clicks. | Compact `MiniMax H3 Continuation Config` card: preset pills, overlap frame chips, and a collapsible advanced AV drawer with automatic ComfyUI zh / en localization. |

<a id="mask-edit"></a>

### 🎨 Mask Edit (experimental)

**Already have a continuation workflow and a mask generator? Add just two cables.**

1. Clip Bin Tree Picker **Video Frames** (`video_frames`) → your mask workflow’s **`images`** input.
2. Your mask workflow’s **`MASK`** output → Continuation Applier **Edit mask** (`mask`).

Keep your existing latent, sampler, decoder and saver connections. Select a shot, click **Mask Edit**, describe the change and run. Switch back to **Auto Continue** without disconnecting the mask.

![Two new connections, then a sail repaint and a switch back to Auto Continue](assets/readme/mask-edit-en.gif)

[View the two cables](assets/readme/mask-wiring-en.png) · [Download SAM 3.1 Mask Edit workflow](examples/MiniMaxH3_Mask_Edit_SAM31.json) · The GIF uses the storyboard interface with simulated tracking, repainting and archiving.

<details>
<summary>Starting from scratch? Show the SAM 3.1 and H3 wiring</summary>

#### 1. Connect both outputs of the Clip Bin Tree Picker

Select the shot you want to change. Send `video_frames` to **Run SAM3 Video Track → images** for tracking. Send `latent` to **Continuation Applier → context_latent** to provide the original picture and audio.

Connect the video VAE to the picker if the archived video is missing or does not match. A 124-frame clip with a 39-frame prefix sends 85 visible frames to SAM. The Applier aligns the resulting masks automatically.

#### 2. Convert the tracks into a mask

1. Load SAM 3.1 with **Load Checkpoint**. Connect its `MODEL` to the tracker's `model`, and its `CLIP` to **CLIP Text Encode → clip**. Enter `red sail` and connect the encoded output to the tracker's `conditioning`.
2. Connect **Run SAM3 Video Track → track_data** to **SAM3 Track to Mask → track_data**. To check object IDs, also send the tracks and picker frames to **SAM3 Track Preview**. Set `object_indices` to the desired ID. Leaving it blank combines all objects.
3. Connect **SAM3 Track to Mask → masks** to **Continuation Applier → mask**. White repaints and black protects by default. Any external generator that outputs a standard `MASK` can connect here directly.

#### 3. Sample, preview and save

Use the H3 model for the Applier and set **Native Masked AV**. Describe the desired result in the H3 prompt, for example, “A blue mainsail with a white four-pointed star in the center.” Keep the existing noise, sampler and schedule connections.

| From | To |
|---|---|
| MiniMaxH3ReferenceToVideo → `positive`, empty `LATENT` | Continuation Applier → `conditioning`, `target_latent` |
| Continuation Applier → `model`, `conditioning` | Basic Guider → `model`, `conditioning` |
| Basic Guider → `GUIDER` | SamplerCustomAdvanced → `guider` |
| Continuation Applier → `masked_latent` | SamplerCustomAdvanced → `latent_image` |
| SamplerCustomAdvanced → **`output`** | Context AV VAE Decode → `curr_latent` |
| SamplerCustomAdvanced → **same `output`** | Clip Bin Saver → `latent` |
| Clip Bin Tree Picker → `clip_context` | Clip Bin Saver → `clip_context` |
| Context AV VAE Decode → `images` | Clip Bin Saver → `images` for thumbnails |

Connect both VAEs to the decoder and send its `images` and `audio` to your video output node. Both the PrefixStream decoder and saver restore the full frame. A generic VAE decoder may show only the sampled crop.

The two edges of the pending card let you lock adjacent shots independently. A grey lock means there is no compatible neighbor.

</details>

<a id="tail-context"></a>

### 🔗 Tail-Context Continuation (Head-to-Tail, Seamless Loops & Tail-Locked Openings)

While continuing, branching, or starting a standalone opening shot, you can **lock the tail of the next clip to the head of any archived clip** in the library and sample seamlessly under **Native Masked AV**:

![Tail-Context Continuation: cross-branch head-to-tail bridge, seamless loop, and tail-locked opening](assets/readme/tail-context-en.gif)

- **Common Workflows**:
  1. **Seamless Looping Videos**: Drag the right port back to the head of the opening clip so the final segment transitions smoothly back into frame 1 — suited for **live wallpapers, stream/stage loops, product turntables, and ambient loops** (keep `VHS_VideoCombine`'s `loop_count = 0` when exporting a single loop cycle; closed-loop export automatically applies wrap-around VAE Halo).
  2. **Bridge Two Shots Across Branches**: Already have two favorite clips on separate branches (e.g. Shot 201 and Shot 17)? Link the pending continuation to Shot 17 to generate the transition bridge between them and export the full joined storyline in one continuous pass.
  3. **Generate Prequels & Openings (Tail-Locked Root / Scene Cut)**: Switch to **Standalone Opening** or **Scene Cut** and link its right port to an existing clip's head to generate a new opening that lands cleanly on that clip with zero left-side context.
  4. **Mid-Clip Shortcut**: Combine with **Mid-Clip Branch Cut** to cut out the second half of a shot and bridge directly into another clip's head.
- **Interaction**: Drag a magnetic wire directly on the tree canvas (with edge auto-pan), click the port for **click-to-pick mode** (`Esc` to cancel), or pick/clear the target from the sidebar **🔗 Tail Context (Head-to-Tail)** selector in either Tree or Deck view.

<a id="import-video"></a>

### 📥 Import an Existing Video as a Clip

Choose an external video in **MiniMax H3 Clip Bin Tree Picker** and click **Import**. The plugin encodes video and audio in chunks, saves them as **one clip**, and selects it so you can continue, branch, or loop back into it right away.

![Import a video from the left sidebar, drag IN to trim it, then double-click the new clip to check its resolution](assets/readme/import-video-en.gif)

*The GIF shows the Clip Bin interface with a sample project and simulated encoding progress.*

**One-time setup** — Connect an H3 video VAE with an encoder to `video_vae` and an H3 audio VAE to `audio_vae` (you can reuse existing loaders; both connections are required even for silent footage). Make sure `ffmpeg` and `ffprobe` are available.

1. **Choose where the clip goes.** Scroll to the bottom of the left sidebar and click **+ Import video** for a standalone clip, or right-click an existing clip in the tree to import as a scene cut after it.
2. **Choose a file and range.** Drop a file or use the picker. If your browser previews the video, drag **IN / OUT** to trim a range; optionally rename the clip or clear **Keep audio** (silent footage gets a silent audio track).
3. **Import and inspect.** Click **Import**. The job runs separately without triggering the sampler. Double-click the new clip in the tree to check **Video resolution** in the right panel.

- **Duration alignment**: After converting to 24 fps, up to 16 frames are trimmed from the start of the selection to fit the H3 temporal grid while preserving the ending (minimum 5 frames). For example, a 10 s / 240-frame selection aligns to 226 frames (~9.42 s).
- **Resolution & auto center-crop**: Defaults to Auto (matching the parent or an existing H3 clip), or choose Original size, a preset long edge, or a custom length. Small aspect mismatches (`<= 10%` crop loss, such as 32-pixel alignment) cover-scale and center-crop without black bars; larger aspect gaps pad with black bars to preserve framing. Keep canvas dimensions consistent across clips for full-lineage export.
- **Storage**: The original upload is kept in ComfyUI's `input/minimax_import`, while the Clip Bin stores the trimmed preview and AV latents.

<a id="two-sided-retake"></a>

### 🔁 Mid-Clip Branching & Two-Sided Regeneration

Retake a clip in the middle of a sequence while keeping the original — the new take locks onto both the preceding tail and the following head and rejoins the same downstream clip:

![Shot 9 retake shortcut with dashed links to the tail of Shot 8 and the head of Shot 10](assets/readme/two-sided-retake.png)

1. In the Storyboard Tree, hover over the target clip (e.g. **Shot 9**) and click **Retake**. If multiple downstream clips exist, select the rejoin target in the sidebar and confirm.
2. The dashed lines indicate the audio and video context locked during sampling (previous tail + next head). Keep **Native Masked AV**, edit the prompt, and queue generation.
3. Once saved, click the **Original** or **Retake** card to switch the active route through the same downstream clip, then click **Export Only**.

Also supported: **[Trim and continue](docs/USER_GUIDE_EN.md#trim-and-continue)**, **New Scene Cut**, **in-place clip renaming**, and **timeline scene-cut reordering** in the detail modal.

---

## 🧠 How It Works

<details>
<summary><b>Why Combined Latent Continuous Decoding Solves Most Seam Degradation</b></summary>

> Special thanks to [@FrancescoSaverioZuppichini](https://github.com/FrancescoSaverioZuppichini) for the architectural insight in [Issue #3](https://github.com/knoic/ComfyUI-MiniMaxH3-PrefixStream/issues/3) that directly inspired the v2.0 continuous latent decoding overhaul.

In clip-by-clip video continuation, **much of the visible seam degradation (soft clip starts, luminance/color steps, detail drift, and audio pops) comes from decoding each clip independently through the VAE**:

- **Causal 3D Video VAE Cold-Start Boundaries**: MiniMax H3's video VAE relies on causal temporal context from preceding frames. Decoding each clip from a zero state starves its opening frames, creating softer detail and brightness/color offsets at every join.
- **BigVGAN Audio VAE Seam Discontinuities**: Independent audio decoding introduces phase steps or audible clicks at clip boundaries.

**Solution — stitch in Latent space first, then decode continuously:**

1. **Full-Lineage / Range Continuous Export (`Clip Bin Lineage Decode`)**: Auto-detects per-clip overlaps (including mixed `5 / 22 / 39f` chains), stitches the route in AV Latent space, and runs **one continuous Video VAE pass** + **chunked BigVGAN Audio VAE decoding with Halo** (`256 core + 32 halo` ticks + global peak normalization). Closed-loop exports add wrap-around edge frames before cropping.
2. **Single-Clip Context Preview (`Context AV VAE Decode`)**: Prepends the full previous clip latent before decoding and crops out only the newly generated frames and audio.

</details>

<details>
<summary><b>Anti-Degradation Stack & Continuation Presets</b></summary>

- **Anti-Degradation Components (Zero Extra NFE)**:
  - **Root-Anchored Spectral & Photometric Clamp (`spectral_clamp_strength`, default `0.0`; enable as needed for long chains or loops)**: Uses a normalized step window decoupled from `sigma_shift_video` (skipping the final step), paired with a 24ch→3D RGB linear subspace derived from measured `minimax_h3_video_vae_fp16` responses and continuous cross-cycle interpolation to stabilize highlights/shadows without 17-frame luminance ripple; auto-bypasses real scene cuts.
  - **Seam-Guarded Lighting-Block Attention Weighting (`ref_lighting_balance`, default `x1.6`)**: Protects seam-adjacent steps from jump-cuts while steering lighting/skin blocks (31–47) toward crisp visual references (`ref_img` or the bridge right target).
  - **DiT Feature Guard (`dit_feature_guard`, default `0.55`)**: Applies tapered spatial HF damping to inherited prefix tokens across blocks 26–47 and per-phase feature alignment on bridge/tail-connect windows.
  - **Bridge / Loop Endpoint Calibration**: Exact per-phase (`0..4`) 9-channel photometric alignment, late-approach full-24ch alignment, wide 2D macro lighting alignment, and structure/motion-gated medium-scale local convergence, paired with left-seam guards on short prefixes.
- **Three Built-In Presets**:
  - **⚡ One-Take ★** Select the preset to enable [Smart Refresh](docs/USER_GUIDE_EN.md#one-take). It borrows appearance from the scene root only when drift persists, framing matches and recent motion is stable. Existing `Off` workflows retain normal continuation.
  - **🌊 No-Ref 60s+ (`Deep Sink`)**: For pure T2V long chains without `ref_img` / `ref_video` — matches framing from a 4-point Segment-1 bank at a constant `51f` relative RoPE gap (automatically skips static FL2VA `cond` injection when an external `ref_video` is present).
  - **🎯 Talking Head** adapts scene-root history to the sampling schedule for a single speaker. Try Euler and 39 frames of overlap. Existing Keystone workflows keep their original behavior.

</details>

---

## 🔀 Workflow Overview

![Generate a new clip or export saved clips](assets/readme/workflow-en.svg)

---

## 🧩 Core Nodes

### Continuation and storage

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
| [`MiniMaxH3_Mask_Edit_SAM31.json`](examples/MiniMaxH3_Mask_Edit_SAM31.json) | **Mask Edit (SAM 3.1 Tracking + H3 Local Repaint + Auto Switch Back)** |
| [`MiniMaxH3_LatentChain_ContinuousDecode.json`](examples/MiniMaxH3_LatentChain_ContinuousDecode.json) | Lightweight Continuous Export Only (No DiT) |
| [English Node Guide](docs/USER_GUIDE_EN.md) · [中文节点指南](docs/USER_GUIDE_CN.md) | Visual guide to continuation, retakes, export and wiring |
| [Ref2V-Latent (CN)](docs/REF2V_LATENT_REFRESH_CN.md) · [Refresh V2 (CN)](docs/REFRESH_V2_CN.md) · [Degradation Analysis (CN)](docs/DEGRADATION_ANALYSIS_CN.md) | Purpose, implementation, limits, and 50s Huang Rong comparison |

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
python -m unittest discover -s tests -p "test_*.py" -v
node tests/test_clip_bin_frontend.cjs
node tests/test_continuation_ui.mjs
```

</details>

---

## 📋 Changelog

### v2.7.2 · Pure 3D-RGB photometric root anchor (anti-darkening)

- Added [`pipeline/root_photo_anchor.py`](pipeline/root_photo_anchor.py) (`OUTER_SAMPLE` wrapper): aligns low-frequency exposure and contrast to the scene root per phase (`p0` / `p1..4`) strictly inside the measured 3D linear RGB subspace of `minimax_h3_video_vae_fp16` via ridge pseudo-inverse projection. The 21D orthogonal texture/geometry/motion subspace gets zero perturbation and the protected prefix stays bit-exact.
- Includes two guards plus seam smoothing: a **same-sign highlight guard** (applies clamped shift/scale only when median `q50` and highlight `q90` shift in the same direction, avoiding wash-out on wide pullbacks), a **scene-cut taper** (ramps linearly to zero as `mean(|q50_v - q50_r|)` rises from `0.35` to `0.60`), and a 10-step cosine ramp from the seam.
- Automatically enabled on non-**Off** modes alongside `Ref2V-Latent`; skipped when `spectral_clamp_strength > 0`, an external `ref_video` is connected, or no scene root is available. Across the 50s 10-shot talking-head run, global `Y` stayed at `137.47–138.29` over Shots 2–10 (vs `128.83` at Shot 10 in `v2.7.1`). [Benchmarks & 3-way comparison (CN)](docs/REF2V_LATENT_REFRESH_CN.md#34-v272-纯-3d-rgb-光度根锚定防渐进变暗)

### v2.7.1 · One-Take Smart Refresh, Ref2V-Latent and global audio-video sync

- Added the **One-Take** preset and gated history refresh mode, refreshing older history only when channel drift, framing and recent motion pass fixed thresholds while keeping the last two video steps and parent audio.
- Enabled **Ref2V-Latent** across all non-**Off** modes: reuses a phase-0 aligned scene-root video latent block (`12` steps for `target_t <= 42`, `7` steps for `target_t > 42`) appended to the tail of `minimax_refs` after text encoding as a non-timeline appearance reference. Auto-skips external `ref_video`, mask edits, bridges and head-trimmed roots. [Implementation & benchmarks (CN)](docs/REF2V_LATENT_REFRESH_CN.md)
- Added a **global exact audio-tick grid with sub-tick Audio RoPE phase compensation** (`target_audio_t` adjusted by ±1 tick as needed and `audio` / `cond_audio` shifted by `-1/3 / 0 / +1/3` ticks), eliminating cumulative A/V sync drift on continuations such as `158f/39f` and `141f/56f`. Legacy archives without the new metadata automatically use monotonic piecewise waveform alignment during continuous lineage decoding.

### v2.7.0 · Talking Head and adaptive history refresh

- Choose **Talking Head** in Continuation Config. The Applier follows the selected branch to the scene's first clip and keeps recent motion and audio at the join. Existing Fixed Shot workflows retain Keystone.
- Auto reads the sigma schedule and overlap length. Euler can correct persistent drift when predictions stabilize. Other samplers use history refresh only. Tested with DMAD at 4 and 6+1 steps and Ref2V Turbo at 8 steps.
- The optional `MiniMax H3 Refresh V2` experimental node exposes window matching, temporal gaps and Legacy 7. [Setup and compatibility](docs/USER_GUIDE_EN.md#talking-head)

### v2.6.0 · Mask Edit (Experimental) & SAM 3.1 Example Workflow

- Added [Mask Edit (experimental)](#mask-edit): switch the Storyboard Tree Picker to **Mask Edit** and add just two cables (`video_frames → images`, `MASK → mask`) to repaint masked regions of an existing clip while preserving original framing and audio. Switching back to **Auto Continue** automatically skips the private mask branch without disconnecting wires.
- Supports automatic local cropping, spatial/temporal mask expansion, inward latent-space feathering, mask inversion (with missing-frame protection), and automatic full-frame restoration in both `Context AV VAE Decode` and `Clip Bin Saver`.
- Pending mask-edit cards support independent **left / right neighbor locking** so edited versions save alongside the original and rejoin downstream clips cleanly.
- Added a ready-to-use SAM 3.1 mask-edit example workflow: [`examples/MiniMaxH3_Mask_Edit_SAM31.json`](examples/MiniMaxH3_Mask_Edit_SAM31.json).

### v2.5.2 · Auto center-crop import, reduced cycle flicker, and cleaner bridge seams

- Clip Bin video import now auto-fits by aspect difference: small mismatches (`<= 10%` crop loss, such as 32-pixel alignment) cover-scale and center-crop without black bars, while larger aspect gaps pad to preserve framing.
- Bridge / tail-connect calibration now runs exact per-phase (`0..4`) 9-channel photometric alignment, late-approach full-24ch alignment, wide 2D macro lighting alignment, and structure/motion-gated medium-scale local photometric convergence, paired with left-seam guards.
- Root-anchored per-cycle photometric calibration now linearly interpolates deltas across valid cycles and blends single-step `p0` adjustments toward adjacent `p1..4` shifts, reducing 17-frame luminance ripple when `spectral_clamp_strength` is enabled.
- When `Deep Sink` is used on `ref2va` continuations with an external `ref_video`, FL2VA `cond` keyframe injection is automatically skipped to prevent end-frame pose snapping back to the root anchor.

### v2.5.1 · Fix continuation color/brightness drift and loop seams

- Updated H3 video RGB channel weights using measured `minimax_h3_video_vae_fp16` responses, and removed global background mean tinting when only a cross-scene reference image is used.
- Tail-context / bridge continuations now run anti-degradation, target-side lighting rebalance, and endpoint RGB ramp calibration; `Fixed Shot Keystone` now also runs post-sample root photometric calibration.
- Increased the right-side locked tail context cap from 22 to 39 frames, and closed-loop exports now decode with wrap-around edge frames before cropping.
- `spectral_clamp_strength` now defaults to `0.0` (optional).

<details>
<summary><b>Earlier releases (v2.5.0 – v2.2.0)</b></summary>

- **v2.5.0**: Added [Clip Bin video import](#import-video) (IN/OUT trimming, 24 fps H3 grid alignment, and auto resolution matching).
- **v2.4.0**: Added [Tail-Context Continuation](#tail-context) (seamless loops, cross-branch head-to-tail bridges, tail-locked openings, and mid-clip shortcuts).
- **v2.3.1**: Added in-place clip renaming, side-by-side clip detail layout with copyable prompts, and scene-cut timeline reordering/reset.
- **v2.3.0**: Added configurable media library directory via `clip_bin_config.json` or `MINIMAX_CLIP_BIN_DIR` with tighter local path checks.
- **v2.2.0**: Added [Two-Sided Regeneration](#two-sided-retake) to retake a mid-sequence clip while keeping the original and rejoining the same downstream clip.

</details>

---

## 🙏 Acknowledgements & License

Special thanks to the contributors and open-source projects that inspired this work:

- [@FrancescoSaverioZuppichini](https://github.com/FrancescoSaverioZuppichini) — for the insightful review in [Issue #3](https://github.com/knoic/ComfyUI-MiniMaxH3-PrefixStream/issues/3) identifying per-clip VAE seam degradation and proposing **combined multi-window latent stitching + single continuous decoding**
- [ComfyUI-H3-Motion-Context](https://github.com/NikoDemon80/ComfyUI-H3-Motion-Context) (H3 temporal grid phase alignment & 5/3 AV scaling)
- [Herrgotts-H3-Infinite-Continuation-Suite](https://github.com/HerrgottMargott/Herrgotts-H3-Infinite-Continuation-Suite) (Native Masked AV per-stream masking)
- [sfumato-ai/tela](https://github.com/sfumato-ai/tela) (Continuous multi-window decoding & chunked BigVGAN audio decoding with Halo)
- [ComfyUI-NKD-Basic-Tools](https://github.com/Nekodificador/ComfyUI-NKD-Basic-Tools) (Masked AV latent packaging, local crop-and-stitch inpainting ideas, and `NKDAVLatent` audio format compatibility)

Licensed under the [MIT License](LICENSE).
