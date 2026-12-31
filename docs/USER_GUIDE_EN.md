# MiniMax H3 visual guide · v2.8.0

[简体中文](USER_GUIDE_CN.md) · [Prompt Guide](PROMPT_GUIDE_EN.md) · [Install](../README_EN.md#-installation) · [First clip](#first-clip) · [Storyboard](#storyboard) · [Trim and continue](#trim-and-continue) · [Retake](#retake-a-middle-clip) · [Export](#export) · [Core nodes and wiring](#core-nodes-and-wiring)

Use **Queue** in ComfyUI to generate a new clip. Use **Export Only** at the bottom left of the storyboard to turn saved clips into a movie.

![Generation sends a new clip to preview and storage. Export Only joins saved clips without running the sampler.](../assets/readme/workflow-en.svg)

## First clip

Drag the [full workflow](../examples/MiniMaxH3_PrefixStream_v1.0.json) into ComfyUI. Select your H3 model, text encoder, video VAE and audio VAE. The example also uses VideoHelperSuite, KJNodes and LayerStyle.

1. Open the project menu at the top left of **Clip Bin Tree Picker**. Click **+ New** and choose **Auto Continue**.
2. In **Continuation Config**, choose **One-Take** and start with **39** overlap frames. Write your opening prompt and queue once.
3. When the first card appears, select it. Describe the next action and queue again. You should see two linked cards.

**Which preset fits the shot?** Newly created Config nodes default to **One-Take** (existing saved workflows keep their stored mode):

| Preset | Best for | v2.8.0 Anti-Degradation Stack |
| :--- | :--- | :--- |
| **One-Take (Default)** | Moving camera, long single takes, or reference-guided clips | Gated `RefreshV2` + `Ref2V-Latent` + in-loop `Uni21D` + Closed-Loop 21D + `3D-RGB (1.0, ramp=4)` |
| **No-Ref 60s+ (`Deep Sink`)** | Pure T2V long chains without a reference image | Constant `51f` relative RoPE + `Ref2V-Latent` + Closed-Loop 21D + `3D-RGB (1.0, ramp=4)` (`Uni21D` when `tail_noise_aug=0`) |
| **Talking Head** | Single-speaker close-ups (39 frames overlap recommended) | Quiet-window `RefreshV2` + `PhaseDrift C` + `Ref2V-MultiKey` + `Uni21D` + Closed-Loop 21D + `3D-RGB (1.0, ramp=4)` |
| **Off (Light Guard)** | Pure parent timeline with zero extra VRAM/tokens | Zero-cost Closed-Loop 21D + `3D-RGB (1.0, ramp=4)` (no `RefreshV2` / `Ref2V` / `Uni21D`) |

No separate Refresh node is needed. Closed-Loop 21D and the `3D-RGB` photometric anchor auto-skip when an external `ref_video` is connected or `spectral_clamp_strength > 0` (`Ref2V-Latent` also skips with an external `ref_video`). Euler supports adaptive drift correction in Talking Head; other samplers use history replacement only. [Talking Head & Refresh V2](REFRESH_V2_EN.md) · [Ref2V-Latent & Closed-Loop 21D](REF2V_LATENT_REFRESH_EN.md)

<a id="one-take"></a>

## One-Take · Smart Refresh (New-Node Default)

Newly created Config nodes default to **One-Take** (or pick **Smart Refresh** manually) with your parent selected in the Clip Bin Picker and 39 frames of overlap. Saved workflows set to **Off** stay on pure parent history, while automatically receiving the zero-cost Closed-Loop 21D + `3D-RGB` photometric root guard.

The Applier compares the actual handover with the current scene root. It refreshes older history only for persistent channel drift, similar framing and stable recent motion. The two latest latent steps and audio come from the parent. No extra model pass or prediction correction is used, while `Ref2V-Latent`, in-loop `Uni21D`, and v2.8.0 Closed-Loop 21D + `3D-RGB (1.0, ramp=4)` run with dual framing-change guards that auto-bypass wide pullbacks.

External video references disable both timeline refresh and tail `Ref2V-Latent` injection (12 clean root steps when `target_t <= 42`, 7 steps when `target_t > 42`). Overlap below 22 frames, insufficient root history, tail noise, spectral correction or context denoise disable the timeline refresh. Bridges, retakes and mask edits keep their own paths. Use a scene cut when the next prompt changes the setting. The decision uses past frames only. Check the console for `[One-Take] refresh=True` or `[Ref2V-Latent] Appended tail scene-root video ref`, or select **Off** to keep pure parent history.

<a id="talking-head"></a>

## Talking Head

[Download the 50-second Huang Rong demo](https://github.com/knoic/ComfyUI-MiniMaxH3-PrefixStream/releases/download/v2.7.0/HuangRong_50s.mp4). Start at 36 seconds to see the speaker rest her cheek in her palm and hold the pose across a clip boundary.

1. Update the plugin, restart ComfyUI and refresh the browser. In your Clip Bin workflow select **Talking Head** and 39 frames of overlap. Existing Fixed Shot workflows keep their previous behavior until you change presets.
2. Generate the opening clip normally. For each continuation, select the parent in the Picker and describe the next line and action. The Applier finds the first clip in the current scene along the selected branch. To carry a gesture across a join, start the next prompt by describing the pose.
3. Select the last clip, connect both VAEs and use **Export Only** for continuous decoding. The demo uses a 158-frame opening followed by nine clips adding 119 frames each. The first 1,200 of the resulting 1,229 frames give 50 seconds at 24 fps.

Euler supports adaptive drift correction. Other samplers use history replacement only. Refresh is skipped for a five-frame overlap, a missing scene root or a root trimmed at the start. Use a scene cut or One-Take for large camera moves or a change of speaker.

**Avoiding start/end gibberish** — In v2.8.0, `Auto` audio mode (without external `ref_audio`) respects `audio_feather_ticks = 0` for both **Talking Head** and **One-Take** (removing the implicit 4-tick / 100 ms boundary redraw), and `RefreshV2` selects a quieter phase-0 Shot 1 window via `select_quiet_window` to minimize lip-vs-audio prefix conflict. Keep script pacing matched to clip duration (~5 s for 119 new frames); when a line finishes early, explicitly prompt a natural closed-mouth pause/silence at the end so H3 does not invent filler speech. See the [Continuation Prompt Guide](PROMPT_GUIDE_EN.md) for templates and tested examples.

**Advanced controls** are available through the standalone MiniMax H3 Refresh V2 node. Leave the preset off when using this node. Connect the Applier model and target latent, select the scene root with another Picker and send the resulting model to BasicGuider. Auto follows the sigma schedule. Legacy 7 keeps the seven-step Euler reference for 158-frame windows and 39-frame overlaps.

## Storyboard

![The blue line connects Shot 2 to Shot 8. Export Only shows two clips at the bottom left.](../assets/readme/storyboard-tree-en.jpg)

Here **Shot 8** is selected. The blue line shows what will play if you click **Export Only** now — **Shot 2 → Shot 8**. The dashed box shows where the next clip will appear if you queue again.

| To do this | Try this |
| --- | --- |
| Try another ending | Select an earlier card, change the prompt and queue. The original branch stays available. |
| Keep the opening and change the ending | [Trim and continue](#trim-and-continue) from a point inside the clip. The original stays intact. |
| Cut from a wide shot to a close-up | Select the wide shot, choose **New Scene Cut** and queue. The close-up follows it with fresh video and audio. |
| Start a separate sequence | Choose **Independent Root** to start a new branch with no preceding clip. |
| Rename a clip | Click its title, type `S02_SH03_A` and press **Enter**. Clear the name and save to restore the original. |
| Reorder scene cuts | Double-click a card and choose **Cut after** under **Timeline order**. A seamless continuation keeps its original preceding clip. |

## Trim and continue

If a character’s movement goes wrong during a turn, start a new take just before the turn. **The original clip stays intact. Only the new branch skips the old ending.**

![Cut at about 3 seconds. The original keeps all 124 frames. The new branch keeps the first 73 frames and adds new footage.](../assets/readme/mid-clip-en.svg)

1. **Pick a cut point.** Select the card and drag **Continue Next Clip From** in the left sidebar. You can also double-click the card, pause the preview and click **Continue from 3.0s**. The button shows the nearest available cut time.
2. **Generate a new branch.** Check the time in the sidebar, revise the prompt and queue. To cancel the trim before queuing, click **End**.
3. **Export the new ending.** Select the new card as the endpoint, include the original clip in the export range and click **Export Only**. Both video and audio switch to the new take at the cut.

## Retake a middle clip

![The dashed lines show how a new Shot 9 connects the end of Shot 8 to the start of Shot 10.](../assets/readme/two-sided-retake.png)

1. Hover over **Shot 9** and click **Retake** (the blue button on the middle card). If prompted, select **Shot 10** and click **Use Both Contexts**.
2. Check that the dashed lines reach **Shot 8** and **Shot 10**. Use **Native Masked AV**, revise the prompt for Shot 9 and queue.
3. Once saved, click **Original** or **Retake**. Check that the blue line runs through the version you want.

## Two-Pass Sampling (Upscale & Refine)

![MiniMax H3 Two-Pass modes, disk isolation, stack flip compare, and one-click upgrade](../assets/readme/two-pass-en.gif)

Multiple zero-bloat two-pass styles are supported with 100% compatibility for existing single-pass workflows:

- **Same-resolution two-pass (zero extra nodes)**: Split sigmas with `SplitSigmas` on the existing `Continuation Applier` setup. All `OUTER_SAMPLE` anchors run only on the final clean pass (`sigma_end <= 1e-4`), skipping intermediate passes automatically.
- **Three Two-Pass Example Workflows (Single-Bus + Single-Saver, 5-zone layout)**:
  1. **Mode 1 (Recommended default) [`MiniMaxH3_PrefixStream_TwoPass.json`](../examples/MiniMaxH3_PrefixStream_TwoPass.json)**: Full Pass 1 (`1→0`) + Latent Upscale + Re-noised Pass 2. Auto-checkpoints clean Pass-1 `latent.safetensors`, locks audio in `Auto`, and supports `pass1_only / two_pass / pass2_only` stage switching.
  2. **Mode 2 (Truncated `x0` / LBH / Spark-H3) [`MiniMaxH3_PrefixStream_TwoPass_TruncatedX0.json`](../examples/MiniMaxH3_PrefixStream_TwoPass_TruncatedX0.json)**: `BasicScheduler(8) + SplitSigmas(4)` feeds `denoised_output` (`x0`) into the upscaler and refines with `ManualSigmas (0.9035→0.0)`. Defers archiving until convergence, storing HD `pass2_latent.safetensors` alongside a derived converged low-res `latent.safetensors`.
  3. **Mode 3 (Continuous Split / Warmup Swap) [`MiniMaxH3_PrefixStream_TwoPass_SplitWarmup.json`](../examples/MiniMaxH3_PrefixStream_TwoPass_SplitWarmup.json)**: `SplitSigmas` splits `1→0.x` and `0.x→0` into `DisableNoise` at `upscale_factor=1.0` (ready for optional `pass2_model` swap). Skips intermediate noisy checkpoints and disables `pass1_only / pass2_only` bypass so mid-trajectory noise is never decoded.
- **Sharpness schedule tip (`ManualSigmas`)**:
  - Under H3's default `shift=12`, `BasicScheduler(simple, 4, 0.45)` emits `[0.9231, 0.8780, 0.8000, 0.6316, 0.0]`, leaving only one jump from `0.6316` to `0.0` which can soften fine details.
  - Prefer `ManualSigmas` to populate low-sigma steps: `0.9035, 0.8000, 0.6316, 0.3158, 0.0000` (same 4-step cost, great for 1.5×) or `0.8500, 0.6800, 0.4200, 0.2000, 0.0000` (stronger structure preservation + crispness).
- **Dual-port third-party compatibility**: Picker `Latent` (slot 0) strictly outputs clean Pass 1, while trailing `Pass 2 Latent` (slot 7 on Picker, slot 8 on TreePicker) outputs Pass-2 HD (falling back to Pass 1 if absent) for third-party nodes.
- **Stack flip, on-demand compare & one-click `↑ P2` badge**:
  - Left rail shows **`Pass 1` / `1+2 HD` / `Upgrade P2`**, `P1 / P2 HD` badges, filters, and `Remove P2` revert.
  - `P2 HD` cards stack both passes: click `⇄` or the peeking rim to flip to the Pass-1 draft, and click the top-right badge to open wipe/side-by-side comparison (Pass 1 archives latent only by default; decode on demand inside the modal).
  - **One-click upgrade**: When an active `MiniMaxSecondPassPrepare` node exists (outside mask-edit mode and excluding `split_warmup` clips), **hovering any `P1` badge turns it into a teal `↑ P2` button. Click once to arm `Upgrade P2` in place targeting that clip (no sidebar trip); click again to cancel and restore `1+2 HD`**.
- **`audio_mode = Auto`**: Locks all Pass-1 audio when Pass 1 ended cleanly at `sigma = 0`, and keeps joint AV denoising active for `SplitSigmas`.

## Export

Pick the last clip first. You can stay in the full workflow or open the [export workflow](../examples/MiniMaxH3_LatentChain_ContinuousDecode.json) and select your project and both VAEs.

| Clips to export | Select | Set the start |
| --- | --- | --- |
| Shot 2 → 8 → 9 → 10 | Shot 10 | Click **Full Chain** if you pinned a start earlier. |
| Shot 8 → 9 → 10 | Shot 10 | Click **Start** on Shot 8. |
| Shot 9 alone | Shot 9 | Click **Start** on Shot 9. |

Check the clip count at the bottom left and click **Export Only**. Video Combine saves a 24 fps MP4 in the example without running the sampler again. New continuations automatically align audio on a global integer tick grid with sub-tick RoPE phase compensation; older archives with cumulative tick drift automatically use piecewise waveform alignment during continuous export.

## Seamless Loops & v2.11.0 Compatibility Notes

- **`loop_mode` (appended optional input on `MiniMaxPrefixCacheConfig`)**: same-scene closed loops default to `Seamless Loop` (single-pass native K-steering without altering saved workflow widget indices); `Original` keeps the legacy path, while `Mask` / `Mask + Keyframe` freeze the opening frames.
- **`repair_loop_seam` (appended optional input on `MiniMaxClipBinLineageDecode`)**: enabled by default for complete same-scene loops (flow/photometric smoothing plus local-slice WSOLA audio blending; skipped automatically on non-loops).
- **New loop nodes**: `MiniMaxLoopTakeSelector` (ranks 2–4 loop endings before trimming using combined video seam metrics and latent audio seam error) and `MiniMaxClipBinLoopRefineDecode` (non-destructive dual-end ring seam refinement, safely handling audio-less loops).
- **Attention & timeline hardening**: all attention hooks chain through `optimized_attention_override` (see [ATTENTION_COMPAT_EN.md](ATTENTION_COMPAT_EN.md)); `v2.11.0` keeps anti-degradation algorithms and default parameters frozen at `v2.10.0` while hardening `TimelineSession` locking, atomic MP4 export, `Map`-backed `graph.links`, and Windows `disk_stream` `ffmpeg` fallback.

<details>
<summary>Change the media library folder</summary>

The library defaults to `minimax_h3_bins` under ComfyUI’s output folder. To keep existing projects, copy the folder contents to the new location first. Edit [clip_bin_config.json](../clip_bin_config.json) in the custom node folder and refresh the library.

```json
{ "clip_bin_dir": "D:/MiniMaxMedia" }
```

Set the destination for the final movie in Video Combine.

</details>

## Core nodes and wiring

Suppose Shot 10 has 124 frames and shares 39 with Shot 9. Send the full sampler output to **④ Context AV VAE Decode** and **⑤ Clip Bin Saver** in parallel. The decoder previews the 85 new frames. The Saver keeps all 124 for future clips and export.

![Six core nodes and their main ports. Select Shot 9, set the overlap, preview and save Shot 10, then export Shots 8 through 10.](../assets/readme/core-nodes-en.svg)

The diagram shows the main ports. The example is already wired. If you prefer Deck view, you can use **Clip Bin Picker** in place of ①. Both pickers have the same ports.

<details>
<summary>Show the port connections</summary>

| From | Connect to |
| --- | --- |
| H3 model and `MiniMaxH3ReferenceToVideo` outputs `positive` and `LATENT` | Continuation Applier → `model`, `conditioning` and `target_latent` respectively |
| Continuation Config → `cache_config` | Applier → `cache_config` |
| Picker → `latent` | Applier → `context_latent` |
| Applier → `model` and `conditioning` | BasicGuider → `model` and `conditioning`. Also feed the model to BasicScheduler. |
| Applier → `masked_latent` | SamplerCustomAdvanced → `latent_image` |
| Sampler → `output` | Context AV VAE Decode → `curr_latent` **and** Clip Bin Saver → `latent` |
| Picker → `clip_context` | Context AV VAE Decode and Saver → `clip_context` |
| Context AV VAE Decode → `images` and `audio` | Preview Video Combine. Also send `images` to Saver → `images`. |
| Preview Video Combine → `Filenames` and the current prompt text | Saver → `video_file_name` and `prompt` respectively |
| Picker → `lineage` | Clip Bin Lineage Decode → `lineage` |
| Clip Bin Lineage Decode → `images` and `audio` | A separate Video Combine or other file output node |

For sound in both preview and export, connect `video_vae` and `audio_vae` to both decoders. Feed the full sampler output directly to the Saver’s `latent` input.

</details>

[Credits and references](../README_EN.md#-acknowledgements--license)
