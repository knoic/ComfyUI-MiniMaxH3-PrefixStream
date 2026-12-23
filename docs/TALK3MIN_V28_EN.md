# Huang Rong 3-Minute (36-Shot) Benchmark: Stability, Prompt Archive & Shot 18 Fix

[简体中文](TALK3MIN_V28_CN.md) · [Ref2V-Latent & Closed-Loop 21D](REF2V_LATENT_REFRESH_EN.md) · [Continuation Prompt Guide](PROMPT_GUIDE_EN.md) · [Back to README](../README_EN.md)

2026-12-23 · Project: `HR_TalkingHead_3min_v28` · Export: `HuangRong_3min.mp4` (`180.00s` / `4,320` frames, `102.0 MB`)

---

## 1. Experiment Setup & Scope

- **Lineage construction**: Cloned Shots 1–10 from `HR_TalkingHead_50s_v28`, then extended continuously through Shots 11–36 using the production v2.8.0 `MiniMaxPrefixCacheApplierNode`. Exported in one continuous pass via `MiniMaxClipBinLineageDecode` (`180s`). Local scripts and raw JSON: `output/run_talk3min_v28.py`, `output/talk3min_v28.json`, `output/retake_shot18_3min.py`, `output/retake_shot18_summary.json`.
- **Settings**: `608 × 832`, `24 fps`, `Minimax-h3_Singularity_x_10Eros-Max_PRISM_int8.safetensors`, DMAD LoRA `0.8` (`dmad_minimax_h3_4step_full_critic_comfyui.safetensors`), Euler / simple `6+1` steps, `158f` window / `39f` overlap (`119f` ≈ `4.96s` new per continuation), preset `Talking Head (口播模式)`, `dit_feature_guard=0.55`, `ref_lighting_balance=1.6`, `spectral_clamp_strength=0.0`, `tail_noise_aug=0.0`, `audio_feather_ticks=0`, seeds `624100..624135`.
- **Prefix check**: All 35 continuations verified `prefix_max_err = 0.0` (bit-exact hard prefix).
- **Scope**: Single-subject, fixed-camera, steady-daylight talking head. Large relighting, multi-subject scenes, heavy camera moves, or other LoRA/sampler setups require separate validation.

---

## 2. 3-Minute Quantitative Stability

![Huang Rong 3-minute 36-shot keyframe timeline (Shots 01–36)](../assets/ref2v/talk3min-v28-timeline.jpg)

| Metric | Shot 1 Baseline | Min 1 (Shots 2–12) | Min 2 (Shots 13–24) | Min 3 (Shots 25–36) | All 2–36 Mean | Slope / Shot |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 21D Full Exc ↓ | 20.88% | 17.10% | 15.34% | 15.97% | 16.11% | `-0.0442%` |
| 21D Tail Exc ↓ | 19.57% | 14.78% | 13.49% | 11.62% | 13.25% | `-0.1328%` |
| Cheek 8–32 px ↓ (excl. Shot 8) | 10.37 | 10.22 | 9.39 | 9.81 | 9.78 | `-0.0169` |
| Eye HF ↑ (excl. Shot 8) | 4.75 | 4.90 | 4.85 | 4.92 | 4.89 (Shot 36: `5.86`) | `+0.0039` |
| Global `Y` | 140.72 | 140.26 | 139.70 | 139.47 | 139.79 | `-0.0382` |
| `mean_L2` ↓ | 0.0298 | 0.0405 | 0.0559 | 0.0750 | 0.0576 | `+0.0017` |
| `ch16_d` | `-0.0018` | `+0.0052` | `+0.0061` | `+0.0067` | `+0.0060` | `+0.0002` |
| `stdR 0–13 / 14–23` | `0.999 / 1.000` | `0.998 / 1.017` | `0.996 / 1.019` | `1.002 / 1.024` | `0.999 / 1.020` | `+0.0002 / +0.0004` |

- **35 seams**: Across all 35 joins, `raw` mean `1.221` (max `2.748`), `blur` mean `1.241` (max `3.060`), and `warp` mean `1.159` (max `2.259`). Excluding the single prompt-induced `17→18` outlier, the other 34 joins average `raw 1.176` (max `1.812`) and `warp 1.127` (max `1.962`).
- **Trends**: Across Minutes 1–3, both `21D` exceedance and cheek band energy stay below the shared Shot 1 baseline, eye HF remains steady (no progressive smoothing), and global `Y` shifts gently from `140.72` to `139.47` (`-0.0382/shot`). Shot 36 ends with an over-the-shoulder glance and silence (`mean_L2 = 0.1895`, reflecting the closing pose shift).

<details>
<summary>Show all 36 per-shot metrics</summary>

| Shot | Time (s) | 21D Full Exc | Cheek 8–32 px | Eye HF | Global `Y` | `mean_L2` | `ch16_d` | Incoming Seam Raw / Warp |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | `0.00–6.58` | 20.88% | 10.37 | 4.75 | 140.72 | 0.0298 | -0.0018 | — |
| 2 | `6.58–11.54` | 18.71% | 9.76 | 4.84 | 140.36 | 0.0336 | -0.0004 | 1.050 / 1.046 |
| 3 | `11.54–16.50` | 18.77% | 10.70 | 4.97 | 140.29 | 0.0379 | +0.0007 | 1.309 / 0.975 |
| 4 | `16.50–21.46` | 15.72% | 11.30 | 4.63 | 140.39 | 0.0346 | +0.0000 | 0.789 / 0.775 |
| 5 | `21.46–26.42` | 19.07% | 11.24 | 4.88 | 140.47 | 0.0353 | +0.0013 | 1.131 / 1.042 |
| 6 | `26.42–31.38` | 17.69% | 10.18 | 4.92 | 140.53 | 0.0375 | +0.0013 | 1.566 / 1.277 |
| 7 | `31.38–36.33` | 15.75% | 9.25 | 4.91 | 140.18 | 0.0499 | +0.0053 | 1.546 / 1.287 |
| 8 | `36.33–41.29` | 17.46% | 20.95 | 3.96 | 139.64 | 0.0511 | +0.0357 | 0.719 / 0.869 |
| 9 | `41.29–46.25` | 14.77% | 9.57 | 5.27 | 140.10 | 0.0407 | +0.0157 | 1.239 / 1.222 |
| 10 | `46.25–51.21` | 16.94% | 10.15 | 5.02 | 140.46 | 0.0460 | -0.0045 | 0.883 / 1.029 |
| 11 | `51.21–56.17` | 16.73% | 9.67 | 4.69 | 140.26 | 0.0440 | +0.0015 | 0.789 / 0.922 |
| 12 | `56.17–61.12` | 16.46% | 10.34 | 4.90 | 140.13 | 0.0344 | +0.0005 | 0.683 / 0.764 |
| 13 | `61.12–66.08` | 17.45% | 8.38 | 4.80 | 140.34 | 0.0329 | +0.0014 | 1.704 / 1.369 |
| 14 | `66.08–71.04` | 15.96% | 9.95 | 4.69 | 139.88 | 0.0330 | +0.0019 | 0.651 / 0.799 |
| 15 | `71.04–76.00` | 16.33% | 10.54 | 4.42 | 139.34 | 0.0648 | +0.0042 | 0.948 / 0.822 |
| 16 | `76.00–80.96` | 16.61% | 8.48 | 4.87 | 139.54 | 0.0384 | +0.0011 | 1.338 / 1.259 |
| 17 | `80.96–85.92` | 15.13% | 8.80 | 4.82 | 139.29 | 0.0474 | +0.0009 | 1.258 / 1.045 |
| 18 | `85.92–90.88` | 10.54% | 6.35 | 5.10 | 139.00 | 0.2043 | +0.0443 | 2.748 / 2.259 |
| 19 | `90.88–95.83` | 14.30% | 12.20 | 4.98 | 139.75 | 0.0409 | -0.0044 | 1.632 / 1.574 |
| 20 | `95.83–100.79` | 13.81% | 9.55 | 4.97 | 140.05 | 0.0355 | +0.0033 | 1.383 / 1.304 |
| 21 | `100.79–105.75` | 15.11% | 9.04 | 4.84 | 139.74 | 0.0270 | +0.0018 | 1.157 / 1.094 |
| 22 | `105.75–110.71` | 16.77% | 9.80 | 5.11 | 139.73 | 0.0800 | +0.0152 | 0.678 / 0.693 |
| 23 | `110.71–115.67` | 15.66% | 9.60 | 4.87 | 139.85 | 0.0327 | +0.0015 | 1.106 / 0.999 |
| 24 | `115.67–120.62` | 16.45% | 9.96 | 4.69 | 139.83 | 0.0336 | +0.0016 | 1.812 / 1.532 |
| 25 | `120.62–125.58` | 16.65% | 10.30 | 4.63 | 139.93 | 0.0464 | +0.0046 | 0.586 / 0.735 |
| 26 | `125.58–130.54` | 13.49% | 10.33 | 4.86 | 139.79 | 0.0346 | +0.0032 | 1.444 / 1.393 |
| 27 | `130.54–135.50` | 14.75% | 9.77 | 4.98 | 139.60 | 0.0366 | -0.0005 | 1.308 / 1.092 |
| 28 | `135.50–140.46` | 15.29% | 8.57 | 4.90 | 139.82 | 0.0544 | -0.0103 | 1.181 / 1.244 |
| 29 | `140.46–145.42` | 17.39% | 9.91 | 4.78 | 139.76 | 0.0345 | +0.0023 | 1.574 / 1.556 |
| 30 | `145.42–150.38` | 17.98% | 10.55 | 4.67 | 139.95 | 0.0699 | +0.0010 | 1.303 / 1.194 |
| 31 | `150.38–155.33` | 16.17% | 10.94 | 4.95 | 140.52 | 0.0579 | +0.0027 | 1.036 / 1.048 |
| 32 | `155.33–160.29` | 19.09% | 11.89 | 4.62 | 141.00 | 0.0958 | +0.0049 | 1.093 / 1.099 |
| 33 | `160.29–165.25` | 9.73% | 8.48 | 5.38 | 139.32 | 0.0905 | +0.0144 | 0.955 / 1.067 |
| 34 | `165.25–170.21` | 13.66% | 9.10 | 4.65 | 139.81 | 0.1437 | +0.0078 | 1.366 / 1.186 |
| 35 | `170.21–175.17` | 15.92% | 9.00 | 4.80 | 139.69 | 0.0467 | +0.0016 | 1.694 / 1.962 |
| 36 | `175.17–180.00` | 21.49% | 8.83 | 5.86 | 134.45 | 0.1895 | +0.0486 | 1.071 / 1.036 |

</details>

---

## 3. Shot 18 Prompt-Induced Jump & Two-Sided Retake Fix

### 1. Root Cause Analysis (`85.92s – 90.88s`)

The single notable outlier in the 3-minute run occurred in **Shot 18** (`clip_20261223_091200_929668_Shot18`). The prompt conflicted with the ending pose of Shot 17:

- **Original action**: `"With bright sparkling eyes and an animated smile, she leans forward slightly and makes a cheerful, expressive open-hand gesture near her chest as if telling a kitchen secret, eyebrows lifted playfully."`
- **Original line** (28 Chinese chars): `外头糊上湿润的黄泥，埋进炭灰里慢慢烤，火候可半点马虎不得。`

Shot 17 ended on a calm front-facing close-up with both hands below frame. Shot 18 jumped straight into a **forward lean plus raised open-hand gesture** without a holding beat, causing two artifacts:
1. Incoming seam `17→18` (`f2062` / `85.92s`) became the worst join of all 35 seams: `raw=2.748`, `blur=3.060`, `warp=2.259`, `MAD=32.81` (`dY=-1.42`).
2. A mid-clip jump occurred at `f2105` (`87.71s`): `MAD=22.95` (`dY=-5.53`), dragging `face_y` down to `128.44`, pushing `mean_L2` to `0.2043` and `ch16_d` to `+0.0443`, and elevating `18→19` (`raw=1.632`, `warp=1.574`).

![Original Shot 18 jump sequence f2102–f2109 (87.58s–87.88s)](../assets/ref2v/talk3min-shot18-jump.jpg)

### 2. Two-Sided Retake Fix (`Shot 37` → `Shot 38` → `Shot 39`)

Without regenerating Shots 19–36, `bridge_selection` locked **Shot 17 tail (`39f`)** and **Shot 19 head (`39f`)** with seed `625117`, and `export_replacement` swapped only Shot 18 during continuous export.

- **Rewritten action** (keeps shoulders/head steady and hands below frame):
  `"Keeping her shoulders and head steady in constant soft daylight with a bright, animated smile, expressive eyebrows, and a gentle emphasizing nod as she speaks (hands remain calmly below frame, no abrupt leaning or sudden hand movements)"`
- **Tightened line** (`Shot 38 / 39`, trimmed from 28 to 22 chars to fit cleanly inside the ~`80f` / `3.3s` free middle between both `39f` locks):
  `外头糊上湿黄泥埋进炭灰慢慢烤，火候可马虎不得。`

| Version | Change | Solo `Y` (std) | Mid-Clip `f2105` / Max MAD | Export `17→18` Seam | Export `18→19` Seam |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `Shot 18` (orig) | Forward lean + open hand + 28-char line | `138.98` (`1.92`) | `22.95` (`dY=-5.53`) | `MAD=32.81` (`warp=2.259`) | `raw=1.632` (`warp=1.574`) |
| `Shot 37` (retake #1) | Steady-shoulders rewrite + orig 28-char line | `129.82` (`1.57`) | max `13.30` (`f98`) | — (not exported full) | — |
| `Shot 38` (retake #2, `HuangRong_3min_fixed.mp4`) | Steady-shoulders rewrite + 22-char line | `129.79` (`1.64`) | `f2105` `6.54` (`dY=-0.36`) | `MAD=49.69` (`dY=-8.53`, `warp=11.358`) | `raw=1.555` (`warp=2.122`, `f2179` `MAD=27.76`) |
| `Shot 39` (retake #3, post bridge-calib fix) | `anchor_sink.py` pooled interior phases `1..4` | `138.56` (`2.63`) | `f0..f116` max `10.71` | — (not exported full) | trailing `f117` `MAD=41.58` (`dY=-6.68`) |

![Shot 38 two-sided retake export strip f2060–f2181 (85.83s–90.88s)](../assets/ref2v/talk3min-shot18-retake.jpg)

**Factual findings**:
1. The v2.8.0 showcase keeps the **original `HuangRong_3min.mp4`** (uncut, no Shot 18 swap). Rewriting the prompt eliminated the mid-clip `87.71s` jump (`MAD=22.95 → 6.54`).
2. Debugging two-sided regeneration (`bridge`) landed three bridge-only fixes with zero change to normal forward generation:
   - [`pipeline/anchor_sink.py`](../pipeline/anchor_sink.py): fixed the `bridge_keep_steps % 5` phase offset on `p_idx` inside `_adain_lock_generated_tokens` (`if is_bridge:`), eliminating bridge 17-frame flicker (`Shot 43` solo `mean|dY|=0.292`, 1st half `0.294` / 2nd half `0.291`).
   - [`pipeline/latent_stitcher.py`](../pipeline/latent_stitcher.py): aligned `load_bridge_context` right-lock cap from `22f` to `39f` (`max_right_frames=39`).
   - [`nodes.py`](../nodes.py): wired `[Bridge Ref2V-Latent]` into the bridge branch.
3. Experimental `bridge_calibrate_video_latent` pooling and per-cycle `root_photo_anchor.py` edits were fully reverted. Because `Shot 17` and `Shot 19` themselves differ by `43.39` BG MAD and `9%` scale, a single-shot bridge shifts the seam from `17→18` (`37.94`) to `18→19` (`25.45` on `Shot 43`), so the original 3-minute export is kept for release display.
4. These prompt-writing takeaways are distilled in the [Continuation Prompt Guide](PROMPT_GUIDE_EN.md).

---

## 4. Complete Prompt Archive: All 36 Shots + Retakes

### Shared Five-Block Template

```text
subject_definitions:
<Picture 1> is the character sheet of <Subject 1>, Huang Rong, a young adult Chinese wuxia heroine with dark twin braids, blossom hairpins, pearl earrings, and a celadon fur-trimmed robe. Preserve her face, hair, costume and cinematic look. Omit the sheet layout.
summary:
[reference generation] One woman speaks directly to camera in Mandarin, a continuous single take at a peach blossom lakeside.
detailed_description:
[Shot 1] Locked tripod, eye-level medium close-up from the chest up. <FOCUS_LINE> A softly blurred pink blossom tree and calm water behind her. <BODY_PREFIX> “<LINE>” She takes a short breath. Keep framing and lighting constant. No captions, text, cuts or other people.
overall_soundscape:
One consistent bright warm young adult female voice speaking clear conversational Mandarin at a natural pace, close microphone, clean quiet background.
non_diegetic_music:
None.
```

Exact variant substitutions (verbatim from archived `meta.json`):

- **`BASE`** (Shots 1–6, 11–14): `<FOCUS_LINE>` = `Her face remains centered, front facing and sharply focused in soft steady daylight.`; `<BODY_PREFIX>` = `She maintains warm eye contact, blinks and makes subtle natural expressions as she says with clear synchronized lips:`.
- **`ANIM`** (Shots 16–17, 19, 21, 23–24, 26–27, 29): `<FOCUS_LINE>` same as `BASE`; `<BODY_PREFIX>` = `She stays lively and animated with sparkling eyes, expressive eyebrows, playful mischievous smiles, and subtle buoyant head and shoulder movement as she says with clear synchronized lips:`.
- **`ACTION`** (Shots 7–10, 15, 18, 20, 22, 25, 28, 30–36): `<FOCUS_LINE>` = `Her face and hands stay in sharp focus under the same steady daylight.`; `<BODY_PREFIX>` = `<Action text below> Throughout this action she says with clear synchronized lips:`.

### Shots 1–10 (Spring on Peach Blossom Island & Opening Actions, seeds `624100..624109`)

| Shot | Time (s) | Seed | Variant | Spoken Line (Mandarin, Verbatim) | Action / Closing Note (Verbatim) |
| :---: | :---: | :---: | :---: | :--- | :--- |
| 1 | `0.00–6.58` | `624100` | `BASE` | 大家好，我是黄蓉。今天想和你聊聊，桃花岛上的春天。 | — |
| 2 | `6.58–11.54` | `624101` | `BASE` | 每年春风一吹，岛上的桃花就开了，远远望去，像一片云霞。 | — |
| 3 | `11.54–16.50` | `624102` | `BASE` | 我小时候最喜欢趁着清晨，沿着石头小路，一直走到海边。 | — |
| 4 | `16.50–21.46` | `624103` | `BASE` | 那时候潮水刚退，沙滩上总能找到几枚漂亮的贝壳。 | — |
| 5 | `21.46–26.42` | `624104` | `BASE` | 我把它们捡回去，洗干净，再用细细的丝线串起来。 | — |
| 6 | `26.42–31.38` | `624105` | `BASE` | 挂在窗前，海风一吹，就能听见清脆的声音。 | — |
| 7 | `31.38–36.33` | `624106` | `ACTION` | 有一天，爹爹听见了，竟拿起玉箫，跟着风声吹了一曲。 | `With an amused, disbelieving smile she visibly shakes her head 'no' twice, turning left, right, left, then right, about 25 degrees each way. Her earrings and twin braids swing behind the motion. She finishes looking at the viewer with her head tilted a little to her right.` |
| 8 | `36.33–41.29` | `624107` | `ACTION` | 我坐在窗边，听得入了神，连锅里的饭都忘了。 | `She lifts her right hand from below frame on the viewer's LEFT, palm inward. Her open palm cups her right cheek, fingers relaxed beside her ear. She leans her head sideways into the supporting palm with a dreamy smile. Keep her cheek resting on her hand through the last frame, elbow down, lips unobstructed.` |
| 9 | `41.29–46.25` | `624108` | `ACTION` | 等我想起来的时候呀，厨房里早就飘出一股焦味了。 | `Her right cheek is still resting in her right palm on the viewer's LEFT. Keep that exact pose for a beat. Her eyes widen in comic realization. She lifts her cheek off the palm, lowers the hand past her shoulder out of view, and turns her head toward her left to glance away with an embarrassed smile.` |
| 10 | `46.25–51.21` | `624109` | `ACTION` | 下回你来，我一定看好火候。 | `She turns back to the viewer with a playful grin, raises her eyebrows, nods once emphatically, then smiles warmly with relaxed shoulders.`<br>Appended: `She finishes the short line within three seconds, then holds a gentle closed-mouth smile in silence.` |

### Shots 11–15 (The Peach Blossom Formation, seeds `624110..624114`)

| Shot | Time (s) | Seed | Variant | Spoken Line (Mandarin, Verbatim) | Action (Verbatim) |
| :---: | :---: | :---: | :---: | :--- | :--- |
| 11 | `51.21–56.17` | `624110` | `BASE` | 说到桃花阵呀，岛上的花树看着都一样，可每一步都暗藏玄机呢。 | — |
| 12 | `56.17–61.12` | `624111` | `BASE` | 小时候我不听话，总爱在花阵里绕来绕去，偷偷藏起爹爹的酒葫芦。 | — |
| 13 | `61.12–66.08` | `624112` | `BASE` | 有一次我学着画八卦图，把石块挪了半尺，结果差点把自己困在里头。 | — |
| 14 | `66.08–71.04` | `624113` | `BASE` | 还好海风把潮声送过来，我顺着水声才一路笑嘻嘻地摸回了凉亭。 | — |
| 15 | `71.04–76.00` | `624114` | `ACTION` | 爹爹嘴上骂我调皮，转头却又给我削了一支短短的竹笛陪我玩。 | `With a lively, mischievous grin, she playfully lifts her right dark twin braid with her right hand, gently twirling and flicking the tip of the braid near her shoulder while blinking brightly as she speaks, then lets the braid drop naturally back against her robe.` |

### Shots 16–20 (Beggar's Chicken & Cooking, seeds `624115..624119`)

| Shot | Time (s) | Seed | Variant | Spoken Line (Mandarin, Verbatim) | Action (Verbatim) |
| :---: | :---: | :---: | :---: | :--- | :--- |
| 16 | `76.00–80.96` | `624115` | `ANIM` | 说起好吃的，我最拿手的还是用荷叶和黄泥闷出来的叫花鸡。 | — |
| 17 | `80.96–85.92` | `624116` | `ANIM` | 得先挑山间肥嫩的小母鸡，塞满蘑菇葱姜，再用清香荷叶严严实实裹好。 | — |
| 18 | `85.92–90.88` | `624117` | `ACTION` | 外头糊上湿润的黄泥，埋进炭灰里慢慢烤，火候可半点马虎不得。 | `With bright sparkling eyes and an animated smile, she leans forward slightly and makes a cheerful, expressive open-hand gesture near her chest as if telling a kitchen secret, eyebrows lifted playfully.` |
| 19 | `90.88–95.83` | `624118` | `ANIM` | 等泥壳烤得龟裂开来，轻轻一敲，那股子香气能飘出半里地去呢。 | — |
| 20 | `95.83–100.79` | `624119` | `ACTION` | 我还在太湖边做过玉笛谁家听落梅，那时候逗得洪老前辈乐不可支。 | `She tilts her head slightly to her left with bright twinkling eyes and an amused, lively grin while speaking, shoulders swaying subtly, keeping her face centered and sharply lit.` |

### Shots 21–25 (Meeting Guo Jing & Twenty-Four Bridges, seeds `624120..624124`)

| Shot | Time (s) | Seed | Variant | Spoken Line (Mandarin, Verbatim) | Action (Verbatim) |
| :---: | :---: | :---: | :---: | :--- | :--- |
| 21 | `100.79–105.75` | `624120` | `ANIM` | 还记得我刚离开桃花岛那会儿，扮成小叫花子，谁也没认出我来。 | — |
| 22 | `105.75–110.71` | `624121` | `ACTION` | 在张家口的小馆子里，偏偏遇上一个傻乎乎的靖哥哥请我吃大餐。 | `With a cheeky, energetic smile and raised eyebrows, she playfully lifts her left dark twin braid with her fingers and gives it a gentle little tug and twirl beside her cheek as she speaks, then releases it naturally.` |
| 23 | `110.71–115.67` | `624122` | `ANIM` | 我点了一桌子又贵又奇怪的菜，他连眉头都不皱，直说只要我吃得开心。 | — |
| 24 | `115.67–120.62` | `624123` | `ANIM` | 后来我们一起去看过二十四桥明月夜，月光照在水面上，亮得像碎银子。 | — |
| 25 | `120.62–125.58` | `624124` | `ACTION` | 风里飘着桂花香，那时候我就觉得，外面的江湖好像也没那么孤单。 | `She lifts her right hand briefly to tuck a loose strand of hair behind her ear beside her pearl earring, then lowers her hand smoothly with a bright, tender smile.` |

### Shots 26–30 (Taihu Lake & Autumn/Winter, seeds `624125..624129`)

| Shot | Time (s) | Seed | Variant | Spoken Line (Mandarin, Verbatim) | Action (Verbatim) |
| :---: | :---: | :---: | :---: | :--- | :--- |
| 26 | `125.58–130.54` | `624125` | `ANIM` | 有一回我们在太湖上泛舟，夕阳把半边湖水都染成了暖暖的橘红色。 | — |
| 27 | `130.54–135.50` | `624126` | `ANIM` | 我坐在船头拨着水花，靖哥哥就安安静静地摇着桨，听我讲岛上的趣事。 | — |
| 28 | `135.50–140.46` | `624127` | `ACTION` | 到了秋天，桃花岛后山的桂花开了，满院子都是甜丝丝的幽香。 | `She gives a light, lively laugh with sparkling eyes and a playful slight head sway from side to side while sharing the memory, keeping her face sharply focused.` |
| 29 | `140.46–145.42` | `624128` | `ANIM` | 我把落下的桂花收进瓷罐里，拌上蜂蜜，冬天下雪时冲一碗热茶喝。 | — |
| 30 | `145.42–150.38` | `624129` | `ACTION` | 岛上极少落大雪，真要飘起雪花来，粉白相间，比画里还好看几分。 | `She glances briefly toward her right with a wistful yet bright smile as if picturing falling snow, then turns her lively warm gaze smoothly back to the camera.` |

### Shots 31–36 (Return to Spring Blossoms & Closing, seeds `624130..624135`)

| Shot | Time (s) | Seed | Variant | Spoken Line (Mandarin, Verbatim) | Action / Closing Note (Verbatim) |
| :---: | :---: | :---: | :---: | :--- | :--- |
| 31 | `150.38–155.33` | `624130` | `ACTION` | 夜里坐在廊下听着远处潮起潮落，炉子上温着一壶清茶，心里特别踏实。 | `She playfully holds the tip of her right twin braid near her collarbone, gently brushing and twirling it between her fingertips with a warm, charming smile as she speaks.` |
| 32 | `155.33–160.29` | `624131` | `ACTION` | 走过那么多山川湖海，最叫人惦记的，还是家里那片不肯凋谢的春色。 | `With a graceful, alluring side-glance and softly hooded eyes, she tilts her head slightly, lets her fingertips lightly brush along her cheek and jawline before resting softly near her collar, smiling with warm, captivating charm.` |
| 33 | `160.29–165.25` | `624132` | `ACTION` | 等来年惊蛰一过，暖风又会从海上吹回来，枝头很快就会冒出新花苞。 | `She leans in subtly toward the camera with a sultry, playful curve of her lips and languid, lingering eye contact, slowly tilting her chin down and looking up through her lashes with a charming wuxia smile.` |
| 34 | `165.25–170.21` | `624133` | `ACTION` | 到时候我们搬张小木桌放在树下，摆上点心和桃花酿，慢慢聊个痛快。 | `She raises her hand gracefully, delicately tucking a lock of hair behind her ear while tilting her head and letting her shoulder dip softly, flashing a coquettish, enchanting smile as she speaks.` |
| 35 | `170.21–175.17` | `624134` | `ACTION` | 你若是迷了路，别慌，只管跟着海鸥飞的方向走，准能看见我的凉亭。 | `With a teasing, captivating gaze, she lightly touches the tip of her finger near her lower lip for a brief playful beat, then lowers her hand smoothly with a soft, alluring smile and a gentle tilt of her head.` |
| 36 | `175.17–180.00` | `624135` | `ACTION` | 今日的故事就讲到这里啦，春天见。 | `She turns her shoulder slightly and casts a lingering, graceful over-the-shoulder glance back at the camera with soft luminous eyes and a tender, captivating closed-mouth smile, holding that poised gaze in silence.`<br>Appended: `She finishes the short closing line within two seconds, then holds a gentle closed-mouth smile in complete silence.` |

### Shot 18 Two-Sided Retake Full Prompts (`Shot 37` and `Shot 38 / 39`, seed `625117`)

- **`Shot 37` (retake #1, rewritten action, original 28-char line)**:

```text
subject_definitions:
<Picture 1> is the character sheet of <Subject 1>, Huang Rong, a young adult Chinese wuxia heroine with dark twin braids, blossom hairpins, pearl earrings, and a celadon fur-trimmed robe. Preserve her face, hair, costume and cinematic look. Omit the sheet layout.
summary:
[reference generation] One woman speaks directly to camera in Mandarin, a continuous single take at a peach blossom lakeside.
detailed_description:
[Shot 1] Locked tripod, eye-level medium close-up from the chest up. Her face remains centered, front facing and sharply focused in soft steady daylight. A softly blurred pink blossom tree and calm water behind her. Keeping her shoulders and head steady in constant soft daylight with a bright, animated smile, expressive eyebrows, and a gentle emphasizing nod as she speaks (hands remain calmly below frame, no abrupt leaning or sudden hand movements), she says with clear synchronized lips: “外头糊上湿润的黄泥，埋进炭灰里慢慢烤，火候可半点马虎不得。” She takes a short breath. Keep framing and lighting constant. No captions, text, cuts or other people.
overall_soundscape:
One consistent bright warm young adult female voice speaking clear conversational Mandarin at a natural pace, close microphone, clean quiet background.
non_diegetic_music:
None.
```

- **`Shot 38 / Shot 39` (retake #2 / #3, rewritten action + tightened 22-char line)**:

```text
subject_definitions:
<Picture 1> is the character sheet of <Subject 1>, Huang Rong, a young adult Chinese wuxia heroine with dark twin braids, blossom hairpins, pearl earrings, and a celadon fur-trimmed robe. Preserve her face, hair, costume and cinematic look. Omit the sheet layout.
summary:
[reference generation] One woman speaks directly to camera in Mandarin, a continuous single take at a peach blossom lakeside.
detailed_description:
[Shot 1] Locked tripod, eye-level medium close-up from the chest up. Her face remains centered, front facing and sharply focused in soft steady daylight. A softly blurred pink blossom tree and calm water behind her. Keeping her shoulders and head steady in constant soft daylight with a bright, animated smile, expressive eyebrows, and a gentle emphasizing nod as she speaks (hands remain calmly below frame, no abrupt leaning or sudden hand movements), she says with clear synchronized lips: “外头糊上湿黄泥埋进炭灰慢慢烤，火候可马虎不得。” She takes a short breath. Keep framing and lighting constant. No captions, text, cuts or other people.
overall_soundscape:
One consistent bright warm young adult female voice speaking clear conversational Mandarin at a natural pace, close microphone, clean quiet background.
non_diegetic_music:
None.
```
