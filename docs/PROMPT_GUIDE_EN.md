# MiniMax H3 Continuation Prompt Guide

[简体中文](PROMPT_GUIDE_CN.md) · [Node Guide](USER_GUIDE_EN.md) · [Back to README](../README_EN.md)

For `Native Masked AV` continuation, start with the **sampling timeline, frozen prefix, and coordinates of new content**, then plan motion, dialogue, and camera movement. All examples below assume 24 fps.

---

## 1. Timeline & Frozen Prefix: What Does the Prompt Cover?

The timeline below assumes hard masking (`video_context_denoise = 0`, `audio_feather_ticks = 0`, and Match Video Handover).

1. **Yes, the model timeline includes the frozen prefix.**
   `Native Masked AV` samples one full window `[0.00s, total_sec]` inside MiniMax H3. The opening `[0.00s, prefix_sec)` holds the parent clip's tail (video and audio) hard-masked at `mask = 0`, and is trimmed off during preview and continuous export.
2. **Writing `"1s"` in a prompt points to `1.00s` of the full sampling window, NOT `1.00s` into the new clip.**
   `0.00s` in the prompt corresponds to the **start of the frozen prefix** (matching native `minimax_keyframes` coordinates, where keyframes below `actual_context_frames` are dropped):

   ```text
   window_time = prefix_sec + new_clip_time
   where prefix_sec = actual_overlap_frames / 24
   ```

   Standard continuation aligns the prefix to H3's `17k + 5` frame grid and available parent footage. Calculate the offset from the overlap that actually takes effect. Audio aligns to 40 Hz ticks and can differ slightly due to rounding. Context denoising, audio feathering, and other refresh strategies may change the details at the boundary.

   **Example (`158f / 39f` continuation)**: the first `1.63s` is already locked to the parent clip's video and audio. If you write `at 1.0s she turns her head`, that timestamp sits **inside the frozen prefix** where the model cannot repaint — the action is either ignored or snaps abruptly right after the join.

### Timeline Layout by Mode

![Standard continuation with 39 frozen frames and 119 generated frames, plus the editable intervals for two-sided retakes and tail-locked openings](../assets/prompt-guide/timeline-en.svg)

In the standard continuation example, output time zero corresponds to zero-based frame 39 (1.625s) of the sampling window. For a two-sided retake the editable interval is `[L, T-R)`; a tail-locked opening uses `L = 0`. The diagram uses seconds for `L`, `R`, and `T`.

> Use these timestamps to plan timing. Natural-language timestamps are interpreted by the model and action timing can vary; native keyframe filtering operates on actual frame indices.

### 24 fps Timeline Offset & Speech Budget Table

| Window / Overlap | Frozen Prefix `[0, prefix_sec)` | New Region / Duration | Where prompt `"1.0s"` lands | Prompt time for "new `+1.0s`" | English Budget | Chinese Budget |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `124f / 5f` | `0.00s – 0.21s` | `0.21s – 5.17s` (`119f / 4.96s`) | `0.79s` into new clip | `1.21s` | 12–16 words | 15–22 chars |
| `141f / 22f` | `0.00s – 0.92s` | `0.92s – 5.88s` (`119f / 4.96s`) | `0.08s` into new clip (2 frames) | `1.92s` | 12–16 words | 15–22 chars |
| `124f / 39f` | `0.00s – 1.63s` | `1.63s – 5.17s` (`85f / 3.54s`) | **Inside frozen prefix (`-0.63s`, locked)** | `2.63s` | 8–11 words | 10–14 chars |
| `158f / 39f` (rec.) | `0.00s – 1.63s` | `1.63s – 6.58s` (`119f / 4.96s`) | **Inside frozen prefix (`-0.63s`, locked)** | `2.63s` | 12–16 words | 15–22 chars |
| `175f / 56f` | `0.00s – 2.33s` | `2.33s – 7.29s` (`119f / 4.96s`) | **Inside frozen prefix (`-1.33s`, locked)** | `3.33s` | 12–16 words | 15–22 chars |

Times are rounded to two decimal places. Speech budgets are starting estimates for natural conversational pacing; allow time for motion, breathing, and pauses.

### Writing for the Frozen Prefix

- **Visuals & pose**: **Match and continue** the frozen prefix's ending state. Open by restating the pose, gaze, hand position, and framing seen at the parent tail so text does not contradict `[0.00s, prefix_sec)`.
- **Spoken dialogue**: **Do not repeat** words already spoken in the parent clip. The frozen audio prefix already carries the previous ending; include only the **new dialogue**, budgeted to the new-frame duration above (not the total window length).
- **Timestamp guidance**:
  - **Default (recommended)**: Prefer relative ordering (`keep that pose for a beat`, `then`, `midway`, `through the last frame`) instead of fixed seconds, so prompts stay portable across `22f / 39f / 56f` overlaps.
  - **When explicit timestamps are required**: Plan every new action within the editable interval starting at `prefix_sec` (and before `total_sec - right_sec` on two-sided retakes, bridges, or tail-locked openings), briefly matching the frozen state on `[0.00s, prefix_sec)`.

---

## 2. Five Core Principles

1. **Anchor the entry state before starting a new action**: Match the parent tail's pose, gaze, hand placement, and camera direction on the first beat. Restate poses meant to persist across a join (hand on cheek, holding a prop, looking back) before describing what happens next.
2. **Budget dialogue and action strictly to the new frames**: Lines that finish too early invite filler gibberish in trailing silence; lines that run too long clip or rush near the end.
3. **Keep invariant blocks verbatim within the same scene**: Reuse `subject_definitions` (appearance, hair, outfit), lighting/environment, `overall_soundscape` (voice timbre and mic distance), and `non_diegetic_music` word-for-word; edit only the action and dialogue.
4. **Use unambiguous screen-space directions**: Write `viewer's LEFT` / `screen right` alongside subject orientation to avoid mirrored hands or reversed turns.
5. **Close intentionally**: Either hold a pose into the next join (`Keep her cheek resting on her hand through the last frame`) or end short lines with explicit silence (`holds a gentle closed-mouth smile in silence`).

---

## 3. Recommended Structured Templates

### 1. Five-Block Template (Talking Head, Narrative & Multi-Clip Chains)

![Five-block prompt structure: reuse the subject definition and scene summary, update action and dialogue per clip, and adjust soundscape as needed](../assets/prompt-guide/prompt-blocks-en.svg)

Adapted from [tools/hr_minute.py](../tools/hr_minute.py):

```text
subject_definitions:
<Picture 1> is the character sheet of <Subject 1>, ... Preserve her face, hair, costume and cinematic look. Omit the sheet layout.
# ^ Keep identical across clips in the same scene

summary:
[reference generation] One woman speaks directly to camera in Mandarin, a continuous single take at a peach blossom lakeside.
# ^ Keep framing/shot type consistent within one take; update if starting a major camera move

detailed_description:
[Shot 1] Locked tripod, eye-level medium close-up from the chest up. <Entry pose matching frozen prefix tail> + <new action and exit pose>. She says with clear synchronized lips: "<new dialogue only, budgeted to new duration>" <pause/breath/closed-mouth silence>. Keep framing and lighting constant. No captions, text, cuts or other people.
# ^ Main block edited per clip

overall_soundscape:
One consistent bright warm young adult female voice speaking clear conversational Mandarin at a natural pace, close microphone, clean quiet background.
# ^ Keep identical in the same scene; switch to ambience + No dialogue on silent camera moves

non_diegetic_music:
None.
# ^ Keep consistent to avoid abrupt music shifts across joins
```

### 2. Compact Action / VFX Template

Taken from [examples/MiniMaxH3_PrefixStream_v1.0.json](../examples/MiniMaxH3_PrefixStream_v1.0.json):

```text
For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully referenced.

integrated_multimodal_description: [Shot 1] The camera pulls out rapidly with a slight tremor. The woman gathers energy in both palms and thrusts forward; the glowing crest on her chest fires a vivid cyan shockwave straight ahead, scattering the light wings in a strong gust before the glow settles.

overall_soundscape: Heavy booming impact of the energy blast and rushing wind.

non_diegetic_music: Swelling orchestral climax accent that fades out quickly.
```

---

## 4. Scenario Recipes & Verified Examples

### 1. Talking Head & Cross-Clip Pose Continuity (`Talking Head`)

In v2.8.0, `Auto` audio mode (without external `ref_audio`) respects `audio_feather_ticks = 0` for `Talking Head` and `One-Take`, and `RefreshV2` enables `select_quiet_window` to avoid loud root-tail lip/audio conflicts. Good prompt continuity completes the setup.

![Shot 8 to Shot 9 hand-on-cheek pose handoff, plus the short line and quiet ending planned for Shot 10](../assets/prompt-guide/handoff-en.svg)

The diagram illustrates the intended actions and timing. The four actions below come directly from the 50-second benchmark script [tools/hr_talk50.py](../tools/hr_talk50.py) (Shots 7–10, `158f / 39f`, frozen prefix `0.00s–1.63s`, new region `1.63s–6.58s` ≈ `4.96s`):

- **Shot 7 (Head shake with explicit ending tilt)**
  > `With an amused, disbelieving smile she visibly shakes her head 'no' twice, turning left, right, left, then right, about 25 degrees each way. Her earrings and twin braids swing behind the motion. She finishes looking at the viewer with her head tilted a little to her right.`
  > New line: `有一天，爹爹听见了，竟拿起玉箫，跟着风声吹了一曲。`
- **Shot 8 (Hand to cheek — screen-space side, hold through final frame, keep mouth clear)**
  > `She lifts her right hand from below frame on the viewer's LEFT, palm inward. Her open palm cups her right cheek, fingers relaxed beside her ear. She leans her head sideways into the supporting palm with a dreamy smile. Keep her cheek resting on her hand through the last frame, elbow down, lips unobstructed.`
  > New line: `我坐在窗边，听得入了神，连锅里的饭都忘了。`
- **Shot 9 (Restate exact entry pose from frozen prefix, hold a beat, then lower hand)**
  > `Her right cheek is still resting in her right palm on the viewer's LEFT. Keep that exact pose for a beat. Her eyes widen in comic realization. She lifts her cheek off the palm, lowers the hand past her shoulder out of view, and turns her head toward her left to glance away with an embarrassed smile.`
  > New line: `等我想起来的时候呀，厨房里早就飘出一股焦味了。`
- **Shot 10 (Turn back, short line closing in explicit silence)**
  > `She turns back to the viewer with a playful grin, raises her eyebrows, nods once emphatically, then smiles warmly with relaxed shoulders.`
  > New line: `下回你来，我一定看好火候。`
  > Closing line: `She finishes the short line within three seconds, then holds a gentle closed-mouth smile in silence.`

![Action stills from the 50-second talking-head demo showing a frontal pose, head tilt, hand on cheek, and side profile](../assets/readme/talking-head-50s.jpg)

> Tip: Adding `lips unobstructed` whenever hands move near the face helps preserve mouth clarity; for short lines, explicitly cap timing and request closed-mouth silence as shown in Shot 10.

### 2. Pullbacks & Turnarounds (Pair with `One-Take`)

When moving from a close-up into a pullback and walk-away, explicitly stop speech, describe the continuous framing progression, and switch the soundscape. Taken from [tools/hr_ref2v_test.py](../tools/hr_ref2v_test.py):

```text
summary:
One continuous pullback tracking shot of Huang Rong turning away and walking along the lake.
detailed_description:
[Shot 1] She stops speaking, turns to her left into a clear side profile facing screen right, then turns her back to the viewer and walks briskly away along the lakeside path. The camera steadily dollies backwards and widens from a chest-up portrait to a full-body rear view. By the end both shoes and the path are visible, her back still facing the viewer, braids and ribbons swinging. Pink blossoms sweep through the foreground with pronounced parallax. Bright steady daylight. No cut or captions.
overall_soundscape:
Quiet footsteps and wind in the trees. No dialogue.
non_diegetic_music:
None.
```

[View the frame-by-frame turnaround and pullback comparison](../assets/ref2v/ref2v-latent-move-compare.jpg) (each column shows a different mode, with f4, f24, f48, and f114 from top to bottom).

### 3. Scene Cut vs. Seamless Continuation

- Do **not** write `cut to close-up`, `hard cut`, or jump to an unrelated location/camera inside a seamless continuation prompt.
- To change angle, shot size, time, or location, select **New Scene Cut** in the storyboard first, then write a fresh opening prompt. Keep `subject_definitions` consistent for the character while rewriting `summary`, lighting, and `overall_soundscape` as needed.

### 4. Two-Sided Retake & Cross-Branch Bridges

The sampling window is `[0..L left frozen] | [L..T-R new transition] | [T-R..T right frozen]`. Prompt the middle `L..T-R` span to bridge both locked ends cleanly:

```text
[Left locked tail state] -> [Bridge motion, turn, or camera move] -> [Right locked head state]
```

For a timing-budget example, with a 158f window and 39f locked on each side, the new transition is 80f (about 3.33s). Its editable window spans frames 39–118, or `[1.625s, 4.958s)`. Budget dialogue, pauses, and camera motion within those 80 frames.

If using explicit timestamps, plan transitions within `[L, T-R)`. If the left side speaks and the right side is quiet, finish the line mid-bridge with a brief pause. See a real example (action rewrite and trimming a 28-char line to 22 chars) in [3-Minute Benchmark · Shot 18 Jump & Fix](TALK3MIN_V28_EN.md#3-shot-18-prompt-induced-jump--two-sided-retake-fix).

### 5. Seamless Closed Loops

When linking the tail port back to Shot 1's head:
- Match camera framing, shot size, lighting direction, and ambience between Shot 1 and the closing clip.
- Guide motion smoothly from the parent tail back into Shot 1's opening pose with a calm beat before entering the right frozen zone (avoid wrapping mid-sentence or mid-gesture).
- Keep background ambience steady or resolve music cleanly before the loop point.

### 6. Mask Edit

Separate the two prompt roles clearly:
- **Tracker keyword (e.g., SAM 3.1)**: Name the **existing** object in the source clip (`red sail`, `jacket`, `hat`).
- **H3 edit prompt**: Describe the **desired final result** affirmatively and explicitly list what must remain unchanged (do not write only "change red to blue").

![Mask edit demonstration showing how to select a source region and generate the intended target image](../assets/readme/mask-edit-en.gif)

The animation simulates the operation. The prompt comes from [examples/MiniMaxH3_Mask_Edit_SAM31.json](../examples/MiniMaxH3_Mask_Edit_SAM31.json):

```text
A sailboat glides steadily across a calm lake at sunset. The large mainsail is vivid cobalt blue with a single white four-pointed star in its center. Keep the small cream sail, boat, lighthouse, distant mountains and warm reflections unchanged. Preserve the original camera motion and composition.
```

### 7. Trim and Continue

![An approximately three-second cut point, retained footage, and the generated branch](../assets/readme/mid-clip-en.svg)

When branching from mid-clip (e.g., `3.0s`), the frozen prefix comes from **immediately before the cut point**, not the discarded ending. Check pose, gaze, and whether speech has finished at the cut point in the detail preview, then anchor the new branch's opening beat there.

---

## 5. Common Issues & Fixes

| Symptom | Likely Cause | Prompt Fix |
| :--- | :--- | :--- |
| Action at `1.0s` vanishes or jumps at join | `1.0s` landed inside the frozen prefix (`0.00s–1.63s` at 39f) | Add `prefix_sec` (e.g., `2.63s`), or switch to `for a beat / then` relative order |
| Pose snaps at seam | Next prompt omits parent tail pose | Restate the final pose and add `for a beat` before the new motion |
| Trailing gibberish after speech | Line ends before new duration, or legacy audio feathering | Match duration budget; add `then holds a gentle closed-mouth smile in silence` |
| Speech cut off at end | Line exceeds `3.54s` / `4.96s` new-frame budget | Trim to 8–11 words (`85f`) or 12–16 words (`119f`), or lengthen window |
| Voice or BGM shifts across clips | Reworded audio/music description per clip | Reuse `overall_soundscape` and `non_diegetic_music` verbatim |
| Mask edit ignored or alters background | H3 prompt names old object or lacks preservation clause | Describe the target state affirmatively and add `Keep ... unchanged` |
| Pullback snaps back to close-up | Fixed-camera preset active or speech not stopped | Switch to `One-Take`; add `She stops speaking`, `No dialogue`, and full framing path |
| Mirrored hands or reversed turn | Ambiguous `left` / `right` wording | Use `viewer's LEFT` / `screen right` paired with body orientation |

---

## 6. Pre-Queue Checklist

- Any explicit timestamps add the actual frozen-prefix offset (`window_time = prefix_sec + new_clip_time`) and stay inside `[L, T-R)` when right-locked?
- Entry beat matches the frozen prefix tail (or mid-clip cut point) without repeating already-spoken words?
- Dialogue fits the **new-frame duration**, not total window length, with explicit closed-mouth silence for short lines?
- `subject_definitions`, `overall_soundscape`, and `non_diegetic_music` match the preceding clip verbatim within the same scene?
- Poses meant to persist specify `through the last frame`; editorial cuts use **New Scene Cut**?
