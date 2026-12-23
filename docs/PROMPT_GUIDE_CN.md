# MiniMax H3 接续提示词编写指南

[English](PROMPT_GUIDE_EN.md) · [中文节点指南](USER_GUIDE_CN.md) · [返回首页](../README.md)

在 `Native Masked AV` 续写模式下，先确定**采样时间轴、冻结前缀与新增内容的坐标关系**，再编排动作、台词与镜头。以下示例统一按 24 fps 计算。

---

## 一、时间轴与冻结前缀：提示词到底管哪一段？

以下时间轴以硬冻结设置为例（`video_context_denoise = 0`、`audio_feather_ticks = 0`，音频使用 Match Video Handover）。

1. **模型时间轴包含冻结前缀**
   `Native Masked AV` 并非只生成新增片段，而是把一整段窗口 `[0.00s, total_sec]` 送入 MiniMax H3 采样：其中 `[0.00s, prefix_sec)` 填入上一段尾部的音视频并施加硬冻结遮罩（`mask = 0`），预览和连续导出时再把这段前缀裁掉。
2. **提示词里的“1s”实际落在窗口的 1.00s，而不是新增片段的 1.00s**
   采样窗口的 `0.00s` 就是**冻结前缀的起点**（与原生 `minimax_keyframes` 坐标系一致；在代码中，帧号 `< actual_context_frames` 的关键帧会被直接丢弃）。换算关系为：

   ```text
   窗口绝对时间 = prefix_sec + 新增片段时间
   其中 prefix_sec = 实际重叠帧数 / 24
   ```

   普通续写前缀按 H3 的 `17k + 5` 帧网格对齐，并受可用父段长度限制；优先以实际生效的重叠帧数计算。音频按 40 Hz tick 对齐，可能与视频时长有细微舍入差异。启用上下文去噪、音频羽化或其他刷新策略时，边界细节会随配置变化。

   **示例（`158f / 39f` 续写）**：前 `1.63s` 已经锁死为上一段画面和声音。如果你在提示词里写 `at 1.0s she turns her head`，这个时间点落在**冻结前缀内部**，模型无法重绘，该动作通常被吃掉或在交接后突然跳姿。

### 三种模式的时间轴结构

![普通续写的 39 帧冻结前缀与 119 帧新增区间，以及双端重生成和尾锁新片头的可编辑区间](../assets/prompt-guide/timeline-zh.svg)

图中的普通续写示例中，输出片段的起点对应窗口第 39 帧（1.625s，以 0 为起点）。双端重生成的可编辑区间为 `[L, T-R)`，尾锁新片头则取 `L = 0`。图中的 `L`、`R`、`T` 均以秒为单位。

> 图中的时间戳用于定位和编排。文本提示词中的秒数由模型理解，动作可能存在时间偏差；原生关键帧的过滤才是按实际帧号执行。

### 24 fps 时间轴偏移与台词预算表

| 窗口 / 重叠 | 冻结前缀 `[0, prefix_sec)` | 新增区间 / 时长 | 提示词写 `1.0s` 实际位置 | 想在“新增第 1.0s”动作应写 | 中文台词参考 | 英文台词参考 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `124f / 5f` | `0.00s – 0.21s` | `0.21s – 5.17s`（`119f / 4.96s`） | 新增后 `0.79s` | `1.21s` | 15–22 字 | 12–16 词 |
| `141f / 22f` | `0.00s – 0.92s` | `0.92s – 5.88s`（`119f / 4.96s`） | 新增后 `0.08s`（仅 2 帧） | `1.92s` | 15–22 字 | 12–16 词 |
| `124f / 39f` | `0.00s – 1.63s` | `1.63s – 5.17s`（`85f / 3.54s`） | **冻结区内（`-0.63s`，不可改）** | `2.63s` | 10–14 字 | 8–11 词 |
| `158f / 39f`（推荐） | `0.00s – 1.63s` | `1.63s – 6.58s`（`119f / 4.96s`） | **冻结区内（`-0.63s`，不可改）** | `2.63s` | 15–22 字 | 12–16 词 |
| `175f / 56f` | `0.00s – 2.33s` | `2.33s – 7.29s`（`119f / 4.96s`） | **冻结区内（`-1.33s`，不可改）** | `3.33s` | 15–22 字 | 12–16 词 |

表中的秒数四舍五入至两位小数。台词字数与词数是自然语速下的估算起点，需为动作、呼吸和停顿预留时间。

### 对冻结前缀的写法

- **画面与姿态**：**必须对齐并顺接**冻结前缀的末尾状态。开头先描述与上一段末帧一致的姿态、视线、手部位置和景别，避免文字语义与 `[0.00s, prefix_sec)` 的冻结画面打架。
- **口播台词**：**不要重复**上一段已经说完的台词。冻结的音频前缀里已经包含上一句结尾，提示词里只写**本段新增台词**，且长度按上方“新增时长”估算（不是总窗口时长）。
- **时间戳写法建议**：
  - **日常续写（推荐）**：尽量少用硬秒数，改用相对顺序词（如 `keep that pose for a beat`、`then`、`midway`、`through the last frame`），这样切换 `22f / 39f / 56f` 重叠时无需重写时间点。
  - **必须写绝对秒数时**：将所有新动作安排在从 `prefix_sec` 开始的可编辑区间（双端重生成/桥接/尾锁新片头还需结束于 `total_sec - right_sec` 之前），并在 `[0.00s, prefix_sec)` 期间简短承接冻结状态。

---

## 二、五条基本原则

1. **先锚定入场状态，再发起变化**：续写首拍的姿态、视线、手部位置和运镜方向应承接上一段末帧。需要跨段保持动作（托腮、持物、回眸）时，在下一段开头显式重复该姿态，再描述后续动作。
2. **台词与动作预算只按“新增帧数”计算**：台词过短时，模型容易在尾部空白帧自行补词；台词过长则会被截断或加速含糊。
3. **同场景不变块逐段原样复用**：同一连续镜头内，`subject_definitions`（外观、服装、发饰）、光线环境、`overall_soundscape`（音色与麦克风距离）和 `non_diegetic_music` 保持逐段一致，只改动作和台词。
4. **使用无歧义的画面坐标描述方向**：优先写 `viewer's LEFT` / `screen right`（画面左侧 / 画面右侧）并结合人物自身朝向，避免只写“左边/右边”导致左右手镜像或转身反向。
5. **显式收尾**：每段末尾交代清楚出口状态——要么保持姿势交接给下一段（`Keep her cheek resting on her hand through the last frame`），要么在短台词结束后明确闭嘴静音（`holds a gentle closed-mouth smile in silence`）。

---

## 三、推荐的结构化模板

### 1. 五段式模板（适合口播、叙事与多段连续镜头）

![五段式提示词结构：复用人物定义，承接场景摘要，逐段更新动作和台词，并按需要更新声景](../assets/prompt-guide/prompt-blocks-zh.svg)

参考实测脚本 [tools/hr_minute.py](../tools/hr_minute.py)：

```text
subject_definitions:
<Picture 1> is the character sheet of <Subject 1>, ... Preserve her face, hair, costume and cinematic look. Omit the sheet layout.
# ↑ 同场景逐段原样保持

summary:
[reference generation] One woman speaks directly to camera in Mandarin, a continuous single take at a peach blossom lakeside.
# ↑ 同镜内保持机位与镜头类型一致；大幅运镜或转变动作时同步更新

detailed_description:
[Shot 1] Locked tripod, eye-level medium close-up from the chest up. <承接冻结前缀末帧姿态> + <本段新增动作与收尾姿势>. She says with clear synchronized lips: “<仅写新增台词，按新增时长预算>” <收尾停顿/呼吸/闭嘴静音描述>. Keep framing and lighting constant. No captions, text, cuts or other people.
# ↑ 每段主要改动这一块

overall_soundscape:
One consistent bright warm young adult female voice speaking clear conversational Mandarin at a natural pace, close microphone, clean quiet background.
# ↑ 同场景逐段原样保持；切换为无对白运镜时改为环境音 + No dialogue

non_diegetic_music:
None.
# ↑ 保持一致，避免段间音乐风格突变
```

### 2. 紧凑动作 / 特效模板（适合单镜头强动态续写）

取自示例工作流 [examples/MiniMaxH3_PrefixStream_v1.0.json](../examples/MiniMaxH3_PrefixStream_v1.0.json)：

```text
For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully referenced.

integrated_multimodal_description: [Shot 1] 镜头迅速 Pull Out 并伴随轻微震颤。女子双掌聚力向前猛力推击，胸前法阵激射出耀眼的青色能量冲击波贯穿前方，强劲风浪震散光翼，随后光芒收敛稳定。

overall_soundscape: 法术暴击的沉重轰鸣冲击声与破空呼啸声。

non_diegetic_music: 气势恢宏的管弦乐高潮重音，随后迅速收尾。
```

---

## 四、常见接续场景写法与实测范例

### 1. 口播与跨段动作衔接（`Talking Head`）

v2.8.0 已在 `Talking Head` 与 `One-Take` 的 `Auto` 音频模式（无外部 `ref_audio`）下默认尊重 `audio_feather_ticks = 0`，并在 `RefreshV2` 中启用 `select_quiet_window` 降低首段尾部高音量人声引发的唇音冲突。提示词层面仍需做好姿态接力与句尾时长控制。

![Shot 8 到 Shot 9 的托腮动作交接与 Shot 10 的短台词、静音收尾时间安排](../assets/prompt-guide/handoff-zh.svg)

图解展示提示词中的目标动作与节奏。以下四段动作描述直接取自 50 秒实测脚本 [tools/hr_talk50.py](../tools/hr_talk50.py)（第 7–10 段，`158f / 39f`，冻结前缀 `0.00s–1.63s`，新增区间 `1.63s–6.58s` ≈ `4.96s`）：

- **Shot 7（摇头动作并交代结束倾斜角）**
  > `With an amused, disbelieving smile she visibly shakes her head 'no' twice, turning left, right, left, then right, about 25 degrees each way. Her earrings and twin braids swing behind the motion. She finishes looking at the viewer with her head tilted a little to her right.`
  > 新增台词：`有一天，爹爹听见了，竟拿起玉箫，跟着风声吹了一曲。`
- **Shot 8（抬手托腮，强调手部方向与末帧保持，不挡口型）**
  > `She lifts her right hand from below frame on the viewer's LEFT, palm inward. Her open palm cups her right cheek, fingers relaxed beside her ear. She leans her head sideways into the supporting palm with a dreamy smile. Keep her cheek resting on her hand through the last frame, elbow down, lips unobstructed.`
  > 新增台词：`我坐在窗边，听得入了神，连锅里的饭都忘了。`
- **Shot 9（先重复冻结前缀末帧姿势，停留一拍后再放下手）**
  > `Her right cheek is still resting in her right palm on the viewer's LEFT. Keep that exact pose for a beat. Her eyes widen in comic realization. She lifts her cheek off the palm, lowers the hand past her shoulder out of view, and turns her head toward her left to glance away with an embarrassed smile.`
  > 新增台词：`等我想起来的时候呀，厨房里早就飘出一股焦味了。`
- **Shot 10（转回镜头，短台词显式闭嘴收尾）**
  > `She turns back to the viewer with a playful grin, raises her eyebrows, nods once emphatically, then smiles warmly with relaxed shoulders.`
  > 新增台词：`下回你来，我一定看好火候。`
  > 追加句：`She finishes the short line within three seconds, then holds a gentle closed-mouth smile in silence.`

![50 秒实测口播的动作截图，包含正面、倾头、右手托腮与侧脸](../assets/readme/talking-head-50s.jpg)

> 经验：手靠近脸部时显式加上 `lips unobstructed` 有助于保持口型与发音清晰；短台词务必像 Shot 10 一样限定完成时间并写明闭嘴静音。

### 2. 大幅拉远与转身运镜（推荐搭配 `One-Take`）

从固定近景切换为拉远转身时，应明确停止说话、写出连续的景别演进路径，并同步切换环境音。范例取自 [tools/hr_ref2v_test.py](../tools/hr_ref2v_test.py)：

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

[查看实测转身与拉远的逐帧对比](../assets/ref2v/ref2v-latent-move-compare.jpg)（每列为不同模式，从上到下为 f4、f24、f48、f114）。

### 3. 切镜新场景（Scene Cut）与无缝续写

- **不要**在无缝续写提示词里写 `cut to close-up`、`hard cut` 或突然更换完全不同的地点/机位。
- 需要切换景别、机位、时间或地点时，在故事板中点击 **切镜新场景（New Scene Cut）**，再编写新镜头的完整开场提示词；保留 `subject_definitions`（保持角色一致），按需重写 `summary`、环境光线与 `overall_soundscape`。

### 4. 双端重生成与跨支线桥接

待生成窗口结构为 `[0..L 左端冻结] | [L..T-R 新增过渡] | [T-R..T 右端冻结]`，提示词只需把中间 `L..T-R` 写顺，并同时对接左右两端：

```text
[左端冻结末尾状态] → [新增段内的过渡动作、转身或镜头移动] → [右端冻结开头状态]
```

例如仅按时间预算计算，总窗口 158f，左右各锁 39f，新增过渡为 80f（约 3.33s）。窗口可编辑范围为第 39–118 帧，即 `[1.625s, 4.958s)`。台词、停顿和镜头运动均应按这 80 帧编排。

如果使用绝对秒数，将过渡动作安排在 `[L, T-R)` 区间内；如果左侧在说话而右侧静音，在中段写明台词收束并留出停顿。实际案例（含动作改写与 28 字精简至 22 字）见 [3 分钟实测报告 · Shot 18 跳变与修复](TALK3MIN_V28_CN.md#三shot-18-提示词诱发跳变与双端重生成修复)。

### 5. 首尾闭环无缝循环

当右侧端口连回首段片头制作循环短片时：
- 首段与尾段保持相同的机位、景别、光向和背景氛围。
- 尾段动作描述应从上一段尾帧自然回到首段开场姿态，并在进入右端冻结区前留出稳定过渡拍（避免在句子中途或剧烈挥手瞬态接回首帧）。
- 音频保持平稳环境音或完整乐句收尾，避免跨闭环接缝出现突兀断句。

### 6. 遮罩重绘（Mask Edit）

区分两个提示词的职责：
- **追踪器识别词（如 SAM 3.1）**：填写**原片中已经存在**的物体名称，如 `red sail`、`jacket`、`hat`。
- **H3 重绘提示词**：使用肯定句描述**修改完成后的目标画面**，并显式说明需要保持不变的区域。不要只写“把红色改成蓝色”。

![遮罩重绘操作演示：选中原片中的目标区域并生成目标画面](../assets/readme/mask-edit-zh.gif)

图为操作模拟演示。提示词取自示例工作流 [examples/MiniMaxH3_Mask_Edit_SAM31.json](../examples/MiniMaxH3_Mask_Edit_SAM31.json)：

```text
A sailboat glides steadily across a calm lake at sunset. The large mainsail is vivid cobalt blue with a single white four-pointed star in its center. Keep the small cream sail, boat, lighthouse, distant mountains and warm reflections unchanged. Preserve the original camera motion and composition.
```

### 7. 中段裁剪接续（Trim and Continue）

![约 3 秒的裁剪接续点与保留的原镜头、新分支内容](../assets/readme/mid-clip-zh.svg)

从旧片段中途（例如 `3.0s`）裁剪分叉时，冻结前缀截取的是**切点之前的尾部**，而不是原片段结尾。先在详情预览窗确认切点处的姿态、眼神和话音是否结束，再让新分支提示词的入场状态对齐切点。

---

## 五、常见问题与改写对照

| 现象 | 常见原因 | 改写建议 |
| :--- | :--- | :--- |
| 写 `at 1.0s` 的动作消失或在接缝跳变 | `1.0s` 落在了冻结前缀内（如 `39f` 前缀为 `0.00s–1.63s`） | 加上 `prefix_sec`（如改写为 `2.63s`），或改用 `for a beat / then` 相对顺序 |
| 接缝首帧突然跳姿 | 未承接冻结前缀末帧姿势，直接写新动作 | 在开头补一句重复末帧姿态，并停留 `for a beat` 后再动作 |
| 句尾出现多余胡话 | 台词短于新增时长，或旧版 `Auto` 边界重绘 | 核对新增时长表；句尾补 `then holds a gentle closed-mouth smile in silence` |
| 台词说到一半被切断 | 台词字数超过 `3.54s` / `4.96s` 新增预算 | 精简台词至 10–14 字（85f）或 15–22 字（119f），或增大窗口长度 |
| 音色/BGM 跨段突变 | 每段随意改写了声景或配乐描述 | 原样复用 `overall_soundscape` 与 `non_diegetic_music` |
| 遮罩重绘没生效或串改背景 | H3 提示词写了旧物体或缺少保留说明 | 用肯定句写目标外观，并列出 `Keep ... unchanged` |
| 拉远转身时画面被拉回近景 | 仍在使用固定机位预设或未停止口播 | 切至 `One-Take`，显式写 `She stops speaking`、`No dialogue` 与完整景别演进 |
| 左右手或转身方向相反 | 只写了模糊的“左手/向右” | 改用 `viewer's LEFT` / `screen right` 并结合人物身体朝向 |

---

## 六、排队前快速检查

- 若提示词含有时间戳，是否已加上实际冻结前缀偏移（`窗口时间 = prefix_sec + 新增片段时间`），双端锁定时是否落在 `[L, T-R)` 内？
- 开头姿态是否承接冻结前缀末帧（或中段裁剪点）？且未重复上一段已经说完的台词？
- 台词字数是否匹配**新增帧时长**（不是总窗口时长）？短台词是否写明闭嘴静音收尾？
- `subject_definitions`、`overall_soundscape`、`non_diegetic_music` 是否与同场景前段保持一致？
- 需要跨段保持的动作是否写明 `through the last frame`？切镜是否已改用 **切镜新场景**？
