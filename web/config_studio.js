import { app } from "../../../scripts/app.js";

const styleId = "minimax-config-studio-styles";
if (typeof document !== "undefined" && !document.getElementById(styleId)) {
    const link = document.createElement("link");
    link.id = styleId;
    link.rel = "stylesheet";
    link.type = "text/css";
    link.href = new URL("./config_studio.css", import.meta.url).href;
    document.head?.appendChild?.(link);
}

const CONFIG_I18N = {
    zh: {
        presetFixed: "🎯 口播模式",
        presetFixedTitle: "单人口播，沿当前镜头读取首段，按实际采样调度恢复外观并保护接缝。建议重叠 39 帧。",
        presetRoPE: "🌊 无图60s+",
        presetRoPETitle: "无 ref_img 纯文生视频 60s+ 长接力：4点景别匹配 Deep Sink + 阶梯加噪 0.05 + 双尺度限幅/白点锚定 0 + 质感护盾 0.55 + 双源光影 x1.6",
        presetStd: "⚡ 一镜到底 ★",
        presetStdTitle: "一镜到底 · 智能刷新 + 末尾首段视频潜变量参考。仅在历史持续漂移、构图相近且接缝运动平稳时替换时间轴历史，同时在 minimax_refs 末尾追加首段视频潜变量作为非时间轴外观参考（有外部参考视频时跳过）。建议重叠 39 帧。",
        anchorSmart: "⚡ 智能刷新",
        anchorSmartSub: "默认推荐",
        anchorSmartTitle: "沿 Clip Bin 当前分支追加干净首段 Ref2V 潜变量，并按漂移与运动智能刷新较早历史。外部参考视频时自动跳过。",
        sumSmart: "智能刷新",
        secAnchor: "首段防劣化策略",
        anchorOff: "⚪ 轻量模式 (Off)",
        anchorOffSub: "零开销防劣化",
        anchorOffTitle: "不换前缀、不加 Ref2V token/显存，保留完整父段历史，同时启用零成本闭环 21D + 光度锁",
        anchorDeep: "🌊 60s+ 相对锚定",
        anchorDeepSub: "Deep Sink 推荐",
        anchorDeepTitle: "恒定 51f 相对 RoPE 间距挂接首帧 + 末尾纯潜变量首段参考 + 双源光影倾斜，60 秒以上不衰减且不干扰运镜",
        anchorRoPE: "🧭 运镜锚点 1f",
        anchorRoPESub: "全局 RoPE",
        anchorRoPETitle: "全局 RoPE 把第 1 段首帧放到 t=0 + 末尾纯潜变量首段参考，适合 15 秒内运镜与大动作变化",
        anchorKeystone: "🎯 口播模式",
        anchorKeystoneSub: "自动适配采样",
        anchorKeystoneTitle: "从当前场景首段恢复外观（时间轴刷新 + 末尾纯潜变量首段参考），保留近端动作。Euler 自动校正漂移。",
        secOverlap: "续写重叠帧数",
        overlapMore: "更多 ▾",
        overlapLess: "收起 ▴",
        overlapRec: "推荐",
        secTailAug: "尾巴条件轻加噪",
        secTailAugTitle: "仅对 DiT 前缀视图施加前重(1.8x)后轻(0.2x)阶梯加噪，输出接缝无损",
        secSpectralClamp: "环内频谱防斑限幅 (x0)",
        secSpectralClampTitle: "去噪中段按 5-step 相位单向回拉平坦区高频过冲，零额外 NFE，末步跳过防发糊",
        secFeatureGuard: "DiT 隐层质感护盾",
        secFeatureGuardTitle: "blocks 26-47 前缀高频阻尼 + 光影层特征 AdaIN 锚定，零额外 SDPA，固定/运镜通用",
        secRefLight: "参考图光影层倾斜 (ref_img)",
        secRefLightTitle: "自由运镜防劣化：在 blocks 31-47 仅对新生成视频帧 Query 将注意力从脏前缀迁回 ref_img（或 Origin 1f），不动文本与音频",
        advTitle: "⚙ 高级音画控制",
        advEngine: "续写引擎",
        advEngineNative: "原生 AV 遮罩 ★",
        advEngineSafe: "安全兼容模式",
        advAudioMode: "音频接续模式",
        advAudioAuto: "自动 ★",
        advAudioMasked: "掩码前缀",
        advAudioGuide: "音频引导",
        advAudioCarry: "音频尾部交接",
        advCarryMatch: "对齐视频交接",
        advCarryFull: "保留全部尾音",
        advFeather: "音频羽化 Ticks",
        advDenoise: "前缀视频去噪重绘",
        maskCrop: "遮罩编辑 · 裁剪范围", maskAuto: "自动", maskFull: "全画面", maskFixed: "固定框",
        maskPolarity: "重绘区域", maskWhite: "白色", maskBlack: "黑色（反选）",
        loopMode: "首尾循环", loopSeamless: "无缝回环 ★", loopOriginal: "原版", loopMask: "尾部 Mask", loopKeyframe: "Mask + 铆钉",
        mask_margin: "裁剪框比例", mask_expand: "遮罩扩张（像素）",
        mask_temporal_expand: "时间扩张（帧）", mask_feather: "回贴羽化（像素）",
        sumKeystone: "旧版 Keystone",
        sumTalk: "口播模式",
        sumDeep: "60s+锚",
        sumRoPE: "运镜1f",
        sumOff: "标准",
        sumFrames: "{n}帧",
        sumAug: "噪{v}",
        sumClamp: "限{v}",
        sumGuard: "护{v}",
        sumRefLight: "光x{v}",
        advSummaryEngineNative: "Native AV",
        advSummaryEngineSafe: "Safe",
        advSummaryAudioAuto: "音频自动",
        advSummaryAudioMasked: "掩码前缀",
        advSummaryAudioGuide: "音频引导",
        advSummaryFeather: "羽化{n}",
        advSummaryDenoise: "重绘{v}",
        p2SumScale: "倍率 {f}×",
        p2SumFixed: "固定 {w}×{h}",
        p2SumSame: "1.0× 原尺寸",
        p2SumAudioAuto: "音频自动",
        p2SumAudioLock: "锁一采音",
        p2SumAudioJoint: "音画联合",
        p2LinkUp: "超分已接",
        p2LinkBilinear: "双线性",
        p2LinkSwap: "双模型",
        p2LinkSingle: "复用主模",
        p2Preset15: "✨ 1.5× 均衡 ★",
        p2Preset15Title: "常用高清精修：1.5× 倍率放大 + 自动音频策略（一采结束自动锁音，分段模式联合去噪）",
        p2Preset20: "🚀 2.0× 超清",
        p2Preset20Title: "高倍超分放大：2.0× 倍率 + 自动音频策略，适合 512→1024 级别精修",
        p2Preset10: "⚡ 1.0× 换模",
        p2Preset10Title: "同分辨率精修或 SplitWarmup 换模续跑（1.0× 不改变分辨率）",
        p2SecRes: "放大倍率与目标尺寸",
        p2TabScale: "倍率模式",
        p2TabFixed: "固定 W×H",
        p2HintScale: "续写段自动对齐父段高清尺寸；0×0 时按倍率计算",
        p2HintFixed: "非零宽高自动对齐 32 的倍数；设为 0 切回自动/倍率",
        p2LabelW: "宽 W",
        p2LabelH: "高 H",
        p2SwapTitle: "互换宽高",
        p2ResetAuto: "自动 (0)",
        p2SecAudio: "二采音频策略",
        p2AudioAuto: "🤖 自动选择",
        p2AudioAutoSub: "默认推荐",
        p2AudioAutoTitle: "一采已收尾到 sigma=0 时锁定一采音频专注画质；SplitSigmas 分段时继续音画联合去噪",
        p2AudioLock: "🔒 锁定一采音频",
        p2AudioLockSub: "仅修画面",
        p2AudioLockTitle: "严格冻结一采音频，二采仅重采样和细化视频画面",
        p2AudioJoint: "🎧 音画联合精修",
        p2AudioJointSub: "分段/联采",
        p2AudioJointTitle: "允许二采继续对音频与画面同步去噪（适合 SplitWarmup 或重绘音频）",
    },
    en: {
        presetFixed: "🎯 Talking Head",
        presetFixedTitle: "Single-speaker continuation with adaptive scene-root history. Use 39 frames of overlap for best-tested settings.",
        presetRoPE: "🌊 No-Ref 60s+",
        presetRoPETitle: "60s+ continuation without ref_img: framing-matched Deep Sink + aug 0.05 + dual-scale/p95 clamp 0 + feature guard 0.55 + dual tilt x1.6",
        presetStd: "⚡ One-Take ★",
        presetStdTitle: "Smart Refresh + tail scene-root video latent reference. Refreshes timeline history only for persistent drift with similar framing and stable motion, and appends a short root video latent to minimax_refs (skipped with external ref_video). Try 39 frames of overlap.",
        anchorSmart: "⚡ Smart Refresh",
        anchorSmartSub: "Default ★",
        anchorSmartTitle: "Appends clean scene-root video latent to minimax_refs tail and refreshes older timeline history on persistent drift. Auto-skipped with external ref_video.",
        sumSmart: "Smart",
        secAnchor: "Root Anchor & Anti-Drift",
        anchorOff: "⚪ Off (Light Guard)",
        anchorOffSub: "Zero-cost 21D",
        anchorOffTitle: "No timeline refresh or Ref2V tokens/VRAM; keeps full parent history with zero-cost closed-loop 21D + photometric anchoring",
        anchorDeep: "🌊 Deep Sink (60s+)",
        anchorDeepSub: "Relative RoPE ★",
        anchorDeepTitle: "Constant 51f relative RoPE gap + tail clean root video latent + dual lighting tilt; stays unattenuated past 60s+",
        anchorRoPE: "🧭 Moving Shot 1f",
        anchorRoPESub: "Global RoPE",
        anchorRoPETitle: "Global RoPE places Segment 1 frame 0 at t=0 + tail clean root video latent for moving camera shots",
        anchorKeystone: "🎯 Talking Head",
        anchorKeystoneSub: "Auto schedule",
        anchorKeystoneTitle: "Restores appearance from scene root (timeline refresh + tail clean root video latent) while keeping recent motion. Euler also corrects drift.",
        secOverlap: "Overlap Frames",
        overlapMore: "More ▾",
        overlapLess: "Less ▴",
        overlapRec: "Rec",
        secTailAug: "Tail Condition Noise Aug",
        secTailAugTitle: "Tapered 1.8x -> 0.2x conditional noise across prefix; outer seam remains bit-exact",
        secSpectralClamp: "In-Loop Spectral Clamp (x0)",
        secSpectralClampTitle: "One-sided phase-aligned HF overshoot clamp on flat regions during mid steps (zero NFE)",
        secFeatureGuard: "DiT Feature Guard",
        secFeatureGuardTitle: "Mid-late double_block Context HF Damping + Lighting-Block Feature AdaIN (zero extra SDPA)",
        secRefLight: "Ref Lighting Tilt (ref_img)",
        secRefLightTitle: "Moving-camera anti-drift: shifts q_gen attention in blocks 31-47 from prefix to clean ref_img (or Origin 1f), untouched text/audio",
        advTitle: "⚙ Advanced A/V Controls",
        advEngine: "Engine Mode",
        advEngineNative: "Native Masked AV ★",
        advEngineSafe: "Safe Fallback",
        advAudioMode: "Audio Mode",
        advAudioAuto: "Auto ★",
        advAudioMasked: "Masked Prefix",
        advAudioGuide: "Audio Guide",
        advAudioCarry: "Audio Carryover",
        advCarryMatch: "Match Video Cut",
        advCarryFull: "Full Prev Tail",
        advFeather: "Audio Feather Ticks",
        advDenoise: "Video Context Denoise",
        maskCrop: "Mask edit · Crop", maskAuto: "Auto", maskFull: "Full", maskFixed: "Fixed",
        maskPolarity: "Edit region", maskWhite: "White", maskBlack: "Black (invert)",
        loopMode: "Loop", loopSeamless: "Seamless ★", loopOriginal: "Original", loopMask: "Tail mask", loopKeyframe: "Mask + keyframe",
        mask_margin: "Crop scale", mask_expand: "Expand (px)",
        mask_temporal_expand: "Temporal expansion (frames)", mask_feather: "Blend (px)",
        sumKeystone: "Legacy Keystone",
        sumTalk: "Talking Head",
        sumDeep: "Deep60s+",
        sumRoPE: "RoPE 1f",
        sumOff: "Std",
        sumFrames: "{n}f",
        sumAug: "Aug {v}",
        sumClamp: "Cmp {v}",
        sumGuard: "Grd {v}",
        sumRefLight: "Ref x{v}",
        advSummaryEngineNative: "Native AV",
        advSummaryEngineSafe: "Safe",
        advSummaryAudioAuto: "Audio Auto",
        advSummaryAudioMasked: "Masked",
        advSummaryAudioGuide: "Guide",
        advSummaryFeather: "Feather {n}",
        advSummaryDenoise: "Denoise {v}",
        p2SumScale: "Scale {f}×",
        p2SumFixed: "Fixed {w}×{h}",
        p2SumSame: "1.0× Same-Res",
        p2SumAudioAuto: "Audio Auto",
        p2SumAudioLock: "Audio Locked",
        p2SumAudioJoint: "Joint Audio",
        p2LinkUp: "Upscaler",
        p2LinkBilinear: "Bilinear",
        p2LinkSwap: "2-Model",
        p2LinkSingle: "1-Model",
        p2Preset15: "✨ 1.5× Balanced ★",
        p2Preset15Title: "Recommended HD refine: 1.5× upscale + Auto audio policy (locks clean Pass-1 audio, joint denoise on split)",
        p2Preset20: "🚀 2.0× Ultra",
        p2Preset20Title: "High-ratio upscale: 2.0× factor + Auto audio policy for 512→1024 style refinement",
        p2Preset10: "⚡ 1.0× Refine",
        p2Preset10Title: "Same-resolution refine or SplitWarmup model swap (1.0× keeps original size)",
        p2SecRes: "Scale & Target Resolution",
        p2TabScale: "Scale",
        p2TabFixed: "Fixed W×H",
        p2HintScale: "Continuations auto-match parent HD size; 0×0 uses scale factor",
        p2HintFixed: "Non-zero values snap to multiples of 32; 0 restores auto/scale",
        p2LabelW: "Width",
        p2LabelH: "Height",
        p2SwapTitle: "Swap width & height",
        p2ResetAuto: "Auto (0)",
        p2SecAudio: "Pass-2 Audio Policy",
        p2AudioAuto: "🤖 Auto",
        p2AudioAutoSub: "Recommended",
        p2AudioAutoTitle: "Locks Pass-1 audio when Pass 1 reached sigma=0; continues joint A/V denoise on split schedules",
        p2AudioLock: "🔒 Lock Pass-1",
        p2AudioLockSub: "Video only",
        p2AudioLockTitle: "Freezes Pass-1 audio strictly; Pass 2 refines video only",
        p2AudioJoint: "🎧 Joint A/V",
        p2AudioJointSub: "Split / Joint",
        p2AudioJointTitle: "Allows Pass 2 to keep denoising audio alongside video (SplitWarmup / joint refine)",
    },
};

function getConfigLocale() {
    let raw = null;
    try {
        raw = app?.extensionManager?.setting?.get?.("Comfy.Locale");
    } catch (_) {}
    if (!raw) {
        try {
            raw = app?.ui?.settings?.getSettingValue?.("Comfy.Locale");
        } catch (_) {}
    }
    if (!raw && typeof document !== "undefined") {
        raw = document.documentElement?.lang;
    }
    if (!raw && typeof navigator !== "undefined") {
        raw = navigator.language;
    }
    return String(raw || "en").toLowerCase().startsWith("zh") ? "zh" : "en";
}

function tc(key, vars = null) {
    const lang = getConfigLocale();
    let str = (CONFIG_I18N[lang] && CONFIG_I18N[lang][key] !== undefined)
        ? CONFIG_I18N[lang][key]
        : (CONFIG_I18N.en[key] ?? key);
    if (vars && typeof vars === "object") {
        for (const [k, v] of Object.entries(vars)) {
            str = str.replaceAll(`{${k}}`, String(v ?? ""));
        }
    }
    return str;
}

const RAW_CACHE_MODES = {
    native: "Native Masked AV (Recommended)",
    safe: "Safe Native (Fallback)",
};

const RAW_ANCHOR_MODES = {
    off: "Off (Default)",
    deep: "Deep Sink (60s+ 相对锚定)",
    rope: "Origin 1f (Global RoPE)",
    talk: "Talking Head (口播模式)",
    smart: "One-Take (智能刷新)",
};

const RAW_AUDIO_MODES = {
    auto: "Auto (Recommended)",
    masked: "Masked Prefix",
    guide: "Native Audio Guide",
};

const RAW_CARRY_MODES = {
    match: "Match Video Handover",
    full: "Full Previous Tail",
};

const PRIMARY_OVERLAPS = ["5", "22", "39", "56", "73"];
const EXTRA_OVERLAPS = ["90", "107", "124", "141", "158", "175", "192"];
const TAIL_AUG_CHIPS = [0.0, 0.05, 0.08, 0.12];
const SPECTRAL_CLAMP_CHIPS = [0.0, 0.35, 0.55, 0.75];
const FEATURE_GUARD_CHIPS = [0.0, 0.35, 0.55, 0.80];
const REF_LIGHT_CHIPS = [1.0, 1.4, 1.6, 2.0];

const RAW_PASS2_AUDIO_MODES = {
    auto: "Auto (Recommended)",
    lock: "Lock Pass 1 Audio (Video Refine Only)",
    joint: "Continue Audio Denoise (Split / Joint Refine)",
};

const PASS2_SCALE_CHIPS = [1.0, 1.25, 1.5, 2.0];
const PASS2_WH_PRESETS = [
    { key: "1280x704", w: 1280, h: 704, label: "1280×704" },
    { key: "1344x768", w: 1344, h: 768, label: "1344×768" },
    { key: "1920x1088", w: 1920, h: 1088, label: "1920×1088" },
    { key: "0x0", w: 0, h: 0, labelKey: "p2ResetAuto" },
];

function hideNativeConfigWidget(widget) {
    if (!widget) return;
    if (!widget._minimaxHidden) {
        widget._minimaxHidden = true;
        widget.origType = widget.type;
        widget.origComputeSize = widget.computeSize;
        widget.origDraw = widget.draw;
    }
    widget.type = "hidden";
    widget.hidden = true;
    widget.options = { ...(widget.options || {}), hidden: true };
    widget.computeSize = () => [0, -4];
    widget.computeLayoutSize = () => ({ minHeight: 0, maxHeight: 0, minWidth: 0 });
    widget.draw = () => {};
    if (widget.inputEl?.style) widget.inputEl.style.display = "none";
    if (widget.element?.style) widget.element.style.display = "none";
}

function stopCanvasPointer(el) {
    if (!el?.addEventListener) return;
    ["pointerdown", "mousedown"].forEach(evt => {
        el.addEventListener(evt, (e) => e?.stopPropagation?.());
    });
}

function isKeystoneVal(val) {
    const s = String(val || "").toLowerCase();
    return s.includes("fixed shot") || s.includes("keystone");
}

function isDeepSinkVal(val) {
    const s = String(val || "").toLowerCase();
    return s.includes("deep sink") || s.includes("relative") || s.includes("相对");
}

function isRopeVal(val) {
    const s = String(val || "").toLowerCase();
    return !isKeystoneVal(s) && !isDeepSinkVal(s) && (s.includes("rope") || s.includes("origin") || s.includes("mid") || s.includes("pyramid"));
}

function setupCacheConfigWidget(node) {
    if (!node || node._configStudioInitialized) return;
    node._configStudioInitialized = true;

    const getWidget = (name) => node.widgets?.find(w => w.name === name);
    const managedNames = [
        "cache_mode",
        "continuation_frames",
        "audio_tail_carryover",
        "audio_feather_ticks",
        "video_context_denoise",
        "audio_continuation_mode",
        "anchor_sink_mode",
        "tail_noise_aug",
        "spectral_clamp_strength",
        "dit_feature_guard",
        "ref_lighting_balance",
        "loop_mode",
        "mask_crop", "mask_margin", "mask_expand", "mask_temporal_expand", "mask_feather", "mask_invert",
    ];
    managedNames.forEach(name => hideNativeConfigWidget(getWidget(name)));

    const setWidgetVal = (name, val) => {
        const w = getWidget(name);
        if (!w) return;
        w.value = val;
        w.callback?.(val);
    };

    const container = document.createElement("div");
    container.className = "minimax-config-studio";

    let moreOverlapsOpen = EXTRA_OVERLAPS.includes(String(getWidget("continuation_frames")?.value || "39"));
    let advancedOpen = false;

    // 1. Header summary + 3 Quick Presets
    const head = document.createElement("div");
    head.className = "minimax-cfg-head";
    const summaryBadge = document.createElement("div");
    summaryBadge.className = "minimax-cfg-summary";
    head.appendChild(summaryBadge);
    container.appendChild(head);

    const presetsBar = document.createElement("div");
    presetsBar.className = "minimax-cfg-presets";
    const presetDefs = [
        { key: "fixed", labelKey: "presetFixed", titleKey: "presetFixedTitle" },
        { key: "rope", labelKey: "presetRoPE", titleKey: "presetRoPETitle" },
        { key: "std", labelKey: "presetStd", titleKey: "presetStdTitle" },
    ];
    const presetBtns = presetDefs.map(p => {
        const btn = document.createElement("button");
        btn.className = "minimax-cfg-preset-btn";
        if (btn.dataset) btn.dataset.presetKey = p.key;
        stopCanvasPointer(btn);
        btn.onclick = (e) => {
            e?.stopPropagation?.();
            setWidgetVal("cache_mode", RAW_CACHE_MODES.native);
            setWidgetVal("audio_continuation_mode", RAW_AUDIO_MODES.auto);
            setWidgetVal("audio_tail_carryover", RAW_CARRY_MODES.match);
            setWidgetVal("spectral_clamp_strength", 0.0);
            setWidgetVal("dit_feature_guard", 0.55);
            setWidgetVal("ref_lighting_balance", 1.6);
            if (p.key === "fixed") {
                setWidgetVal("anchor_sink_mode", RAW_ANCHOR_MODES.talk);
                setWidgetVal("tail_noise_aug", 0.0);
                setWidgetVal("video_context_denoise", 0.0);
                setWidgetVal("audio_feather_ticks", 0);
                if (Number(getWidget("continuation_frames")?.value) < 22) setWidgetVal("continuation_frames", "39");
            } else if (p.key === "rope") {
                setWidgetVal("anchor_sink_mode", RAW_ANCHOR_MODES.deep);
                setWidgetVal("tail_noise_aug", 0.05);
            } else {
                setWidgetVal("anchor_sink_mode", RAW_ANCHOR_MODES.smart);
                setWidgetVal("tail_noise_aug", 0.0);
                setWidgetVal("audio_feather_ticks", 0);
                setWidgetVal("video_context_denoise", 0.0);
            }
            syncUIFromWidgets();
        };
        presetsBar.appendChild(btn);
        return { btn, def: p };
    });
    container.appendChild(presetsBar);

    // 2. Root anchor strategy
    const anchorSec = document.createElement("div");
    anchorSec.className = "minimax-cfg-section";
    const anchorHead = document.createElement("div");
    anchorHead.className = "minimax-cfg-sec-head";
    const anchorLabel = document.createElement("span");
    anchorLabel.className = "minimax-cfg-sec-label";
    anchorHead.appendChild(anchorLabel);
    anchorSec.appendChild(anchorHead);

    const anchorList = document.createElement("div");
    anchorList.className = "minimax-cfg-anchor-list";
    const anchorDefs = [
        { key: "off", value: RAW_ANCHOR_MODES.off, labelKey: "anchorOff", subKey: "anchorOffSub", titleKey: "anchorOffTitle" },
        { key: "smart", value: RAW_ANCHOR_MODES.smart, labelKey: "anchorSmart", subKey: "anchorSmartSub", titleKey: "anchorSmartTitle" },
        { key: "deep", value: RAW_ANCHOR_MODES.deep, labelKey: "anchorDeep", subKey: "anchorDeepSub", titleKey: "anchorDeepTitle" },
        { key: "talk", value: RAW_ANCHOR_MODES.talk, labelKey: "anchorKeystone", subKey: "anchorKeystoneSub", titleKey: "anchorKeystoneTitle" },
    ];
    const anchorBtns = anchorDefs.map(def => {
        const btn = document.createElement("button");
        btn.className = "minimax-cfg-anchor-btn";
        if (btn.dataset) btn.dataset.anchorKey = def.key;
        const leftSpan = document.createElement("span");
        const rightSpan = document.createElement("span");
        rightSpan.className = "minimax-cfg-anchor-sub";
        btn.appendChild(leftSpan);
        btn.appendChild(rightSpan);
        stopCanvasPointer(btn);
        btn.onclick = (e) => {
            e?.stopPropagation?.();
            setWidgetVal("anchor_sink_mode", def.value);
            if (def.key === "talk" || def.key === "smart") {
                setWidgetVal("cache_mode", RAW_CACHE_MODES.native);
                setWidgetVal("tail_noise_aug", 0);
                setWidgetVal("spectral_clamp_strength", 0);
                setWidgetVal("video_context_denoise", 0);
                if (def.key === "talk" && Number(getWidget("continuation_frames")?.value) < 22) setWidgetVal("continuation_frames", "39");
            }
            syncUIFromWidgets();
        };
        anchorList.appendChild(btn);
        return { btn, leftSpan, rightSpan, def };
    });
    anchorSec.appendChild(anchorList);
    container.appendChild(anchorSec);

    // 3. Overlap Frames (Chip grid + expandable More row)
    const overlapSec = document.createElement("div");
    overlapSec.className = "minimax-cfg-section";
    const overlapHead = document.createElement("div");
    overlapHead.className = "minimax-cfg-sec-head";
    const overlapLabel = document.createElement("span");
    overlapLabel.className = "minimax-cfg-sec-label";
    const overlapBadge = document.createElement("span");
    overlapBadge.className = "minimax-cfg-val-badge";
    overlapHead.appendChild(overlapLabel);
    overlapHead.appendChild(overlapBadge);
    overlapSec.appendChild(overlapHead);

    const primaryOverlapGrid = document.createElement("div");
    primaryOverlapGrid.className = "minimax-cfg-chip-grid";

    const createOverlapChip = (frameStr) => {
        const btn = document.createElement("button");
        btn.className = "minimax-cfg-chip";
        if (btn.dataset) btn.dataset.frames = frameStr;
        const mainSpan = document.createElement("span");
        const subSpan = document.createElement("span");
        subSpan.className = "minimax-cfg-chip-sub";
        btn.appendChild(mainSpan);
        btn.appendChild(subSpan);
        stopCanvasPointer(btn);
        btn.onclick = (e) => {
            e?.stopPropagation?.();
            setWidgetVal("continuation_frames", frameStr);
            syncUIFromWidgets();
        };
        return { btn, mainSpan, subSpan, frameStr };
    };

    const primaryOverlapChips = PRIMARY_OVERLAPS.map(f => {
        const item = createOverlapChip(f);
        primaryOverlapGrid.appendChild(item.btn);
        return item;
    });
    const moreOverlapBtn = document.createElement("button");
    moreOverlapBtn.className = "minimax-cfg-chip";
    stopCanvasPointer(moreOverlapBtn);
    moreOverlapBtn.onclick = (e) => {
        e?.stopPropagation?.();
        moreOverlapsOpen = !moreOverlapsOpen;
        syncUIFromWidgets();
        scheduleResize();
    };
    primaryOverlapGrid.appendChild(moreOverlapBtn);
    overlapSec.appendChild(primaryOverlapGrid);

    const extraOverlapWrap = document.createElement("div");
    extraOverlapWrap.className = "minimax-cfg-more-wrap";
    extraOverlapWrap.style.display = moreOverlapsOpen ? "flex" : "none";
    const extraOverlapChips = EXTRA_OVERLAPS.map(f => {
        const item = createOverlapChip(f);
        extraOverlapWrap.appendChild(item.btn);
        return item;
    });
    overlapSec.appendChild(extraOverlapWrap);
    container.appendChild(overlapSec);

    // 4. Tail Condition Noise Aug (Slider + quick chips)
    const augSec = document.createElement("div");
    augSec.className = "minimax-cfg-section";
    const augHead = document.createElement("div");
    augHead.className = "minimax-cfg-sec-head";
    const augLabel = document.createElement("span");
    augLabel.className = "minimax-cfg-sec-label";
    const augBadge = document.createElement("span");
    augBadge.className = "minimax-cfg-val-badge";
    augHead.appendChild(augLabel);
    augHead.appendChild(augBadge);
    augSec.appendChild(augHead);

    const augRow = document.createElement("div");
    augRow.className = "minimax-cfg-slider-row";
    const augSlider = document.createElement("input");
    augSlider.type = "range";
    augSlider.className = "minimax-cfg-slider";
    augSlider.min = "0";
    augSlider.max = "0.25";
    augSlider.step = "0.01";
    stopCanvasPointer(augSlider);
    augSlider.oninput = (e) => {
        e?.stopPropagation?.();
        const v = Number(augSlider.value);
        setWidgetVal("tail_noise_aug", v);
        syncUIFromWidgets();
    };
    augRow.appendChild(augSlider);

    const augChipsWrap = document.createElement("div");
    augChipsWrap.className = "minimax-cfg-mini-pills";
    const augChipBtns = TAIL_AUG_CHIPS.map(v => {
        const btn = document.createElement("button");
        btn.className = "minimax-cfg-mini-pill";
        btn.textContent = v === 0 ? "0" : v.toFixed(2);
        stopCanvasPointer(btn);
        btn.onclick = (e) => {
            e?.stopPropagation?.();
            setWidgetVal("tail_noise_aug", v);
            syncUIFromWidgets();
        };
        augChipsWrap.appendChild(btn);
        return { btn, val: v };
    });
    augRow.appendChild(augChipsWrap);
    augSec.appendChild(augRow);
    container.appendChild(augSec);

    const createQuickSliderSection = (widgetName, minVal, maxVal, stepVal, chips, datasetAttr) => {
        const sec = document.createElement("div");
        sec.className = "minimax-cfg-section";
        const sHead = document.createElement("div");
        sHead.className = "minimax-cfg-sec-head";
        const label = document.createElement("span");
        label.className = "minimax-cfg-sec-label";
        const badge = document.createElement("span");
        badge.className = "minimax-cfg-val-badge";
        sHead.appendChild(label);
        sHead.appendChild(badge);
        sec.appendChild(sHead);

        const row = document.createElement("div");
        row.className = "minimax-cfg-slider-row";
        const slider = document.createElement("input");
        slider.type = "range";
        slider.className = "minimax-cfg-slider";
        slider.min = String(minVal);
        slider.max = String(maxVal);
        slider.step = String(stepVal);
        stopCanvasPointer(slider);
        slider.oninput = (e) => {
            e?.stopPropagation?.();
            const v = Math.round(Number(slider.value) * 100) / 100;
            setWidgetVal(widgetName, v);
            syncUIFromWidgets();
        };
        row.appendChild(slider);

        const chipsWrap = document.createElement("div");
        chipsWrap.className = "minimax-cfg-mini-pills";
        const chipBtns = chips.map(v => {
            const btn = document.createElement("button");
            btn.className = "minimax-cfg-mini-pill";
            btn.textContent = v === 0 ? "0" : v.toFixed(2);
            if (btn.dataset && datasetAttr) btn.dataset[datasetAttr] = String(v);
            stopCanvasPointer(btn);
            btn.onclick = (e) => {
                e?.stopPropagation?.();
                setWidgetVal(widgetName, v);
                syncUIFromWidgets();
            };
            chipsWrap.appendChild(btn);
            return { btn, val: v };
        });
        row.appendChild(chipsWrap);
        sec.appendChild(row);
        container.appendChild(sec);
        return { sec, label, badge, slider, chipBtns };
    };

    // 4b. In-Loop Spectral Clamp (x0), DiT Feature Guard & Ref Lighting Tilt
    const clampCtrl = createQuickSliderSection("spectral_clamp_strength", 0, 1, 0.05, SPECTRAL_CLAMP_CHIPS, "spectralClamp");
    const guardCtrl = createQuickSliderSection("dit_feature_guard", 0, 1, 0.05, FEATURE_GUARD_CHIPS, "featureGuard");
    const refLightCtrl = createQuickSliderSection("ref_lighting_balance", 1.0, 2.5, 0.1, REF_LIGHT_CHIPS, "refLight");
    refLightCtrl.chipBtns.forEach(({ btn, val }) => {
        btn.textContent = val === 1.0 ? "1.0" : `x${val.toFixed(1)}`;
    });

    // 5. Collapsible Advanced A/V Drawer
    const advTrigger = document.createElement("button");
    advTrigger.className = "minimax-cfg-adv-trigger";
    const advTitleSpan = document.createElement("span");
    const advMetaSpan = document.createElement("span");
    advMetaSpan.className = "minimax-cfg-adv-meta";
    advTrigger.appendChild(advTitleSpan);
    advTrigger.appendChild(advMetaSpan);
    stopCanvasPointer(advTrigger);
    advTrigger.onclick = (e) => {
        e?.stopPropagation?.();
        advancedOpen = !advancedOpen;
        advDrawer.style.display = advancedOpen ? "flex" : "none";
        syncUIFromWidgets();
        scheduleResize();
    };
    container.appendChild(advTrigger);

    const advDrawer = document.createElement("div");
    advDrawer.className = "minimax-cfg-adv-drawer";
    advDrawer.style.display = "none";

    const createSegRow = (labelKey, options) => {
        const row = document.createElement("div");
        row.className = "minimax-cfg-seg-row";
        const lbl = document.createElement("div");
        lbl.className = "minimax-cfg-seg-label";
        const grp = document.createElement("div");
        grp.className = "minimax-cfg-seg-group";
        const btns = options.map(opt => {
            const b = document.createElement("button");
            b.className = "minimax-cfg-seg-btn";
            stopCanvasPointer(b);
            b.onclick = (e) => {
                e?.stopPropagation?.();
                setWidgetVal(opt.widget, opt.value);
                syncUIFromWidgets();
            };
            grp.appendChild(b);
            return { btn: b, opt };
        });
        row.appendChild(lbl);
        row.appendChild(grp);
        advDrawer.appendChild(row);
        return { labelEl: lbl, labelKey, btns };
    };

    const segEngine = createSegRow("advEngine", [
        { widget: "cache_mode", value: RAW_CACHE_MODES.native, labelKey: "advEngineNative" },
        { widget: "cache_mode", value: RAW_CACHE_MODES.safe, labelKey: "advEngineSafe" },
    ]);
    const segAudioMode = createSegRow("advAudioMode", [
        { widget: "audio_continuation_mode", value: RAW_AUDIO_MODES.auto, labelKey: "advAudioAuto" },
        { widget: "audio_continuation_mode", value: RAW_AUDIO_MODES.masked, labelKey: "advAudioMasked" },
        { widget: "audio_continuation_mode", value: RAW_AUDIO_MODES.guide, labelKey: "advAudioGuide" },
    ]);
    const segAudioCarry = createSegRow("advAudioCarry", [
        { widget: "audio_tail_carryover", value: RAW_CARRY_MODES.match, labelKey: "advCarryMatch" },
        { widget: "audio_tail_carryover", value: RAW_CARRY_MODES.full, labelKey: "advCarryFull" },
    ]);

    const loopMode = getWidget("loop_mode") && createSegRow("loopMode", [
        { widget: "loop_mode", value: "Seamless Loop", labelKey: "loopSeamless" },
        { widget: "loop_mode", value: "Original", labelKey: "loopOriginal" },
        { widget: "loop_mode", value: "Mask", labelKey: "loopMask" },
        { widget: "loop_mode", value: "Mask + Keyframe", labelKey: "loopKeyframe" },
    ]);

    const createAdvSliderRow = (widgetName, min, max, step, formatFn) => {
        const row = document.createElement("div");
        row.className = "minimax-cfg-seg-row";
        const sHead = document.createElement("div");
        sHead.className = "minimax-cfg-sec-head";
        const lbl = document.createElement("span");
        lbl.className = "minimax-cfg-seg-label";
        const badge = document.createElement("span");
        badge.className = "minimax-cfg-val-badge";
        sHead.appendChild(lbl);
        sHead.appendChild(badge);
        const slider = document.createElement("input");
        slider.type = "range";
        slider.className = "minimax-cfg-slider";
        slider.min = String(min);
        slider.max = String(max);
        slider.step = String(step);
        stopCanvasPointer(slider);
        slider.oninput = (e) => {
            e?.stopPropagation?.();
            const raw = Number(slider.value);
            const v = step >= 1 ? Math.round(raw) : Math.round(raw * 100) / 100;
            setWidgetVal(widgetName, v);
            syncUIFromWidgets();
        };
        row.appendChild(sHead);
        row.appendChild(slider);
        advDrawer.appendChild(row);
        return { lbl, badge, slider, formatFn };
    };

    const advFeather = createAdvSliderRow("audio_feather_ticks", 0, 16, 1, (v) => String(Math.round(v)));
    const advDenoise = createAdvSliderRow("video_context_denoise", 0, 1, 0.01, (v) => Number(v).toFixed(2));
    const crop = createSegRow("maskCrop", ["Auto", "Full", "Fixed"].map(value =>
        ({ widget: "mask_crop", value, labelKey: "mask" + value })));
    const polarity = createSegRow("maskPolarity", [
        { widget: "mask_invert", value: false, labelKey: "maskWhite" },
        { widget: "mask_invert", value: true, labelKey: "maskBlack" },
    ]);
    const maskSliders = [
        ["mask_margin", 1, 4, 0.05, 1.5], ["mask_expand", 0, 64, 1, 10],
        ["mask_temporal_expand", 0, 24, 1, 4], ["mask_feather", 0, 48, 1, 8],
    ].map(([name, min, max, step, fallback]) => ({
        name, fallback, ...createAdvSliderRow(name, min, max, step, String),
    }));

    container.appendChild(advDrawer);

    function syncUIFromWidgets() {
        const cacheMode = String(getWidget("cache_mode")?.value || RAW_CACHE_MODES.native);
        const overlapStr = String(getWidget("continuation_frames")?.value || "39");
        const anchorMode = String(getWidget("anchor_sink_mode")?.value || RAW_ANCHOR_MODES.off);
        const audioMode = String(getWidget("audio_continuation_mode")?.value || RAW_AUDIO_MODES.auto);
        const carryMode = String(getWidget("audio_tail_carryover")?.value || RAW_CARRY_MODES.match);
        const feather = Number(getWidget("audio_feather_ticks")?.value ?? 0);
        const denoise = Number(getWidget("video_context_denoise")?.value ?? 0);
        const tailAug = Number(getWidget("tail_noise_aug")?.value ?? 0);
        const spectralClamp = Number(getWidget("spectral_clamp_strength")?.value ?? 0.0);
        const featureGuard = Number(getWidget("dit_feature_guard")?.value ?? 0.55);
        const refLight = Number(getWidget("ref_lighting_balance")?.value ?? 1.6);

        const isKeystone = isKeystoneVal(anchorMode);
        const isTalk = anchorMode === RAW_ANCHOR_MODES.talk;
        const isSmart = anchorMode === RAW_ANCHOR_MODES.smart;
        const isDeep = isDeepSinkVal(anchorMode);
        const isRope = isRopeVal(anchorMode);
        const isNative = cacheMode.includes("Native Masked");

        // Header summary pill
        const anchorShort = isSmart ? tc("sumSmart") : isTalk ? tc("sumTalk") : isKeystone ? tc("sumKeystone") : (isDeep ? tc("sumDeep") : (isRope ? tc("sumRoPE") : tc("sumOff")));
        const summaryParts = [anchorShort, tc("sumFrames", { n: overlapStr }), tc("sumAug", { v: tailAug.toFixed(2) })];
        if (spectralClamp > 0.005) summaryParts.push(tc("sumClamp", { v: spectralClamp.toFixed(2) }));
        if (featureGuard > 0.005) summaryParts.push(tc("sumGuard", { v: featureGuard.toFixed(2) }));
        if (refLight > 1.01) summaryParts.push(tc("sumRefLight", { v: refLight.toFixed(1) }));
        summaryBadge.textContent = summaryParts.join(" · ");

        // Quick preset highlights
        const hasAntiDriftBundle =
            Math.abs(spectralClamp) < 0.005 &&
            Math.abs(featureGuard - 0.55) < 0.005 &&
            Math.abs(refLight - 1.6) < 0.03;
        presetBtns.forEach(({ btn, def }) => {
            btn.textContent = tc(def.labelKey);
            btn.title = tc(def.titleKey);
            let active = false;
            if (def.key === "fixed") active = isNative && isTalk && tailAug === 0 && denoise === 0 && Number(overlapStr) >= 22 && hasAntiDriftBundle;
            else if (def.key === "rope") active = isNative && isDeep && Math.abs(tailAug - 0.05) < 0.005 && hasAntiDriftBundle;
            else active = isNative && isSmart && tailAug === 0 && denoise === 0 && hasAntiDriftBundle;
            btn.className = "minimax-cfg-preset-btn" + (active ? " active" : "");
        });

        // Anchor cards
        anchorLabel.textContent = tc("secAnchor");
        anchorBtns.forEach(({ btn, leftSpan, rightSpan, def }) => {
            leftSpan.textContent = tc(def.labelKey);
            rightSpan.textContent = tc(def.subKey);
            btn.title = tc(def.titleKey);
            const active =
                (def.key === "talk" && isTalk) ||
                (def.key === "smart" && isSmart) ||
                (def.key === "deep" && isDeep) ||
                (def.key === "rope" && isRope) ||
                (def.key === "off" && !isSmart && !isTalk && !isKeystone && !isDeep && !isRope);
            btn.className = "minimax-cfg-anchor-btn" + (active ? " active" : "");
        });

        // Overlap frames
        overlapLabel.textContent = tc("secOverlap");
        const overlapSecNum = (parseInt(overlapStr, 10) || 39) / 24.0;
        overlapBadge.textContent = `${overlapStr}f (${overlapSecNum.toFixed(1)}s)`;
        [...primaryOverlapChips, ...extraOverlapChips].forEach(({ btn, mainSpan, subSpan, frameStr }) => {
            mainSpan.textContent = frameStr === "39" ? `${frameStr} ★` : `${frameStr}`;
            const sec = (parseInt(frameStr, 10) / 24.0).toFixed(1);
            subSpan.textContent = frameStr === "39" ? tc("overlapRec") : `${sec}s`;
            btn.className = "minimax-cfg-chip" + (overlapStr === frameStr ? " active" : "");
        });
        moreOverlapBtn.textContent = moreOverlapsOpen ? tc("overlapLess") : tc("overlapMore");
        extraOverlapWrap.style.display = moreOverlapsOpen ? "flex" : "none";

        // Tail noise aug
        augLabel.textContent = tc("secTailAug");
        augSec.title = tc("secTailAugTitle");
        augBadge.textContent = tailAug.toFixed(2);
        augSlider.value = String(tailAug);
        augChipBtns.forEach(({ btn, val }) => {
            btn.className = "minimax-cfg-mini-pill" + (Math.abs(tailAug - val) < 0.005 ? " active" : "");
        });

        // In-Loop Spectral Clamp (x0)
        clampCtrl.label.textContent = tc("secSpectralClamp");
        clampCtrl.sec.title = tc("secSpectralClampTitle");
        clampCtrl.badge.textContent = spectralClamp.toFixed(2);
        clampCtrl.slider.value = String(spectralClamp);
        clampCtrl.chipBtns.forEach(({ btn, val }) => {
            btn.className = "minimax-cfg-mini-pill" + (Math.abs(spectralClamp - val) < 0.005 ? " active" : "");
        });

        // DiT Feature Guard
        guardCtrl.label.textContent = tc("secFeatureGuard");
        guardCtrl.sec.title = tc("secFeatureGuardTitle");
        guardCtrl.badge.textContent = featureGuard.toFixed(2);
        guardCtrl.slider.value = String(featureGuard);
        guardCtrl.chipBtns.forEach(({ btn, val }) => {
            btn.className = "minimax-cfg-mini-pill" + (Math.abs(featureGuard - val) < 0.005 ? " active" : "");
        });

        // Ref Lighting Tilt (ref_img)
        refLightCtrl.label.textContent = tc("secRefLight");
        refLightCtrl.sec.title = tc("secRefLightTitle");
        refLightCtrl.badge.textContent = refLight <= 1.01 ? "1.0" : `x${refLight.toFixed(1)}`;
        refLightCtrl.slider.value = String(refLight);
        refLightCtrl.chipBtns.forEach(({ btn, val }) => {
            btn.className = "minimax-cfg-mini-pill" + (Math.abs(refLight - val) < 0.03 ? " active" : "");
        });

        // Advanced summary & drawer
        advTitleSpan.textContent = `${tc("advTitle")} ${advancedOpen ? "▴" : "▾"}`;
        const engShort = isNative ? tc("advSummaryEngineNative") : tc("advSummaryEngineSafe");
        const audShort = audioMode.includes("Auto")
            ? tc("advSummaryAudioAuto")
            : (audioMode.includes("Masked") ? tc("advSummaryAudioMasked") : tc("advSummaryAudioGuide"));
        const extraParts = [engShort, audShort];
        if (feather > 0) extraParts.push(tc("advSummaryFeather", { n: feather }));
        if (denoise > 0.005) extraParts.push(tc("advSummaryDenoise", { v: denoise.toFixed(2) }));
        advMetaSpan.textContent = extraParts.join(" · ");

        [segEngine, segAudioMode, segAudioCarry, loopMode, crop, polarity].filter(Boolean).forEach(seg => {
            seg.labelEl.textContent = tc(seg.labelKey);
            seg.btns.forEach(({ btn, opt }) => {
                btn.textContent = tc(opt.labelKey);
                const cur = getWidget(opt.widget)?.value ??
                    (opt.widget === "mask_crop" ? "Auto"
                        : opt.widget === "mask_invert" ? false
                        : opt.widget === "loop_mode" ? "Seamless Loop"
                        : undefined);
                btn.className = "minimax-cfg-seg-btn" + (cur === opt.value ? " active" : "");
            });
        });

        advFeather.lbl.textContent = tc("advFeather");
        advFeather.badge.textContent = advFeather.formatFn(feather);
        advFeather.slider.value = String(Math.round(feather));

        advDenoise.lbl.textContent = tc("advDenoise");
        advDenoise.badge.textContent = advDenoise.formatFn(denoise);
        advDenoise.slider.value = String(denoise);
        for (const { name, fallback, lbl, slider, badge } of maskSliders) {
            lbl.textContent = tc(name);
            slider.value = String(getWidget(name)?.value ?? fallback);
            badge.textContent = slider.value;
        }
    }

    function estimatedDomHeight() {
        const extraRows = moreOverlapsOpen ? Math.ceil(EXTRA_OVERLAPS.length / 6) * 32 : 0;
        const advHeight = advancedOpen ? 576 : 0;
        return 559 + extraRows + advHeight;
    }

    function measureDomHeight() {
        const sh = Number(container.scrollHeight || 0);
        const oh = Number(container.offsetHeight || 0);
        const rectH = Number(container.getBoundingClientRect?.().height || 0);
        const measured = Math.max(sh, oh, rectH);
        return measured > 80 ? Math.ceil(measured) : estimatedDomHeight();
    }

    let domWidget = null;

    function updateNodeSize() {
        const domH = measureDomHeight();
        const targetH = domH + 10;
        if (domWidget) {
            domWidget.computeSize = () => [416, targetH];
            domWidget.computeLayoutSize = () => ({ minHeight: targetH, maxHeight: targetH, minWidth: 416 });
        }
        const computed = typeof node.computeSize === "function" ? node.computeSize() : [416, targetH + 46];
        const curW = Array.isArray(node.size) && node.size[0] ? node.size[0] : 416;
        const nextW = Math.max(curW, computed?.[0] || 416, 416);
        const nextH = Math.max(computed?.[1] || 0, targetH + 46);
        node.setSize?.([nextW, nextH]);
        node.setDirtyCanvas?.(true, true);
    }

    function scheduleResize() {
        updateNodeSize();
        if (typeof requestAnimationFrame === "function") {
            requestAnimationFrame(() => updateNodeSize());
        }
    }

    domWidget = node.addDOMWidget?.("config_studio_ui", "custom", container, {
        serialize: false,
        getValue() { return ""; },
        setValue() {},
    });
    if (domWidget) {
        domWidget.serialize = false;
        if (domWidget.options) domWidget.options.serialize = false;
    }

    if (typeof ResizeObserver === "function") {
        let lastObservedH = 0;
        const ro = new ResizeObserver(() => {
            const h = measureDomHeight();
            if (Math.abs(h - lastObservedH) >= 2) {
                lastObservedH = h;
                updateNodeSize();
            }
        });
        ro.observe(container);
        const origOnRemoved = node.onRemoved;
        node.onRemoved = function () {
            try { ro.disconnect(); } catch (_) {}
            return origOnRemoved ? origOnRemoved.apply(this, arguments) : undefined;
        };
    }

    node._syncConfigStudio = () => {
        managedNames.forEach(name => hideNativeConfigWidget(getWidget(name)));
        if (EXTRA_OVERLAPS.includes(String(getWidget("continuation_frames")?.value || ""))) {
            moreOverlapsOpen = true;
        }
        syncUIFromWidgets();
        scheduleResize();
    };

    syncUIFromWidgets();
    scheduleResize();
}

function snapPass2DimTo32(val) {
    const n = Math.round(Number(val) || 0);
    if (n <= 0) return 0;
    return Math.max(32, Math.min(8192, Math.round(n / 32) * 32));
}

function setupSecondPassPrepareWidget(node) {
    if (!node || node._minimaxSecondPassUI) return;
    node._minimaxSecondPassUI = true;

    const getWidget = (name) => node.widgets?.find(w => w.name === name);
    const managedNames = ["upscale_factor", "width", "height", "audio_mode"];
    managedNames.forEach(name => hideNativeConfigWidget(getWidget(name)));

    const setWidgetVal = (name, val) => {
        const w = getWidget(name);
        if (!w) return;
        w.value = val;
        w.callback?.(val);
    };

    const hasInputLink = (slotName) => {
        const inp = node.inputs?.find?.(i => i?.name === slotName);
        return inp ? inp.link !== null && inp.link !== undefined : false;
    };

    const curWInit = snapPass2DimTo32(getWidget("width")?.value ?? 0);
    const curHInit = snapPass2DimTo32(getWidget("height")?.value ?? 0);
    let resTab = (curWInit > 0 || curHInit > 0) ? "fixed" : "scale";

    const container = document.createElement("div");
    container.className = "minimax-config-studio minimax-pass2-studio";

    // 1. Header: summary pill + live link status chip
    const head = document.createElement("div");
    head.className = "minimax-cfg-head";
    const summaryBadge = document.createElement("div");
    summaryBadge.className = "minimax-cfg-summary";
    const linkChip = document.createElement("div");
    linkChip.className = "minimax-p2-link-chip";
    head.appendChild(summaryBadge);
    head.appendChild(linkChip);
    container.appendChild(head);

    // 2. Quick presets (1.5× / 2.0× / 1.0×)
    const presetsBar = document.createElement("div");
    presetsBar.className = "minimax-cfg-presets";
    const presetDefs = [
        { key: "1.5", factor: 1.5, labelKey: "p2Preset15", titleKey: "p2Preset15Title" },
        { key: "2.0", factor: 2.0, labelKey: "p2Preset20", titleKey: "p2Preset20Title" },
        { key: "1.0", factor: 1.0, labelKey: "p2Preset10", titleKey: "p2Preset10Title" },
    ];
    const presetBtns = presetDefs.map(def => {
        const btn = document.createElement("button");
        btn.className = "minimax-cfg-preset-btn";
        if (btn.dataset) btn.dataset.p2Preset = def.key;
        stopCanvasPointer(btn);
        btn.onclick = (e) => {
            e?.stopPropagation?.();
            setWidgetVal("upscale_factor", def.factor);
            setWidgetVal("width", 0);
            setWidgetVal("height", 0);
            setWidgetVal("audio_mode", RAW_PASS2_AUDIO_MODES.auto);
            resTab = "scale";
            syncUIFromWidgets();
            scheduleResize();
        };
        presetsBar.appendChild(btn);
        return { btn, def };
    });
    container.appendChild(presetsBar);

    // 3. Scale & Target Resolution section
    const resSec = document.createElement("div");
    resSec.className = "minimax-cfg-section";
    const resHead = document.createElement("div");
    resHead.className = "minimax-cfg-sec-head";
    const resLabel = document.createElement("span");
    resLabel.className = "minimax-cfg-sec-label";

    const resTabs = document.createElement("div");
    resTabs.className = "minimax-p2-res-tabs";
    const tabBtns = ["scale", "fixed"].map(tabKey => {
        const btn = document.createElement("button");
        btn.className = "minimax-p2-res-tab";
        if (btn.dataset) btn.dataset.p2Tab = tabKey;
        stopCanvasPointer(btn);
        btn.onclick = (e) => {
            e?.stopPropagation?.();
            resTab = tabKey;
            syncUIFromWidgets();
            scheduleResize();
        };
        resTabs.appendChild(btn);
        return { btn, tabKey };
    });
    resHead.appendChild(resLabel);
    resHead.appendChild(resTabs);
    resSec.appendChild(resHead);

    // Scale pane
    const scalePane = document.createElement("div");
    scalePane.className = "minimax-cfg-seg-row";
    const scaleRow = document.createElement("div");
    scaleRow.className = "minimax-cfg-slider-row";
    const scaleSlider = document.createElement("input");
    scaleSlider.type = "range";
    scaleSlider.min = "1.0";
    scaleSlider.max = "3.0";
    scaleSlider.step = "0.05";
    scaleSlider.className = "minimax-cfg-slider";
    stopCanvasPointer(scaleSlider);
    scaleSlider.oninput = () => {
        const v = Math.round(Number(scaleSlider.value) * 20) / 20;
        setWidgetVal("upscale_factor", v);
        setWidgetVal("width", 0);
        setWidgetVal("height", 0);
        syncUIFromWidgets();
    };
    const scalePills = document.createElement("div");
    scalePills.className = "minimax-cfg-mini-pills";
    const scaleChipItems = PASS2_SCALE_CHIPS.map(v => {
        const btn = document.createElement("button");
        btn.className = "minimax-cfg-mini-pill";
        if (btn.dataset) btn.dataset.p2Scale = String(v);
        btn.textContent = `${v}×`;
        stopCanvasPointer(btn);
        btn.onclick = (e) => {
            e?.stopPropagation?.();
            setWidgetVal("upscale_factor", v);
            setWidgetVal("width", 0);
            setWidgetVal("height", 0);
            syncUIFromWidgets();
        };
        scalePills.appendChild(btn);
        return { btn, val: v };
    });
    scaleRow.appendChild(scaleSlider);
    scaleRow.appendChild(scalePills);
    const scaleHint = document.createElement("div");
    scaleHint.className = "minimax-p2-hint";
    scalePane.appendChild(scaleRow);
    scalePane.appendChild(scaleHint);
    resSec.appendChild(scalePane);

    // Fixed W×H pane
    const fixedPane = document.createElement("div");
    fixedPane.className = "minimax-cfg-seg-row";
    const whRow = document.createElement("div");
    whRow.className = "minimax-p2-wh-row";

    const createWhField = (slotName) => {
        const wrap = document.createElement("div");
        wrap.className = "minimax-p2-wh-field";
        const lbl = document.createElement("span");
        lbl.className = "minimax-p2-wh-label";
        const input = document.createElement("input");
        input.type = "number";
        input.min = "0";
        input.max = "8192";
        input.step = "32";
        input.className = "minimax-p2-wh-input";
        if (input.dataset) input.dataset.p2Wh = slotName;
        stopCanvasPointer(input);
        input.addEventListener?.("wheel", (e) => e?.stopPropagation?.());
        const commit = () => {
            const snapped = snapPass2DimTo32(input.value);
            setWidgetVal(slotName, snapped);
            syncUIFromWidgets();
        };
        input.onchange = commit;
        input.onblur = commit;
        wrap.appendChild(lbl);
        wrap.appendChild(input);
        return { wrap, lbl, input };
    };

    const wField = createWhField("width");
    const hField = createWhField("height");
    const swapBtn = document.createElement("button");
    swapBtn.className = "minimax-p2-swap-btn";
    swapBtn.textContent = "⇄";
    if (swapBtn.dataset) swapBtn.dataset.p2Swap = "1";
    stopCanvasPointer(swapBtn);
    swapBtn.onclick = (e) => {
        e?.stopPropagation?.();
        const curW = snapPass2DimTo32(getWidget("width")?.value ?? 0);
        const curH = snapPass2DimTo32(getWidget("height")?.value ?? 0);
        setWidgetVal("width", curH);
        setWidgetVal("height", curW);
        syncUIFromWidgets();
    };
    whRow.appendChild(wField.wrap);
    whRow.appendChild(swapBtn);
    whRow.appendChild(hField.wrap);

    const whPresets = document.createElement("div");
    whPresets.className = "minimax-p2-wh-presets";
    const whPresetItems = PASS2_WH_PRESETS.map(p => {
        const btn = document.createElement("button");
        btn.className = "minimax-cfg-mini-pill";
        if (btn.dataset) btn.dataset.p2WhPreset = p.key;
        if (p.label) btn.textContent = p.label;
        stopCanvasPointer(btn);
        btn.onclick = (e) => {
            e?.stopPropagation?.();
            setWidgetVal("width", p.w);
            setWidgetVal("height", p.h);
            if (p.w === 0 && p.h === 0) resTab = "scale";
            syncUIFromWidgets();
            scheduleResize();
        };
        whPresets.appendChild(btn);
        return { btn, preset: p };
    });

    const fixedHint = document.createElement("div");
    fixedHint.className = "minimax-p2-hint";
    fixedPane.appendChild(whRow);
    fixedPane.appendChild(whPresets);
    fixedPane.appendChild(fixedHint);
    resSec.appendChild(fixedPane);
    container.appendChild(resSec);

    // 4. Audio Policy section
    const audioSec = document.createElement("div");
    audioSec.className = "minimax-cfg-section";
    const audioHead = document.createElement("div");
    audioHead.className = "minimax-cfg-sec-head";
    const audioLabel = document.createElement("span");
    audioLabel.className = "minimax-cfg-sec-label";
    audioHead.appendChild(audioLabel);
    audioSec.appendChild(audioHead);

    const audioList = document.createElement("div");
    audioList.className = "minimax-cfg-anchor-list";
    const audioDefs = [
        { key: "auto", value: RAW_PASS2_AUDIO_MODES.auto, labelKey: "p2AudioAuto", subKey: "p2AudioAutoSub", titleKey: "p2AudioAutoTitle" },
        { key: "lock", value: RAW_PASS2_AUDIO_MODES.lock, labelKey: "p2AudioLock", subKey: "p2AudioLockSub", titleKey: "p2AudioLockTitle" },
        { key: "joint", value: RAW_PASS2_AUDIO_MODES.joint, labelKey: "p2AudioJoint", subKey: "p2AudioJointSub", titleKey: "p2AudioJointTitle" },
    ];
    const audioBtns = audioDefs.map(def => {
        const btn = document.createElement("button");
        btn.className = "minimax-cfg-anchor-btn";
        if (btn.dataset) btn.dataset.p2Audio = def.key;
        const leftSpan = document.createElement("span");
        const rightSpan = document.createElement("span");
        rightSpan.className = "minimax-cfg-anchor-sub";
        btn.appendChild(leftSpan);
        btn.appendChild(rightSpan);
        stopCanvasPointer(btn);
        btn.onclick = (e) => {
            e?.stopPropagation?.();
            setWidgetVal("audio_mode", def.value);
            syncUIFromWidgets();
        };
        audioList.appendChild(btn);
        return { btn, leftSpan, rightSpan, def };
    });
    audioSec.appendChild(audioList);
    container.appendChild(audioSec);

    function syncUIFromWidgets() {
        const factorRaw = Number(getWidget("upscale_factor")?.value ?? 1.5);
        const factor = Number.isFinite(factorRaw) ? Math.max(1.0, Math.min(4.0, factorRaw)) : 1.5;
        const w = snapPass2DimTo32(getWidget("width")?.value ?? 0);
        const h = snapPass2DimTo32(getWidget("height")?.value ?? 0);
        const audioRaw = String(getWidget("audio_mode")?.value || RAW_PASS2_AUDIO_MODES.auto);
        const audioKey = audioRaw === RAW_PASS2_AUDIO_MODES.lock
            ? "lock"
            : (audioRaw === RAW_PASS2_AUDIO_MODES.joint ? "joint" : "auto");

        const isFixedActive = w > 0 || h > 0;
        const resSummary = isFixedActive
            ? tc("p2SumFixed", { w, h })
            : (Math.abs(factor - 1.0) < 1e-3 ? tc("p2SumSame") : tc("p2SumScale", { f: factor.toFixed(2) }));
        const audioSummary = audioKey === "lock"
            ? tc("p2SumAudioLock")
            : (audioKey === "joint" ? tc("p2SumAudioJoint") : tc("p2SumAudioAuto"));
        summaryBadge.textContent = `${resSummary} · ${audioSummary}`;

        const upLinked = hasInputLink("upscale_model");
        const swapLinked = hasInputLink("pass2_model");
        linkChip.textContent = `${upLinked ? tc("p2LinkUp") : tc("p2LinkBilinear")} · ${swapLinked ? tc("p2LinkSwap") : tc("p2LinkSingle")}`;
        linkChip.classList?.toggle?.("is-linked", upLinked || swapLinked);

        for (const { btn, def } of presetBtns) {
            btn.textContent = tc(def.labelKey);
            btn.title = tc(def.titleKey);
            const active = !isFixedActive && audioKey === "auto" && Math.abs(factor - def.factor) < 0.01;
            btn.classList?.toggle?.("active", active);
        }

        resLabel.textContent = tc("p2SecRes");
        for (const { btn, tabKey } of tabBtns) {
            btn.textContent = tabKey === "scale" ? tc("p2TabScale") : tc("p2TabFixed");
            btn.classList?.toggle?.("active", resTab === tabKey);
        }
        scalePane.style.display = resTab === "scale" ? "flex" : "none";
        fixedPane.style.display = resTab === "fixed" ? "flex" : "none";

        scaleSlider.value = String(Math.min(3.0, Math.max(1.0, factor)));
        for (const { btn, val } of scaleChipItems) {
            btn.classList?.toggle?.("active", !isFixedActive && Math.abs(factor - val) < 0.01);
        }
        scaleHint.textContent = tc("p2HintScale");

        wField.lbl.textContent = tc("p2LabelW");
        hField.lbl.textContent = tc("p2LabelH");
        wField.input.value = String(w);
        hField.input.value = String(h);
        swapBtn.title = tc("p2SwapTitle");
        for (const { btn, preset } of whPresetItems) {
            if (preset.labelKey) btn.textContent = tc(preset.labelKey);
            const active = w === preset.w && h === preset.h && (preset.w > 0 || resTab === "fixed");
            btn.classList?.toggle?.("active", active);
        }
        fixedHint.textContent = tc("p2HintFixed");

        audioLabel.textContent = tc("p2SecAudio");
        for (const { btn, leftSpan, rightSpan, def } of audioBtns) {
            leftSpan.textContent = tc(def.labelKey);
            rightSpan.textContent = tc(def.subKey);
            btn.title = tc(def.titleKey);
            btn.classList?.toggle?.("active", audioKey === def.key);
        }
    }

    function estimatedDomHeight() {
        return resTab === "fixed" ? 316 : 304;
    }

    function measureDomHeight() {
        const sh = Number(container.scrollHeight || 0);
        const oh = Number(container.offsetHeight || 0);
        const rectH = Number(container.getBoundingClientRect?.().height || 0);
        const measured = Math.max(sh, oh, rectH);
        return measured > 80 ? Math.ceil(measured) : estimatedDomHeight();
    }

    let domWidget = null;

    function updateNodeSize() {
        const MIN_W = 396;
        const domH = measureDomHeight();
        const targetH = domH + 10;
        if (domWidget) {
            domWidget.computeSize = () => [MIN_W, targetH];
            domWidget.computeLayoutSize = () => ({ minHeight: targetH, maxHeight: targetH, minWidth: MIN_W });
        }
        const computed = typeof node.computeSize === "function" ? node.computeSize() : [MIN_W, targetH + 148];
        const curW = Array.isArray(node.size) && node.size[0] ? node.size[0] : MIN_W;
        const nextW = Math.max(curW, computed?.[0] || MIN_W, MIN_W);
        const nextH = Math.max(computed?.[1] || 0, targetH + 148);
        node.setSize?.([nextW, nextH]);
        node.setDirtyCanvas?.(true, true);
    }

    function scheduleResize() {
        updateNodeSize();
        if (typeof requestAnimationFrame === "function") {
            requestAnimationFrame(() => updateNodeSize());
        }
    }

    domWidget = node.addDOMWidget?.("second_pass_studio_ui", "custom", container, {
        serialize: false,
        getValue() { return ""; },
        setValue() {},
    });
    if (domWidget) {
        domWidget.serialize = false;
        if (domWidget.options) domWidget.options.serialize = false;
    }

    if (typeof ResizeObserver === "function") {
        let lastObservedH = 0;
        const ro = new ResizeObserver(() => {
            const h = measureDomHeight();
            if (Math.abs(h - lastObservedH) >= 2) {
                lastObservedH = h;
                updateNodeSize();
            }
        });
        ro.observe(container);
        const origOnRemoved = node.onRemoved;
        node.onRemoved = function () {
            try { ro.disconnect(); } catch (_) {}
            return origOnRemoved ? origOnRemoved.apply(this, arguments) : undefined;
        };
    }

    node._syncSecondPassStudio = () => {
        managedNames.forEach(name => hideNativeConfigWidget(getWidget(name)));
        const curW = snapPass2DimTo32(getWidget("width")?.value ?? 0);
        const curH = snapPass2DimTo32(getWidget("height")?.value ?? 0);
        if (curW > 0 || curH > 0) resTab = "fixed";
        syncUIFromWidgets();
        scheduleResize();
    };

    syncUIFromWidgets();
    scheduleResize();
}

if (app?.registerExtension) {
    app.registerExtension({
        name: "MiniMaxH3.ConfigStudio",
        beforeRegisterNodeDef(nodeType, nodeData) {
            if (nodeData?.name === "MiniMaxPrefixCacheConfig") {
                const onNodeCreated = nodeType.prototype.onNodeCreated;
                nodeType.prototype.onNodeCreated = function () {
                    const res = onNodeCreated ? onNodeCreated.apply(this, arguments) : undefined;
                    setupCacheConfigWidget(this);
                    return res;
                };
                const onConfigure = nodeType.prototype.onConfigure;
                nodeType.prototype.onConfigure = function () {
                    const res = onConfigure ? onConfigure.apply(this, arguments) : undefined;
                    setupCacheConfigWidget(this);
                    this._syncConfigStudio?.();
                    return res;
                };
            } else if (nodeData?.name === "MiniMaxSecondPassPrepare") {
                const onNodeCreated = nodeType.prototype.onNodeCreated;
                nodeType.prototype.onNodeCreated = function () {
                    const res = onNodeCreated ? onNodeCreated.apply(this, arguments) : undefined;
                    setupSecondPassPrepareWidget(this);
                    return res;
                };
                const onConfigure = nodeType.prototype.onConfigure;
                nodeType.prototype.onConfigure = function () {
                    const res = onConfigure ? onConfigure.apply(this, arguments) : undefined;
                    setupSecondPassPrepareWidget(this);
                    this._syncSecondPassStudio?.();
                    return res;
                };
                const onConnectionsChange = nodeType.prototype.onConnectionsChange;
                nodeType.prototype.onConnectionsChange = function () {
                    const res = onConnectionsChange ? onConnectionsChange.apply(this, arguments) : undefined;
                    this._syncSecondPassStudio?.();
                    return res;
                };
            }
        },
        loadedGraphNode(node) {
            const cls = node?.comfyClass || node?.type;
            if (cls === "MiniMaxPrefixCacheConfig") {
                setupCacheConfigWidget(node);
                node._syncConfigStudio?.();
            } else if (cls === "MiniMaxSecondPassPrepare") {
                setupSecondPassPrepareWidget(node);
                node._syncSecondPassStudio?.();
            }
        },
    });
}
