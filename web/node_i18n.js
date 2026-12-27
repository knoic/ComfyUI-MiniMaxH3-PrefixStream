import { app } from "../../../scripts/app.js";

export function getComfyLocale() {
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

const CLIP_BIN_COMBO_LABELS = {
    mode: {
        "Auto (首段全新 / 后续自动接力)": {
            zh: "自动模式 (首段全新 / 后续接力)",
            en: "Auto (Fresh / Auto Chain)",
        },
        "Force Initial (强制新建首段，无上下文)": {
            zh: "强制新建首段 (无上下文)",
            en: "Force Initial (No Context)",
        },
        "Strict Chaining (必须接力指定或最新镜头)": {
            zh: "严格接力 (必须接续所选或最新)",
            en: "Strict Chaining (Require Source)",
        },
    },
    filter_rating: {
        "All (1-5 ⭐)": {
            zh: "全部 (1-5 ⭐)",
            en: "All (1-5 ⭐)",
        },
        "⭐⭐⭐+ (3+ ⭐)": {
            zh: "⭐⭐⭐+ (3 星及以上)",
            en: "⭐⭐⭐+ (3+ ⭐)",
        },
        "⭐⭐⭐⭐+ (4+ ⭐)": {
            zh: "⭐⭐⭐⭐+ (4 星及以上)",
            en: "⭐⭐⭐⭐+ (4+ ⭐)",
        },
        "⭐⭐⭐⭐⭐ (5 ⭐)": {
            zh: "⭐⭐⭐⭐⭐ (仅 5 星)",
            en: "⭐⭐⭐⭐⭐ (5 ⭐)",
        },
    },
    view_mode: {
        "Deck (卡片流)": {
            zh: "卡片流",
            en: "Deck",
        },
        "Tree (关系树)": {
            zh: "关系树",
            en: "Tree",
        },
    },
};

export const NODE_COMBO_OPTION_LABELS = {
    MiniMaxPrefixCacheConfig: {
        cache_mode: {
            "Native Masked AV (Recommended)": {
                zh: "原生 AV 遮罩 (推荐)",
                en: "Native Masked AV (Recommended)",
            },
            "Safe Native (Fallback)": {
                zh: "安全原生模式 (兼容备选)",
                en: "Safe Native (Fallback)",
            },
        },
        continuation_frames: {
            "39": {
                zh: "39 (推荐)",
                en: "39 (Recommended)",
            },
        },
        audio_tail_carryover: {
            "Match Video Handover": {
                zh: "对齐视频交接点",
                en: "Match Video Handover",
            },
            "Full Previous Tail": {
                zh: "保留全部上段尾音",
                en: "Full Previous Tail",
            },
        },
        audio_continuation_mode: {
            "Auto (Recommended)": {
                zh: "自动选择 (推荐)",
                en: "Auto (Recommended)",
            },
            "Masked Prefix": {
                zh: "音频掩码前缀",
                en: "Masked Prefix",
            },
            "Native Audio Guide": {
                zh: "原生音频引导",
                en: "Native Audio Guide",
            },
        },
        anchor_sink_mode: {
            "One-Take (智能刷新)": {
                zh: "一镜到底 · 智能刷新",
                en: "One-Take · Smart Refresh",
            },
            "Talking Head (口播模式)": {
                zh: "口播模式",
                en: "Talking Head",
            },
            "Off (Default)": {
                zh: "关闭 (默认)",
                en: "Off (Default)",
            },
            "Origin 1f (Global RoPE)": {
                zh: "首帧锚点 1f (全局 RoPE)",
                en: "Origin 1f (Global RoPE)",
            },
            "Fixed Shot Keystone (固定机位防劣化)": {
                zh: "固定机位首帧锁定 (防劣化)",
                en: "Fixed Shot Keystone",
            },
            "Fixed Shot Keystone": {
                zh: "固定机位首帧锁定 (防劣化)",
                en: "Fixed Shot Keystone",
            },
        },
    },
    MiniMaxClipBinPicker: CLIP_BIN_COMBO_LABELS,
    PrefixStreamClipBinPicker: CLIP_BIN_COMBO_LABELS,
    MiniMaxClipBinTreePicker: CLIP_BIN_COMBO_LABELS,
    MiniMaxH3LatentUpscaleLoader: {
        precision: {
            auto: { zh: "自动 (auto)", en: "auto" },
            fp16: { zh: "FP16", en: "fp16" },
            bf16: { zh: "BF16", en: "bf16" },
            fp32: { zh: "FP32", en: "fp32" },
        },
        temporal_chunking: {
            chunked: { zh: "分块 (chunked)", en: "chunked" },
            "single pass": { zh: "整段单次 (single pass)", en: "single pass" },
        },
    },
    MiniMaxSecondPassPrepare: {
        audio_mode: {
            "Auto (Recommended)": {
                zh: "自动选择 (推荐)",
                en: "Auto (Recommended)",
            },
            "Lock Pass 1 Audio (Video Refine Only)": {
                zh: "锁定一采音频 (仅精修画面)",
                en: "Lock Pass 1 Audio (Video Refine Only)",
            },
            "Continue Audio Denoise (Split / Joint Refine)": {
                zh: "继续音频去噪 (分段/联合精修)",
                en: "Continue Audio Denoise (Split / Joint Refine)",
            },
        },
    },
    MiniMaxVideoChunkSlicer: {
        slice_mode: {
            "Auto Chunk Grid (网格切分)": {
                zh: "智能网格切分",
                en: "Auto Chunk Grid",
            },
            "Custom Range (自由区间)": {
                zh: "自由选区范围",
                en: "Custom Range",
            },
            "Next Unedited (自动下一未编辑段)": {
                zh: "自动下一未编辑段",
                en: "Next Unedited",
            },
        },
        auto_advance: {
            "None (手动控制)": {
                zh: "手动控制",
                en: "None (Manual)",
            },
            "Next Chunk (顺序下一段)": {
                zh: "顺序下一段",
                en: "Next Chunk",
            },
            "Next Unedited (跳至下一未编辑)": {
                zh: "跳至下一未编辑",
                en: "Next Unedited",
            },
        },
        first_chunk_ref_mode: {
            "Current Chunk First Frame (当前片段首帧)": {
                zh: "当前片段首帧",
                en: "Current Chunk First Frame",
            },
            "Black / Zero Frame (全黑空帧)": {
                zh: "全黑空帧",
                en: "Black / Zero Frame",
            },
        },
    },
    MiniMaxVideoPatchReassembler: {
        output_mode: {
            "Full Assembled Video (完整拼装长视频)": {
                zh: "完整拼装长视频",
                en: "Full Assembled Video",
            },
            "Current Patch Only (仅当前片段)": {
                zh: "仅输出当前片段",
                en: "Current Patch Only",
            },
        },
    },
};

export function translateComboOption(nodeClassName, widgetName, rawValue, locale = null) {
    if (rawValue === null || rawValue === undefined) return "";
    const key = String(rawValue);
    const nodeMap = NODE_COMBO_OPTION_LABELS[nodeClassName];
    const widgetMap = nodeMap?.[widgetName];
    const entry = widgetMap?.[key];
    if (!entry) return key;
    const lang = locale || getComfyLocale();
    return entry[lang] || entry.en || key;
}

export function attachComboLocalization(node, explicitClassName = null) {
    if (!node || !Array.isArray(node.widgets)) return;
    const nodeClassName = explicitClassName || node.comfyClass || node.type;
    const nodeMap = NODE_COMBO_OPTION_LABELS[nodeClassName];
    if (!nodeMap) return;

    for (const widget of node.widgets) {
        if (!widget || !nodeMap[widget.name]) continue;
        const widgetType = widget.origType || widget.type;
        if (widgetType !== "combo") continue;
        widget.options = widget.options || {};
        if (!widget.options._minimaxOrigGetOptionLabel) {
            widget.options._minimaxOrigGetOptionLabel = widget.options.getOptionLabel || null;
        }
        const widgetName = widget.name;
        widget.options.getOptionLabel = (val) => {
            if (val === null || val === undefined) return "";
            const translated = translateComboOption(nodeClassName, widgetName, val);
            if (translated !== String(val)) return translated;
            return widget.options._minimaxOrigGetOptionLabel
                ? widget.options._minimaxOrigGetOptionLabel(val)
                : translated;
        };
    }
}

if (app?.registerExtension) {
    app.registerExtension({
        name: "MiniMaxH3.NodeComboI18n",
        beforeRegisterNodeDef(nodeType, nodeData) {
            if (!NODE_COMBO_OPTION_LABELS[nodeData?.name]) return;
            const nodeClassName = nodeData.name;
            const onNodeCreated = nodeType.prototype.onNodeCreated;
            nodeType.prototype.onNodeCreated = function () {
                const res = onNodeCreated ? onNodeCreated.apply(this, arguments) : undefined;
                attachComboLocalization(this, nodeClassName);
                return res;
            };
            const onConfigure = nodeType.prototype.onConfigure;
            nodeType.prototype.onConfigure = function () {
                const res = onConfigure ? onConfigure.apply(this, arguments) : undefined;
                attachComboLocalization(this, nodeClassName);
                return res;
            };
        },
        loadedGraphNode(node) {
            attachComboLocalization(node);
        },
    });
}
