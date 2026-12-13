import { app } from "../../../scripts/app.js";
import { api } from "../../../scripts/api.js";

/**
 * MiniMax H3 Clip Bin - Visual Non-Linear Timeline & Interactive Card Deck Extension.
 *
 * Implements:
 * - Horizontal carousel of clip cards directly inside MiniMaxClipBinPicker node.
 * - Thumbnail previews (First Frame & Tail Handover Frame).
 * - Interactive 5-star ratings with real-time API persistence.
 * - Click-to-select active continuation source (highlights card, syncs clip_selection widget).
 * - Special Auto / Initial mode card.
 * - Auto-refresh on generation completion.
 */

function escapeHTML(value) {
    return String(value ?? "").replace(/[&<>"']/g, char => ({
        "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"
    })[char]);
}

const I18N = {
    zh: {
        projectBarTitle: "📁 项目库",
        switchProjectTitle: "切换到项目库: {name}",
        newProjectPlaceholder: "新项目名...",
        createAndSwitch: "创建并切换",
        newProjectBtn: "+ 新建",
        newProjectTitle: "新建项目库",
        projTriggerTitle: "点击切换或新建项目库",
        projCount: "{count} 镜头",
        projLibrary: "项目库",
        sectionMode: "续写模式",
        modeAutoLabel: "自动续写",
        modeInitialLabel: "全新首段",
        modeStrictLabel: "严格接力",
        modeAutoTitle: "空库时新建首段，有素材时自动接力最新镜头",
        modeInitialTitle: "无历史上下文，全新生成一段首镜",
        modeStrictTitle: "必须从当前选中镜头接力，无素材时报错",
        sectionViewFilter: "视图与筛选",
        viewTree: "关系树",
        viewTreeTitle: "分支血缘故事板视图",
        viewDeck: "卡片流",
        viewDeckTitle: "横向卡片流视图",
        searchPlaceholder: "搜索标签 / 提示词...",
        ratingAll: "全部",
        ratingOnlyTitle: "仅显示 {value}",
        focusMainline: "仅看当前主线",
        focusMainlineTitle: "仅展示当前选中镜头的血缘主线，隐藏无关分支",
        advPathPlaceholder: "外部 Clip 目录路径...",
        btnRefresh: "刷新",
        btnRefreshTitle: "刷新素材库",
        btnRescan: "索引",
        btnRescanBusy: "扫描…",
        btnRescanTitle: "重新扫描磁盘并重建当前项目索引",
        btnPath: "路径",
        btnPathTitle: "展开或收起外部物理路径覆盖",
        hudFocus: "🎯 聚焦",
        hudFocusTitle: "居中聚焦到当前选中镜头",
        hudFit: "⛶ 全览",
        hudFitTitle: "缩放适配以完整查看整棵树",
        hudZoomOutTitle: "缩小",
        hudZoomResetTitle: "重置为 100% 缩放",
        hudZoomInTitle: "放大",
        canvasBtnDetail: "详情",
        canvasBtnStart: "起点",
        canvasBtnStartPinned: "⚑ 起点",
        canvasActiveBadge: "当前",
        toastRestoreFullChain: "已恢复全链导出",
        toastSetExportStart: "已设导出起点 · {tag}",
        toastDeleted: "已删除 · {tag}",
        toastRated: "{tag} 已评为 {star}★",
        toastSelected: "已选中 · {tag}",
        shotFallback: "镜头",
        confirmDeleteClip: "确定彻底删除镜头 \"{tag}\" 及其媒体文件吗？\n此操作无法撤销。",
        selectedClipPrefix: "选中镜头",
        clearStartBtn: "↺ 恢复全链",
        clearStartTitle: "清除自定义导出起点，恢复从根镜头到终点的完整主线",
        exportOnlyBtn: "🎬 仅导出",
        exportOnlySingle: "🎬 仅导出 (单段)",
        exportOnlyMulti: "🎬 仅导出 ({count}段)",
        exportOnlyTitleDefault: "仅运行下游「Clip Bin Lineage Decode」导出当前所选主线/区间，绝对不触发采样器",
        exportOnlyTitleActive: "仅运行下游「Clip Bin Lineage Decode」导出当前{mode} ({count}段 · ~{sec}s)，绝对不触发采样器",
        exportOnlyTitleInitial: "当前处于「全新首段」模式，请先切换为已有镜头后再导出",
        exportOnlyTitleEmpty: "当前项目暂无可导出的镜头",
        exportSubmitting: "⏳ 提交中...",
        exportQueued: "✅ 已入队",
        exportNoDecoder: "⚠ 未连导出节点",
        exportNoDecoderTitle: "请先将本节点的 lineage 端口连接到「Clip Bin Lineage Decode」节点",
        exportNoGraphTitle: "当前画布不可用，无法提交导出",
        exportFailed: "❌ 导出失败",
        lineageModeSingle: "单段(含Halo)",
        lineageModeRange: "区间",
        lineageModeFull: "全链",
        lineageStats: "({count}段 · ~{sec}s)",
        initialSelectionLabel: "✨ 全新首段 (无历史上下文)",
        starTitle: "评级: {star} 星 (点击修改)",
        modalCloseTitle: "关闭 (Esc)",
        modalMetaTitle: "镜头属性看板",
        modalProjectLabel: "归属项目:",
        modalSpecsLabel: "规格参数:",
        modalSpecsValue: "{frames} 帧 | {sec} 秒 ({fps} fps)",
        modalCreatedLabel: "生成时间:",
        modalUnknown: "未知",
        modalRatingLabel: "品质评级:",
        modalParentLabel: "父镜头血缘:",
        modalPromptLabel: "正向描述词 (Prompt):",
        modalCopyPromptBtn: "📋 复制提示词",
        modalCopyPromptDone: "✅ 已复制",
        modalCopyPromptFail: "❌ 复制失败",
        modalSelectBtn: "🎯 设为当前接力源",
        modalCloseBtn: "关闭",
        modalDeleteBtn: "🗑️ 删除镜头",
        errBackendOffline: "未连接到后台服务或素材库为空 (HTTP {status})",
        deckActiveBadge: "当前接力源",
        deckAutoTitle: "✨ Auto / 自动最新",
        deckAutoMetrics: "首段开辟 / 持续自动",
        deckAutoLineage: "智能递推 | 零手动配置",
        deckInitialTitle: "✨ 全新首段",
        deckInitialLineage: "无历史上下文（Auto 模式）",
        deckEmpty: "素材库暂无片段，执行生成后将自动收入...",
        deckPlayBadgeTitle: "点击全屏视听播放",
        deckPlayTitle: "视听播放",
        deckDeleteTitle: "删除该镜头及磁盘文件",
        deckFramesUnit: "{frames}帧",
        deckDerivedFrom: "↳ 衍生自: {id}",
        deckParentTitle: "父镜头: {id}",
        treeEmpty: "当前项目暂无镜头，执行一次生成后会自动呈现故事板血缘树",
    },
    en: {
        projectBarTitle: "📁 Project",
        switchProjectTitle: "Switch to project: {name}",
        newProjectPlaceholder: "New project name...",
        createAndSwitch: "Create & switch",
        newProjectBtn: "+ New",
        newProjectTitle: "Create new project",
        projTriggerTitle: "Click to switch or create project",
        projCount: "{count} clips",
        projLibrary: "Projects",
        sectionMode: "Continuation",
        modeAutoLabel: "Auto Continue",
        modeInitialLabel: "Fresh Initial",
        modeStrictLabel: "Strict Chain",
        modeAutoTitle: "Start fresh when empty, or auto-continue from the latest clip",
        modeInitialTitle: "Generate a brand-new initial clip with zero prior context",
        modeStrictTitle: "Require continuation from the selected/latest clip (errors if empty)",
        sectionViewFilter: "View & Filter",
        viewTree: "Tree",
        viewTreeTitle: "Branch lineage storyboard tree view",
        viewDeck: "Deck",
        viewDeckTitle: "Horizontal card deck view",
        searchPlaceholder: "Search tag / prompt...",
        ratingAll: "All",
        ratingOnlyTitle: "Show only {value}",
        focusMainline: "Mainline Only",
        focusMainlineTitle: "Show only the active lineage path and hide unrelated branches",
        advPathPlaceholder: "External clip folder path...",
        btnRefresh: "Refresh",
        btnRefreshTitle: "Refresh clip bin",
        btnRescan: "Rescan",
        btnRescanBusy: "Scan…",
        btnRescanTitle: "Rescan disk and rebuild current project index",
        btnPath: "Path",
        btnPathTitle: "Toggle external physical path override",
        hudFocus: "🎯 Focus",
        hudFocusTitle: "Center on the active clip",
        hudFit: "⛶ Fit",
        hudFitTitle: "Zoom to fit the entire tree",
        hudZoomOutTitle: "Zoom out",
        hudZoomResetTitle: "Reset zoom to 100%",
        hudZoomInTitle: "Zoom in",
        canvasBtnDetail: "Info",
        canvasBtnStart: "Start",
        canvasBtnStartPinned: "⚑ Start",
        canvasActiveBadge: "Active",
        toastRestoreFullChain: "Restored full-chain export",
        toastSetExportStart: "Export start · {tag}",
        toastDeleted: "Deleted · {tag}",
        toastRated: "{tag} rated {star}★",
        toastSelected: "Selected · {tag}",
        shotFallback: "Shot",
        confirmDeleteClip: "Permanently delete clip \"{tag}\" and its media files?\nThis action cannot be undone.",
        selectedClipPrefix: "Selected",
        clearStartBtn: "↺ Full Chain",
        clearStartTitle: "Clear custom export start and restore full lineage from root",
        exportOnlyBtn: "🎬 Export Only",
        exportOnlySingle: "🎬 Export Only (1 clip)",
        exportOnlyMulti: "🎬 Export Only ({count} clips)",
        exportOnlyTitleDefault: "Run downstream Clip Bin Lineage Decode only — never triggers the sampler",
        exportOnlyTitleActive: "Run downstream Clip Bin Lineage Decode for {mode} ({count} clips · ~{sec}s) without triggering the sampler",
        exportOnlyTitleInitial: "Fresh Initial mode active — select an existing clip before exporting",
        exportOnlyTitleEmpty: "No clips available to export in this project",
        exportSubmitting: "⏳ Queueing...",
        exportQueued: "✅ Queued",
        exportNoDecoder: "⚠ No Decoder",
        exportNoDecoderTitle: "Connect this node's lineage output to Clip Bin Lineage Decode first",
        exportNoGraphTitle: "Canvas graph unavailable for export",
        exportFailed: "❌ Failed",
        lineageModeSingle: "Single (Halo)",
        lineageModeRange: "Range",
        lineageModeFull: "Full",
        lineageStats: "({count} clips · ~{sec}s)",
        initialSelectionLabel: "✨ Fresh Initial (No Prior Context)",
        starTitle: "Rating: {star} stars (click to update)",
        modalCloseTitle: "Close (Esc)",
        modalMetaTitle: "Clip Details",
        modalProjectLabel: "Project:",
        modalSpecsLabel: "Specs:",
        modalSpecsValue: "{frames} frames | {sec}s ({fps} fps)",
        modalCreatedLabel: "Created:",
        modalUnknown: "Unknown",
        modalRatingLabel: "Rating:",
        modalParentLabel: "Parent Clip:",
        modalPromptLabel: "Prompt:",
        modalCopyPromptBtn: "📋 Copy Prompt",
        modalCopyPromptDone: "✅ Copied",
        modalCopyPromptFail: "❌ Copy Failed",
        modalSelectBtn: "🎯 Set as Active Source",
        modalCloseBtn: "Close",
        modalDeleteBtn: "🗑️ Delete Clip",
        errBackendOffline: "Backend unavailable or clip bin empty (HTTP {status})",
        deckActiveBadge: "Active Source",
        deckAutoTitle: "✨ Auto / Latest",
        deckAutoMetrics: "Initial / Auto-Continue",
        deckAutoLineage: "Smart Chaining | Zero Setup",
        deckInitialTitle: "✨ Fresh Initial",
        deckInitialLineage: "No prior context (Auto mode)",
        deckEmpty: "No clips yet — run a generation to populate this project...",
        deckPlayBadgeTitle: "Open fullscreen A/V preview",
        deckPlayTitle: "Play A/V preview",
        deckDeleteTitle: "Delete clip and disk files",
        deckFramesUnit: "{frames}f",
        deckDerivedFrom: "↳ Parent: {id}",
        deckParentTitle: "Parent clip: {id}",
        treeEmpty: "No clips in this project yet — run a generation to build the storyboard tree",
    },
};

function getComfyLocale() {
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

function t(key, vars = null) {
    const lang = getComfyLocale();
    let str = (I18N[lang] && I18N[lang][key] !== undefined)
        ? I18N[lang][key]
        : (I18N.en[key] ?? key);
    if (vars && typeof vars === "object") {
        for (const [k, v] of Object.entries(vars)) {
            str = str.replaceAll(`{${k}}`, String(v ?? ""));
        }
    }
    return str;
}

async function runLineageExportOnly(sourceNode) {
    const graph = sourceNode?.graph || app?.graph;
    if (!graph || !Array.isArray(graph._nodes)) {
        return { ok: false, reason: "graph_unavailable" };
    }
    const linksMap = graph.links || {};
    const nodeById = new Map(graph._nodes.map(n => [n.id, n]));

    // 1. Find downstream MiniMaxClipBinLineageDecode nodes connected to sourceNode
    const lineageDecoders = [];
    for (const out of (sourceNode.outputs || [])) {
        for (const lid of (out.links || [])) {
            const link = linksMap[lid];
            if (!link) continue;
            const target = nodeById.get(link.target_id);
            if (target && target.type === "MiniMaxClipBinLineageDecode") {
                lineageDecoders.push(target);
            }
        }
    }
    if (lineageDecoders.length === 0) {
        return { ok: false, reason: "no_lineage_decoder" };
    }

    // 2. Walk downstream from lineageDecoders to collect all export pipeline & sink nodes
    const exportDownstreamIds = new Set();
    const downQueue = [...lineageDecoders];
    while (downQueue.length > 0) {
        const cur = downQueue.shift();
        if (!cur || exportDownstreamIds.has(cur.id)) continue;
        exportDownstreamIds.add(cur.id);
        for (const out of (cur.outputs || [])) {
            for (const lid of (out.links || [])) {
                const link = linksMap[lid];
                if (!link) continue;
                const target = nodeById.get(link.target_id);
                if (target && !exportDownstreamIds.has(target.id)) {
                    downQueue.push(target);
                }
            }
        }
    }

    // 3. Walk upstream from all exportDownstreamIds to collect all required upstream nodes
    const exportNodeIds = new Set();
    const upQueue = [...exportDownstreamIds].map(id => nodeById.get(id)).filter(Boolean);
    while (upQueue.length > 0) {
        const cur = upQueue.shift();
        if (!cur || exportNodeIds.has(cur.id)) continue;
        exportNodeIds.add(cur.id);
        for (const inp of (cur.inputs || [])) {
            if (inp.link == null) continue;
            const link = linksMap[inp.link];
            if (!link) continue;
            const origin = nodeById.get(link.origin_id);
            if (origin && !exportNodeIds.has(origin.id)) {
                upQueue.push(origin);
            }
        }
    }

    // 4. Preserve virtual SetNode -> GetNode providers (e.g. kjnodes vedio_vae / audio_vae)
    const neededGetNames = new Set();
    for (const id of exportNodeIds) {
        const n = nodeById.get(id);
        if (n && typeof n.type === "string" && (n.type === "GetNode" || n.type.endsWith("GetNode"))) {
            const varName = n.widgets?.[0]?.value ?? n.widgets_values?.[0];
            if (varName != null && String(varName).trim()) {
                neededGetNames.add(String(varName).trim());
            }
        }
    }
    const keepActiveIds = new Set(exportNodeIds);
    const setQueue = graph._nodes.filter(n => {
        if (!n || typeof n.type !== "string" || !(n.type === "SetNode" || n.type.endsWith("SetNode"))) {
            return false;
        }
        if (neededGetNames.size === 0) return false;
        const varName = n.widgets?.[0]?.value ?? n.widgets_values?.[0];
        return varName != null && neededGetNames.has(String(varName).trim());
    });
    while (setQueue.length > 0) {
        const cur = setQueue.shift();
        if (!cur || keepActiveIds.has(cur.id)) continue;
        keepActiveIds.add(cur.id);
        for (const inp of (cur.inputs || [])) {
            if (inp.link == null) continue;
            const link = linksMap[inp.link];
            if (!link) continue;
            const origin = nodeById.get(link.origin_id);
            if (origin && !keepActiveIds.has(origin.id)) {
                setQueue.push(origin);
            }
        }
    }

    // 5. Snapshot modes, isolate export subgraph, queue prompt, and restore immediately
    const savedModes = new Map();
    for (const n of graph._nodes) {
        savedModes.set(n.id, n.mode);
        if (exportNodeIds.has(n.id)) {
            n.mode = 0; // Active
        } else if (!keepActiveIds.has(n.id)) {
            n.mode = 2; // NEVER (Muted)
        }
    }

    try {
        await app.queuePrompt(0, 1);
        return { ok: true, exportNodeCount: exportNodeIds.size };
    } finally {
        for (const n of graph._nodes) {
            if (savedModes.has(n.id)) {
                n.mode = savedModes.get(n.id);
            }
        }
        graph.setDirtyCanvas?.(true, true);
    }
}

// Inject CSS stylesheet into page header
const styleId = "minimax-clip-bin-styles";
if (!document.getElementById(styleId)) {
    const link = document.createElement("link");
    link.id = styleId;
    link.rel = "stylesheet";
    link.type = "text/css";
    link.href = new URL("./clip_bin_picker.css", import.meta.url).href;
    document.head.appendChild(link);
}

app.registerExtension({
    name: "MiniMaxH3.ClipBinPicker",

    async beforeRegisterNodeDef(nodeType, nodeData, appInstance) {
        if (nodeData.name === "MiniMaxClipBinSaver" || nodeData.name === "PrefixStreamClipBinSaver") {
            const onNodeCreated = nodeType.prototype.onNodeCreated;
            nodeType.prototype.onNodeCreated = function () {
                const r = onNodeCreated ? onNodeCreated.apply(this, arguments) : undefined;
                setupCompactProjectBarWidget(this, "project_name");
                return r;
            };
            const onConfigure = nodeType.prototype.onConfigure;
            nodeType.prototype.onConfigure = function () {
                const r = onConfigure ? onConfigure.apply(this, arguments) : undefined;
                this._minimaxSyncProjectBar?.();
                return r;
            };
            return;
        }

        if (
            nodeData.name !== "MiniMaxClipBinPicker" &&
            nodeData.name !== "PrefixStreamClipBinPicker" &&
            nodeData.name !== "MiniMaxClipBinTreePicker"
        ) {
            return;
        }

        const onNodeCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const r = onNodeCreated ? onNodeCreated.apply(this, arguments) : undefined;
            this.imgs = null;
            setupClipBinPickerWidget(this);
            return r;
        };

        const onConfigure = nodeType.prototype.onConfigure;
        nodeType.prototype.onConfigure = function () {
            const r = onConfigure ? onConfigure.apply(this, arguments) : undefined;
            this.imgs = null;
            this._minimaxHideNativeWidgets?.();
            this._minimaxReloadClips?.();
            return r;
        };

        const onExecuted = nodeType.prototype.onExecuted;
        nodeType.prototype.onExecuted = function (message) {
            const r = onExecuted ? onExecuted.apply(this, arguments) : undefined;
            // Prevent ComfyUI from displaying default preview image in this picker node
            this.imgs = null;
            return r;
        };

        nodeType.prototype.setSizeForImage = function () {
            // Prevent auto-resizing picker node for image previews
        };
    }
});

const MODE_OPTIONS = [
    { key: "auto", label: "⚡ 自动最新", value: "Auto (首段全新 / 后续自动接力)", title: "空库时新建首段，有素材时自动接力最新镜头" },
    { key: "initial", label: "✨ 全新首段", value: "Auto (首段全新 / 后续自动接力)", title: "无历史上下文，全新生成一段首镜" },
    { key: "strict", label: "🔒 严格接力", value: "Strict Chaining (必须接力指定或最新镜头)", title: "必须从当前选中镜头接力，无素材时报错" },
];

const RATING_OPTIONS = [
    { key: "all", label: "全部", value: "All (1-5 ⭐)", min: 1 },
    { key: "3", label: "★3+", value: "⭐⭐⭐+ (3+ ⭐)", min: 3 },
    { key: "4", label: "★4+", value: "⭐⭐⭐⭐+ (4+ ⭐)", min: 4 },
    { key: "5", label: "★5", value: "⭐⭐⭐⭐⭐ (5 ⭐)", min: 5 },
];

function hideNativeWidget(widget) {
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

function createVisualProjectBar({ getCurrent, onSelect }) {
    const bar = document.createElement("div");
    bar.className = "minimax-project-bar";

    const pillsWrap = document.createElement("div");
    pillsWrap.className = "minimax-project-pills";
    bar.appendChild(pillsWrap);

    let creating = false;
    let summaries = [];

    function render(projectSummaries) {
        if (Array.isArray(projectSummaries)) {
            summaries = projectSummaries;
        }
        const current = String(getCurrent() || "Default_Project").trim() || "Default_Project";
        const map = new Map();
        summaries.forEach(item => {
            if (typeof item === "string") map.set(item, null);
            else if (item && item.name) map.set(item.name, item.count);
        });
        if (!map.has(current)) map.set(current, null);

        pillsWrap.innerHTML = "";
        map.forEach((count, pName) => {
            const pill = document.createElement("button");
            pill.className = "minimax-project-pill" + (pName === current ? " active" : "");
            pill.title = t("switchProjectTitle", { name: pName });
            const label = document.createElement("span");
            label.className = "minimax-project-pill-name";
            label.textContent = pName;
            pill.appendChild(label);
            if (typeof count === "number") {
                const badge = document.createElement("span");
                badge.className = "minimax-project-pill-count";
                badge.textContent = String(count);
                pill.appendChild(badge);
            }
            pill.onclick = (e) => {
                e?.stopPropagation?.();
                creating = false;
                onSelect(pName);
            };
            pillsWrap.appendChild(pill);
        });

        if (creating) {
            const wrap = document.createElement("span");
            wrap.className = "minimax-project-inline-new";
            const input = document.createElement("input");
            input.type = "text";
            input.className = "minimax-project-input";
            input.placeholder = t("newProjectPlaceholder");
            const okBtn = document.createElement("button");
            okBtn.className = "minimax-project-create-btn";
            okBtn.textContent = "✓";
            okBtn.title = t("createAndSwitch");
            const submit = () => {
                const val = String(input.value || "").trim();
                creating = false;
                if (val) onSelect(val);
                else render();
            };
            okBtn.onclick = (e) => { e?.stopPropagation?.(); submit(); };
            input.addEventListener("keydown", (e) => {
                e?.stopPropagation?.();
                if (e.key === "Enter") submit();
                else if (e.key === "Escape") { creating = false; render(); }
            });
            wrap.appendChild(input);
            wrap.appendChild(okBtn);
            pillsWrap.appendChild(wrap);
            setTimeout(() => input.focus?.(), 0);
        } else {
            const addBtn = document.createElement("button");
            addBtn.className = "minimax-project-add-pill";
            addBtn.textContent = t("newProjectBtn");
            addBtn.title = t("newProjectTitle");
            addBtn.onclick = (e) => {
                e?.stopPropagation?.();
                creating = true;
                render();
            };
            pillsWrap.appendChild(addBtn);
        }
    }

    return { element: bar, render };
}

function setupCompactProjectBarWidget(node, widgetName) {
    const projectWidget = node.widgets?.find(w => w.name === widgetName);
    if (!projectWidget) return;
    hideNativeWidget(projectWidget);

    const wrap = document.createElement("div");
    wrap.className = "minimax-compact-project-wrap";
    const title = document.createElement("span");
    title.className = "minimax-compact-project-label";
    title.textContent = t("projectBarTitle");
    wrap.appendChild(title);

    const projectBar = createVisualProjectBar({
        getCurrent: () => projectWidget.value || "Default_Project",
        onSelect: (name) => {
            projectWidget.value = name;
            projectWidget.callback?.(name);
            refreshProjects();
        },
    });
    wrap.appendChild(projectBar.element);

    function isContextLinked() {
        return Boolean(node.inputs?.some(i => i && i.name === "clip_context" && i.link != null));
    }

    function syncLinkedVisibility() {
        const linked = isContextLinked();
        wrap.style.display = linked ? "none" : "flex";
    }

    let disposed = false;
    async function refreshProjects() {
        if (disposed) return;
        hideNativeWidget(projectWidget);
        title.textContent = t("projectBarTitle");
        syncLinkedVisibility();
        if (isContextLinked()) return;
        const cur = projectWidget.value || "Default_Project";
        projectBar.render();
        try {
            const res = await api.fetchApi(`/minimax/clip_bin/list?project=${encodeURIComponent(cur)}`);
            if (disposed || !res.ok) return;
            const data = await res.json();
            if (disposed) return;
            const list = data.project_summaries || data.available_projects || [cur];
            projectBar.render(list);
        } catch (err) {
            console.warn("[Clip Bin] Failed to fetch project list:", err);
        }
    }

    const origOnConn = node.onConnectionsChange;
    node.onConnectionsChange = function () {
        const r = origOnConn ? origOnConn.apply(this, arguments) : undefined;
        refreshProjects();
        return r;
    };

    node._minimaxSyncProjectBar = refreshProjects;
    node.addDOMWidget("minimax_project_bar", "project_bar", wrap, {
        serialize: false,
        hideOnZoom: false,
        getMinHeight: () => (isContextLinked() ? 0 : 48),
    });
    setTimeout(refreshProjects, 150);

    const onStatus = (e) => {
        if (e.detail?.exec_info?.queue_remaining === 0) setTimeout(refreshProjects, 600);
    };
    api.addEventListener("status", onStatus);
    const prevRemoved = node.onRemoved;
    node.onRemoved = function () {
        disposed = true;
        api.removeEventListener("status", onStatus);
        return prevRemoved?.apply(this, arguments);
    };
}

function setupClipBinPickerWidget(node) {
    let closeCurrentModal = null;
    // Find relevant widgets
    const projectWidget = node.widgets?.find(w => w.name === "project_name");
    const modeWidget = node.widgets?.find(w => w.name === "mode");
    const selectionWidget = node.widgets?.find(w => w.name === "clip_selection");
    const ratingFilterWidget = node.widgets?.find(w => w.name === "filter_rating");
    const customPathWidget = node.widgets?.find(w => w.name === "custom_clip_path");
    const exportStartWidget = node.widgets?.find(w => w.name === "export_start_clip_id");
    const viewModeWidget = node.widgets?.find(w => w.name === "view_mode");

    function hideAllNativeWidgets() {
        [projectWidget, modeWidget, ratingFilterWidget, selectionWidget, customPathWidget, exportStartWidget, viewModeWidget]
            .forEach(hideNativeWidget);
    }
    hideAllNativeWidgets();
    node._minimaxHideNativeWidgets = hideAllNativeWidgets;

    const isTreePickerNode = node.type === "MiniMaxClipBinTreePicker" || node.comfyClass === "MiniMaxClipBinTreePicker";
    let currentView = node.properties?.clip_bin_view || (isTreePickerNode ? "tree" : (viewModeWidget?.value?.toLowerCase?.().includes("tree") ? "tree" : "deck"));
    let searchQuery = "";
    let filterDrawerOpen = false;
    let projectPopoverOpen = false;
    let advancedOpen = Boolean((customPathWidget?.value || "").trim());
    let focusPathOnly = false;
    let treeZoom = 1.0;
    const collapsedNodes = new Set();
    let cachedProjectCounts = new Map();

    // Container DOM — Desktop Studio Shell (Left Control Rail + Full-Height Canvas)
    const container = document.createElement("div");
    container.className = "minimax-clip-bin-container minimax-studio-shell";

    // === Left Studio Control Rail ===
    const studioRail = document.createElement("div");
    studioRail.className = "minimax-studio-rail";

    // 1. Workspace Project Switcher Card
    const projDropdownWrap = document.createElement("div");
    projDropdownWrap.className = "minimax-proj-dropdown-wrap";

    const projTriggerBtn = document.createElement("button");
    projTriggerBtn.className = "minimax-proj-trigger";
    projTriggerBtn.title = t("projTriggerTitle");
    const projMetaCol = document.createElement("div");
    projMetaCol.className = "minimax-proj-trigger-meta";
    const projNameSpan = document.createElement("span");
    projNameSpan.className = "minimax-proj-trigger-name";
    projNameSpan.textContent = projectWidget?.value || "Default_Project";
    const projCountSpan = document.createElement("span");
    projCountSpan.className = "minimax-proj-trigger-count";
    projCountSpan.textContent = t("projCount", { count: 0 });
    projMetaCol.appendChild(projNameSpan);
    projMetaCol.appendChild(projCountSpan);
    const projCaretSpan = document.createElement("span");
    projCaretSpan.className = "minimax-proj-trigger-caret";
    projCaretSpan.textContent = "▾";
    projTriggerBtn.appendChild(projMetaCol);
    projTriggerBtn.appendChild(projCaretSpan);

    const projPopover = document.createElement("div");
    projPopover.className = "minimax-proj-popover";
    projPopover.style.display = "none";

    const projectBar = createVisualProjectBar({
        getCurrent: () => projectWidget?.value || "Default_Project",
        onSelect: (name) => {
            const clean = String(name || "").trim() || "Default_Project";
            if (projectWidget) {
                projectWidget.value = clean;
                projectWidget.callback?.(clean);
            }
            projectPopoverOpen = false;
            projPopover.style.display = "none";
            projTriggerBtn.className = "minimax-proj-trigger";
            updateProjectTriggerLabel();
            loadClips();
        },
    });
    projectBar.render([projectWidget?.value || "Default_Project"]);
    projPopover.appendChild(projectBar.element);

    function updateProjectTriggerLabel(summaries) {
        if (Array.isArray(summaries)) {
            cachedProjectCounts = new Map();
            summaries.forEach(item => {
                if (item && typeof item === "object" && item.name) {
                    cachedProjectCounts.set(String(item.name), Number(item.count || 0));
                }
            });
        }
        const cur = projectWidget?.value || "Default_Project";
        projNameSpan.textContent = cur;
        const cnt = cachedProjectCounts.get(cur);
        projCountSpan.textContent = cnt != null ? t("projCount", { count: cnt }) : t("projLibrary");
    }

    projTriggerBtn.onclick = (e) => {
        e?.stopPropagation?.();
        projectPopoverOpen = !projectPopoverOpen;
        projPopover.style.display = projectPopoverOpen ? "flex" : "none";
        projTriggerBtn.className = "minimax-proj-trigger" + (projectPopoverOpen ? " open" : "");
    };
    projPopover.onclick = (e) => e?.stopPropagation?.();
    projDropdownWrap.appendChild(projTriggerBtn);
    projDropdownWrap.appendChild(projPopover);
    studioRail.appendChild(projDropdownWrap);

    // 2. Vertical Tactile Continuation Mode Cards
    const modeSection = document.createElement("div");
    modeSection.className = "minimax-rail-section";
    const modeLabel = document.createElement("div");
    modeLabel.className = "minimax-rail-label";
    modeLabel.textContent = t("sectionMode");
    modeSection.appendChild(modeLabel);

    const modeGroup = document.createElement("div");
    modeGroup.className = "minimax-rail-mode-list";
    const modeButtons = [];
    const RAIL_MODE_META = {
        auto: { icon: "⚡", labelKey: "modeAutoLabel", titleKey: "modeAutoTitle" },
        initial: { icon: "✦", labelKey: "modeInitialLabel", titleKey: "modeInitialTitle" },
        strict: { icon: "⛓", labelKey: "modeStrictLabel", titleKey: "modeStrictTitle" },
    };
    MODE_OPTIONS.forEach(opt => {
        const meta = RAIL_MODE_META[opt.key] || { icon: "•", labelKey: null, titleKey: null };
        const btn = document.createElement("button");
        btn.className = "minimax-seg-btn minimax-rail-mode-btn";
        if (btn.dataset) btn.dataset.modeKey = opt.key;
        btn.innerText = `${meta.icon}  ${meta.labelKey ? t(meta.labelKey) : opt.label}`;
        btn.title = meta.titleKey ? t(meta.titleKey) : opt.title;
        btn.onclick = (e) => {
            e?.stopPropagation?.();
            if (modeWidget) {
                modeWidget.value = opt.value;
                modeWidget.callback?.(opt.value);
            }
            if (opt.key === "initial" && selectionWidget) {
                selectionWidget.value = "initial";
                selectionWidget.callback?.("initial");
                updateSelectionDisplay("initial");
            } else if (opt.key === "auto" && selectionWidget) {
                selectionWidget.value = "latest";
                selectionWidget.callback?.("latest");
                updateSelectionDisplay("latest");
            }
            syncToolbarState();
            loadClips();
        };
        modeButtons.push({ btn, opt, meta });
        modeGroup.appendChild(btn);
    });
    modeSection.appendChild(modeGroup);
    studioRail.appendChild(modeSection);

    // 3. View & Filter Controls
    const filterSection = document.createElement("div");
    filterSection.className = "minimax-rail-section";
    const filterLabel = document.createElement("div");
    filterLabel.className = "minimax-rail-label";
    filterLabel.textContent = t("sectionViewFilter");
    filterSection.appendChild(filterLabel);

    const viewToggle = document.createElement("div");
    viewToggle.className = "minimax-rail-view-grid";
    const treeBtn = document.createElement("button");
    treeBtn.className = "minimax-view-btn" + (currentView === "tree" ? " active" : "");
    treeBtn.innerText = t("viewTree");
    treeBtn.title = t("viewTreeTitle");
    const deckBtn = document.createElement("button");
    deckBtn.className = "minimax-view-btn" + (currentView === "deck" ? " active" : "");
    deckBtn.innerText = t("viewDeck");
    deckBtn.title = t("viewDeckTitle");
    viewToggle.appendChild(treeBtn);
    viewToggle.appendChild(deckBtn);
    filterSection.appendChild(viewToggle);

    const searchInput = document.createElement("input");
    searchInput.type = "text";
    searchInput.className = "minimax-search-input minimax-rail-search";
    searchInput.placeholder = t("searchPlaceholder");
    searchInput.addEventListener("input", () => {
        searchQuery = String(searchInput.value || "").trim().toLowerCase();
        syncToolbarState();
        loadClips();
    });
    searchInput.addEventListener("keydown", (e) => e?.stopPropagation?.());
    filterSection.appendChild(searchInput);

    const ratingGroup = document.createElement("div");
    ratingGroup.className = "minimax-rail-rating-grid";
    const ratingButtons = [];
    const getRatingShortLabel = (key) => (key === "all" ? t("ratingAll") : `${key}★`);
    RATING_OPTIONS.forEach(opt => {
        const btn = document.createElement("button");
        btn.className = "minimax-filter-chip";
        if (btn.dataset) btn.dataset.ratingKey = opt.key;
        btn.innerText = getRatingShortLabel(opt.key);
        btn.title = t("ratingOnlyTitle", { value: opt.value });
        btn.onclick = (e) => {
            e?.stopPropagation?.();
            if (ratingFilterWidget) {
                ratingFilterWidget.value = opt.value;
                ratingFilterWidget.callback?.(opt.value);
            }
            syncToolbarState();
            loadClips();
        };
        ratingButtons.push({ btn, opt });
        ratingGroup.appendChild(btn);
    });
    filterSection.appendChild(ratingGroup);

    const focusPathBtn = document.createElement("button");
    focusPathBtn.className = "minimax-rail-toggle-btn";
    focusPathBtn.innerText = t("focusMainline");
    focusPathBtn.title = t("focusMainlineTitle");
    focusPathBtn.style.display = currentView === "tree" ? "flex" : "none";
    focusPathBtn.onclick = (e) => {
        e?.stopPropagation?.();
        focusPathOnly = !focusPathOnly;
        focusPathBtn.className = "minimax-rail-toggle-btn" + (focusPathOnly ? " active" : "");
        loadClips();
    };
    filterSection.appendChild(focusPathBtn);
    studioRail.appendChild(filterSection);

    // Flexible spacer pushes Export Card & Utilities cleanly to bottom
    const railSpacer = document.createElement("div");
    railSpacer.className = "minimax-rail-spacer";
    studioRail.appendChild(railSpacer);

    // 4. Anchored Export Action Card (populated below with selectionInfo + clearStartBtn + exportOnlyBtn)
    const exportCard = document.createElement("div");
    exportCard.className = "minimax-studio-export-card";
    studioRail.appendChild(exportCard);

    // 5. Collapsible Custom Path Input + Utility Row (Refresh / Rescan / Path)
    const advDrawer = document.createElement("div");
    advDrawer.className = "minimax-rail-adv-box";
    advDrawer.style.display = advancedOpen ? "flex" : "none";
    const advInput = document.createElement("input");
    advInput.type = "text";
    advInput.className = "minimax-adv-input";
    advInput.placeholder = t("advPathPlaceholder");
    advInput.value = customPathWidget?.value || "";
    advInput.addEventListener("change", () => {
        if (customPathWidget) {
            customPathWidget.value = advInput.value;
            customPathWidget.callback?.(advInput.value);
        }
    });
    advInput.addEventListener("keydown", (e) => e?.stopPropagation?.());
    advDrawer.appendChild(advInput);
    studioRail.appendChild(advDrawer);

    const utilRow = document.createElement("div");
    utilRow.className = "minimax-studio-util-row";

    const refreshBtn = document.createElement("button");
    refreshBtn.className = "minimax-util-btn";
    refreshBtn.innerText = t("btnRefresh");
    refreshBtn.title = t("btnRefreshTitle");

    const rescanBtn = document.createElement("button");
    rescanBtn.className = "minimax-util-btn";
    rescanBtn.innerText = t("btnRescan");
    rescanBtn.title = t("btnRescanTitle");
    rescanBtn.onclick = async (e) => {
        e?.stopPropagation?.();
        rescanBtn.disabled = true;
        rescanBtn.innerText = t("btnRescanBusy");
        try {
            await api.fetchApi("/minimax/clip_bin/rescan", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ project: projectWidget?.value || "Default_Project" })
            });
            await loadClips();
        } catch (err) {
            console.error("[Clip Bin] Failed to rescan:", err);
        } finally {
            rescanBtn.disabled = false;
            rescanBtn.innerText = t("btnRescan");
        }
    };

    const advBtn = document.createElement("button");
    advBtn.className = "minimax-util-btn" + (advancedOpen ? " active" : "");
    advBtn.innerText = t("btnPath");
    advBtn.title = t("btnPathTitle");
    advBtn.onclick = (e) => {
        e?.stopPropagation?.();
        advancedOpen = !advancedOpen;
        advDrawer.style.display = advancedOpen ? "flex" : "none";
        advBtn.className = "minimax-util-btn" + (advancedOpen ? " active" : "");
    };

    utilRow.appendChild(refreshBtn);
    utilRow.appendChild(rescanBtn);
    utilRow.appendChild(advBtn);
    studioRail.appendChild(utilRow);

    // Stop ComfyUI LiteGraph pointer/wheel events from stealing focus inside left studio rail
    ["pointerdown", "mousedown", "wheel"].forEach(evtName => {
        studioRail.addEventListener(evtName, (e) => e?.stopPropagation?.());
    });

    container.appendChild(studioRail);

    let hudControlsReady = false;
    let footerControlsReady = false;

    function applyLocaleTexts() {
        projTriggerBtn.title = t("projTriggerTitle");
        modeLabel.textContent = t("sectionMode");
        modeButtons.forEach(({ btn, opt, meta }) => {
            btn.innerText = `${meta.icon}  ${meta.labelKey ? t(meta.labelKey) : opt.label}`;
            btn.title = meta.titleKey ? t(meta.titleKey) : opt.title;
        });
        filterLabel.textContent = t("sectionViewFilter");
        treeBtn.innerText = t("viewTree");
        treeBtn.title = t("viewTreeTitle");
        deckBtn.innerText = t("viewDeck");
        deckBtn.title = t("viewDeckTitle");
        searchInput.placeholder = t("searchPlaceholder");
        ratingButtons.forEach(({ btn, opt }) => {
            btn.innerText = getRatingShortLabel(opt.key);
            btn.title = t("ratingOnlyTitle", { value: opt.value });
        });
        focusPathBtn.innerText = t("focusMainline");
        focusPathBtn.title = t("focusMainlineTitle");
        advInput.placeholder = t("advPathPlaceholder");
        refreshBtn.innerText = t("btnRefresh");
        refreshBtn.title = t("btnRefreshTitle");
        if (!rescanBtn.disabled) rescanBtn.innerText = t("btnRescan");
        rescanBtn.title = t("btnRescanTitle");
        advBtn.innerText = t("btnPath");
        advBtn.title = t("btnPathTitle");
        if (hudControlsReady) {
            focusActiveHudBtn.innerText = t("hudFocus");
            focusActiveHudBtn.title = t("hudFocusTitle");
            fitAllHudBtn.innerText = t("hudFit");
            fitAllHudBtn.title = t("hudFitTitle");
            zoomOutBtn.title = t("hudZoomOutTitle");
            zoomResetBtn.title = t("hudZoomResetTitle");
            zoomInBtn.title = t("hudZoomInTitle");
        }
        if (footerControlsReady) {
            clearStartBtn.innerText = t("clearStartBtn");
            clearStartBtn.title = t("clearStartTitle");
        }
    }

    function syncToolbarState() {
        applyLocaleTexts();
        const mVal = String(modeWidget?.value || "Auto");
        const sVal = String(selectionWidget?.value || "latest").trim().toLowerCase();
        const activeModeKey = mVal.startsWith("Strict")
            ? "strict"
            : (mVal.startsWith("Force Initial") || sVal === "initial" ? "initial" : "auto");
        modeButtons.forEach(({ btn, opt }) => {
            btn.className = "minimax-seg-btn minimax-rail-mode-btn" + (opt.key === activeModeKey ? " active" : "");
        });

        const rVal = String(ratingFilterWidget?.value || "All");
        const activeRatingKey = rVal.includes("⭐⭐⭐⭐⭐") ? "5"
            : (rVal.includes("⭐⭐⭐⭐") ? "4"
            : (rVal.includes("⭐⭐⭐") ? "3" : "all"));
        ratingButtons.forEach(({ btn, opt }) => {
            btn.className = "minimax-filter-chip" + (opt.key === activeRatingKey ? " active" : "");
        });

        updateProjectTriggerLabel();
        projectBar.render();
    }
    syncToolbarState();

    // === Right Full-Height Storyboard Canvas Stage ===
    const canvasStage = document.createElement("div");
    canvasStage.className = "minimax-canvas-stage";

    // Deck carousel
    const deck = document.createElement("div");
    deck.className = "minimax-clip-bin-deck";
    deck.style.display = currentView === "deck" ? "flex" : "none";
    canvasStage.appendChild(deck);

    // === HiDPI 2D Canvas Storyboard Tree Engine ===
    const treeContainer = document.createElement("div");
    treeContainer.className = "minimax-clip-bin-tree-container";
    treeContainer.style.display = currentView === "tree" ? "block" : "none";

    const treeCanvas = document.createElement("canvas");
    treeCanvas.className = "minimax-tree-canvas";
    treeCanvas.tabIndex = 0;
    treeContainer.appendChild(treeCanvas);

    // Subtle top-center micro-toast for instant action confirmation
    const canvasToast = document.createElement("div");
    canvasToast.className = "minimax-canvas-toast";
    canvasStage.appendChild(canvasToast);
    let canvasToastTimer = null;
    function showCanvasToast(message) {
        if (!message) return;
        canvasToast.textContent = message;
        canvasToast.className = "minimax-canvas-toast visible";
        if (canvasToastTimer) clearTimeout(canvasToastTimer);
        canvasToastTimer = setTimeout(() => {
            canvasToast.className = "minimax-canvas-toast";
        }, 1500);
    }

    const canvasHoverVideo = document.createElement("video");
    canvasHoverVideo.className = "minimax-canvas-hover-video";
    canvasHoverVideo.muted = true;
    canvasHoverVideo.loop = true;
    canvasHoverVideo.playsInline = true;
    canvasHoverVideo.autoplay = true;
    treeContainer.appendChild(canvasHoverVideo);

    // Lightweight empty-state overlay (hidden when clips exist)
    const treeEmptyOverlay = document.createElement("div");
    treeEmptyOverlay.className = "minimax-tree-empty-overlay";
    treeEmptyOverlay.style.display = "none";
    treeContainer.appendChild(treeEmptyOverlay);

    canvasStage.appendChild(treeContainer);

    // Floating Frosted Glass Camera & Focus HUD (bottom-right overlay for Tree view)
    const canvasHud = document.createElement("div");
    canvasHud.className = "minimax-canvas-hud";
    canvasHud.style.display = currentView === "tree" ? "inline-flex" : "none";

    const focusActiveHudBtn = document.createElement("button");
    focusActiveHudBtn.className = "minimax-hud-btn minimax-hud-accent";
    focusActiveHudBtn.innerText = t("hudFocus");
    focusActiveHudBtn.title = t("hudFocusTitle");

    const fitAllHudBtn = document.createElement("button");
    fitAllHudBtn.className = "minimax-hud-btn";
    fitAllHudBtn.innerText = t("hudFit");
    fitAllHudBtn.title = t("hudFitTitle");

    const hudSep = document.createElement("span");
    hudSep.className = "minimax-hud-sep";

    const zoomGroup = document.createElement("div");
    zoomGroup.className = "minimax-hud-zoom";
    const zoomOutBtn = document.createElement("button");
    zoomOutBtn.className = "minimax-hud-btn";
    zoomOutBtn.innerText = "−";
    zoomOutBtn.title = t("hudZoomOutTitle");
    const zoomResetBtn = document.createElement("button");
    zoomResetBtn.className = "minimax-hud-btn";
    zoomResetBtn.innerText = "100%";
    zoomResetBtn.title = t("hudZoomResetTitle");
    const zoomInBtn = document.createElement("button");
    zoomInBtn.className = "minimax-hud-btn";
    zoomInBtn.innerText = "+";
    zoomInBtn.title = t("hudZoomInTitle");
    hudControlsReady = true;

    // Canvas Camera & Scene State
    const TREE_CARD_W = 224;
    const TREE_CARD_H = 162;
    const TREE_POSTER_H = 118;
    const TREE_COL_GAP = 54;
    const TREE_ROW_GAP = 24;
    const TREE_PAD_X = 28;
    const TREE_PAD_Y = 28;

    let camX = 0;
    let camY = 0;
    let hasInitializedCam = false;
    let lastCamProject = "";
    let treeScene = { placed: [], edges: [], projectName: "", currentSelection: "", customStartId: "", hasValidCustomStart: false, pathIds: new Set(), exportRangeIds: new Set() };
    let hoveredCardId = null;
    let hoveredAction = null;
    let isPanningCanvas = false;
    let panStartClientX = 0;
    let panStartClientY = 0;
    let panOriginCamX = 0;
    let panOriginCamY = 0;
    let pointerMovedDist = 0;
    let rafId = null;
    let hoverVidTimer = null;
    let hoverVidClipId = null;
    let pulseStartTime = 0;
    let pulseTargetId = null;
    const PULSE_DURATION_MS = 650;
    let minimapRect = null;
    let isDraggingMinimap = false;
    const posterImgCache = new Map();

    function triggerSelectionPulse(clipId) {
        pulseTargetId = clipId || null;
        pulseStartTime = typeof performance !== "undefined" ? performance.now() : Date.now();
        requestCanvasDraw();
    }

    function getHoveredBranchIds() {
        const set = new Set();
        if (!hoveredCardId || !treeScene.placed.length) return set;
        const entry = treeScene.placed.find(p => p.item.id === hoveredCardId);
        let cur = entry?.item;
        while (cur && !set.has(cur.id)) {
            set.add(cur.id);
            cur = cur.parent;
        }
        return set;
    }

    function stopCanvasHoverVideo() {
        if (hoverVidTimer) {
            clearTimeout(hoverVidTimer);
            hoverVidTimer = null;
        }
        if (hoverVidClipId !== null) {
            hoverVidClipId = null;
            try {
                canvasHoverVideo.pause?.();
                canvasHoverVideo.src = "";
            } catch (_) {}
            requestCanvasDraw();
        }
    }

    function scheduleCanvasHoverVideo(entry) {
        const clip = entry?.item?.clip;
        if (!clip?.has_video || !clip?.video_url) {
            stopCanvasHoverVideo();
            return;
        }
        if (hoverVidClipId === entry.item.id) return;
        stopCanvasHoverVideo();
        hoverVidTimer = setTimeout(() => {
            if (disposed || isPanningCanvas || hoveredCardId !== entry.item.id) return;
            hoverVidClipId = entry.item.id;
            canvasHoverVideo.src = clip.video_url;
            canvasHoverVideo.play?.().catch?.(() => {});
            requestCanvasDraw();
        }, 160);
    }

    function getCanvasCssSize() {
        const w = treeContainer.clientWidth || treeCanvas.clientWidth || 780;
        const h = treeContainer.clientHeight || treeCanvas.clientHeight || 560;
        return { w: Math.max(100, w), h: Math.max(100, h) };
    }

    function requestCanvasDraw() {
        if (disposed || currentView !== "tree") return;
        if (rafId != null) return;
        const schedule = typeof requestAnimationFrame === "function" ? requestAnimationFrame : (fn => setTimeout(fn, 0));
        rafId = schedule(() => {
            rafId = null;
            drawTreeCanvas();
        });
    }

    function getCachedPoster(url) {
        if (!url || typeof Image === "undefined") return null;
        let rec = posterImgCache.get(url);
        if (!rec) {
            const img = new Image();
            rec = { img, loaded: false, failed: false };
            img.onload = () => { rec.loaded = true; requestCanvasDraw(); };
            img.onerror = () => { rec.failed = true; };
            img.src = url;
            posterImgCache.set(url, rec);
        }
        return rec.loaded && !rec.failed ? rec.img : null;
    }

    function roundRectPath(ctx, x, y, w, h, r) {
        const rad = Math.min(r, w / 2, h / 2);
        ctx.beginPath();
        ctx.moveTo(x + rad, y);
        ctx.lineTo(x + w - rad, y);
        ctx.quadraticCurveTo(x + w, y, x + w, y + rad);
        ctx.lineTo(x + w, y + h - rad);
        ctx.quadraticCurveTo(x + w, y + h, x + w - rad, y + h);
        ctx.lineTo(x + rad, y + h);
        ctx.quadraticCurveTo(x, y + h, x, y + h - rad);
        ctx.lineTo(x, y + rad);
        ctx.quadraticCurveTo(x, y, x + rad, y);
        ctx.closePath();
    }

    function drawImageCover(ctx, img, x, y, w, h) {
        const iw = img.naturalWidth || img.width || 1;
        const ih = img.naturalHeight || img.height || 1;
        const scale = Math.max(w / iw, h / ih);
        const dw = iw * scale;
        const dh = ih * scale;
        ctx.drawImage(img, x + (w - dw) / 2, y + (h - dh) / 2, dw, dh);
    }

    function computeEntryButtons(entry) {
        const clip = entry.item.clip;
        const isInPath = treeScene.pathIds.has(clip.clip_id);
        const isStartNode = treeScene.hasValidCustomStart && treeScene.customStartId === clip.clip_id;
        const btns = [];
        let cursorRight = entry.x + TREE_CARD_W - 8;
        const btnH = 26;
        const btnY = entry.y + TREE_POSTER_H - btnH - 8;

        // Delete button (✕)
        const delW = 28;
        cursorRight -= delW;
        btns.push({ type: "delete", label: "✕", x: cursorRight, y: btnY, w: delW, h: btnH, danger: true });
        cursorRight -= 6;

        // Details button (详情 / Info)
        const detLabel = t("canvasBtnDetail");
        const detW = detLabel.length > 3 ? 46 : 44;
        cursorRight -= detW;
        btns.push({ type: "detail", label: detLabel, x: cursorRight, y: btnY, w: detW, h: btnH });
        cursorRight -= 6;

        // Start pin button (起点 / Start) for clips on active lineage
        if (isInPath) {
            const pinLabel = isStartNode ? t("canvasBtnStartPinned") : t("canvasBtnStart");
            const pinW = isStartNode ? (pinLabel.length > 5 ? 62 : 56) : (pinLabel.length > 3 ? 48 : 44);
            cursorRight -= pinW;
            btns.push({ type: "pin", label: pinLabel, x: cursorRight, y: btnY, w: pinW, h: btnH, activeStart: isStartNode });
        }
        return btns;
    }

    function computeCollapseRect(entry) {
        if (focusPathOnly || !entry.item.children || entry.item.children.length === 0) return null;
        const isCollapsed = collapsedNodes.has(entry.item.id);
        const w = isCollapsed ? 34 : 26;
        const h = 26;
        return {
            x: entry.x + TREE_CARD_W - w / 2 + 6,
            y: entry.y + TREE_CARD_H / 2 - h / 2,
            w,
            h,
            isCollapsed,
            descCount: entry.descCount || entry.item.children.length,
        };
    }

    function hitTestCanvas(worldX, worldY) {
        // Reverse order so visually top-most items win
        for (let i = treeScene.placed.length - 1; i >= 0; i--) {
            const entry = treeScene.placed[i];
            const clip = entry.item.clip;
            const cRect = computeCollapseRect(entry);
            if (cRect && worldX >= cRect.x && worldX <= cRect.x + cRect.w && worldY >= cRect.y && worldY <= cRect.y + cRect.h) {
                return { kind: "collapse", entry };
            }
            if (worldX >= entry.x && worldX <= entry.x + TREE_CARD_W && worldY >= entry.y && worldY <= entry.y + TREE_CARD_H) {
                // Check hover action buttons (always active if card is hovered or start-pinned)
                const isStartNode = treeScene.hasValidCustomStart && treeScene.customStartId === clip.clip_id;
                if (hoveredCardId === entry.item.id || isStartNode) {
                    const btns = computeEntryButtons(entry);
                    for (const b of btns) {
                        if (worldX >= b.x && worldX <= b.x + b.w && worldY >= b.y && worldY <= b.y + b.h) {
                            return { kind: b.type, entry, button: b };
                        }
                    }
                }
                // Check 5 individual stars in bottom metadata strip
                const starY0 = entry.y + TREE_POSTER_H + 6;
                const starY1 = entry.y + TREE_CARD_H - 6;
                if (worldY >= starY0 && worldY <= starY1) {
                    for (let s = 1; s <= 5; s++) {
                        const sx0 = entry.x + 10 + (s - 1) * 19;
                        const sx1 = sx0 + 18;
                        if (worldX >= sx0 && worldX <= sx1) {
                            return { kind: "star", entry, star: s };
                        }
                    }
                }
                return { kind: "card", entry };
            }
        }
        return null;
    }

    function drawTreeCanvas() {
        if (typeof treeCanvas.getContext !== "function") return;
        const ctx = treeCanvas.getContext("2d");
        if (!ctx) return;

        const { w: cssW, h: cssH } = getCanvasCssSize();
        // Use higher HiDPI ceiling (up to 3x) so canvas text stays razor-sharp even under ComfyUI canvas zoom
        const dpr = Math.min(Math.max((typeof window !== "undefined" ? window.devicePixelRatio : 1) || 1, 2), 3);
        const targetW = Math.round(cssW * dpr);
        const targetH = Math.round(cssH * dpr);
        if (treeCanvas.width !== targetW || treeCanvas.height !== targetH) {
            treeCanvas.width = targetW;
            treeCanvas.height = targetH;
        }

        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
        ctx.clearRect(0, 0, cssW, cssH);

        // 1. Clean Flat Dark Canvas + Subtle Crisp Grid Dots
        ctx.fillStyle = "#111216";
        ctx.fillRect(0, 0, cssW, cssH);

        const dotStep = Math.max(14, 24 * treeZoom);
        const offX = ((camX % dotStep) + dotStep) % dotStep;
        const offY = ((camY % dotStep) + dotStep) % dotStep;
        ctx.fillStyle = "#262934";
        for (let gx = offX; gx < cssW; gx += dotStep) {
            for (let gy = offY; gy < cssH; gy += dotStep) {
                ctx.fillRect(Math.round(gx), Math.round(gy), 1.5, 1.5);
            }
        }

        if (treeScene.placed.length === 0) return;

        ctx.save();
        ctx.translate(camX, camY);
        ctx.scale(treeZoom, treeZoom);

        // 1.5 Whisper-Soft Swimlane Track (only softly fades in while panning/snapping)
        if ((isPanningCanvas || physicsRafId != null) && treeScene.placed.length > 0) {
            const rowPitch = TREE_CARD_H + TREE_ROW_GAP;
            const worldTopRow = Math.max(0, Math.round((-camY + SNAP_MARGIN - TREE_PAD_Y * treeZoom) / (rowPitch * treeZoom)));
            const laneY = TREE_PAD_Y + worldTopRow * rowPitch - 10;
            const b = getTreeWorldBounds();
            ctx.save();
            roundRectPath(ctx, b.minX - 18, laneY, b.width + 36, TREE_CARD_H + 20, 16);
            ctx.fillStyle = "rgba(255, 255, 255, 0.026)";
            ctx.fill();
            ctx.strokeStyle = "rgba(255, 255, 255, 0.07)";
            ctx.lineWidth = 1 / treeZoom;
            ctx.stroke();
            ctx.restore();
        }

        // 2. Crisp Cubic Bezier Storyline Rails + Hover Branch Preview + Selection Pulse Flash
        const nowMs = typeof performance !== "undefined" ? performance.now() : Date.now();
        const pulseElapsed = pulseStartTime ? (nowMs - pulseStartTime) : PULSE_DURATION_MS + 1;
        const pulseActive = pulseElapsed >= 0 && pulseElapsed < PULSE_DURATION_MS;
        const pulseT = pulseActive ? (pulseElapsed / PULSE_DURATION_MS) : 1;
        // Double-beat flash intensity (crisp peak then smooth decay)
        const pulseIntensity = pulseActive ? Math.sin(pulseT * Math.PI) * (0.65 + 0.35 * Math.cos(pulseT * Math.PI * 3)) : 0;

        const hoverBranchIds = getHoveredBranchIds();
        const orderedEdges = [
            ...treeScene.edges.filter(e => !e.inPath),
            ...treeScene.edges.filter(e => e.inPath),
        ];
        for (const edge of orderedEdges) {
            const x1 = edge.from.x + TREE_CARD_W;
            const y1 = edge.from.y + TREE_CARD_H / 2;
            const x2 = edge.toX;
            const y2 = edge.toY + TREE_CARD_H / 2;
            const mx = (x1 + x2) / 2;
            const isHoverPreviewEdge = !edge.inPath && hoverBranchIds.has(edge.from.item.id) && hoverBranchIds.has(edge.toId);

            ctx.save();
            ctx.beginPath();
            ctx.moveTo(x1, y1);
            ctx.bezierCurveTo(mx, y1, mx, y2, x2, y2);
            if (edge.inPath) {
                ctx.strokeStyle = "#3b82f6";
                ctx.lineWidth = 3;
            } else if (isHoverPreviewEdge) {
                ctx.strokeStyle = "#94a3b8";
                ctx.lineWidth = 2.4;
            } else {
                ctx.strokeStyle = "#2e3340";
                ctx.lineWidth = 1.8;
            }
            ctx.lineCap = "round";
            ctx.stroke();

            // Traveling luminous confirmation flash along the newly selected storyline!
            if (edge.inPath && pulseActive && pulseIntensity > 0.02) {
                ctx.beginPath();
                ctx.moveTo(x1, y1);
                ctx.bezierCurveTo(mx, y1, mx, y2, x2, y2);
                ctx.strokeStyle = `rgba(191, 219, 254, ${Math.min(1, pulseIntensity * 1.15).toFixed(3)})`;
                ctx.lineWidth = 3 + pulseIntensity * 3.5;
                ctx.stroke();
            }

            // Crisp port anchor dots on active & hover-preview junctions
            if (edge.inPath || isHoverPreviewEdge) {
                const dotColor = edge.inPath ? (pulseActive ? "#bfdbfe" : "#3b82f6") : "#94a3b8";
                ctx.fillStyle = dotColor;
                ctx.beginPath();
                ctx.arc(x1, y1, 3.5, 0, Math.PI * 2);
                ctx.arc(x2, y2, 3.5, 0, Math.PI * 2);
                ctx.fill();
            }
            ctx.restore();
        }

        // 3. Storyboard Poster Cards
        for (const entry of treeScene.placed) {
            const clip = entry.item.clip;
            const isHovered = hoveredCardId === entry.item.id;
            const isInHoverBranch = hoverBranchIds.has(clip.clip_id);
            const isActive = treeScene.currentSelection === clip.clip_id || (
                ["latest", "auto", "", "0", "default"].includes(String(treeScene.currentSelection || "").toLowerCase()) &&
                treeScene.pathIds.size > 0 &&
                entry.item.id === treeScene.latestActiveId
            );
            const isInPath = treeScene.pathIds.has(clip.clip_id);
            const isStartNode = treeScene.hasValidCustomStart && treeScene.customStartId === clip.clip_id;
            const isInExportRange = treeScene.exportRangeIds.has(clip.clip_id);
            const stepNum = treeScene.exportOrderMap ? treeScene.exportOrderMap.get(clip.clip_id) : null;

            ctx.save();
            if (!isInPath && treeScene.pathIds.size > 0 && !isHovered) {
                ctx.globalAlpha = isInHoverBranch ? 0.94 : 0.68;
            }

            const x = entry.x;
            const y = entry.y;
            const R = 13;

            // Flat Card Base (zero muddy drop shadows)
            roundRectPath(ctx, x, y, TREE_CARD_W, TREE_CARD_H, R);
            ctx.fillStyle = "#1b1e26";
            ctx.fill();

            // Clipped Card Interior
            ctx.save();
            roundRectPath(ctx, x, y, TREE_CARD_W, TREE_CARD_H, R);
            ctx.clip();

            // Poster Image or Live Hover Video Frame (drawn UNDERNEATH pills & action buttons!)
            ctx.fillStyle = "#0b0e15";
            ctx.fillRect(x, y, TREE_CARD_W, TREE_POSTER_H);
            const isPlayingLiveVid = hoverVidClipId === entry.item.id &&
                canvasHoverVideo &&
                (canvasHoverVideo.readyState || 0) >= 2 &&
                !canvasHoverVideo.paused;
            if (isPlayingLiveVid) {
                const vw = canvasHoverVideo.videoWidth || 16;
                const vh = canvasHoverVideo.videoHeight || 9;
                const sc = Math.max(TREE_CARD_W / vw, TREE_POSTER_H / vh);
                const dw = vw * sc;
                const dh = vh * sc;
                ctx.drawImage(canvasHoverVideo, x + (TREE_CARD_W - dw) / 2, y + (TREE_POSTER_H - dh) / 2, dw, dh);
            } else {
                const posterUrl = clip.tail_frame_url || clip.thumbnail_url;
                const img = getCachedPoster(posterUrl);
                if (img) {
                    drawImageCover(ctx, img, x, y, TREE_CARD_W, TREE_POSTER_H);
                } else {
                    ctx.fillStyle = "#334155";
                    ctx.font = "600 22px system-ui, sans-serif";
                    ctx.textAlign = "center";
                    ctx.textBaseline = "middle";
                    ctx.fillText("🎬", x + TREE_CARD_W / 2, y + TREE_POSTER_H / 2);
                }
            }

            // Dark Vignette for Crisp Overlays
            const vig = ctx.createLinearGradient(x, y, x, y + TREE_POSTER_H);
            vig.addColorStop(0, "rgba(6, 9, 15, 0.62)");
            vig.addColorStop(0.45, "rgba(6, 9, 15, 0)");
            vig.addColorStop(1, "rgba(6, 9, 15, 0.78)");
            ctx.fillStyle = vig;
            ctx.fillRect(x, y, TREE_CARD_W, TREE_POSTER_H);

            // Top-Left Shot Title Pill (Crisp High-Contrast Flat Pill)
            const shotLabel = String(clip.shot_tag || "Shot");
            ctx.font = "700 14px 'PingFang SC', 'Microsoft YaHei', system-ui, sans-serif";
            const maxTitleW = 128;
            let drawTitle = shotLabel;
            while (drawTitle.length > 2 && ctx.measureText(drawTitle).width > maxTitleW) {
                drawTitle = drawTitle.slice(0, -1);
            }
            if (drawTitle !== shotLabel) drawTitle += "…";
            const titlePillW = Math.min(maxTitleW + 18, ctx.measureText(drawTitle).width + 18);
            roundRectPath(ctx, x + 8, y + 8, titlePillW, 25, 6);
            ctx.fillStyle = "#111318";
            ctx.fill();
            ctx.fillStyle = "#ffffff";
            ctx.textAlign = "left";
            ctx.textBaseline = "middle";
            ctx.fillText(drawTitle, x + 17, y + 21);

            // Top-Right Duration Pill
            const durVal = Number(clip.duration_seconds);
            const durText = Number.isFinite(durVal) ? `${durVal.toFixed(1)}s` : `${clip.frames || 124}f`;
            ctx.font = "700 12px 'PingFang SC', 'Microsoft YaHei', system-ui, sans-serif";
            const durW = ctx.measureText(durText).width + 14;
            roundRectPath(ctx, x + TREE_CARD_W - durW - 8, y + 8, durW, 25, 6);
            ctx.fillStyle = "#111318";
            ctx.fill();
            ctx.fillStyle = "#f1f5f9";
            ctx.textAlign = "center";
            ctx.textBaseline = "middle";
            ctx.fillText(durText, x + TREE_CARD_W - durW / 2 - 8, y + 21);

            // Hover Action Buttons (Flat Solid High-Contrast Pills)
            if (isHovered || isStartNode) {
                const btns = computeEntryButtons(entry);
                for (const b of btns) {
                    if (!isHovered && !b.activeStart) continue;
                    const isBtnHot = hoveredAction && hoveredAction.entry === entry && hoveredAction.kind === b.type;
                    roundRectPath(ctx, b.x, b.y, b.w, b.h, 6);
                    if (b.activeStart) {
                        ctx.fillStyle = "#d97706";
                    } else if (isBtnHot && b.danger) {
                        ctx.fillStyle = "#dc2626";
                    } else if (isBtnHot) {
                        ctx.fillStyle = "#2563eb";
                    } else {
                        ctx.fillStyle = "#181a20";
                    }
                    ctx.fill();
                    ctx.strokeStyle = b.activeStart ? "#fbbf24" : "#4b5563";
                    ctx.lineWidth = 1;
                    ctx.stroke();

                    ctx.fillStyle = "#ffffff";
                    ctx.font = "700 12px 'PingFang SC', 'Microsoft YaHei', system-ui, sans-serif";
                    ctx.textAlign = "center";
                    ctx.textBaseline = "middle";
                    ctx.fillText(b.label, b.x + b.w / 2, b.y + b.h / 2 + 0.5);
                }
            }

            // Bottom 44px Metadata Strip (Flat Solid Surface)
            ctx.fillStyle = isInExportRange ? "#1f2430" : "#1b1e26";
            ctx.fillRect(x, y + TREE_POSTER_H, TREE_CARD_W, TREE_CARD_H - TREE_POSTER_H);

            // 5 Interactive Stars
            const rating = Number(clip.rating || 3);
            ctx.font = "16px system-ui, sans-serif";
            ctx.textAlign = "center";
            ctx.textBaseline = "middle";
            const starMidY = y + TREE_POSTER_H + (TREE_CARD_H - TREE_POSTER_H) / 2;
            for (let s = 1; s <= 5; s++) {
                const sx = x + 19 + (s - 1) * 19;
                ctx.fillStyle = s <= rating ? "#fbbf24" : "#3f4654";
                ctx.fillText("★", sx, starMidY);
            }

            // Right Status Indicator (with export step sequence #1, #2...)
            if (isActive) {
                const activeBadgeText = stepNum ? `#${stepNum}` : t("canvasActiveBadge");
                const activeBadgeW = activeBadgeText.length > 3 ? 52 : 46;
                roundRectPath(ctx, x + TREE_CARD_W - activeBadgeW - 10, starMidY - 11, activeBadgeW, 22, 6);
                ctx.fillStyle = "#2563eb";
                ctx.fill();
                ctx.fillStyle = "#ffffff";
                ctx.font = "700 12px 'PingFang SC', 'Microsoft YaHei', system-ui, sans-serif";
                ctx.textAlign = "center";
                ctx.fillText(activeBadgeText, x + TREE_CARD_W - activeBadgeW / 2 - 10, starMidY + 0.5);
            } else if (isInExportRange && stepNum) {
                roundRectPath(ctx, x + TREE_CARD_W - 44, starMidY - 10, 34, 20, 5);
                ctx.fillStyle = "#1e3a8a";
                ctx.fill();
                ctx.fillStyle = "#bfdbfe";
                ctx.font = "700 11px system-ui, sans-serif";
                ctx.textAlign = "center";
                ctx.fillText(`#${stepNum}`, x + TREE_CARD_W - 27, starMidY + 0.5);
            }
            ctx.restore(); // end clip

            // Crisp Flat Card Border + Expanding Selection Confirm Ring
            roundRectPath(ctx, x, y, TREE_CARD_W, TREE_CARD_H, R);
            if (isActive) {
                ctx.strokeStyle = pulseActive ? "#93c5fd" : "#3b82f6";
                ctx.lineWidth = pulseActive ? 3.2 : 2.5;
            } else if (isStartNode) {
                ctx.strokeStyle = "#f59e0b";
                ctx.lineWidth = 2.5;
            } else if (isInExportRange) {
                ctx.strokeStyle = pulseActive ? "#60a5fa" : "#3b82f6";
                ctx.lineWidth = pulseActive ? 2.2 : 1.6;
            } else if (isHovered || isInHoverBranch) {
                ctx.strokeStyle = "#94a3b8";
                ctx.lineWidth = 1.6;
            } else {
                ctx.strokeStyle = "#2e3340";
                ctx.lineWidth = 1.2;
            }
            ctx.stroke();

            if (isActive && pulseActive && pulseTargetId === clip.clip_id) {
                const expand = pulseT * 12;
                const alpha = Math.max(0, (1 - pulseT) * 0.85);
                ctx.save();
                roundRectPath(ctx, x - expand, y - expand, TREE_CARD_W + expand * 2, TREE_CARD_H + expand * 2, R + expand * 0.5);
                ctx.strokeStyle = `rgba(147, 197, 253, ${alpha.toFixed(3)})`;
                ctx.lineWidth = 2.5;
                ctx.stroke();
                ctx.restore();
            }

            // Branch Collapse Pill on Right Edge
            const cRect = computeCollapseRect(entry);
            if (cRect) {
                const isCHot = hoveredAction && hoveredAction.entry === entry && hoveredAction.kind === "collapse";
                roundRectPath(ctx, cRect.x, cRect.y, cRect.w, cRect.h, 999);
                ctx.fillStyle = cRect.isCollapsed ? "#0284c7" : (isCHot ? "#2563eb" : "#182030");
                ctx.fill();
                ctx.strokeStyle = cRect.isCollapsed ? "#38bdf8" : "rgba(255, 255, 255, 0.24)";
                ctx.lineWidth = 1.4;
                ctx.stroke();
                ctx.fillStyle = "#f8fafc";
                ctx.font = "700 12px system-ui, sans-serif";
                ctx.textAlign = "center";
                ctx.textBaseline = "middle";
                ctx.fillText(cRect.isCollapsed ? `+${cRect.descCount}` : "−", cRect.x + cRect.w / 2, cRect.y + cRect.h / 2 + 0.5);
            }

            ctx.restore();
        }

        ctx.restore();

        // 4. Auto-Appearing Flat Minimap (bottom-left corner when tree exceeds viewport!)
        const b = getTreeWorldBounds();
        const needsMinimap = treeScene.placed.length > 4 && (b.width * treeZoom > cssW + 40 || b.height * treeZoom > cssH + 40);
        if (needsMinimap) {
            const mmW = 148;
            const mmH = 82;
            const mmX = 16;
            const mmY = cssH - mmH - 14;
            const mmPad = 8;
            const scale = Math.min((mmW - mmPad * 2) / Math.max(1, b.width), (mmH - mmPad * 2) / Math.max(1, b.height));
            const offWorldX = mmX + (mmW - b.width * scale) / 2 - b.minX * scale;
            const offWorldY = mmY + (mmH - b.height * scale) / 2 - b.minY * scale;
            minimapRect = { x: mmX, y: mmY, w: mmW, h: mmH, scale, offWorldX, offWorldY };

            ctx.save();
            roundRectPath(ctx, mmX, mmY, mmW, mmH, 8);
            ctx.fillStyle = "rgba(24, 26, 32, 0.94)";
            ctx.fill();
            ctx.strokeStyle = "#353b4a";
            ctx.lineWidth = 1;
            ctx.stroke();
            ctx.clip();

            for (const p of treeScene.placed) {
                const px = offWorldX + p.x * scale;
                const py = offWorldY + p.y * scale;
                const pw = Math.max(3, TREE_CARD_W * scale);
                const ph = Math.max(2, TREE_CARD_H * scale);
                ctx.fillStyle = treeScene.exportRangeIds.has(p.item.id) ? "#3b82f6" : "#475569";
                ctx.fillRect(px, py, pw, ph);
            }

            // Current Viewport Box on Minimap
            const vpWorldX = -camX / treeZoom;
            const vpWorldY = -camY / treeZoom;
            const vpWorldW = cssW / treeZoom;
            const vpWorldH = cssH / treeZoom;
            ctx.strokeStyle = "#ffffff";
            ctx.lineWidth = 1.4;
            ctx.strokeRect(
                offWorldX + vpWorldX * scale,
                offWorldY + vpWorldY * scale,
                vpWorldW * scale,
                vpWorldH * scale
            );
            ctx.restore();
        } else {
            minimapRect = null;
        }

        // Keep animating smoothly while hover video or selection pulse is active
        if ((hoverVidClipId || pulseActive) && !disposed && currentView === "tree") {
            requestCanvasDraw();
        }
    }

    function getTreeWorldBounds() {
        if (!treeScene.placed.length) return { minX: 0, minY: 0, maxX: 0, maxY: 0, width: 0, height: 0 };
        let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
        for (const p of treeScene.placed) {
            if (p.x < minX) minX = p.x;
            if (p.y < minY) minY = p.y;
            if (p.x + TREE_CARD_W > maxX) maxX = p.x + TREE_CARD_W;
            if (p.y + TREE_CARD_H > maxY) maxY = p.y + TREE_CARD_H;
        }
        return { minX, minY, maxX, maxY, width: maxX - minX, height: maxY - minY };
    }

    const SNAP_MARGIN = 28;
    const MAGNET_ZONE = 18;
    let velX = 0;
    let velY = 0;
    let lastPanClientX = 0;
    let lastPanClientY = 0;
    let lastPanTime = 0;
    let physicsRafId = null;
    let camAnim = null;

    function stopCameraPhysics() {
        if (physicsRafId != null && typeof cancelAnimationFrame === "function") {
            cancelAnimationFrame(physicsRafId);
        }
        physicsRafId = null;
        camAnim = null;
        velX = 0;
        velY = 0;
    }

    function getCameraSnapRange(zoomVal = treeZoom) {
        if (!treeScene.placed.length) return { minX: 0, maxX: 0, minY: 0, maxY: 0 };
        const { w: cssW, h: cssH } = getCanvasCssSize();
        const b = getTreeWorldBounds();
        const scaledW = b.width * zoomVal;
        const scaledH = b.height * zoomVal;

        let minX, maxX;
        if (scaledW + SNAP_MARGIN * 2 <= cssW) {
            minX = maxX = SNAP_MARGIN - b.minX * zoomVal;
        } else {
            minX = cssW - SNAP_MARGIN - b.maxX * zoomVal;
            maxX = SNAP_MARGIN - b.minX * zoomVal;
        }

        let minY, maxY;
        if (scaledH + SNAP_MARGIN * 2 <= cssH) {
            minY = maxY = SNAP_MARGIN - b.minY * zoomVal;
        } else {
            minY = cssH - SNAP_MARGIN - b.maxY * zoomVal;
            maxY = SNAP_MARGIN - b.minY * zoomVal;
        }
        return { minX, maxX, minY, maxY };
    }

    // Apple UIScrollView-exact hyperbolic rubber-band curve (zero janky hitch!)
    function iosRubberBand(overscroll, dim) {
        const c = 0.55;
        const abs = Math.abs(overscroll);
        const damped = (1.0 - (1.0 / ((abs * c / Math.max(120, dim)) + 1.0))) * Math.max(120, dim);
        return overscroll < 0 ? -damped : damped;
    }

    function applyMagneticDrag(rawVal, minVal, maxVal, viewportDim = 600) {
        if (rawVal < minVal) {
            return minVal + iosRubberBand(rawVal - minVal, viewportDim);
        }
        if (rawVal > maxVal) {
            return maxVal + iosRubberBand(rawVal - maxVal, viewportDim);
        }
        return rawVal;
    }

    function clampCamera() {
        if (!treeScene.placed.length) return;
        const r = getCameraSnapRange();
        camX = Math.max(r.minX, Math.min(r.maxX, camX));
        camY = Math.max(r.minY, Math.min(r.maxY, camY));
    }

    function animateCameraTo(targetX, targetY, targetZoom = treeZoom, durationMs = 200) {
        stopCameraPhysics();
        if (typeof requestAnimationFrame !== "function" || typeof performance === "undefined") {
            camX = targetX;
            camY = targetY;
            treeZoom = targetZoom;
            zoomResetBtn.innerText = `${Math.round(treeZoom * 100)}%`;
            requestCanvasDraw();
            return;
        }
        camAnim = {
            startX: camX,
            startY: camY,
            startZoom: treeZoom,
            targetX,
            targetY,
            targetZoom,
            startTime: performance.now(),
            duration: durationMs,
        };
        const step = (now) => {
            if (disposed || !camAnim) {
                physicsRafId = null;
                return;
            }
            const t = Math.min(1, (now - camAnim.startTime) / camAnim.duration);
            const ease = 1 - Math.pow(1 - t, 3); // Smooth ease-out cubic
            camX = camAnim.startX + (camAnim.targetX - camAnim.startX) * ease;
            camY = camAnim.startY + (camAnim.targetY - camAnim.startY) * ease;
            treeZoom = camAnim.startZoom + (camAnim.targetZoom - camAnim.startZoom) * ease;
            zoomResetBtn.innerText = `${Math.round(treeZoom * 100)}%`;
            requestCanvasDraw();
            if (t < 1) {
                physicsRafId = requestAnimationFrame(step);
            } else {
                camX = camAnim.targetX;
                camY = camAnim.targetY;
                treeZoom = camAnim.targetZoom;
                zoomResetBtn.innerText = `${Math.round(treeZoom * 100)}%`;
                camAnim = null;
                physicsRafId = null;
                requestCanvasDraw();
            }
        };
        physicsRafId = requestAnimationFrame(step);
    }

    // True dt-independent iOS UIScrollView deceleration + critically-damped spring physics
    // Butter-smooth at 60Hz, 120Hz, 144Hz, and 240Hz!
    function startInertiaAndMagneticSnap() {
        if (typeof requestAnimationFrame !== "function" || typeof performance === "undefined") {
            clampCamera();
            requestCanvasDraw();
            return;
        }
        if (physicsRafId != null) cancelAnimationFrame(physicsRafId);
        camAnim = null;

        let lastTs = performance.now();
        const TAU = 0.325;        // Apple UIScrollView normal deceleration time constant (seconds)
        const SPRING_K = 260;     // Critically damped spring stiffness
        const SPRING_C = 32;      // Damping (~2 * sqrt(260) => zero ugly overshoot!)

        const tick = (now) => {
            if (disposed || isPanningCanvas) {
                physicsRafId = null;
                return;
            }
            const dt = Math.min(0.04, Math.max(0.001, (now - lastTs) / 1000));
            lastTs = now;

            const r = getCameraSnapRange();
            const rowPitchPx = (TREE_CARD_H + TREE_ROW_GAP) * treeZoom;
            const colPitchPx = (TREE_CARD_W + TREE_COL_GAP) * treeZoom;

            // 1. Exponential velocity decay (px/sec)
            const decay = Math.exp(-dt / TAU);
            velX *= decay;
            velY *= decay;

            // 2. Compute smooth magnetic target when overscrolled or coasting gently near a swimlane
            let targetX = null;
            if (camX < r.minX) targetX = r.minX;
            else if (camX > r.maxX) targetX = r.maxX;
            else if (Math.abs(velX) < 110) {
                if (Math.abs(camX - r.minX) < MAGNET_ZONE) targetX = r.minX;
                else if (Math.abs(camX - r.maxX) < MAGNET_ZONE) targetX = r.maxX;
                else if (colPitchPx > 40) {
                    const colIdx = Math.round((r.maxX - camX) / colPitchPx);
                    const colTarget = Math.max(r.minX, Math.min(r.maxX, r.maxX - colIdx * colPitchPx));
                    if (Math.abs(camX - colTarget) < 28) targetX = colTarget;
                }
            }

            let targetY = null;
            if (camY < r.minY) targetY = r.minY;
            else if (camY > r.maxY) targetY = r.maxY;
            else if (Math.abs(velY) < 120) {
                if (Math.abs(camY - r.minY) < MAGNET_ZONE) targetY = r.minY;
                else if (Math.abs(camY - r.maxY) < MAGNET_ZONE) targetY = r.maxY;
                else if (rowPitchPx > 40) {
                    const rowIdx = Math.round((r.maxY - camY) / rowPitchPx);
                    const rowTarget = Math.max(r.minY, Math.min(r.maxY, r.maxY - rowIdx * rowPitchPx));
                    if (Math.abs(camY - rowTarget) < rowPitchPx * 0.34) targetY = rowTarget;
                }
            }

            // 3. Critically-damped spring integration when pulling to target, else pure iOS coasting
            if (targetX !== null) {
                const forceX = SPRING_K * (targetX - camX) - SPRING_C * velX;
                velX += forceX * dt;
            }
            if (targetY !== null) {
                const forceY = SPRING_K * (targetY - camY) - SPRING_C * velY;
                velY += forceY * dt;
            }

            camX += velX * dt;
            camY += velY * dt;

            requestCanvasDraw();

            const errX = targetX !== null ? Math.abs(targetX - camX) : 0;
            const errY = targetY !== null ? Math.abs(targetY - camY) : 0;
            const speed = Math.hypot(velX, velY);
            if (speed > 4 || errX > 0.35 || errY > 0.35) {
                physicsRafId = requestAnimationFrame(tick);
            } else {
                if (targetX !== null) camX = targetX;
                if (targetY !== null) camY = targetY;
                velX = 0;
                velY = 0;
                physicsRafId = null;
                requestCanvasDraw();
            }
        };
        physicsRafId = requestAnimationFrame(tick);
    }

    function centerCanvasOnActive(resetZoom = false, animate = true) {
        const targetZoom = resetZoom ? 1.0 : treeZoom;
        const { w: cssW, h: cssH } = getCanvasCssSize();
        const target = treeScene.placed.find(p => p.item.id === treeScene.currentSelection) ||
            treeScene.placed.find(p => p.item.id === treeScene.latestActiveId) ||
            treeScene.placed[0];
        let tx = 0, ty = 0;
        if (target) {
            const r = getCameraSnapRange(targetZoom);
            tx = cssW * 0.58 - (target.x + TREE_CARD_W / 2) * targetZoom;
            ty = cssH * 0.46 - (target.y + TREE_CARD_H / 2) * targetZoom;
            tx = Math.max(r.minX, Math.min(r.maxX, tx));
            ty = Math.max(r.minY, Math.min(r.maxY, ty));
        }
        if (animate) {
            animateCameraTo(tx, ty, targetZoom, 210);
        } else {
            stopCameraPhysics();
            treeZoom = targetZoom;
            camX = tx;
            camY = ty;
            zoomResetBtn.innerText = `${Math.round(treeZoom * 100)}%`;
            requestCanvasDraw();
        }
    }

    function fitTreeToViewport() {
        if (!treeScene.placed.length) return;
        const { w: cssW, h: cssH } = getCanvasCssSize();
        const b = getTreeWorldBounds();
        const pad = 32;
        const fitX = (cssW - pad * 2) / Math.max(1, b.width);
        const fitY = (cssH - pad * 2) / Math.max(1, b.height);
        const targetZoom = Math.max(0.35, Math.min(1.05, +Math.min(fitX, fitY).toFixed(2)));
        const tx = (cssW - b.width * targetZoom) / 2 - b.minX * targetZoom;
        const ty = (cssH - b.height * targetZoom) / 2 - b.minY * targetZoom;
        animateCameraTo(tx, ty, targetZoom, 220);
    }

    function ensureActiveTargetVisible() {
        const target = treeScene.placed.find(p => p.item.id === treeScene.currentSelection) ||
            treeScene.placed.find(p => p.item.id === treeScene.latestActiveId) ||
            treeScene.placed[0];
        if (!target) return;
        const { w: cssW, h: cssH } = getCanvasCssSize();
        const sx = camX + target.x * treeZoom;
        const sy = camY + target.y * treeZoom;
        const sw = TREE_CARD_W * treeZoom;
        const sh = TREE_CARD_H * treeZoom;
        const outOfView = (sx + sw < 40) || (sx > cssW - 40) || (sy + sh < 40) || (sy > cssH - 40);
        if (outOfView) {
            centerCanvasOnActive(false, true);
        } else {
            clampCamera();
            requestCanvasDraw();
        }
    }

    // Liquid spring-smoothed zoom (accumulates wheel target, interpolates smoothly at any Hz)
    let zoomAnimTarget = null;
    function applyTreeZoom(newZoom, anchorLocalX = null, anchorLocalY = null, instant = false) {
        const clamped = Math.max(0.35, Math.min(1.5, +newZoom.toFixed(3)));
        const { w: cssW, h: cssH } = getCanvasCssSize();
        let ax = anchorLocalX;
        let ay = anchorLocalY;
        if (ax == null || ay == null) {
            const activeEntry = treeScene.placed.find(p => p.item.id === treeScene.currentSelection) ||
                treeScene.placed.find(p => p.item.id === treeScene.latestActiveId) ||
                treeScene.placed[0];
            if (activeEntry) {
                ax = camX + (activeEntry.x + TREE_CARD_W / 2) * treeZoom;
                ay = camY + (activeEntry.y + TREE_CARD_H / 2) * treeZoom;
                ax = Math.max(60, Math.min(cssW - 60, ax));
                ay = Math.max(60, Math.min(cssH - 60, ay));
            } else {
                ax = cssW / 2;
                ay = cssH / 2;
            }
        }
        if (instant || typeof requestAnimationFrame !== "function" || typeof performance === "undefined") {
            stopCameraPhysics();
            const wx = (ax - camX) / treeZoom;
            const wy = (ay - camY) / treeZoom;
            treeZoom = clamped;
            camX = ax - wx * treeZoom;
            camY = ay - wy * treeZoom;
            zoomResetBtn.innerText = `${Math.round(treeZoom * 100)}%`;
            requestCanvasDraw();
            return;
        }
        const worldX = (ax - camX) / treeZoom;
        const worldY = (ay - camY) / treeZoom;
        zoomAnimTarget = { zoom: clamped, ax, ay, worldX, worldY };
        if (physicsRafId != null) cancelAnimationFrame(physicsRafId);
        camAnim = null;
        velX = 0;
        velY = 0;
        let lastTs = performance.now();
        const tickZoom = (now) => {
            if (disposed || isPanningCanvas || !zoomAnimTarget) {
                physicsRafId = null;
                return;
            }
            const dt = Math.min(0.04, Math.max(0.001, (now - lastTs) / 1000));
            lastTs = now;
            const alpha = 1 - Math.exp(-dt * 18); // Liquid spring convergence
            treeZoom += (zoomAnimTarget.zoom - treeZoom) * alpha;
            camX = zoomAnimTarget.ax - zoomAnimTarget.worldX * treeZoom;
            camY = zoomAnimTarget.ay - zoomAnimTarget.worldY * treeZoom;
            zoomResetBtn.innerText = `${Math.round(treeZoom * 100)}%`;
            requestCanvasDraw();
            if (Math.abs(zoomAnimTarget.zoom - treeZoom) > 0.002) {
                physicsRafId = requestAnimationFrame(tickZoom);
            } else {
                treeZoom = zoomAnimTarget.zoom;
                camX = zoomAnimTarget.ax - zoomAnimTarget.worldX * treeZoom;
                camY = zoomAnimTarget.ay - zoomAnimTarget.worldY * treeZoom;
                zoomResetBtn.innerText = `${Math.round(treeZoom * 100)}%`;
                zoomAnimTarget = null;
                physicsRafId = null;
                startInertiaAndMagneticSnap();
            }
        };
        physicsRafId = requestAnimationFrame(tickZoom);
    }

    focusActiveHudBtn.onclick = (e) => { e?.stopPropagation?.(); centerCanvasOnActive(true); };
    fitAllHudBtn.onclick = (e) => { e?.stopPropagation?.(); fitTreeToViewport(); };
    zoomOutBtn.onclick = (e) => { e?.stopPropagation?.(); applyTreeZoom(treeZoom - 0.15); };
    zoomInBtn.onclick = (e) => { e?.stopPropagation?.(); applyTreeZoom(treeZoom + 0.15); };
    zoomResetBtn.onclick = (e) => { e?.stopPropagation?.(); centerCanvasOnActive(true); };
    canvasHud.appendChild(focusActiveHudBtn);
    canvasHud.appendChild(fitAllHudBtn);
    canvasHud.appendChild(hudSep);
    zoomGroup.appendChild(zoomOutBtn);
    zoomGroup.appendChild(zoomResetBtn);
    zoomGroup.appendChild(zoomInBtn);
    canvasHud.appendChild(zoomGroup);
    ["pointerdown", "mousedown", "wheel"].forEach(evtName => {
        canvasHud.addEventListener(evtName, (e) => e?.stopPropagation?.());
    });
    canvasStage.appendChild(canvasHud);

    function eventToCanvasCoords(e) {
        const rect = treeCanvas.getBoundingClientRect?.() || { left: 0, top: 0, width: 780, height: 560 };
        const { w: cssW, h: cssH } = getCanvasCssSize();
        const scaleX = rect.width ? (cssW / rect.width) : 1;
        const scaleY = rect.height ? (cssH / rect.height) : 1;
        const localX = (e.clientX - rect.left) * scaleX;
        const localY = (e.clientY - rect.top) * scaleY;
        return {
            localX,
            localY,
            worldX: (localX - camX) / treeZoom,
            worldY: (localY - camY) / treeZoom,
        };
    }

    // Block ComfyUI LiteGraph PointerEvents so dragging/clicking inside the tree NEVER moves the outer node!
    ["pointerdown", "pointermove", "pointerup"].forEach(evtName => {
        treeCanvas.addEventListener(evtName, (e) => e?.stopPropagation?.());
    });

    function jumpCameraFromMinimap(localX, localY) {
        if (!minimapRect) return;
        const { w: cssW, h: cssH } = getCanvasCssSize();
        const worldX = (localX - minimapRect.offWorldX) / minimapRect.scale;
        const worldY = (localY - minimapRect.offWorldY) / minimapRect.scale;
        camX = cssW / 2 - worldX * treeZoom;
        camY = cssH / 2 - worldY * treeZoom;
        clampCamera();
        requestCanvasDraw();
    }

    function isInsideMinimap(localX, localY) {
        return Boolean(
            minimapRect &&
            localX >= minimapRect.x && localX <= minimapRect.x + minimapRect.w &&
            localY >= minimapRect.y && localY <= minimapRect.y + minimapRect.h
        );
    }

    treeCanvas.addEventListener("mousedown", (e) => {
        e?.stopPropagation?.();
        treeCanvas.focus?.();
        if (projectPopoverOpen) {
            projectPopoverOpen = false;
            projPopover.style.display = "none";
            projTriggerBtn.className = "minimax-proj-trigger";
        }
        if (e.button !== 0 && e.button !== 1) return;
        stopCameraPhysics();
        const { localX, localY } = eventToCanvasCoords(e);
        if (isInsideMinimap(localX, localY)) {
            isDraggingMinimap = true;
            stopCanvasHoverVideo();
            jumpCameraFromMinimap(localX, localY);
            treeCanvas.style.cursor = "crosshair";
            return;
        }
        isPanningCanvas = true;
        pointerMovedDist = 0;
        panStartClientX = e.clientX;
        panStartClientY = e.clientY;
        lastPanClientX = e.clientX;
        lastPanClientY = e.clientY;
        lastPanTime = typeof performance !== "undefined" ? performance.now() : Date.now();
        panOriginCamX = camX;
        panOriginCamY = camY;
        treeCanvas.style.cursor = "grabbing";
    });

    treeCanvas.addEventListener("mousemove", (e) => {
        e?.stopPropagation?.();
        if (isDraggingMinimap) {
            const { localX, localY } = eventToCanvasCoords(e);
            jumpCameraFromMinimap(localX, localY);
            return;
        }
        if (isPanningCanvas) {
            const dx = e.clientX - panStartClientX;
            const dy = e.clientY - panStartClientY;
            pointerMovedDist = Math.hypot(dx, dy);
            if (pointerMovedDist > 4) {
                stopCanvasHoverVideo();
                const rect = treeCanvas.getBoundingClientRect?.();
                const { w: cssW, h: cssH } = getCanvasCssSize();
                const sx = rect && rect.width ? (cssW / rect.width) : 1;
                const sy = rect && rect.height ? (cssH / rect.height) : 1;

                const now = typeof performance !== "undefined" ? performance.now() : Date.now();
                const dtSec = Math.max(0.006, (now - lastPanTime) / 1000);
                const stepX = (e.clientX - lastPanClientX) * sx;
                const stepY = (e.clientY - lastPanClientY) * sy;
                // Smooth EMA velocity in px/sec (clamped for natural iOS flick feel)
                const instVx = Math.max(-2800, Math.min(2800, stepX / dtSec));
                const instVy = Math.max(-2800, Math.min(2800, stepY / dtSec));
                velX = velX * 0.35 + instVx * 0.65;
                velY = velY * 0.35 + instVy * 0.65;
                lastPanClientX = e.clientX;
                lastPanClientY = e.clientY;
                lastPanTime = now;

                const r = getCameraSnapRange();
                // Pure 1:1 finger-locked drag with subtle axis stabilization & iOS hyperbolic rubber-band
                let effDx = dx * sx;
                let effDy = dy * sy;
                const absDx = Math.abs(effDx);
                const absDy = Math.abs(effDy);
                if (absDx > absDy * 1.6 && absDy < 20) {
                    effDy *= 0.2;
                    velY *= 0.3;
                } else if (absDy > absDx * 1.6 && absDx < 20) {
                    effDx *= 0.25;
                    velX *= 0.3;
                }
                camX = applyMagneticDrag(panOriginCamX + effDx, r.minX, r.maxX, cssW);
                camY = applyMagneticDrag(panOriginCamY + effDy, r.minY, r.maxY, cssH);
                requestCanvasDraw();
            }
            return;
        }
        const { worldX, worldY } = eventToCanvasCoords(e);
        const hit = hitTestCanvas(worldX, worldY);
        const nextCardId = hit?.entry?.item?.id || null;
        const prevKey = `${hoveredCardId}|${hoveredAction?.kind}`;
        hoveredCardId = nextCardId;
        hoveredAction = hit;
        treeCanvas.style.cursor = hit ? "pointer" : "grab";
        if (hit && hit.entry) {
            scheduleCanvasHoverVideo(hit.entry);
        } else {
            stopCanvasHoverVideo();
        }
        if (`${hoveredCardId}|${hoveredAction?.kind}` !== prevKey) {
            requestCanvasDraw();
        }
    });

    const handleCanvasPointerUp = async (e) => {
        if (!isPanningCanvas) return;
        isPanningCanvas = false;
        treeCanvas.style.cursor = "grab";
        if (pointerMovedDist > 6) {
            startInertiaAndMagneticSnap();
            return;
        }

        const { worldX, worldY } = eventToCanvasCoords(e);
        const hit = hitTestCanvas(worldX, worldY);
        if (!hit) return;

        const clip = hit.entry.item.clip;
        if (hit.kind === "collapse") {
            if (collapsedNodes.has(clip.clip_id)) collapsedNodes.delete(clip.clip_id);
            else collapsedNodes.add(clip.clip_id);
            loadClips();
        } else if (hit.kind === "pin") {
            const isStartNode = treeScene.hasValidCustomStart && treeScene.customStartId === clip.clip_id;
            if (exportStartWidget) {
                exportStartWidget.value = isStartNode ? "" : clip.clip_id;
                exportStartWidget.callback?.(exportStartWidget.value);
            }
            triggerSelectionPulse(clip.clip_id);
            showCanvasToast(isStartNode ? t("toastRestoreFullChain") : t("toastSetExportStart", { tag: clip.shot_tag || clip.clip_id.slice(-6) }));
            loadClips();
        } else if (hit.kind === "detail") {
            stopCanvasHoverVideo();
            openVideoModal(clip, treeScene.projectName);
        } else if (hit.kind === "delete") {
            stopCanvasHoverVideo();
            const ok = confirm(t("confirmDeleteClip", { tag: clip.shot_tag || clip.clip_id }));
            if (!ok) return;
            try {
                const resp = await api.fetchApi("/minimax/clip_bin/delete", {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({ project: treeScene.projectName, clip_id: clip.clip_id })
                });
                if (resp.ok && (await resp.json()).success) {
                    if (treeScene.currentSelection === clip.clip_id && selectionWidget) {
                        selectionWidget.value = "latest";
                        selectionWidget.callback?.(selectionWidget.value);
                        updateSelectionDisplay("latest");
                    }
                    showCanvasToast(t("toastDeleted", { tag: clip.shot_tag || clip.clip_id.slice(-6) }));
                    loadClips();
                }
            } catch (err) {
                console.error("[Clip Bin] Failed to delete clip from canvas:", err);
            }
        } else if (hit.kind === "star") {
            try {
                const resp = await api.fetchApi("/minimax/clip_bin/rate", {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({ project: treeScene.projectName, clip_id: clip.clip_id, rating: hit.star })
                });
                if (resp.ok) {
                    clip.rating = hit.star;
                    showCanvasToast(t("toastRated", { tag: clip.shot_tag || t("shotFallback"), star: hit.star }));
                    requestCanvasDraw();
                }
            } catch (err) {
                console.error("[Clip Bin] Failed to update rating from canvas:", err);
            }
        } else if (hit.kind === "card") {
            if (selectionWidget) {
                selectionWidget.value = clip.clip_id;
                selectionWidget.callback?.(selectionWidget.value);
            }
            updateSelectionDisplay(clip.shot_tag ? `${clip.shot_tag} (${clip.clip_id.slice(-8)})` : clip.clip_id);
            triggerSelectionPulse(clip.clip_id);
            showCanvasToast(t("toastSelected", { tag: clip.shot_tag || clip.clip_id.slice(-6) }));
            loadClips();
        }
    };

    const onWindowMouseUp = () => {
        if (isDraggingMinimap) {
            isDraggingMinimap = false;
            treeCanvas.style.cursor = "grab";
            return;
        }
        if (!isPanningCanvas) return;
        isPanningCanvas = false;
        treeCanvas.style.cursor = "grab";
        startInertiaAndMagneticSnap();
    };
    window.addEventListener("mouseup", onWindowMouseUp);

    treeCanvas.addEventListener("mouseup", (e) => {
        e?.stopPropagation?.();
        if (isDraggingMinimap) {
            isDraggingMinimap = false;
            treeCanvas.style.cursor = "grab";
            return;
        }
        handleCanvasPointerUp(e);
    });

    // Keyboard navigation when canvas is focused: ← Parent, → Child, ↑/↓ Siblings, Space Detail, F Focus
    treeCanvas.addEventListener("keydown", (e) => {
        if (currentView !== "tree" || !treeScene.placed.length) return;
        const activeEntry = treeScene.placed.find(p => p.item.id === treeScene.currentSelection) ||
            treeScene.placed.find(p => p.item.id === treeScene.latestActiveId) ||
            treeScene.placed[0];
        if (!activeEntry) return;
        const curItem = activeEntry.item;
        let nextItem = null;
        if (e.key === "ArrowLeft" && curItem.parent) {
            nextItem = curItem.parent;
        } else if (e.key === "ArrowRight" && curItem.children?.length > 0) {
            nextItem = curItem.children[0];
        } else if (e.key === "ArrowUp" || e.key === "ArrowDown") {
            const siblings = curItem.parent ? curItem.parent.children : treeScene.placed.filter(p => !p.item.parent).map(p => p.item);
            const idx = siblings.findIndex(s => s.id === curItem.id);
            if (idx >= 0) {
                const targetIdx = e.key === "ArrowUp" ? idx - 1 : idx + 1;
                if (targetIdx >= 0 && targetIdx < siblings.length) nextItem = siblings[targetIdx];
            }
        } else if (e.key === " " || e.key === "Enter") {
            e.preventDefault?.();
            e.stopPropagation?.();
            stopCanvasHoverVideo();
            openVideoModal(curItem.clip, treeScene.projectName);
            return;
        } else if (e.key === "f" || e.key === "F") {
            e.preventDefault?.();
            e.stopPropagation?.();
            centerCanvasOnActive(true, true);
            return;
        }
        if (nextItem) {
            e.preventDefault?.();
            e.stopPropagation?.();
            if (selectionWidget) {
                selectionWidget.value = nextItem.id;
                selectionWidget.callback?.(nextItem.id);
            }
            triggerSelectionPulse(nextItem.id);
            showCanvasToast(t("toastSelected", { tag: nextItem.clip.shot_tag || nextItem.id.slice(-6) }));
            loadClips();
        }
    });
    treeCanvas.addEventListener("mouseleave", () => {
        hoveredCardId = null;
        hoveredAction = null;
        stopCanvasHoverVideo();
        if (!isPanningCanvas) requestCanvasDraw();
    });
    treeCanvas.addEventListener("dblclick", (e) => {
        e?.stopPropagation?.();
        const { worldX, worldY } = eventToCanvasCoords(e);
        const hit = hitTestCanvas(worldX, worldY);
        if (hit && hit.entry) {
            stopCanvasHoverVideo();
            openVideoModal(hit.entry.item.clip, treeScene.projectName);
        }
    });
    treeCanvas.addEventListener("wheel", (e) => {
        e?.preventDefault?.();
        e?.stopPropagation?.();
        stopCanvasHoverVideo();
        const { localX, localY, worldX, worldY } = eventToCanvasCoords(e);
        const hit = hitTestCanvas(worldX, worldY);
        let ax = localX;
        let ay = localY;
        if (hit && hit.entry) {
            ax = camX + (hit.entry.x + TREE_CARD_W / 2) * treeZoom;
            ay = camY + (hit.entry.y + TREE_CARD_H / 2) * treeZoom;
        }
        const baseZ = zoomAnimTarget ? zoomAnimTarget.zoom : treeZoom;
        const factor = e.deltaY < 0 ? 1.12 : (1 / 1.12);
        applyTreeZoom(baseZ * factor, ax, ay);
    }, { passive: false });

    let resizeObserver = null;
    if (typeof ResizeObserver !== "undefined") {
        resizeObserver = new ResizeObserver(() => requestCanvasDraw());
        resizeObserver.observe(treeContainer);
    }

    // Clicking anywhere on canvas closes project popover cleanly
    canvasStage.addEventListener("mousedown", () => {
        if (projectPopoverOpen) {
            projectPopoverOpen = false;
            projPopover.style.display = "none";
            projTriggerBtn.className = "minimax-proj-trigger";
        }
    });

    container.appendChild(canvasStage);

    function clearHoverPreview() {
        stopCanvasHoverVideo();
    }

    function switchView(mode) {
        currentView = mode;
        if (!node.properties) node.properties = {};
        node.properties.clip_bin_view = mode;
        if (viewModeWidget) {
            viewModeWidget.value = mode === "tree" ? "Tree (关系树)" : "Deck (卡片流)";
            viewModeWidget.callback?.(viewModeWidget.value);
        }
        deckBtn.className = "minimax-view-btn" + (mode === "deck" ? " active" : "");
        treeBtn.className = "minimax-view-btn" + (mode === "tree" ? " active" : "");
        deck.style.display = mode === "deck" ? "flex" : "none";
        treeContainer.style.display = mode === "tree" ? "block" : "none";
        canvasHud.style.display = mode === "tree" ? "inline-flex" : "none";
        focusPathBtn.style.display = mode === "tree" ? "flex" : "none";

        if (mode === "tree" && node.size[0] < 960) {
            node.setSize([Math.max(node.size[0], 1060), Math.max(node.size[1], 620)]);
        }
        loadClips();
    }
    deckBtn.onclick = (e) => { e?.stopPropagation?.(); switchView("deck"); };
    treeBtn.onclick = (e) => { e?.stopPropagation?.(); switchView("tree"); };

    // Footer bar with quick selection reset pills
    const footer = document.createElement("div");
    footer.className = "minimax-clip-bin-footer";
    const selectionInfo = document.createElement("div");
    selectionInfo.className = "minimax-clip-bin-selection-info";
    selectionInfo.innerHTML = `${escapeHTML(t("selectedClipPrefix"))}: <span class="minimax-clip-bin-selected-target">${escapeHTML(selectionWidget?.value || "latest")}</span>`;

    const quickPicks = document.createElement("div");
    quickPicks.className = "minimax-footer-quick-picks";
    const clearStartBtn = document.createElement("button");
    clearStartBtn.className = "minimax-quick-pill";
    clearStartBtn.innerText = t("clearStartBtn");
    clearStartBtn.title = t("clearStartTitle");
    clearStartBtn.style.display = "none";
    footerControlsReady = true;
    clearStartBtn.onclick = (e) => {
        e?.stopPropagation?.();
        if (exportStartWidget) {
            exportStartWidget.value = "";
            exportStartWidget.callback?.("");
        }
        loadClips();
    };
    quickPicks.appendChild(clearStartBtn);

    let isExportSubmitting = false;
    let lastExportLabel = t("exportOnlyBtn");
    let lastExportTitle = t("exportOnlyTitleDefault");
    let lastExportEnabled = false;

    function applyExportButtonState() {
        if (isExportSubmitting) return;
        exportOnlyBtn.disabled = !lastExportEnabled;
        exportOnlyBtn.innerText = lastExportLabel;
        exportOnlyBtn.title = lastExportTitle;
    }

    const exportOnlyBtn = document.createElement("button");
    exportOnlyBtn.className = "minimax-export-only-btn";
    exportOnlyBtn.innerText = lastExportLabel;
    exportOnlyBtn.title = lastExportTitle;
    exportOnlyBtn.disabled = true;
    exportOnlyBtn.onclick = async (e) => {
        e?.stopPropagation?.();
        if (exportOnlyBtn.disabled || isExportSubmitting) return;
        isExportSubmitting = true;
        exportOnlyBtn.disabled = true;
        exportOnlyBtn.innerText = t("exportSubmitting");
        try {
            const res = await runLineageExportOnly(node);
            if (res.ok) {
                exportOnlyBtn.innerText = t("exportQueued");
                setTimeout(() => {
                    isExportSubmitting = false;
                    applyExportButtonState();
                }, 1500);
            } else {
                const msg = res.reason === "no_lineage_decoder"
                    ? t("exportNoDecoderTitle")
                    : t("exportNoGraphTitle");
                exportOnlyBtn.innerText = t("exportNoDecoder");
                exportOnlyBtn.title = msg;
                setTimeout(() => {
                    isExportSubmitting = false;
                    applyExportButtonState();
                }, 2200);
            }
        } catch (err) {
            console.error("[Clip Bin] Export-only queue failed:", err);
            exportOnlyBtn.innerText = t("exportFailed");
            setTimeout(() => {
                isExportSubmitting = false;
                applyExportButtonState();
            }, 2000);
        }
    };
    quickPicks.appendChild(exportOnlyBtn);

    function syncFooterAndExportState(allClips, currentSelection) {
        const normalizedSel = String(currentSelection || "").trim().toLowerCase();
        const isForceInit = String(modeWidget?.value || "").startsWith("Force Initial");
        const isInitialSel = isForceInit || normalizedSel === "initial";

        const byId = new Map();
        (allClips || []).forEach(c => {
            if (c && c.clip_id) byId.set(c.clip_id, c);
        });

        const pathClips = [];
        if (!isInitialSel && allClips && allClips.length > 0) {
            const isLatestSel = ["latest", "auto", "", "0", "default"].includes(normalizedSel);
            let cur = byId.get(currentSelection);
            if (!cur && isLatestSel) {
                cur = allClips[0];
            }
            const seen = new Set();
            while (cur && !seen.has(cur.clip_id)) {
                seen.add(cur.clip_id);
                pathClips.push(cur);
                cur = cur.parent_clip_id ? byId.get(cur.parent_clip_id) : null;
            }
            pathClips.reverse();
        }

        const customStartId = String(exportStartWidget?.value || "").trim();
        let rangeClips = pathClips;
        let hasValidCustomStart = false;
        if (customStartId && pathClips.length > 0) {
            const sIdx = pathClips.findIndex(c => c.clip_id === customStartId);
            if (sIdx >= 0) {
                rangeClips = pathClips.slice(sIdx);
                hasValidCustomStart = true;
            } else if (exportStartWidget) {
                exportStartWidget.value = "";
            }
        }

        clearStartBtn.style.display = hasValidCustomStart ? "inline-flex" : "none";

        if (rangeClips.length > 0) {
            const tags = rangeClips.map(c => escapeHTML(c.shot_tag || c.clip_id.slice(-6)));
            const chainLabel = tags.length <= 5 ? tags.join(" → ") : `${tags[0]} → … → ${tags[tags.length - 1]}`;
            const approxFrames = rangeClips.reduce((acc, c, i) => {
                const f = Number(c.frames || 124);
                const lf = c.latent_frames != null ? Number(c.latent_frames) : null;
                const alreadyCropped = lf != null && f < lf;
                const overlap = (i > 0 && !alreadyCropped) ? Number(c.minimax_prefix_frames || 22) : 0;
                return acc + Math.max(1, f - overlap);
            }, 0);
            const approxSec = (approxFrames / 24.0).toFixed(1);
            const modeTag = rangeClips.length === 1
                ? t("lineageModeSingle")
                : (hasValidCustomStart ? t("lineageModeRange") : t("lineageModeFull"));
            const statsLabel = t("lineageStats", { count: rangeClips.length, sec: approxSec });
            selectionInfo.innerHTML = `<span class="minimax-lineage-badge">${escapeHTML(modeTag)}</span> <span class="minimax-clip-bin-selected-target">${chainLabel}</span> <span class="minimax-lineage-stats">${escapeHTML(statsLabel)}</span>`;

            lastExportEnabled = true;
            lastExportLabel = rangeClips.length === 1
                ? t("exportOnlySingle")
                : t("exportOnlyMulti", { count: rangeClips.length });
            lastExportTitle = t("exportOnlyTitleActive", { mode: modeTag, count: rangeClips.length, sec: approxSec });
        } else {
            updateSelectionDisplay(isInitialSel ? t("initialSelectionLabel") : currentSelection);
            lastExportEnabled = false;
            lastExportLabel = t("exportOnlyBtn");
            lastExportTitle = isInitialSel
                ? t("exportOnlyTitleInitial")
                : t("exportOnlyTitleEmpty");
        }
        applyExportButtonState();
        return { rangeClips, hasValidCustomStart };
    }

    exportCard.appendChild(selectionInfo);
    exportCard.appendChild(quickPicks);

    // Add DOM widget to node
    const widget = node.addDOMWidget("clip_bin_gallery", "gallery", container, {
        serialize: false,
        hideOnZoom: false,
    });

    node.imgs = null;

    // Ensure spacious desktop-studio proportions
    if (isTreePickerNode) {
        if (node.size[0] < 960 || node.size[1] < 560) {
            node.setSize?.([Math.max(node.size[0], 1060), Math.max(node.size[1], 620)]);
        }
    } else if (node.size[1] > 600 && node.size[0] <= 560) {
        node.setSize?.([node.size[0] < 500 ? 540 : node.size[0], 380]);
    } else if (node.size[0] < 540) {
        node.setSize?.([540, Math.max(node.size[1], 360)]);
    }

    // Function to render stars
    function renderStars(rating, clipId, projectName, onRated) {
        const starWrap = document.createElement("div");
        starWrap.className = "minimax-clip-rating";
        for (let i = 1; i <= 5; i++) {
            const star = document.createElement("span");
            star.className = `minimax-clip-star ${i <= rating ? "filled" : "empty"}`;
            star.innerText = "★";
            star.title = t("starTitle", { star: i });
            star.onclick = async (e) => {
                e.stopPropagation();
                try {
                    const resp = await api.fetchApi("/minimax/clip_bin/rate", {
                        method: "POST",
                        headers: { "Content-Type": "application/json" },
                        body: JSON.stringify({ project: projectName, clip_id: clipId, rating: i })
                    });
                    if (resp.ok && (await resp.json()).success) {
                        const stars = starWrap.querySelectorAll(".minimax-clip-star");
                        stars.forEach((s, idx) => {
                            if (idx + 1 <= i) {
                                s.className = "minimax-clip-star filled";
                            } else {
                                s.className = "minimax-clip-star empty";
                            }
                        });
                        onRated?.(i);
                    }
                } catch (err) {
                    console.error("[Clip Bin] Failed to update rating:", err);
                }
            };
            starWrap.appendChild(star);
        }
        return starWrap;
    }

    // Function to open full-featured audio/video modal preview
    function openVideoModal(clip, projectName) {
        const existing = document.getElementById("minimax-video-modal-overlay");
        if (existing) {
            existing.closePreview?.();
            existing.remove();
        }

        const overlay = document.createElement("div");
        overlay.id = "minimax-video-modal-overlay";
        overlay.className = "minimax-video-modal-overlay";

        const modal = document.createElement("div");
        modal.className = "minimax-video-modal";

        // Modal Header
        const mHeader = document.createElement("div");
        mHeader.className = "minimax-modal-header";
        mHeader.innerHTML = `
            <div class="minimax-modal-title">
                <span class="minimax-modal-shot-title">🎬 ${escapeHTML(clip.shot_tag || "Shot")}</span>
                <span class="minimax-modal-clip-id">${escapeHTML(clip.clip_id)}</span>
            </div>
            <button class="minimax-modal-close-btn" title="${escapeHTML(t("modalCloseTitle"))}">✕</button>
        `;

        // Modal Body
        const mBody = document.createElement("div");
        mBody.className = "minimax-modal-body";

        const videoWrap = document.createElement("div");
        videoWrap.className = "minimax-modal-video-wrap";
        const video = document.createElement("video");
        video.className = "minimax-modal-video";
        video.src = clip.video_url;
        video.controls = true;
        video.autoplay = true;
        video.playsInline = true;
        videoWrap.appendChild(video);

        const metaPanel = document.createElement("div");
        metaPanel.className = "minimax-modal-meta";
        metaPanel.innerHTML = `
            <div class="minimax-modal-meta-title">${escapeHTML(t("modalMetaTitle"))}</div>
            <div class="minimax-modal-row">
                <span class="label">${escapeHTML(t("modalProjectLabel"))}</span>
                <span class="value">${escapeHTML(projectName)}</span>
            </div>
            <div class="minimax-modal-row">
                <span class="label">${escapeHTML(t("modalSpecsLabel"))}</span>
                <span class="value">${escapeHTML(t("modalSpecsValue", { frames: clip.frames || 124, sec: clip.duration_seconds || 5.2, fps: clip.fps || 24 }))}</span>
            </div>
            <div class="minimax-modal-row">
                <span class="label">${escapeHTML(t("modalCreatedLabel"))}</span>
                <span class="value">${escapeHTML(clip.created_at || t("modalUnknown"))}</span>
            </div>
            <div class="minimax-modal-row">
                <span class="label">${escapeHTML(t("modalRatingLabel"))}</span>
                <span class="value" id="minimax-modal-stars-container"></span>
            </div>
            ${clip.parent_clip_id ? `
            <div class="minimax-modal-row">
                <span class="label">${escapeHTML(t("modalParentLabel"))}</span>
                <span class="value parent-link" title="${escapeHTML(clip.parent_clip_id)}">${escapeHTML(clip.parent_clip_id)}</span>
            </div>` : ""}
            ${clip.prompt ? `
            <div class="minimax-modal-prompt-wrap">
                <div class="minimax-modal-prompt-header">
                    <div class="label">${escapeHTML(t("modalPromptLabel"))}</div>
                    <button type="button" class="minimax-modal-copy-prompt-btn" id="minimax-modal-copy-prompt-btn">${escapeHTML(t("modalCopyPromptBtn"))}</button>
                </div>
                <div class="prompt-content">${escapeHTML(clip.prompt)}</div>
            </div>` : ""}
        `;

        // Interactive rating inside modal
        const starsContainer = metaPanel.querySelector("#minimax-modal-stars-container");
        if (starsContainer) {
            starsContainer.appendChild(renderStars(clip.rating || 3, clip.clip_id, projectName));
        }

        const copyPromptBtn = metaPanel.querySelector("#minimax-modal-copy-prompt-btn");
        if (copyPromptBtn && clip.prompt) {
            let copyResetTimer = null;
            copyPromptBtn.onclick = async () => {
                let copied = false;
                try {
                    if (navigator.clipboard && window.isSecureContext) {
                        await navigator.clipboard.writeText(clip.prompt);
                        copied = true;
                    }
                } catch (_) {
                    copied = false;
                }
                if (!copied) {
                    try {
                        const ta = document.createElement("textarea");
                        ta.value = clip.prompt;
                        ta.style.position = "fixed";
                        ta.style.opacity = "0";
                        ta.style.pointerEvents = "none";
                        document.body.appendChild(ta);
                        ta.focus();
                        ta.select();
                        copied = document.execCommand("copy");
                        document.body.removeChild(ta);
                    } catch (_) {
                        copied = false;
                    }
                }
                if (copyResetTimer) clearTimeout(copyResetTimer);
                copyPromptBtn.textContent = copied ? t("modalCopyPromptDone") : t("modalCopyPromptFail");
                copyPromptBtn.classList.toggle("copied", copied);
                copyResetTimer = setTimeout(() => {
                    copyPromptBtn.textContent = t("modalCopyPromptBtn");
                    copyPromptBtn.classList.remove("copied");
                }, 1500);
            };
        }

        mBody.appendChild(videoWrap);
        mBody.appendChild(metaPanel);

        // Modal Footer
        const mFooter = document.createElement("div");
        mFooter.className = "minimax-modal-footer";

        const selectBtn = document.createElement("button");
        selectBtn.className = "minimax-modal-select-btn";
        selectBtn.innerHTML = escapeHTML(t("modalSelectBtn"));
        selectBtn.onclick = () => {
            if (selectionWidget) {
                selectionWidget.value = clip.clip_id;
                selectionWidget.callback?.(selectionWidget.value);
            }
            updateSelectionDisplay(clip.shot_tag ? `${clip.shot_tag} (${clip.clip_id.slice(-8)})` : clip.clip_id);
            closeModal();
            loadClips();
        };

        const closeBtn = document.createElement("button");
        closeBtn.className = "minimax-modal-cancel-btn";
        closeBtn.innerText = t("modalCloseBtn");
        closeBtn.onclick = closeModal;

        const modalDelBtn = document.createElement("button");
        modalDelBtn.className = "minimax-modal-delete-btn";
        modalDelBtn.innerHTML = escapeHTML(t("modalDeleteBtn"));
        modalDelBtn.onclick = async () => {
            const ok = confirm(t("confirmDeleteClip", { tag: clip.shot_tag || clip.clip_id }));
            if (!ok) return;
            try {
                const resp = await api.fetchApi("/minimax/clip_bin/delete", {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({ project: projectName, clip_id: clip.clip_id })
                });
                if (resp.ok && (await resp.json()).success) {
                    closeModal();
                    loadClips();
                }
            } catch (err) {
                console.error("[Clip Bin] Modal failed to delete clip:", err);
            }
        };

        mFooter.appendChild(modalDelBtn);
        mFooter.appendChild(selectBtn);
        mFooter.appendChild(closeBtn);

        modal.appendChild(mHeader);
        modal.appendChild(mBody);
        modal.appendChild(mFooter);
        overlay.appendChild(modal);
        document.body.appendChild(overlay);

        function closeModal() {
            video.pause();
            video.src = "";
            overlay.classList.add("closing");
            setTimeout(() => overlay.remove(), 180);
            window.removeEventListener("keydown", onKeyDown);
            closeCurrentModal = null;
        }
        closeCurrentModal = closeModal;
        overlay.closePreview = closeModal;

        function onKeyDown(e) {
            if (e.key === "Escape") {
                closeModal();
            }
        }
        window.addEventListener("keydown", onKeyDown);

        mHeader.querySelector(".minimax-modal-close-btn").onclick = closeModal;
        overlay.onclick = (e) => {
            if (e.target === overlay) closeModal();
        };
    }

    // Function to load and render clips
    let disposed = false;
    let loadVersion = 0;
    async function loadClips() {
        if (disposed) return;
        const version = ++loadVersion;
        const currentProject = projectWidget?.value || "Default_Project";
        const currentSelection = (selectionWidget?.value || "latest").trim();
        syncToolbarState();

        try {
            const res = await api.fetchApi(`/minimax/clip_bin/list?project=${encodeURIComponent(currentProject)}`);
            if (disposed || version !== loadVersion) return;
            if (!res.ok) {
                const errHtml = `<div style="padding: 12px; color: #94a3b8; font-size: 11px;">${escapeHTML(t("errBackendOffline", { status: res.status }))}</div>`;
                deck.innerHTML = errHtml;
                treeContainer.innerHTML = errHtml;
                return;
            }
            const data = await res.json();
            if (disposed || version !== loadVersion) return;
            if (Array.isArray(data.project_summaries) && data.project_summaries.length > 0) {
                projectBar.render(data.project_summaries);
                updateProjectTriggerLabel(data.project_summaries);
            } else if (Array.isArray(data.available_projects) && data.available_projects.length > 0) {
                projectBar.render(data.available_projects);
                updateProjectTriggerLabel();
            }
            const clips = data.clips || [];

            // Filter clips by rating and optional search query
            let minRating = 1;
            const rfVal = ratingFilterWidget?.value || "";
            if (rfVal.includes("⭐⭐⭐⭐⭐")) minRating = 5;
            else if (rfVal.includes("⭐⭐⭐⭐")) minRating = 4;
            else if (rfVal.includes("⭐⭐⭐")) minRating = 3;

            const filteredClips = clips.filter(c => {
                if ((c.rating || 3) < minRating) return false;
                if (!searchQuery) return true;
                const hay = `${c.shot_tag || ""} ${c.prompt || ""} ${c.clip_id || ""}`.toLowerCase();
                return hay.includes(searchQuery);
            });

            syncFooterAndExportState(filteredClips, currentSelection);

            if (currentView === "tree") {
                deck.style.display = "none";
                treeContainer.style.display = "block";
                renderTree(filteredClips, currentSelection, currentProject);
            } else {
                deck.style.display = "flex";
                treeContainer.style.display = "none";
                renderDeck(filteredClips, currentSelection, currentProject);
            }
        } catch (e) {
            console.warn("[Clip Bin] Error loading clips:", e);
        }
    }

    function renderDeck(filteredClips, currentSelection, currentProject) {
        deck.innerHTML = "";

        // Latest and a context-free root are distinct selections.
        const autoCard = document.createElement("div");
        const isAutoActive = currentSelection.toLowerCase() === "latest" || currentSelection.toLowerCase() === "auto" || currentSelection === "";
        autoCard.className = `minimax-clip-card auto-card ${isAutoActive ? "active" : ""}`;
        autoCard.innerHTML = `
            <div class="minimax-clip-thumb-wrap">
                <div class="minimax-clip-thumb-placeholder">⚡</div>
                ${isAutoActive ? `<div class="minimax-clip-active-badge">${escapeHTML(t("deckActiveBadge"))}</div>` : ""}
            </div>
            <div class="minimax-clip-body">
                <div class="minimax-clip-shot-name">${escapeHTML(t("deckAutoTitle"))}</div>
                <div class="minimax-clip-metrics">
                    <span>${escapeHTML(t("deckAutoMetrics"))}</span>
                </div>
                <div class="minimax-clip-lineage">${escapeHTML(t("deckAutoLineage"))}</div>
            </div>
        `;
        autoCard.onclick = () => {
            if (selectionWidget) {
                selectionWidget.value = "latest";
                selectionWidget.callback?.(selectionWidget.value);
            }
            updateSelectionDisplay("latest");
            loadClips();
        };
        deck.appendChild(autoCard);

        const initialCard = document.createElement("div");
        initialCard.className = "minimax-clip-card initial-card" + (currentSelection.toLowerCase() === "initial" ? " active" : "");
        initialCard.innerHTML = `<div class="minimax-clip-body"><div class="minimax-clip-shot-name">${escapeHTML(t("deckInitialTitle"))}</div><div class="minimax-clip-lineage">${escapeHTML(t("deckInitialLineage"))}</div></div>`;
        initialCard.onclick = () => {
            if (selectionWidget) {
                selectionWidget.value = "initial";
                selectionWidget.callback?.(selectionWidget.value);
            }
            updateSelectionDisplay("initial");
            loadClips();
        };
        deck.appendChild(initialCard);

        if (filteredClips.length === 0) {
            const emptyMsg = document.createElement("div");
            emptyMsg.style.cssText = "padding: 20px 10px; color: #64748b; font-size: 11px; white-space: nowrap;";
            emptyMsg.innerText = t("deckEmpty");
            deck.appendChild(emptyMsg);
            return;
        }

        filteredClips.forEach(clip => {
            const card = document.createElement("div");
            const isActive = currentSelection === clip.clip_id;
            card.className = `minimax-clip-card ${isActive ? "active" : ""}`;

            // Thumbnail
            const thumbWrap = document.createElement("div");
            thumbWrap.className = "minimax-clip-thumb-wrap";

            if (clip.thumbnail_url) {
                const img = document.createElement("img");
                img.className = "minimax-clip-thumb";
                img.src = clip.thumbnail_url;
                img.loading = "lazy";
                img.onerror = () => {
                    thumbWrap.innerHTML = `<div class="minimax-clip-thumb-placeholder">🎬</div>`;
                };
                thumbWrap.appendChild(img);
            } else {
                thumbWrap.innerHTML = `<div class="minimax-clip-thumb-placeholder">🎬</div>`;
            }

            // Video badge & play trigger
            if (clip.has_video && clip.video_url) {
                const vidBadge = document.createElement("div");
                vidBadge.className = "minimax-clip-video-badge";
                vidBadge.innerHTML = "▶ MP4";
                vidBadge.title = t("deckPlayBadgeTitle");
                vidBadge.onclick = (e) => {
                    e.stopPropagation();
                    openVideoModal(clip, currentProject);
                };
                thumbWrap.appendChild(vidBadge);

                const playOverlay = document.createElement("button");
                playOverlay.className = "minimax-clip-play-overlay";
                playOverlay.innerHTML = "▶";
                playOverlay.title = t("deckPlayTitle");
                playOverlay.onclick = (e) => {
                    e.stopPropagation();
                    openVideoModal(clip, currentProject);
                };
                thumbWrap.appendChild(playOverlay);

                // Hover-to-Play dynamic preview (muted, lightweight loop)
                let hoverVideo = null;
                let hoverTimer = null;

                card.addEventListener("mouseenter", () => {
                    hoverTimer = setTimeout(() => {
                        if (!hoverVideo) {
                            hoverVideo = document.createElement("video");
                            hoverVideo.className = "minimax-clip-hover-video";
                            hoverVideo.src = clip.video_url;
                            hoverVideo.muted = true;
                            hoverVideo.loop = true;
                            hoverVideo.playsInline = true;
                            hoverVideo.autoplay = true;
                            thumbWrap.appendChild(hoverVideo);
                        }
                        hoverVideo.play().catch(() => {});
                        hoverVideo.style.opacity = "1";
                    }, 180);
                });

                card.addEventListener("mouseleave", () => {
                    if (hoverTimer) {
                        clearTimeout(hoverTimer);
                        hoverTimer = null;
                    }
                    if (hoverVideo) {
                        hoverVideo.pause();
                        hoverVideo.style.opacity = "0";
                        const vRef = hoverVideo;
                        hoverVideo = null;
                        setTimeout(() => {
                            if (vRef && vRef.parentNode) {
                                vRef.remove();
                            }
                        }, 200);
                    }
                });

                // Double click to open full video modal
                card.ondblclick = (e) => {
                    e.stopPropagation();
                    openVideoModal(clip, currentProject);
                };
            }

            if (isActive) {
                const badge = document.createElement("div");
                badge.className = "minimax-clip-active-badge";
                badge.innerText = t("deckActiveBadge");
                thumbWrap.appendChild(badge);
            }
            card.appendChild(thumbWrap);

            // Delete button on card
            const delBtn = document.createElement("button");
            delBtn.className = "minimax-clip-delete-btn";
            delBtn.innerHTML = "✕";
            delBtn.title = t("deckDeleteTitle");
            delBtn.onclick = async (e) => {
                e.stopPropagation();
                const ok = confirm(t("confirmDeleteClip", { tag: clip.shot_tag || clip.clip_id }));
                if (!ok) return;
                try {
                    const resp = await api.fetchApi("/minimax/clip_bin/delete", {
                        method: "POST",
                        headers: { "Content-Type": "application/json" },
                        body: JSON.stringify({ project: currentProject, clip_id: clip.clip_id })
                    });
                    if (resp.ok && (await resp.json()).success) {
                        card.style.opacity = "0";
                        card.style.transform = "scale(0.8)";
                        setTimeout(() => {
                            card.remove();
                            if (currentSelection === clip.clip_id && selectionWidget) {
                                selectionWidget.value = "latest";
                                selectionWidget.callback?.(selectionWidget.value);
                                updateSelectionDisplay("latest");
                            }
                        }, 200);
                    }
                } catch (err) {
                    console.error("[Clip Bin] Failed to delete clip:", err);
                }
            };
            thumbWrap.appendChild(delBtn);

            // Body
            const body = document.createElement("div");
            body.className = "minimax-clip-body";

            // Stars (in-place update without rebuilding deck)
            body.appendChild(renderStars(clip.rating || 3, clip.clip_id, currentProject, (newR) => {
                clip.rating = newR;
            }));

            // Shot tag
            const shotName = document.createElement("div");
            shotName.className = "minimax-clip-shot-name";
            shotName.innerText = clip.shot_tag || "Shot";
            shotName.title = `${clip.shot_tag} (${clip.clip_id})`;
            body.appendChild(shotName);

            // Metrics
            const metrics = document.createElement("div");
            metrics.className = "minimax-clip-metrics";
            metrics.innerHTML = `<span>${escapeHTML(t("deckFramesUnit", { frames: clip.frames || 124 }))}</span><span>${escapeHTML(clip.duration_seconds || 5.2)}s</span>`;
            body.appendChild(metrics);

            // Lineage / Parent
            if (clip.parent_clip_id) {
                const lineage = document.createElement("div");
                lineage.className = "minimax-clip-lineage";
                lineage.innerText = t("deckDerivedFrom", { id: clip.parent_clip_id.slice(-8) });
                lineage.title = t("deckParentTitle", { id: clip.parent_clip_id });
                body.appendChild(lineage);
            }

            card.appendChild(body);

            // Click to select
            card.onclick = () => {
                if (selectionWidget) {
                    selectionWidget.value = clip.clip_id;
                    selectionWidget.callback?.(selectionWidget.value);
                }
                updateSelectionDisplay(clip.shot_tag ? `${clip.shot_tag} (${clip.clip_id.slice(-8)})` : clip.clip_id);
                loadClips();
            };

            deck.appendChild(card);
        });
    }

    function renderTree(filteredClips, currentSelection, currentProject) {
        stopCanvasHoverVideo();

        if (!filteredClips || filteredClips.length === 0) {
            treeScene = {
                placed: [], edges: [], projectName: currentProject, currentSelection,
                latestActiveId: null, customStartId: "", hasValidCustomStart: false,
                pathIds: new Set(), exportRangeIds: new Set(),
            };
            treeEmptyOverlay.innerText = t("treeEmpty");
            treeEmptyOverlay.style.display = "flex";
            requestCanvasDraw();
            return;
        }
        treeEmptyOverlay.style.display = "none";

        // Build Forest
        const clipMap = new Map();
        const roots = [];
        filteredClips.forEach(c => {
            clipMap.set(c.clip_id, { clip: c, id: c.clip_id, parentId: c.parent_clip_id, children: [] });
        });

        clipMap.forEach(item => {
            let parent = null;
            if (item.parentId) {
                parent = clipMap.get(item.parentId);
                if (!parent) {
                    for (const [otherId, otherNode] of clipMap.entries()) {
                        if (otherId.endsWith(item.parentId) || item.parentId.endsWith(otherId)) {
                            parent = otherNode;
                            break;
                        }
                    }
                }
            }
            if (parent && parent !== item) {
                parent.children.push(item);
                item.parent = parent;
            } else {
                roots.push(item);
            }
        });

        // Compute ancestors path for currentSelection (if latest/auto, trace newest clip)
        const pathIds = new Set();
        const pathNodes = [];
        const normalizedSel = currentSelection.toLowerCase();
        const isLatestSel = ["latest", "auto", "", "0", "default"].includes(normalizedSel);
        let curr = clipMap.get(currentSelection);
        if (!curr && isLatestSel && filteredClips.length > 0) {
            curr = clipMap.get(filteredClips[0].clip_id);
        }
        const latestActiveId = curr ? curr.id : null;
        while (curr) {
            pathIds.add(curr.id);
            pathNodes.push(curr);
            curr = curr.parent;
        }
        pathNodes.reverse();

        const customStartId = String(exportStartWidget?.value || "").trim();
        let rangeNodes = pathNodes;
        let hasValidCustomStart = false;
        if (customStartId) {
            const sIdx = pathNodes.findIndex(n => n.id === customStartId);
            if (sIdx >= 0) {
                rangeNodes = pathNodes.slice(sIdx);
                hasValidCustomStart = true;
            } else if (exportStartWidget && pathNodes.length > 0) {
                exportStartWidget.value = "";
            }
        }
        const exportRangeIds = new Set(rangeNodes.map(n => n.id));

        function countDescendants(item) {
            let total = 0;
            item.children.forEach(ch => { total += 1 + countDescendants(ch); });
            return total;
        }

        // Stable chronological order: NEVER reshuffle rows when clicking a node,
        // so spatial memory stays intact and the glowing blue path clearly traces the chosen branch!
        function sortStableChronological(a, b) {
            return String(a.clip.created_at || a.id).localeCompare(String(b.clip.created_at || b.id));
        }
        roots.sort(sortStableChronological);
        clipMap.forEach(item => item.children.sort(sortStableChronological));

        const visibleRoots = focusPathOnly && pathIds.size > 0
            ? roots.filter(r => pathIds.has(r.id))
            : roots;

        const placed = [];
        const edges = [];

        function getVisibleChildren(item) {
            if (focusPathOnly && pathIds.size > 0) {
                return item.children.filter(ch => pathIds.has(ch.id));
            }
            if (collapsedNodes.has(item.id)) return [];
            return item.children;
        }

        function layoutSubtree(item, col, startRow) {
            const x = TREE_PAD_X + col * (TREE_CARD_W + TREE_COL_GAP);
            const y = TREE_PAD_Y + startRow * (TREE_CARD_H + TREE_ROW_GAP);
            const entry = { item, col, row: startRow, x, y, descCount: countDescendants(item) };
            placed.push(entry);

            const children = getVisibleChildren(item);
            if (children.length === 0) return startRow + 1;

            let cursorRow = startRow;
            children.forEach(ch => {
                const childStart = cursorRow;
                cursorRow = layoutSubtree(ch, col + 1, childStart);
                edges.push({
                    from: entry,
                    toId: ch.id,
                    toX: TREE_PAD_X + (col + 1) * (TREE_CARD_W + TREE_COL_GAP),
                    toY: TREE_PAD_Y + childStart * (TREE_CARD_H + TREE_ROW_GAP),
                    inPath: exportRangeIds.has(item.id) && exportRangeIds.has(ch.id),
                });
            });
            return cursorRow;
        }

        let totalRows = 0;
        visibleRoots.forEach(rootItem => {
            totalRows = layoutSubtree(rootItem, 0, totalRows);
        });

        const exportOrderMap = new Map();
        rangeNodes.forEach((rn, idx) => exportOrderMap.set(rn.id, idx + 1));

        treeScene = {
            placed,
            edges,
            projectName: currentProject,
            currentSelection,
            latestActiveId,
            customStartId,
            hasValidCustomStart,
            pathIds,
            exportRangeIds,
            exportOrderMap,
        };
        node._minimaxTreeScene = treeScene;
        node._minimaxHitTestTree = hitTestCanvas;

        if (!hasInitializedCam || lastCamProject !== currentProject) {
            hasInitializedCam = true;
            lastCamProject = currentProject;
            centerCanvasOnActive(false);
        } else {
            ensureActiveTargetVisible();
        }
    }

    function updateSelectionDisplay(val) {
        selectionInfo.innerHTML = `${escapeHTML(t("selectedClipPrefix"))}: <span class="minimax-clip-bin-selected-target">${escapeHTML(val)}</span>`;
    }

    // Bind refresh button
    refreshBtn.onclick = (e) => {
        e.stopPropagation();
        loadClips();
    };

    // Watch projectWidget changes
    if (projectWidget) {
        const origCallback = projectWidget.callback;
        projectWidget.callback = function (v) {
            const r = origCallback ? origCallback.apply(this, arguments) : undefined;
            loadClips();
            return r;
        };
    }

    // Watch modeWidget changes
    if (modeWidget) {
        const origModeCallback = modeWidget.callback;
        modeWidget.callback = function (v) {
            const r = origModeCallback ? origModeCallback.apply(this, arguments) : undefined;
            syncToolbarState();
            return r;
        };
    }

    // Watch rating filter changes
    if (ratingFilterWidget) {
        const origRfCallback = ratingFilterWidget.callback;
        ratingFilterWidget.callback = function (v) {
            const r = origRfCallback ? origRfCallback.apply(this, arguments) : undefined;
            syncToolbarState();
            loadClips();
            return r;
        };
    }

    // Watch clip_selection changes
    if (selectionWidget) {
        const origSelCallback = selectionWidget.callback;
        selectionWidget.callback = function (v) {
            const r = origSelCallback ? origSelCallback.apply(this, arguments) : undefined;
            updateSelectionDisplay(v);
            loadClips();
            return r;
        };
    }

    // Watch view_mode changes
    if (viewModeWidget) {
        const origVmCallback = viewModeWidget.callback;
        viewModeWidget.callback = function (v) {
            const r = origVmCallback ? origVmCallback.apply(this, arguments) : undefined;
            const targetMode = String(v).toLowerCase().includes("tree") ? "tree" : "deck";
            if (targetMode !== currentView) {
                switchView(targetMode);
            }
            return r;
        };
    }

    node._minimaxReloadClips = loadClips;
    // Initial load
    setTimeout(loadClips, 200);

    // Auto-refresh when generation execution finishes
    const onExecutedEvent = (e) => {
        if (e.detail?.node === String(node.id) || e.detail?.output?.ui?.images) {
            setTimeout(loadClips, 500);
        }
    };

    const onStatusEvent = (e) => {
        if (e.detail?.exec_info?.queue_remaining === 0) {
            setTimeout(loadClips, 600);
        }
    };
    api.addEventListener("executed", onExecutedEvent);
    api.addEventListener("status", onStatusEvent);
    const previousRemoved = node.onRemoved;
    node.onRemoved = function () {
        disposed = true;
        stopCameraPhysics();
        clearHoverPreview();
        window.removeEventListener("mouseup", onWindowMouseUp);
        resizeObserver?.disconnect?.();
        if (rafId != null && typeof cancelAnimationFrame === "function") {
            cancelAnimationFrame(rafId);
            rafId = null;
        }
        closeCurrentModal?.();
        api.removeEventListener("executed", onExecutedEvent);
        api.removeEventListener("status", onStatusEvent);
        return previousRemoved?.apply(this, arguments);
    };
}
