import { app } from "../../../scripts/app.js";
import { api } from "../../../scripts/api.js";

/**
 * MiniMax H3 Video Timeline & Smart Chunk Slicer - High Performance & Clean UI Edition.
 *
 * Solves:
 * 1. Double yellow box confusion: Removed overlapping rangeOverlay layer; single clear chunk highlight.
 * 2. Canvas stutter/lag: Removed heavy setDirtyCanvas and global mousemove listeners, added seek-locks.
 * 3. Instant video preview: Smooth local playback with frame-stepping and loop-chunk capabilities.
 */

// Inject CSS stylesheet
const styleId = "minimax-video-timeline-styles";
if (!document.getElementById(styleId)) {
    const link = document.createElement("link");
    link.id = styleId;
    link.rel = "stylesheet";
    link.type = "text/css";
    link.href = new URL("./video_timeline.css", import.meta.url).href;
    document.head.appendChild(link);
}

const TIMELINE_I18N = {
    zh: {
        titleSlicer: "🎬 视频智能切片工作台",
        titleReassembler: "🧩 回填总装时间轴",
        noVideoBadge: "无视频",
        videoFallbackBadge: "视频",
        btnNext: "⏭️ 下一段",
        btnNextTitle: "自动切换并跳转到下一个切片段落",
        btnNextUnedited: "🎯 下一未编辑",
        btnNextUneditedTitle: "自动寻找并跳转到下一个尚未编辑或遗漏的分段",
        btnExport: "🎬 导出全片 MP4",
        btnExportTitle: "直接将已回填缝合的长视频与音频压制导出为 H.264 MP4 文件至 output 目录",
        btnExporting: "⏳ 正在压制导出...",
        btnReset: "↩️ 重置当前段",
        btnResetTitle: "将当前段标记为未编辑重新生成",
        btnRefreshTitle: "重新探测并同步视频与时间轴状态",
        presetLabel: "⚡ 推荐预设:",
        presetDefaultBtn: "🌟 MiniMax标配 (1344x768)",
        presetDefaultTitle: "MiniMax 官方默认推荐 (1344x768 / 124帧 / 16:9)",
        preset720Title: "标准 720p 宽屏 (1280x720)",
        preset1080Title: "全高清 1080p (1920x1080)",
        presetOrigBtn: "原尺寸",
        presetOrigTitle: "保持原视频自身原始分辨率",
        placeholderDefault: "<span>🎞️ 选择或上传视频后将在此实时预览</span>",
        placeholderSelectFile: "<span>🎞️ 请在上方下拉框选择视频文件</span>",
        playBtn: "▶ 播放",
        pauseBtn: "⏸ 暂停",
        prevFrameTitle: "后退 1 帧",
        nextFrameTitle: "前进 1 帧",
        loopOn: "🔁 循环当前段: 开",
        loopOff: "🔁 循环当前段: 关",
        loopTitle: "开启后播放到当前段末尾会自动回到起始帧循环播放",
        markInBtn: "[ 入点",
        markInTitle: "将当前播放帧设为自由区间起始帧 (靠近上一段边缘时自动吸附)",
        markOutBtn: "] 出点",
        markOutTitle: "将当前播放帧设为自由区间结束帧",
        snapBtn: "🧲 磁吸接上一段",
        snapTitle: "自动将起始帧精准吸附至上一已编辑片段的结束帧，杜绝断层或重复",
        timecodeInit: "00:00.0 / 00:00.0 | 帧 0",
        timecodeNow: "{cur} / {total} | 帧: {frame}",
        h3PresetLabel: "H3预设长度:",
        h3PresetFrameUnit: "⚡ {len}帧 ({sec}s)",
        rulerPoint: "{time} ({frame} 帧)",
        legendCompleted: "已编辑",
        legendActive: "当前段",
        legendUnprocessed: "未编辑",
        legendGap: "⚠️漏编",
        detailsLoading: "正在加载状态...",
        toastSnapEnd: "🧲 已磁吸对齐上一段末尾 (第 {frame} 帧，选区 {start}~{end} 帧)",
        toastMarkInSnapped: "🧲 已自动吸附至上一段末尾 (第 {frame} 帧)",
        toastMarkIn: "📍 已设入点: 第 {frame} 帧",
        toastMarkOut: "📍 已设出点: 第 {frame} 帧 (长度: {len} 帧)",
        toastCustomLen: "⚡ 自由区间长度已调整为 {len} 帧 ({sf}~{ef} 帧)",
        toastCustomNext: "⏭️ 自由区间已递进: {sf}~{ef} 帧",
        reasmConnected: "<span>⏳ 项目 [{project}] 已连接，运行后自动显示各段拼接进度</span>",
        reasmDisconnected: "<span>🔗 请将切片器 (Slicer) 的 slice_context 连入此节点</span>",
        statsAssembled: "{pct}% 已组装",
        customCompletedTitle: "已完成片段 #{idx} ({sf}~{ef}帧, {st}~{ed})\n点击在上方播放此段",
        customGapTitle: "⚠️ 未完成/漏编区间 ({sf}~{ef}帧)",
        selBandLabel: "🎯 自由选区 {sf}~{ef}帧",
        snapBadge: " | 🧲 已磁吸对齐",
        detailsCustom: "🎯 自由选区: {sf}~{ef}帧 ({st}~{ed}) | 长度: {len}帧 ({dur}s){snap} | 组装完成度: {pct}%",
        gridChunkTitle: "分段 #{idx} ({sf}~{ef}帧, {st}~{ed})\n点击选中并在上方播放此段",
        detailsGridSlicer: "选中 #{idx}: {sf}~{ef}帧 ({st}~{ed}) | 长度: {len}帧 ({dur}s)",
        detailsAllDone: "<span style=\"color:#10b981;font-weight:bold;\">🎉 全长视频已 100% 拼接完成！所有分段均已缝合到位。可点击右上角【🎬 导出全片 MP4】。</span>",
        chunkEdited: "已回填",
        chunkUnedited: "未回填",
        detailsGridReasm: "总装进度: {pct}% (已缝合 {done}/{total} 段){sel}",
        detailsGridReasmSel: " | 选中 #{idx} ({status})",
        exportSuccessAlert: "🎉 恭喜！长视频完整成品已导出成功！\n\n📁 文件名: {file}\n⏱️ 时长: {dur} 秒 ({frames} 帧 @ {fps}fps)\n📐 分辨率: {w}x{h}\n💾 文件大小: {mb} MB\n🎵 包含音频: {audio}\n\n已保存至 ComfyUI 输出目录:\n{path}",
        yes: "是",
        no: "否",
        exportIncompleteAlert: "⚠️ 导出未完成: {error}",
        unknownError: "未知错误",
        exportReqErrorAlert: "⚠️ 导出请求异常: {error}",
        allChunksDoneAlert: "🎉 全片所有分段均已编辑完成！无未完成或遗漏段落。",
        confirmResetChunk: "确定重置分段 #{idx} 的编辑状态吗？",
    },
    en: {
        titleSlicer: "🎬 Smart Video Chunk Slicer",
        titleReassembler: "🧩 Video Reassembly Timeline",
        noVideoBadge: "No Video",
        videoFallbackBadge: "Video",
        btnNext: "⏭️ Next Chunk",
        btnNextTitle: "Switch and jump to the next chunk",
        btnNextUnedited: "🎯 Next Unedited",
        btnNextUneditedTitle: "Find and jump to the next unedited or missing chunk",
        btnExport: "🎬 Export Full MP4",
        btnExportTitle: "Encode and export the assembled long video + audio to an H.264 MP4 in the output folder",
        btnExporting: "⏳ Exporting MP4...",
        btnReset: "↩️ Reset Chunk",
        btnResetTitle: "Mark the current chunk as unedited to regenerate it",
        btnRefreshTitle: "Re-probe video metadata and sync timeline status",
        presetLabel: "⚡ Presets:",
        presetDefaultBtn: "🌟 MiniMax Default (1344x768)",
        presetDefaultTitle: "MiniMax recommended preset (1344x768 / 124 frames / 16:9)",
        preset720Title: "Standard 720p widescreen (1280x720)",
        preset1080Title: "Full HD 1080p (1920x1080)",
        presetOrigBtn: "Original",
        presetOrigTitle: "Keep source video original resolution",
        placeholderDefault: "<span>🎞️ Select or upload a video to preview here</span>",
        placeholderSelectFile: "<span>🎞️ Select a video file in the dropdown above</span>",
        playBtn: "▶ Play",
        pauseBtn: "⏸ Pause",
        prevFrameTitle: "Step back 1 frame",
        nextFrameTitle: "Step forward 1 frame",
        loopOn: "🔁 Loop Chunk: On",
        loopOff: "🔁 Loop Chunk: Off",
        loopTitle: "Loop back to the active chunk start when playback reaches the end",
        markInBtn: "[ Mark In",
        markInTitle: "Set custom range start to current frame (auto-snaps near completed chunks)",
        markOutBtn: "] Mark Out",
        markOutTitle: "Set custom range end to current frame",
        snapBtn: "🧲 Snap to Prev End",
        snapTitle: "Snap range start precisely to the end of the previous completed chunk",
        timecodeInit: "00:00.0 / 00:00.0 | Frame 0",
        timecodeNow: "{cur} / {total} | Frame: {frame}",
        h3PresetLabel: "H3 Grid Presets:",
        h3PresetFrameUnit: "⚡ {len}f ({sec}s)",
        rulerPoint: "{time} (Frame {frame})",
        legendCompleted: "Edited",
        legendActive: "Active",
        legendUnprocessed: "Unedited",
        legendGap: "⚠️ Gap",
        detailsLoading: "Loading timeline state...",
        toastSnapEnd: "🧲 Snapped to previous end (Frame {frame}, range {start}~{end})",
        toastMarkInSnapped: "🧲 Auto-snapped to previous end (Frame {frame})",
        toastMarkIn: "📍 Marked In: Frame {frame}",
        toastMarkOut: "📍 Marked Out: Frame {frame} (Length: {len}f)",
        toastCustomLen: "⚡ Custom range length set to {len}f ({sf}~{ef})",
        toastCustomNext: "⏭️ Advanced custom range: {sf}~{ef}f",
        reasmConnected: "<span>⏳ Project [{project}] connected — assembly progress will update after execution</span>",
        reasmDisconnected: "<span>🔗 Connect slice_context from MiniMax Video Chunk Slicer to this node</span>",
        statsAssembled: "{pct}% Assembled",
        customCompletedTitle: "Completed #{idx} ({sf}~{ef}f, {st}~{ed})\nClick to play above",
        customGapTitle: "⚠️ Unedited / Gap Range ({sf}~{ef}f)",
        selBandLabel: "🎯 Range {sf}~{ef}f",
        snapBadge: " | 🧲 Snapped",
        detailsCustom: "🎯 Custom Range: {sf}~{ef}f ({st}~{ed}) | Length: {len}f ({dur}s){snap} | Assembled: {pct}%",
        gridChunkTitle: "Chunk #{idx} ({sf}~{ef}f, {st}~{ed})\nClick to select and play above",
        detailsGridSlicer: "Selected #{idx}: {sf}~{ef}f ({st}~{ed}) | Length: {len}f ({dur}s)",
        detailsAllDone: "<span style=\"color:#10b981;font-weight:bold;\">🎉 100% Assembled! All chunks are stitched. Click [🎬 Export Full MP4] to save.</span>",
        chunkEdited: "Edited",
        chunkUnedited: "Pending",
        detailsGridReasm: "Progress: {pct}% ({done}/{total} chunks stitched){sel}",
        detailsGridReasmSel: " | Selected #{idx} ({status})",
        exportSuccessAlert: "🎉 Full assembled video exported successfully!\n\n📁 File: {file}\n⏱️ Duration: {dur}s ({frames} frames @ {fps}fps)\n📐 Resolution: {w}x{h}\n💾 Size: {mb} MB\n🎵 Audio: {audio}\n\nSaved to ComfyUI output directory:\n{path}",
        yes: "Yes",
        no: "No",
        exportIncompleteAlert: "⚠️ Export incomplete: {error}",
        unknownError: "Unknown error",
        exportReqErrorAlert: "⚠️ Export request failed: {error}",
        allChunksDoneAlert: "🎉 All chunks are already completed with no remaining gaps.",
        confirmResetChunk: "Reset completion status for chunk #{idx}?",
    },
};

function getTimelineLocale() {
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

function tl(key, vars = null) {
    const lang = getTimelineLocale();
    let str = (TIMELINE_I18N[lang] && TIMELINE_I18N[lang][key] !== undefined)
        ? TIMELINE_I18N[lang][key]
        : (TIMELINE_I18N.en[key] ?? key);
    if (vars && typeof vars === "object") {
        for (const [k, v] of Object.entries(vars)) {
            str = str.replaceAll(`{${k}}`, String(v ?? ""));
        }
    }
    return str;
}

function formatTime(seconds) {
    const s = Math.max(0, seconds || 0);
    const m = Math.floor(s / 60);
    const sec = Math.floor(s % 60);
    const ms = Math.floor((s % 1) * 10);
    return `${String(m).padStart(2, '0')}:${String(sec).padStart(2, '0')}.${ms}`;
}

function selectNextUneditedTarget(meta, activeWindow, chunkLength) {
    if (!meta) return null;
    const chunks = Array.isArray(meta.chunks) ? meta.chunks : [];
    const chunkLen = Math.max(16, parseInt(chunkLength || meta.chunk_length || 124, 10) || 124);

    if (Array.isArray(meta.gaps)) {
        const gaps = meta.gaps
            .filter(g => g && Number(g.end_frame) > Number(g.start_frame))
            .map(g => ({
                start_frame: Number(g.start_frame),
                end_frame: Number(g.end_frame),
                chunk_index: g.chunk_index,
            }))
            .sort((a, b) => a.start_frame - b.start_frame);
        if (gaps.length === 0) return null;

        const curStart = Number(activeWindow?.startFrame ?? 0);
        const curEnd = Number(activeWindow?.endFrame ?? 0);
        let chosenGap = gaps.find(g => g.start_frame >= curEnd);
        let sf;
        if (chosenGap) {
            sf = chosenGap.start_frame;
        } else {
            chosenGap = gaps.find(g => g.start_frame <= curStart && g.end_frame > curEnd);
            if (chosenGap) {
                sf = curEnd;
            } else {
                chosenGap = gaps[0];
                sf = chosenGap.start_frame;
            }
        }
        const ef = Math.min(chosenGap.end_frame, sf + chunkLen);
        const matchedChunk = chunks.find(c => Number(c.start_frame) === sf && Number(c.end_frame) === ef);
        if (matchedChunk) {
            return { mode: "grid", chunkIndex: matchedChunk.chunk_index, startFrame: sf, endFrame: ef };
        }
        const containingChunk = chunks.find(c => Number(c.start_frame) <= sf && sf < Number(c.end_frame));
        return {
            mode: "custom",
            chunkIndex: containingChunk ? containingChunk.chunk_index : (chosenGap.chunk_index ?? 0),
            startFrame: sf,
            endFrame: ef,
        };
    }

    const activeIdx = parseInt(activeWindow?.chunkIndex ?? 0, 10) || 0;
    let target = chunks.find(c => c.chunk_index > activeIdx && c.status !== "completed");
    if (!target) {
        target = chunks.find(c => c.status !== "completed");
    }
    if (!target) return null;
    return {
        mode: "grid",
        chunkIndex: target.chunk_index,
        startFrame: Number(target.start_frame),
        endFrame: Number(target.end_frame),
    };
}

function findLinkedTimelineNodes(sourceNode, targetType, projectName, graph) {
    const g = graph || sourceNode?.graph || app?.graph;
    if (!g || !Array.isArray(g._nodes)) return [];
    const results = new Set();
    const links = g.links || {};
    const getLink = (id) => (typeof links.get === "function" ? links.get(id) : links[id]);
    const getProject = (n) => {
        const w = n?.widgets?.find(item => item.name === "project_name");
        return w ? String(w.value || "").trim() : "";
    };

    if (sourceNode) {
        for (const inp of sourceNode.inputs || []) {
            if (inp?.link == null) continue;
            const link = getLink(inp.link);
            if (!link) continue;
            const origin = g._nodes.find(n => n.id === link.origin_id);
            if (origin && origin.type === targetType) results.add(origin);
        }
        for (const out of sourceNode.outputs || []) {
            for (const linkId of out?.links || []) {
                const link = getLink(linkId);
                if (!link) continue;
                const dest = g._nodes.find(n => n.id === link.target_id);
                if (dest && dest.type === targetType) results.add(dest);
            }
        }
    }

    const wantedProj = String(projectName || "").trim();
    if (wantedProj && results.size === 0) {
        for (const candidate of g._nodes) {
            if (candidate && candidate !== sourceNode && candidate.type === targetType) {
                const candProj = getProject(candidate);
                if (!candProj || candProj === wantedProj) {
                    results.add(candidate);
                }
            }
        }
    }
    return Array.from(results);
}

app.registerExtension({
    name: "MiniMaxH3.VideoTimeline",

    async beforeRegisterNodeDef(nodeType, nodeData, appInstance) {
        if (nodeData.name === "MiniMaxVideoChunkSlicer" || nodeData.name === "MiniMaxVideoPatchReassembler") {
            const onNodeCreated = nodeType.prototype.onNodeCreated;
            nodeType.prototype.onNodeCreated = function () {
                const r = onNodeCreated ? onNodeCreated.apply(this, arguments) : undefined;
                setupTimelineWidget(this, nodeData.name);
                return r;
            };

            const onConfigure = nodeType.prototype.onConfigure;
            nodeType.prototype.onConfigure = function () {
                const r = onConfigure ? onConfigure.apply(this, arguments) : undefined;
                this._isConfigured = true;
                // Auto-heal legacy widget values (e.g. if 24 was saved for auto_advance)
                const autoAdv = this.widgets?.find(w => w.name === "auto_advance");
                if (autoAdv) {
                    if (typeof autoAdv.value === "number" || (autoAdv.options?.values && !autoAdv.options.values.includes(autoAdv.value))) {
                        autoAdv.value = "None (手动控制)";
                    }
                }
                if (this._probeVideoImmediate) {
                    this._probeVideoImmediate();
                }
                return r;
            };

            const onConnectionsChange = nodeType.prototype.onConnectionsChange;
            nodeType.prototype.onConnectionsChange = function () {
                const r = onConnectionsChange ? onConnectionsChange.apply(this, arguments) : undefined;
                if (this._refreshTimeline) {
                    this._refreshTimeline();
                }
                return r;
            };

            const onExecuted = nodeType.prototype.onExecuted;
            nodeType.prototype.onExecuted = function (message) {
                const r = onExecuted ? onExecuted.apply(this, arguments) : undefined;
                if (this._onExecutedHook) {
                    this._onExecutedHook(message);
                }
                const hasFreshMeta = Boolean(message?.timeline_state?.[0]?.meta);
                if (!hasFreshMeta && this._refreshTimeline) {
                    this._refreshTimeline();
                }
                return r;
            };
        }
    }
});

function setupTimelineWidget(node, nodeTypeName) {
    // Singleton guard to prevent duplicate widgets and memory leaks
    if (node._timelineInitialized) return;
    node._timelineInitialized = true;

    // Auto-heal legacy widget values
    const autoAdvWidget = node.widgets?.find(w => w.name === "auto_advance");
    if (autoAdvWidget) {
        if (typeof autoAdvWidget.value === "number" || (autoAdvWidget.options?.values && !autoAdvWidget.options.values.includes(autoAdvWidget.value))) {
            autoAdvWidget.value = "None (手动控制)";
        }
    }

    const isSlicer = (nodeTypeName === "MiniMaxVideoChunkSlicer");

    // Container DOM
    const container = document.createElement("div");
    container.className = "minimax-timeline-container";

    // 1. Header
    const header = document.createElement("div");
    header.className = "minimax-timeline-header";

    const titleGroup = document.createElement("div");
    titleGroup.className = "minimax-timeline-title-group";
    titleGroup.innerHTML = `
        <span class="minimax-timeline-title-text">${isSlicer ? tl("titleSlicer") : tl("titleReassembler")}</span>
        <span class="minimax-timeline-project-badge" id="project-badge">${tl("noVideoBadge")}</span>
        <span class="minimax-timeline-stats-badge" id="stats-badge">0%</span>
    `;

    const btnBar = document.createElement("div");
    btnBar.className = "minimax-timeline-btn-bar";

    let nextBtn = null;
    let nextUneditedBtn = null;
    let exportBtn = null;
    let resetChunkBtn = null;

    if (isSlicer) {
        nextBtn = document.createElement("button");
        nextBtn.className = "minimax-timeline-btn primary";
        nextBtn.innerHTML = tl("btnNext");
        nextBtn.title = tl("btnNextTitle");
        nextBtn.onclick = (e) => {
            e.stopPropagation();
            advanceChunk(1);
        };
        btnBar.appendChild(nextBtn);

        nextUneditedBtn = document.createElement("button");
        nextUneditedBtn.className = "minimax-timeline-btn";
        nextUneditedBtn.innerHTML = tl("btnNextUnedited");
        nextUneditedBtn.title = tl("btnNextUneditedTitle");
        nextUneditedBtn.onclick = (e) => {
            e.stopPropagation();
            jumpToNextUnedited();
        };
        btnBar.appendChild(nextUneditedBtn);
    } else {
        exportBtn = document.createElement("button");
        exportBtn.className = "minimax-timeline-btn primary";
        exportBtn.innerHTML = tl("btnExport");
        exportBtn.title = tl("btnExportTitle");
        exportBtn.onclick = async (e) => {
            e.stopPropagation();
            await exportMasterVideo(exportBtn);
        };
        btnBar.appendChild(exportBtn);

        resetChunkBtn = document.createElement("button");
        resetChunkBtn.className = "minimax-timeline-btn";
        resetChunkBtn.innerHTML = tl("btnReset");
        resetChunkBtn.title = tl("btnResetTitle");
        resetChunkBtn.onclick = async (e) => {
            e.stopPropagation();
            await resetActiveChunk();
        };
        btnBar.appendChild(resetChunkBtn);
    }

    const refreshBtn = document.createElement("button");
    refreshBtn.className = "minimax-timeline-btn";
    refreshBtn.innerHTML = "🔄";
    refreshBtn.title = tl("btnRefreshTitle");
    refreshBtn.onclick = (e) => {
        e.stopPropagation();
        probeVideo(true);
    };
    btnBar.appendChild(refreshBtn);

    header.appendChild(titleGroup);
    header.appendChild(btnBar);
    container.appendChild(header);

    // Progress Bar Strip
    const progressTrack = document.createElement("div");
    progressTrack.className = "minimax-progress-track";
    progressTrack.innerHTML = `<div class="minimax-progress-fill" id="progress-fill" style="width: 0%;"></div>`;
    container.appendChild(progressTrack);

    // Quick Resolution & Length Presets Bar (for Slicer)
    let presetBar = null;
    if (isSlicer) {
        presetBar = document.createElement("div");
        presetBar.className = "minimax-preset-capsules";
        presetBar.innerHTML = `
            <span class="minimax-preset-label" style="color:#64748b;font-weight:600;font-size:10px;">${tl("presetLabel")}</span>
            <button class="preset-capsule primary" data-preset="default" data-w="1344" data-h="768" data-len="124" title="${tl("presetDefaultTitle")}">${tl("presetDefaultBtn")}</button>
            <button class="preset-capsule" data-preset="720p" data-w="1280" data-h="720" data-len="124" title="${tl("preset720Title")}">720p</button>
            <button class="preset-capsule" data-preset="1080p" data-w="1920" data-h="1080" data-len="124" title="${tl("preset1080Title")}">1080p</button>
            <button class="preset-capsule" data-preset="orig" data-w="0" data-h="0" title="${tl("presetOrigTitle")}">${tl("presetOrigBtn")}</button>
        `;
        presetBar.querySelectorAll(".preset-capsule").forEach(btn => {
            btn.onclick = (e) => {
                e.stopPropagation();
                const tw = parseInt(btn.dataset.w, 10);
                const th = parseInt(btn.dataset.h, 10);
                const tlen = btn.dataset.len ? parseInt(btn.dataset.len, 10) : null;
                const wW = node.widgets?.find(w => w.name === "target_width");
                const hW = node.widgets?.find(w => w.name === "target_height");
                const lW = node.widgets?.find(w => w.name === "chunk_length");
                if (wW) { wW.value = tw; if (wW.callback) wW.callback(tw); }
                if (hW) { hW.value = th; if (hW.callback) hW.callback(th); }
                if (tlen && lW) { lW.value = tlen; if (lW.callback) lW.callback(tlen); }
                probeVideo(true);
            };
        });
        container.appendChild(presetBar);
    }

    // 2. Embedded Video Player Box (For Slicer)
    let videoEl = null;
    let loopSelectionEnabled = true;
    let isSeeking = false;
    let playBtn = null;
    let prevFrameBtn = null;
    let nextFrameBtn = null;
    let loopBtn = null;
    let markInBtn = null;
    let markOutBtn = null;
    let snapBtn = null;
    let capsuleBar = null;

    if (isSlicer) {
        const playerBox = document.createElement("div");
        playerBox.className = "minimax-player-box";

        const viewport = document.createElement("div");
        viewport.className = "minimax-video-viewport";

        videoEl = document.createElement("video");
        videoEl.className = "minimax-timeline-video";
        videoEl.preload = "auto";
        videoEl.playsInline = true;
        videoEl.muted = false;

        const placeholder = document.createElement("div");
        placeholder.className = "minimax-video-placeholder";
        placeholder.innerHTML = tl("placeholderDefault");

        viewport.appendChild(videoEl);
        viewport.appendChild(placeholder);
        playerBox.appendChild(viewport);

        // Player Controls Bar
        const controls = document.createElement("div");
        controls.className = "minimax-player-controls";

        const leftGroup = document.createElement("div");
        leftGroup.className = "player-left-group";

        playBtn = document.createElement("button");
        playBtn.className = "player-btn";
        playBtn.innerHTML = tl("playBtn");
        playBtn.onclick = (e) => {
            e.stopPropagation();
            if (videoEl.paused) {
                videoEl.play()?.catch?.(() => {});
                playBtn.innerHTML = tl("pauseBtn");
            } else {
                videoEl.pause();
                playBtn.innerHTML = tl("playBtn");
            }
        };

        prevFrameBtn = document.createElement("button");
        prevFrameBtn.className = "player-btn";
        prevFrameBtn.innerHTML = "◀ -1F";
        prevFrameBtn.title = tl("prevFrameTitle");
        prevFrameBtn.onclick = (e) => {
            e.stopPropagation();
            stepFrame(-1);
        };

        nextFrameBtn = document.createElement("button");
        nextFrameBtn.className = "player-btn";
        nextFrameBtn.innerHTML = "+1F ▶";
        nextFrameBtn.title = tl("nextFrameTitle");
        nextFrameBtn.onclick = (e) => {
            e.stopPropagation();
            stepFrame(1);
        };

        loopBtn = document.createElement("button");
        loopBtn.className = "player-btn active";
        loopBtn.innerHTML = tl("loopOn");
        loopBtn.title = tl("loopTitle");
        loopBtn.onclick = (e) => {
            e.stopPropagation();
            loopSelectionEnabled = !loopSelectionEnabled;
            loopBtn.className = `player-btn ${loopSelectionEnabled ? 'active' : ''}`;
            loopBtn.innerHTML = loopSelectionEnabled ? tl("loopOn") : tl("loopOff");
        };

        markInBtn = document.createElement("button");
        markInBtn.className = "player-btn mark-btn";
        markInBtn.innerHTML = tl("markInBtn");
        markInBtn.title = tl("markInTitle");
        markInBtn.onclick = (e) => {
            e.stopPropagation();
            markIn();
        };

        markOutBtn = document.createElement("button");
        markOutBtn.className = "player-btn mark-btn";
        markOutBtn.innerHTML = tl("markOutBtn");
        markOutBtn.title = tl("markOutTitle");
        markOutBtn.onclick = (e) => {
            e.stopPropagation();
            markOut();
        };

        snapBtn = document.createElement("button");
        snapBtn.className = "player-btn snap-btn";
        snapBtn.innerHTML = tl("snapBtn");
        snapBtn.title = tl("snapTitle");
        snapBtn.onclick = (e) => {
            e.stopPropagation();
            snapToPreviousEnd();
        };

        leftGroup.appendChild(playBtn);
        leftGroup.appendChild(prevFrameBtn);
        leftGroup.appendChild(nextFrameBtn);
        leftGroup.appendChild(loopBtn);
        leftGroup.appendChild(markInBtn);
        leftGroup.appendChild(markOutBtn);
        leftGroup.appendChild(snapBtn);

        const rightGroup = document.createElement("div");
        rightGroup.className = "player-right-group";

        const timecode = document.createElement("div");
        timecode.className = "minimax-timecode-badge";
        timecode.id = "player-timecode";
        timecode.innerText = tl("timecodeInit");

        rightGroup.appendChild(timecode);
        controls.appendChild(leftGroup);
        controls.appendChild(rightGroup);
        playerBox.appendChild(controls);
        container.appendChild(playerBox);

        // Preset Length Capsules (H3 Golden Grid Lengths)
        capsuleBar = document.createElement("div");
        capsuleBar.className = "minimax-preset-capsules";
        capsuleBar.innerHTML = `
            <span class="minimax-h3-preset-label">${tl("h3PresetLabel")}</span>
            <span class="preset-capsule" data-len="39" data-sec="1.6">${tl("h3PresetFrameUnit", { len: 39, sec: "1.6" })}</span>
            <span class="preset-capsule" data-len="90" data-sec="3.75">${tl("h3PresetFrameUnit", { len: 90, sec: "3.75" })}</span>
            <span class="preset-capsule" data-len="124" data-sec="5.16">${tl("h3PresetFrameUnit", { len: 124, sec: "5.16" })}</span>
            <span class="preset-capsule" data-len="141" data-sec="5.87">${tl("h3PresetFrameUnit", { len: 141, sec: "5.87" })}</span>
        `;
        capsuleBar.querySelectorAll(".preset-capsule").forEach(cap => {
            cap.onclick = (e) => {
                e.stopPropagation();
                const targetLen = parseInt(cap.getAttribute("data-len"), 10);
                applyChunkLength(targetLen);
            };
        });
        container.appendChild(capsuleBar);
    }

    // 3. Main Track & Clean Chunk Grid (No overlapping rangeOverlay!)
    const trackWrap = document.createElement("div");
    trackWrap.className = "minimax-timeline-track-wrap";

    const ruler = document.createElement("div");
    ruler.className = "minimax-timeline-ruler";
    ruler.innerHTML = `<span id="ruler-start">${tl("rulerPoint", { time: "00:00", frame: 0 })}</span><span id="ruler-end">${tl("rulerPoint", { time: "00:00", frame: 0 })}</span>`;

    const blocksBar = document.createElement("div");
    blocksBar.className = "minimax-timeline-blocks-bar";

    // Smooth real-time playhead needle
    const playhead = document.createElement("div");
    playhead.className = "minimax-playhead";
    playhead.id = "timeline-playhead";
    blocksBar.appendChild(playhead);

    trackWrap.appendChild(ruler);
    trackWrap.appendChild(blocksBar);
    container.appendChild(trackWrap);

    // 4. Footer Legend & Current Selection Details
    const footer = document.createElement("div");
    footer.className = "minimax-timeline-footer";
    footer.innerHTML = `
        <div class="minimax-timeline-legend">
            <div class="legend-item"><div class="legend-dot completed"></div><span data-legend="completed">${tl("legendCompleted")}</span></div>
            <div class="legend-item"><div class="legend-dot active"></div><span data-legend="active">${tl("legendActive")}</span></div>
            <div class="legend-item"><div class="legend-dot unprocessed"></div><span data-legend="unprocessed">${tl("legendUnprocessed")}</span></div>
            <div class="legend-item"><div class="legend-dot gap"></div><span data-legend="gap">${tl("legendGap")}</span></div>
        </div>
        <div class="minimax-timeline-details" id="timeline-details">${tl("detailsLoading")}</div>
    `;
    container.appendChild(footer);

    function applyTimelineLocaleTexts() {
        const titleEl = titleGroup.querySelector(".minimax-timeline-title-text");
        if (titleEl) titleEl.textContent = isSlicer ? tl("titleSlicer") : tl("titleReassembler");
        refreshBtn.title = tl("btnRefreshTitle");
        if (nextBtn) { nextBtn.innerHTML = tl("btnNext"); nextBtn.title = tl("btnNextTitle"); }
        if (nextUneditedBtn) { nextUneditedBtn.innerHTML = tl("btnNextUnedited"); nextUneditedBtn.title = tl("btnNextUneditedTitle"); }
        if (exportBtn && !exportBtn.disabled) { exportBtn.innerHTML = tl("btnExport"); exportBtn.title = tl("btnExportTitle"); }
        if (resetChunkBtn) { resetChunkBtn.innerHTML = tl("btnReset"); resetChunkBtn.title = tl("btnResetTitle"); }
        if (presetBar) {
            const lbl = presetBar.querySelector(".minimax-preset-label");
            if (lbl) lbl.textContent = tl("presetLabel");
            const bDef = presetBar.querySelector('[data-preset="default"]');
            if (bDef) { bDef.textContent = tl("presetDefaultBtn"); bDef.title = tl("presetDefaultTitle"); }
            const b720 = presetBar.querySelector('[data-preset="720p"]');
            if (b720) b720.title = tl("preset720Title");
            const b1080 = presetBar.querySelector('[data-preset="1080p"]');
            if (b1080) b1080.title = tl("preset1080Title");
            const bOrig = presetBar.querySelector('[data-preset="orig"]');
            if (bOrig) { bOrig.textContent = tl("presetOrigBtn"); bOrig.title = tl("presetOrigTitle"); }
        }
        if (playBtn && videoEl) playBtn.innerHTML = videoEl.paused ? tl("playBtn") : tl("pauseBtn");
        if (prevFrameBtn) prevFrameBtn.title = tl("prevFrameTitle");
        if (nextFrameBtn) nextFrameBtn.title = tl("nextFrameTitle");
        if (loopBtn) {
            loopBtn.innerHTML = loopSelectionEnabled ? tl("loopOn") : tl("loopOff");
            loopBtn.title = tl("loopTitle");
        }
        if (markInBtn) { markInBtn.innerHTML = tl("markInBtn"); markInBtn.title = tl("markInTitle"); }
        if (markOutBtn) { markOutBtn.innerHTML = tl("markOutBtn"); markOutBtn.title = tl("markOutTitle"); }
        if (snapBtn) { snapBtn.innerHTML = tl("snapBtn"); snapBtn.title = tl("snapTitle"); }
        if (capsuleBar) {
            const h3Lbl = capsuleBar.querySelector(".minimax-h3-preset-label");
            if (h3Lbl) h3Lbl.textContent = tl("h3PresetLabel");
            capsuleBar.querySelectorAll(".preset-capsule").forEach(cap => {
                cap.textContent = tl("h3PresetFrameUnit", {
                    len: cap.getAttribute("data-len"),
                    sec: cap.getAttribute("data-sec"),
                });
            });
        }
        const rulerStart = ruler.querySelector("#ruler-start");
        if (rulerStart) rulerStart.textContent = tl("rulerPoint", { time: "00:00", frame: 0 });
        const legC = footer.querySelector('[data-legend="completed"]');
        const legA = footer.querySelector('[data-legend="active"]');
        const legU = footer.querySelector('[data-legend="unprocessed"]');
        const legG = footer.querySelector('[data-legend="gap"]');
        if (legC) legC.textContent = tl("legendCompleted");
        if (legA) legA.textContent = tl("legendActive");
        if (legU) legU.textContent = tl("legendUnprocessed");
        if (legG) legG.textContent = tl("legendGap");
    }

    // Register widget with ComfyUI
    node.addDOMWidget("timeline_ui", "custom", container, {
        getValue() { return ""; },
        setValue(v) { }
    });

    node.setSize([Math.max(node.size[0] || 520, 560), Math.max(node.size[1] || 480, 520)]);

    let cachedMeta = null;
    let isProbing = false;

    function escapeTimelineHtml(text) {
        return String(text ?? "").replace(/[&<>"']/g, ch => (
            ch === "&" ? "&amp;"
                : ch === "<" ? "&lt;"
                : ch === ">" ? "&gt;"
                : ch === '"' ? "&quot;"
                : "&#39;"
        ));
    }

    function seekVideo(sec, autoPlay = false) {
        if (!videoEl || videoEl.readyState < 1) return;
        const dur = Number.isFinite(videoEl.duration) && videoEl.duration > 0 ? videoEl.duration : Infinity;
        const target = Math.max(0, Math.min(dur, Number(sec) || 0));
        if (Math.abs(videoEl.currentTime - target) > 1e-4) {
            isSeeking = true;
            videoEl.currentTime = target;
        }
        if (autoPlay) {
            videoEl.play()?.catch?.(() => {});
        }
    }

    function getCompletedRegionsForSnap() {
        const edits = (cachedMeta?.edits || []).filter(e => Number(e.end_frame) > Number(e.start_frame));
        if (edits.length > 0) {
            return edits.map(e => ({
                start_frame: Number(e.start_frame),
                end_frame: Number(e.end_frame),
            }));
        }
        return (cachedMeta?.chunks || []).filter(c => c.status === "completed");
    }

    // ================= Optimized Video Player & Seeking =================
    if (videoEl) {
        videoEl.addEventListener("seeking", () => { isSeeking = true; });
        videoEl.addEventListener("seeked", () => { isSeeking = false; });

        videoEl.ontimeupdate = () => {
            const timecodeEl = container.querySelector("#player-timecode");
            const fps = cachedMeta?.fps || 24.0;
            const curSec = videoEl.currentTime;
            const curFrame = Math.round(curSec * fps);
            const totalSec = videoEl.duration || (cachedMeta?.total_frames ? cachedMeta.total_frames / fps : 0);

            if (timecodeEl) {
                timecodeEl.innerText = tl("timecodeNow", {
                    cur: formatTime(curSec),
                    total: formatTime(totalSec),
                    frame: curFrame,
                });
            }

            // Update playhead position smoothly
            if (totalSec > 0) {
                const pct = Math.min(100, Math.max(0, (curSec / totalSec) * 100));
                playhead.style.left = `${pct}%`;
            }

            // Loop active chunk boundary guard (with isSeeking lock to prevent CPU freeze)
            if (loopSelectionEnabled && cachedMeta && !isSeeking) {
                const { startFrame, endFrame } = getActiveWindow();
                const startSec = startFrame / fps;
                const endSec = endFrame / fps;
                if (curSec >= endSec - 0.04 || curSec < startSec - 0.5) {
                    seekVideo(startSec, false);
                }
            }
        };

        videoEl.onended = () => {
            const pBtn = container.querySelector(".player-left-group .player-btn");
            if (pBtn) pBtn.innerHTML = tl("playBtn");
        };

        const origOnRemoved = node.onRemoved;
        node.onRemoved = function () {
            try {
                videoEl.pause();
                videoEl.removeAttribute("src");
                videoEl.load();
            } catch (_) {
                // ignore teardown errors on detached media elements
            }
            if (typeof origOnRemoved === "function") {
                return origOnRemoved.apply(this, arguments);
            }
        };
    }

    function stepFrame(delta) {
        if (!videoEl || isSeeking || videoEl.readyState < 1) return;
        const fps = cachedMeta?.fps || 24.0;
        seekVideo(videoEl.currentTime + (delta / fps), false);
    }

    function showSnapToast(msg) {
        const oldToast = container.querySelector(".minimax-snap-toast");
        if (oldToast) oldToast.remove();
        const toast = document.createElement("div");
        toast.className = "minimax-snap-toast";
        toast.innerText = msg;
        container.appendChild(toast);
        setTimeout(() => { if (toast.parentNode) toast.remove(); }, 2500);
    }

    function snapToPreviousEnd() {
        const startWidget = node.widgets?.find(w => w.name === "custom_start_frame");
        const endWidget = node.widgets?.find(w => w.name === "custom_end_frame");
        const modeWidget = node.widgets?.find(w => w.name === "slice_mode");
        const chunkLenWidget = node.widgets?.find(w => w.name === "chunk_length");
        const totalFrames = cachedMeta?.total_frames || 99999;
        const defSpan = parseInt(chunkLenWidget?.value || 120, 10);

        // Find highest completed frame from edits (falling back to completed chunks)
        const completedChunks = getCompletedRegionsForSnap();
        let snapFrame = 0;
        if (completedChunks.length > 0) {
            snapFrame = Math.max(...completedChunks.map(c => c.end_frame));
        } else if (startWidget && endWidget) {
            const curEf = parseInt(endWidget.value || 0, 10);
            if (curEf > 0) snapFrame = curEf;
        }

        snapFrame = Math.max(0, Math.min(snapFrame, totalFrames - 1));
        const newEnd = Math.min(totalFrames, snapFrame + defSpan);

        if (modeWidget && !modeWidget.value?.includes("Custom Range")) {
            modeWidget.value = "Custom Range (自由区间)";
            if (modeWidget.callback) modeWidget.callback(modeWidget.value);
        }
        if (startWidget) {
            startWidget.value = snapFrame;
            if (startWidget.callback) startWidget.callback(snapFrame);
        }
        if (endWidget) {
            endWidget.value = newEnd;
            if (endWidget.callback) endWidget.callback(newEnd);
        }

        if (videoEl && cachedMeta) {
            const fps = cachedMeta.fps || 24.0;
            videoEl.currentTime = snapFrame / fps;
        }

        showSnapToast(tl("toastSnapEnd", { frame: snapFrame, start: snapFrame, end: newEnd }));
        renderTimeline();
    }

    function markIn() {
        if (!videoEl) return;
        const fps = cachedMeta?.fps || 24.0;
        let curFrame = Math.round(videoEl.currentTime * fps);
        const totalFrames = cachedMeta?.total_frames || 99999;

        // Smart snap: if within 3 frames of any completed region's end frame, snap exactly to it!
        const completedChunks = getCompletedRegionsForSnap();
        let didSnap = false;
        for (const c of completedChunks) {
            if (Math.abs(curFrame - c.end_frame) <= 3) {
                curFrame = c.end_frame;
                didSnap = true;
                break;
            }
        }

        curFrame = Math.max(0, Math.min(curFrame, totalFrames - 1));

        const startWidget = node.widgets?.find(w => w.name === "custom_start_frame");
        const endWidget = node.widgets?.find(w => w.name === "custom_end_frame");
        const modeWidget = node.widgets?.find(w => w.name === "slice_mode");
        const chunkLenWidget = node.widgets?.find(w => w.name === "chunk_length");
        const defSpan = parseInt(chunkLenWidget?.value || 120, 10);

        if (modeWidget && !modeWidget.value?.includes("Custom Range")) {
            modeWidget.value = "Custom Range (自由区间)";
            if (modeWidget.callback) modeWidget.callback(modeWidget.value);
        }
        if (startWidget) {
            startWidget.value = curFrame;
            if (startWidget.callback) startWidget.callback(curFrame);
        }
        if (endWidget && parseInt(endWidget.value || 0, 10) <= curFrame) {
            const newEnd = Math.min(totalFrames, curFrame + defSpan);
            endWidget.value = newEnd;
            if (endWidget.callback) endWidget.callback(newEnd);
        }

        showSnapToast(didSnap ? tl("toastMarkInSnapped", { frame: curFrame }) : tl("toastMarkIn", { frame: curFrame }));
        renderTimeline();
    }

    function markOut() {
        if (!videoEl) return;
        const fps = cachedMeta?.fps || 24.0;
        let curFrame = Math.round(videoEl.currentTime * fps);
        const totalFrames = cachedMeta?.total_frames || 99999;

        const startWidget = node.widgets?.find(w => w.name === "custom_start_frame");
        const endWidget = node.widgets?.find(w => w.name === "custom_end_frame");
        const modeWidget = node.widgets?.find(w => w.name === "slice_mode");

        const curStart = parseInt(startWidget?.value || 0, 10);
        curFrame = Math.max(curStart + 1, Math.min(curFrame, totalFrames));

        if (modeWidget && !modeWidget.value?.includes("Custom Range")) {
            modeWidget.value = "Custom Range (自由区间)";
            if (modeWidget.callback) modeWidget.callback(modeWidget.value);
        }
        if (endWidget) {
            endWidget.value = curFrame;
            if (endWidget.callback) endWidget.callback(curFrame);
        }

        showSnapToast(tl("toastMarkOut", { frame: curFrame, len: curFrame - curStart }));
        renderTimeline();
    }

    function getActiveWindow() {
        const chunkIndexWidget = node.widgets?.find(w => w.name === "chunk_index");
        const chunkLenWidget = node.widgets?.find(w => w.name === "chunk_length");
        const modeWidget = node.widgets?.find(w => w.name === "slice_mode");
        const startWidget = node.widgets?.find(w => w.name === "custom_start_frame");
        const endWidget = node.widgets?.find(w => w.name === "custom_end_frame");

        const isCustom = modeWidget?.value?.includes("Custom Range");
        if (isCustom && startWidget && endWidget) {
            const totalF = cachedMeta?.total_frames || 99999;
            const sf = Math.max(0, Math.min(parseInt(startWidget.value || 0, 10), totalF - 1));
            const ef = Math.max(sf + 1, Math.min(parseInt(endWidget.value || 124, 10), totalF));
            return { startFrame: sf, endFrame: ef };
        }

        const cIdx = parseInt(chunkIndexWidget?.value || 0, 10);
        const cLen = parseInt(chunkLenWidget?.value || 124, 10);
        const sf = cIdx * cLen;
        const totalF = cachedMeta?.total_frames || 99999;
        const ef = Math.min(totalF, sf + cLen);
        return { startFrame: sf, endFrame: ef };
    }

    function applyChunkLength(targetLen) {
        const modeWidget = node.widgets?.find(w => w.name === "slice_mode");
        if (modeWidget?.value?.includes("Custom Range")) {
            const startWidget = node.widgets?.find(w => w.name === "custom_start_frame");
            const endWidget = node.widgets?.find(w => w.name === "custom_end_frame");
            const sf = parseInt(startWidget?.value || 0, 10);
            const totalF = cachedMeta?.total_frames || 99999;
            const newEf = Math.min(totalF, sf + targetLen);
            if (endWidget) {
                endWidget.value = newEf;
                if (endWidget.callback) endWidget.callback(newEf);
            }
            showSnapToast(tl("toastCustomLen", { len: targetLen, sf, ef: newEf }));
            renderTimeline();
            return;
        }

        const chunkLenWidget = node.widgets?.find(w => w.name === "chunk_length");
        if (chunkLenWidget) {
            chunkLenWidget.value = targetLen;
            if (chunkLenWidget.callback) chunkLenWidget.callback(targetLen);
        }
        probeVideo(true);
    }

    let selectedChunkIdx = 0;

    function getResolvedProjectName() {
        const projectWidget = node.widgets?.find(w => w.name === "project_name");
        if (projectWidget?.value) return String(projectWidget.value).trim() || "Video_Edit_Project";
        if (!isSlicer) {
            const g = node.graph || app.graph;
            const ctxInput = node.inputs?.find(inp => inp.name === "slice_context");
            if (ctxInput && ctxInput.link != null && g?.links) {
                const link = typeof g.links.get === "function" ? g.links.get(ctxInput.link) : g.links[ctxInput.link];
                if (link) {
                    const originNode = g.getNodeById?.(link.origin_id);
                    const p = originNode?.widgets?.find(w => w.name === "project_name")?.value;
                    if (p) return String(p).trim() || "Video_Edit_Project";
                }
            }
            if (g?._nodes) {
                const slicerNode = g._nodes.find(n => n.type === "MiniMaxVideoChunkSlicer");
                const p = slicerNode?.widgets?.find(w => w.name === "project_name")?.value;
                if (p) return String(p).trim() || "Video_Edit_Project";
            }
        }
        return "Video_Edit_Project";
    }

    let currentProbeSeq = 0;

    // ================= Probe Video & Sync with Server =================
    async function probeVideo(force = false) {
        applyTimelineLocaleTexts();
        if (isProbing && !force) return;
        isProbing = true;
        const probeSeq = ++currentProbeSeq;

        if (!isSlicer) {
            // Reassembler node: Trace upstream Slicer connected via slice_context or graph
            const projectName = getResolvedProjectName();
            const details = container.querySelector("#timeline-details");
            const projectBadge = container.querySelector("#project-badge");

            const ctxInput = node.inputs?.find(inp => inp.name === "slice_context");
            const isConnected = (ctxInput && ctxInput.link != null);

            try {
                const res = await api.fetchApi(`/minimax/timeline/state?project=${encodeURIComponent(projectName)}`);
                if (res.ok) {
                    const data = await res.json();
                    if (probeSeq !== currentProbeSeq) return;
                    if (data.success && data.meta && data.meta.total_frames > 0) {
                        cachedMeta = data.meta;
                        renderTimeline(true);
                    } else {
                        if (projectBadge) projectBadge.innerText = projectName;
                        if (details) {
                            details.innerHTML = isConnected
                                ? tl("reasmConnected", { project: escapeTimelineHtml(projectName) })
                                : tl("reasmDisconnected");
                        }
                    }
                }
            } catch (err) {
                console.debug("[Reassembler Widget] Fetch state failed:", err);
            } finally {
                if (probeSeq === currentProbeSeq) {
                    isProbing = false;
                }
            }
            return;
        }

        const videoWidget = node.widgets?.find(w => w.name === "video_file");
        const projectWidget = node.widgets?.find(w => w.name === "project_name");
        const chunkLenWidget = node.widgets?.find(w => w.name === "chunk_length");
        const fpsWidget = node.widgets?.find(w => w.name === "force_fps");
        const widthWidget = node.widgets?.find(w => w.name === "target_width");
        const heightWidget = node.widgets?.find(w => w.name === "target_height");

        const videoName = videoWidget?.value;
        const projectName = projectWidget?.value || "Video_Edit_Project";

        if (!videoName || videoName === "none") {
            const placeholder = container.querySelector(".minimax-video-placeholder");
            if (placeholder) {
                placeholder.style.display = "flex";
                placeholder.innerHTML = tl("placeholderSelectFile");
            }
            isProbing = false;
            return;
        }

        const params = new URLSearchParams({
            video: videoName,
            project: projectName,
            chunk_length: chunkLenWidget?.value || 124,
            force_fps: fpsWidget?.value || 24.0,
            target_width: widthWidget?.value || 0,
            target_height: heightWidget?.value || 0,
        });

        try {
            const res = await api.fetchApi(`/minimax/timeline/probe_video?${params.toString()}`);
            if (res.ok) {
                const data = await res.json();
                if (probeSeq !== currentProbeSeq) return;
                if (data.success) {
                    cachedMeta = data.meta;
                    if (videoEl && data.video_url) {
                        const placeholder = container.querySelector(".minimax-video-placeholder");
                        if (placeholder) placeholder.style.display = "none";
                        const fullTarget = data.video_url.startsWith("http") ? data.video_url : (window.location.origin + data.video_url);
                        if (videoEl.src !== fullTarget) {
                            videoEl.src = data.video_url;
                            videoEl.load();
                        }
                    }
                    renderTimeline(true);
                }
            }
        } catch (err) {
            console.debug("[Timeline Widget] Probe video failed:", err);
        } finally {
            if (probeSeq === currentProbeSeq) {
                isProbing = false;
            }
        }
    }

    function renderTimeline(fromProbe = false) {
        applyTimelineLocaleTexts();
        if (!cachedMeta) return;

        // Auto-heal / resync if cachedMeta is stale compared to current node widget values
        if (isSlicer && !fromProbe) {
            const chunkLenWidget = node.widgets?.find(w => w.name === "chunk_length");
            const projectWidget = node.widgets?.find(w => w.name === "project_name");
            const curChunkLen = chunkLenWidget ? Math.max(16, parseInt(chunkLenWidget.value || 124, 10) || 124) : 124;
            const curProject = projectWidget ? (String(projectWidget.value || "Video_Edit_Project").trim() || "Video_Edit_Project") : "Video_Edit_Project";

            if (cachedMeta.chunk_length !== curChunkLen || (cachedMeta.project_name && cachedMeta.project_name !== curProject)) {
                probeVideo(true);
                return;
            }
        }

        const projectBadge = container.querySelector("#project-badge");
        const statsBadge = container.querySelector("#stats-badge");
        const rulerEnd = container.querySelector("#ruler-end");
        const details = container.querySelector("#timeline-details");

        const totalFrames = cachedMeta.total_frames || 0;
        const fps = cachedMeta.fps || 24.0;
        const totalSec = totalFrames > 0 ? (totalFrames / fps) : 0;
        const covRatio = cachedMeta.coverage_ratio || 0.0;
        const covPct = Math.round(covRatio * 100);
        const gaps = cachedMeta.gaps || [];
        const chunks = cachedMeta.chunks || [];

        const srcFile = cachedMeta.source_video_path ? cachedMeta.source_video_path.split(/[\\/]/).pop() : (cachedMeta.project_name || tl("videoFallbackBadge"));
        if (projectBadge) projectBadge.innerText = srcFile;
        if (statsBadge) {
            statsBadge.innerText = tl("statsAssembled", { pct: covPct });
            statsBadge.className = `minimax-timeline-stats-badge ${cachedMeta.is_fully_assembled ? 'all-done' : (gaps.length > 0 && covPct > 0 ? 'has-gap' : '')}`;
        }
        const progressFill = container.querySelector("#progress-fill");
        if (progressFill) {
            progressFill.style.width = `${covPct}%`;
            progressFill.className = `minimax-progress-fill ${cachedMeta.is_fully_assembled ? 'done' : (gaps.length > 0 && covPct > 0 ? 'gap' : '')}`;
        }
        if (rulerEnd) {
            rulerEnd.innerText = tl("rulerPoint", { time: formatTime(totalSec), frame: totalFrames });
        }

        // Active chunk index & mode
        const chunkIndexWidget = node.widgets?.find(w => w.name === "chunk_index");
        const activeIdx = chunkIndexWidget ? parseInt(chunkIndexWidget.value || 0, 10) : selectedChunkIdx;
        const modeWidget = node.widgets?.find(w => w.name === "slice_mode");
        const isCustomRange = (isSlicer && modeWidget?.value?.includes("Custom Range"));

        // Clean old rendered items in blocksBar except playhead
        const children = Array.from(blocksBar.children);
        children.forEach(child => {
            if (child.id !== "timeline-playhead") {
                child.remove();
            }
        });

        if (totalFrames <= 0) return;

        if (isCustomRange) {
            // ================= Custom Range Mode Rendering =================
            blocksBar.className = "minimax-timeline-blocks-bar custom-range-mode";

            // 1. Background unedited track
            const bgTrack = document.createElement("div");
            bgTrack.className = "minimax-custom-track-bg";
            blocksBar.appendChild(bgTrack);

            // 2. Render all completed edits (or grid chunks for legacy meta) proportionally
            const completedChunks = chunks.filter(c => c.status === "completed");
            const editEntries = Array.isArray(cachedMeta.edits) && cachedMeta.edits.length > 0
                ? cachedMeta.edits
                : null;
            const completedRegions = editEntries
                ? editEntries.map((e, i) => ({
                    start_frame: e.start_frame,
                    end_frame: e.end_frame,
                    label: `${e.start_frame}~${e.end_frame}`,
                    chunk_index: chunks.find(c => c.start_frame === e.start_frame && c.end_frame === e.end_frame)?.chunk_index ?? i,
                }))
                : completedChunks.map(c => ({
                    start_frame: c.start_frame,
                    end_frame: c.end_frame,
                    label: `#${c.chunk_index}`,
                    chunk_index: c.chunk_index,
                }));
            completedRegions.forEach(c => {
                const sf = Math.max(0, Math.min(c.start_frame, totalFrames));
                const ef = Math.max(sf, Math.min(c.end_frame, totalFrames));
                const leftPct = (sf / totalFrames) * 100;
                const widthPct = Math.max(0.6, ((ef - sf) / totalFrames) * 100);

                const cBlock = document.createElement("div");
                cBlock.className = "minimax-custom-completed-block";
                cBlock.style.left = `${leftPct}%`;
                cBlock.style.width = `${widthPct}%`;
                cBlock.innerText = c.label;
                cBlock.title = tl("customCompletedTitle", {
                    idx: c.chunk_index,
                    sf,
                    ef,
                    st: formatTime(sf / fps),
                    ed: formatTime(ef / fps),
                });
                cBlock.onclick = (e) => {
                    e.stopPropagation();
                    seekVideo(sf / fps, true);
                };
                blocksBar.appendChild(cBlock);
            });

            // 3. Render gaps if any
            gaps.forEach(g => {
                const sf = Math.max(0, Math.min(g.start_frame, totalFrames));
                const ef = Math.max(sf, Math.min(g.end_frame, totalFrames));
                const leftPct = (sf / totalFrames) * 100;
                const widthPct = Math.max(0.4, ((ef - sf) / totalFrames) * 100);

                const gBlock = document.createElement("div");
                gBlock.className = "minimax-custom-gap-block";
                gBlock.style.left = `${leftPct}%`;
                gBlock.style.width = `${widthPct}%`;
                gBlock.title = tl("customGapTitle", { sf, ef });
                blocksBar.appendChild(gBlock);
            });

            // 4. Render Active Custom Selection Band
            const startWidget = node.widgets?.find(w => w.name === "custom_start_frame");
            const endWidget = node.widgets?.find(w => w.name === "custom_end_frame");
            const curSf = Math.max(0, Math.min(parseInt(startWidget?.value || 0, 10), totalFrames - 1));
            const curEf = Math.max(curSf + 1, Math.min(parseInt(endWidget?.value || 50, 10), totalFrames));
            const selLeftPct = (curSf / totalFrames) * 100;
            const selWidthPct = Math.max(0.8, ((curEf - curSf) / totalFrames) * 100);
            const dur = (curEf - curSf) / fps;

            const selBand = document.createElement("div");
            selBand.className = "minimax-custom-selection-band";
            selBand.style.left = `${selLeftPct}%`;
            selBand.style.width = `${selWidthPct}%`;
            selBand.innerHTML = `
                <div class="selection-label">${tl("selBandLabel", { sf: curSf, ef: curEf })}</div>
                <div class="selection-sub">${dur.toFixed(2)}s (${formatTime(curSf/fps)}~${formatTime(curEf/fps)})</div>
            `;
            blocksBar.appendChild(selBand);

            // Check if curSf is magnetically snapped to previous end
            const isSnapped = completedRegions.some(c => c.end_frame === curSf) || curSf === 0;

            if (details) {
                const snapBadge = isSnapped ? tl("snapBadge") : "";
                details.innerText = tl("detailsCustom", {
                    sf: curSf,
                    ef: curEf,
                    st: formatTime(curSf / fps),
                    ed: formatTime(curEf / fps),
                    len: curEf - curSf,
                    dur: dur.toFixed(2),
                    snap: snapBadge,
                    pct: covPct,
                });
            }

        } else {
            // ================= Classic Auto Chunk Grid Rendering =================
            blocksBar.className = "minimax-timeline-blocks-bar";

            if (chunks.length === 0) return;

            const completedIndices = new Set(chunks.filter(c => c.status === "completed").map(c => c.chunk_index));
            const maxCompleted = completedIndices.size > 0 ? Math.max(...completedIndices) : -1;

            chunks.forEach((c) => {
                const block = document.createElement("div");
                const cIdx = c.chunk_index;
                const isCompleted = (c.status === "completed");
                const isActive = (cIdx === activeIdx);
                const isGap = (!isCompleted && cIdx < maxCompleted);

                let statusClass = "status-unprocessed";
                if (isCompleted) statusClass = "status-completed";
                else if (isGap) statusClass = "status-gap";
                if (isActive) statusClass += " status-active";

                block.className = `minimax-chunk-block ${statusClass}`;
                const stTime = formatTime(c.start_frame / fps);
                const edTime = formatTime(c.end_frame / fps);

                block.innerHTML = `
                    <div class="chunk-label">#${cIdx}</div>
                    <div class="chunk-time">${stTime}</div>
                `;

                block.title = tl("gridChunkTitle", {
                    idx: cIdx,
                    sf: c.start_frame,
                    ef: c.end_frame,
                    st: stTime,
                    ed: edTime,
                });

                block.onclick = (e) => {
                    e.stopPropagation();
                    selectedChunkIdx = cIdx;
                    if (chunkIndexWidget) {
                        chunkIndexWidget.value = cIdx;
                        if (chunkIndexWidget.callback) chunkIndexWidget.callback(cIdx);
                    }
                    const mWidget = node.widgets?.find(w => w.name === "slice_mode");
                    if (mWidget) {
                        mWidget.value = "Auto Chunk Grid (网格切分)";
                    }
                    seekVideo(c.start_frame / fps, true);
                    renderTimeline();
                };

                blocksBar.appendChild(block);
            });

            // Update footer details info
            if (details) {
                if (isSlicer) {
                    const activeChunk = chunks.find(c => c.chunk_index === activeIdx);
                    const { startFrame: actSf, endFrame: actEf } = getActiveWindow();
                    const sf = activeChunk ? activeChunk.start_frame : actSf;
                    const ef = activeChunk ? activeChunk.end_frame : actEf;
                    const dur = (ef - sf) / fps;
                    details.innerText = tl("detailsGridSlicer", {
                        idx: activeIdx,
                        sf,
                        ef,
                        st: formatTime(sf / fps),
                        ed: formatTime(ef / fps),
                        len: ef - sf,
                        dur: dur.toFixed(2),
                    });
                } else {
                    const doneCount = completedIndices.size;
                    const totalCount = chunks.length;
                    if (Boolean(cachedMeta.is_fully_assembled)) {
                        details.innerHTML = tl("detailsAllDone");
                    } else {
                        const activeChunk = chunks.find(c => c.chunk_index === activeIdx);
                        const selInfo = activeChunk
                            ? tl("detailsGridReasmSel", {
                                idx: activeIdx,
                                status: activeChunk.status === "completed" ? tl("chunkEdited") : tl("chunkUnedited"),
                            })
                            : "";
                        details.innerText = tl("detailsGridReasm", {
                            pct: covPct,
                            done: doneCount,
                            total: totalCount,
                            sel: selInfo,
                        });
                    }
                }
            }
        }
    }

    async function exportMasterVideo(targetBtn) {
        const projectName = getResolvedProjectName();
        targetBtn.innerHTML = tl("btnExporting");
        targetBtn.disabled = true;

        try {
            const res = await api.fetchApi("/minimax/timeline/export_video", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ project: projectName, crf: 18, preset: "fast" })
            });
            const data = await res.json();
            if (data.success) {
                alert(tl("exportSuccessAlert", {
                    file: data.file_name,
                    dur: data.duration,
                    frames: data.total_frames,
                    fps: data.fps,
                    w: data.width,
                    h: data.height,
                    mb: data.file_size_mb,
                    audio: data.has_audio ? tl("yes") : tl("no"),
                    path: data.file_path,
                }));
            } else {
                alert(tl("exportIncompleteAlert", { error: data.error || tl("unknownError") }));
            }
        } catch (err) {
            alert(tl("exportReqErrorAlert", { error: err.message }));
        } finally {
            targetBtn.innerHTML = tl("btnExport");
            targetBtn.disabled = false;
        }
    }

    function advanceChunk(delta = 1) {
        const modeWidget = node.widgets?.find(w => w.name === "slice_mode");
        if (modeWidget?.value?.includes("Custom Range")) {
            const startWidget = node.widgets?.find(w => w.name === "custom_start_frame");
            const endWidget = node.widgets?.find(w => w.name === "custom_end_frame");
            const chunkIndexWidget = node.widgets?.find(w => w.name === "chunk_index");
            const totalFrames = cachedMeta?.total_frames || 99999;
            const curSf = parseInt(startWidget?.value || 0, 10);
            const curEf = parseInt(endWidget?.value || 120, 10);
            const span = Math.max(16, curEf - curSf);

            const nextSf = Math.min(totalFrames - 1, curEf);
            const nextEf = Math.min(totalFrames, nextSf + span);

            if (startWidget) {
                startWidget.value = nextSf;
                if (startWidget.callback) startWidget.callback(nextSf);
            }
            if (endWidget) {
                endWidget.value = nextEf;
                if (endWidget.callback) endWidget.callback(nextEf);
            }
            if (chunkIndexWidget) {
                const nextIdx = parseInt(chunkIndexWidget.value || 0, 10) + 1;
                chunkIndexWidget.value = nextIdx;
                if (chunkIndexWidget.callback) chunkIndexWidget.callback(nextIdx);
            }

            if (videoEl && cachedMeta) {
                seekVideo(nextSf / (cachedMeta.fps || 24.0), true);
            }
            showSnapToast(tl("toastCustomNext", { sf: nextSf, ef: nextEf }));
            renderTimeline();
            return;
        }

        const chunkIndexWidget = node.widgets?.find(w => w.name === "chunk_index");
        if (!chunkIndexWidget) return;
        const totalChunks = cachedMeta?.total_chunks || 999;
        let nextVal = parseInt(chunkIndexWidget.value || 0, 10) + delta;
        if (nextVal >= totalChunks) nextVal = 0;
        chunkIndexWidget.value = Math.max(0, nextVal);
        if (chunkIndexWidget.callback) chunkIndexWidget.callback(chunkIndexWidget.value);

        if (modeWidget) modeWidget.value = "Auto Chunk Grid (网格切分)";

        const { startFrame } = getActiveWindow();
        if (videoEl && cachedMeta) {
            seekVideo(startFrame / (cachedMeta.fps || 24.0), true);
        }
        renderTimeline();
    }

    function jumpToNextUnedited(opts = {}) {
        const chunkIndexWidget = node.widgets?.find(w => w.name === "chunk_index");
        if (!chunkIndexWidget || !cachedMeta) return;

        const modeWidget = node.widgets?.find(w => w.name === "slice_mode");
        const startWidget = node.widgets?.find(w => w.name === "custom_start_frame");
        const endWidget = node.widgets?.find(w => w.name === "custom_end_frame");
        const chunkLenWidget = node.widgets?.find(w => w.name === "chunk_length");
        const activeWindow = {
            ...getActiveWindow(),
            chunkIndex: parseInt(chunkIndexWidget.value || 0, 10),
        };
        const target = selectNextUneditedTarget(cachedMeta, activeWindow, chunkLenWidget?.value);

        if (target) {
            if (target.mode === "grid") {
                chunkIndexWidget.value = target.chunkIndex;
                if (chunkIndexWidget.callback) chunkIndexWidget.callback(target.chunkIndex);
                if (modeWidget) {
                    modeWidget.value = "Auto Chunk Grid (网格切分)";
                    if (modeWidget.callback) modeWidget.callback(modeWidget.value);
                }
            } else {
                if (modeWidget) {
                    modeWidget.value = "Custom Range (自由区间)";
                    if (modeWidget.callback) modeWidget.callback(modeWidget.value);
                }
                if (startWidget) {
                    startWidget.value = target.startFrame;
                    if (startWidget.callback) startWidget.callback(target.startFrame);
                }
                if (endWidget) {
                    endWidget.value = target.endFrame;
                    if (endWidget.callback) endWidget.callback(target.endFrame);
                }
                chunkIndexWidget.value = target.chunkIndex;
                if (chunkIndexWidget.callback) chunkIndexWidget.callback(target.chunkIndex);
            }
            if (videoEl) {
                seekVideo(target.startFrame / (cachedMeta.fps || 24.0), true);
            }
            renderTimeline();
        } else if (opts && opts.silent) {
            showSnapToast(tl("allChunksDoneAlert"));
        } else {
            alert(tl("allChunksDoneAlert"));
        }
    }

    async function resetActiveChunk() {
        const projectName = getResolvedProjectName();
        const chunkIndexWidget = node.widgets?.find(w => w.name === "chunk_index");
        const activeIdx = chunkIndexWidget ? parseInt(chunkIndexWidget.value || 0, 10) : selectedChunkIdx;

        if (!confirm(tl("confirmResetChunk", { idx: activeIdx }))) return;

        try {
            const res = await api.fetchApi("/minimax/timeline/reset_chunk", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ project: projectName, chunk_index: activeIdx })
            });
            if (res.ok) {
                probeVideo(true);
            }
        } catch (err) {
            console.error("[Timeline Widget] Reset failed:", err);
        }
    }

    node._applyTimelineMeta = (meta) => {
        if (meta && typeof meta === "object") {
            cachedMeta = meta;
            renderTimeline();
        }
    };

    node._runAutoAdvance = () => {
        if (!isSlicer) return;
        const autoAdv = node.widgets?.find(w => w.name === "auto_advance")?.value || "";
        if (autoAdv.includes("Next Chunk") || autoAdv.includes("顺序下一段")) {
            console.log("[MiniMax Timeline] Auto-advancing chunk index (+1)...");
            advanceChunk(1);
        } else if (autoAdv.includes("Next Unedited") || autoAdv.includes("下一未编辑")) {
            console.log("[MiniMax Timeline] Auto-jumping to next unedited chunk...");
            jumpToNextUnedited({ silent: true });
        }
    };

    node._onReassemblerSaved = (payload) => {
        if (!isSlicer) return;
        if (payload?.meta) {
            node._applyTimelineMeta(payload.meta);
        }
        node._runAutoAdvance();
    };

    node._onExecutedHook = (message) => {
        const payload = message?.timeline_state?.[0];
        if (payload?.meta) {
            node._applyTimelineMeta(payload.meta);
        }
        const projectName = payload?.project_name || getResolvedProjectName();
        if (isSlicer) {
            const paired = findLinkedTimelineNodes(node, "MiniMaxVideoPatchReassembler", projectName, node.graph);
            if (paired.length === 0) {
                node._runAutoAdvance();
            }
        } else if (payload?.saved !== false) {
            const slicers = findLinkedTimelineNodes(node, "MiniMaxVideoChunkSlicer", projectName, node.graph);
            for (const slicerNode of slicers) {
                if (typeof slicerNode._onReassemblerSaved === "function") {
                    slicerNode._onReassemblerSaved(payload || { project_name: projectName });
                }
            }
        }
    };

    // Attach callbacks to relevant ComfyUI widgets (lightweight, zero setDirtyCanvas!)
    ["video_file", "project_name", "chunk_length", "chunk_index", "slice_mode", "custom_start_frame", "custom_end_frame", "force_fps", "target_width", "target_height", "auto_advance"].forEach(wName => {
        const w = node.widgets?.find(w => w.name === wName);
        if (w) {
            const origCb = w.callback;
            w.callback = function () {
                if (origCb) origCb.apply(this, arguments);
                if (wName === "video_file" || wName === "project_name" || wName === "chunk_length" || wName === "force_fps" || wName === "target_width" || wName === "target_height") {
                    probeVideo(true);
                } else {
                    renderTimeline();
                }
            };
        }
    });

    node._refreshTimeline = () => probeVideo(true);
    node._probeVideoImmediate = () => probeVideo(true);

    // Initial probe for newly created interactive nodes (if not configured by graph load)
    setTimeout(() => {
        if (!node._isConfigured) {
            probeVideo(true);
        }
    }, 250);
}
