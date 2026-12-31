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

const inFlightPass1DecodeKeys = new Set();
const P1_DECODE_COOLDOWN_MS = 800;

function clipName(clip) {
    return clip?.display_name || clip?.shot_tag || "";
}

function clipSelectionLabel(clip) {
    const name = clipName(clip);
    return name ? `${name} (${clip.clip_id.slice(-8)})` : clip.clip_id;
}

function fitClipTitle(ctx, title, maxWidth) {
    if (ctx.measureText(title).width <= maxWidth) return title;
    const chars = Array.from(title);
    let low = 2;
    let high = chars.length - 1;
    let best = "…";
    while (low <= high) {
        const keep = Math.floor((low + high) / 2);
        const start = chars.slice(0, Math.ceil(keep / 2)).join("");
        const end = chars.slice(-Math.floor(keep / 2)).join("");
        const shortened = `${start}…${end}`;
        if (ctx.measureText(shortened).width <= maxWidth) {
            best = shortened;
            low = keep + 1;
        } else {
            high = keep - 1;
        }
    }
    return best;
}

const H3_FRAME_PER_TOKEN = [1, 4, 4, 4, 4];

function computeClipCutPoints(clip) {
    if (!clip) return [];
    const fps = Number(clip.fps) > 0 ? Number(clip.fps) : 24;
    const startStep = Number(clip.minimax_video_start_step || 0);
    const prefix = Math.max(0, Number(clip.minimax_prefix_frames || 0));
    let totalSteps = Array.isArray(clip.video_shape) && clip.video_shape.length >= 3
        ? Number(clip.video_shape[2])
        : 0;
    if (!(totalSteps > 2)) {
        const approxFull = Number(clip.latent_frames || 0) > 0
            ? Number(clip.latent_frames)
            : (Number(clip.frames || 0) + prefix);
        if (!(approxFull > 5)) return [];
        let cov = 0;
        let k = 0;
        while (cov < approxFull && k < 512) {
            cov += H3_FRAME_PER_TOKEN[(startStep + k) % 5];
            k += 1;
        }
        totalSteps = k;
    }
    const points = [];
    let covered = 0;
    for (let i = 0; i < totalSteps; i++) {
        covered += H3_FRAME_PER_TOKEN[(startStep + i) % 5];
        const endSteps = i + 1;
        const isEnd = endSteps === totalSteps;
        if ((startStep + endSteps) % 5 === 2 || isEnd) {
            const bodyFrames = covered - prefix - (isEnd ? Number(clip.minimax_import_tail_frames || 0) : 0);
            if (bodyFrames > 0) {
                points.push({
                    bodyFrames,
                    endSteps,
                    endFrames: covered,
                    sec: bodyFrames / fps,
                    isEnd,
                });
            }
        }
    }
    return points;
}

function snapCutPointForSeconds(points, targetSec) {
    if (!Array.isArray(points) || points.length === 0) return null;
    let best = points[points.length - 1];
    let bestDiff = Infinity;
    for (const pt of points) {
        const diff = Math.abs(pt.sec - targetSec);
        if (diff < bestDiff) {
            bestDiff = diff;
            best = pt;
        }
    }
    return best;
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
        sectionMode: "生成模式",
        modeAutoLabel: "自动续写",
        modeCutLabel: "切镜新场景",
        modeInitialLabel: "独立新片头",
        modeStrictLabel: "严格接力",
        modeAutoTitle: "空库时新建首段，有素材时自动接力最新镜头",
        modeCutTitle: "不继承上一段画面，紧接在当前选中镜头后开拍新场景（拍完自动切回自动续写）",
        modeInitialTitle: "彻底断开前置关联，另起一段无上下文的独立新片头",
        modeStrictTitle: "必须从当前选中镜头接力，无素材时报错",
        sectionViewFilter: "视图与筛选",
        viewTree: "关系树",
        viewTreeTitle: "分支血缘故事板视图",
        viewDeck: "卡片流",
        viewDeckTitle: "横向卡片流视图",
        searchPlaceholder: "搜索名称 / 提示词...",
        ratingAll: "全部",
        ratingAllTitleValue: "全部 (1-5 ⭐)",
        rating3TitleValue: "3 星及以上 (⭐⭐⭐+)",
        rating4TitleValue: "4 星及以上 (⭐⭐⭐⭐+)",
        rating5TitleValue: "仅 5 星 (⭐⭐⭐⭐⭐)",
        ratingOnlyTitle: "仅显示 {value}",
        focusMainline: "仅看当前主线",
        focusMainlineTitle: "仅展示当前选中镜头的血缘主线，隐藏无关分支",
        sortRootsNewest: "↓ 新片头",
        sortRootsOldest: "↑ 早片头",
        sortNewestRootsTitle: "切换独立片头排序：最新片头置顶 / 按时间顺序从上往下",
        advPathPlaceholder: "外部 Clip 目录路径...",
        btnRefresh: "刷新",
        importVideo: "＋ 导入视频",
        ghostImport: "导入",
        importAfter: "在此镜头后导入视频",
        importVae: "请先将 H3 视频 VAE 和音频 VAE 接到镜头库的两个输入端口。",
        importRunning: "正在排队或编码…",
        importFailed: "导入失败或已中断，请检查 ComfyUI 队列。",
        importTimeout: "等待超时，请先检查队列和镜头库，避免重复导入。",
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
        initialSelectionLabel: "✨ 独立新片头 (无历史上下文)",
        sceneCutSelectionBadge: "✂️ 切镜新场景",
        sceneCutSelectionLabel: "将在 \"{tag}\" 之后全新生成（不继承画面，拍完自动恢复接力）",
        sceneCutNoTargetToast: "当前库为空，已直接设为全新首段",
        sceneCutAutoSwitchedToast: "已生成切镜 \"{tag}\"，自动切回连续接力",
        treeEdgeSceneCutBadge: "✂️ 切镜",
        deckSceneCutFrom: "✂️ 切镜自: {id}",
        bridgeLabel: "双端重生成",
        bridgeShortcut: "重生成",
        bridgeChoose: "选择要接回的下一段",
        bridgePrepare: "使用两端上下文",
        bridgeTitle: "重生成 {clip}",
        bridgeLeft: "锁定 {tag} 片尾",
        bridgeRight: "锁定 {tag} 片头",
        bridgeHint: "调整提示词后排队",
        bridgeCancel: "取消重生成设置",
        bridgeSaved: "新版本已归档并接回原路线",
        versionOriginal: "原版",
        versionRetake: "新版",
        versionMaskEdit: "重绘版",
        repaintSource: "重绘自 {clip}",
        repaintAgain: "再次重绘 {clip}",
        maskEditLabel: "遮罩重绘",
        lockLeft: "锁前", lockRight: "锁后",
        lockNone: "不锁定", lockPrev: "仅锁前", lockNext: "仅锁后", lockBoth: "前后锁定",
        lockMissingLeft: "无相邻前镜", lockMissingRight: "无相邻后镜",
        lockPrevHelp: "锁定上一镜头的结尾", lockNextHelp: "锁定下一镜头的开头并建立回接路线",
        lockBranch: "选择回接镜头", lockRejoin: "另存新版并接回下一镜头",
        maskEditActive: "当前重绘源",
        maskEditLatest: "重绘最新镜头",
        maskEditEnd: "重绘截止位置",
        maskEditHere: "重绘到当前画面",
        maskEditReset: "已恢复整段重绘",
        maskEditChoose: "设为重绘源",
        maskEditTitle: "重绘 {clip}",
        maskEditSub: "保留原片和音频",
        maskEditCut: "重绘前 {sec} 秒，保留原片",
        maskEditHint: "排队后另存为新版本",
        maskEditMode: "使用外部遮罩重绘当前镜头。点击自动续写可跳过遮罩分支。",
        maskWireHint: "请把树谱 Latent 接到应用器的上一段 Latent，并连接重绘遮罩。",
        maskRestart: "当前 ComfyUI 后端未加载遮罩功能。请完整重启 ComfyUI，再按 Ctrl+F5 刷新。",
        maskDirect: "当前是直接重绘。要切换模式，请把树谱 Latent 接到应用器的上一段 Latent。",
        maskEditConflict: "请先取消接尾或重生成设置",
        maskEditSelect: "请先选择已有镜头",
        maskEditSaved: "重绘版已归档，原片已保留",
        versionTailConnect: "接续",
        tailConnectBadge: "⏳ 即将生成 · 首尾接续",
        tailConnectLoopBadge: "⏳ 即将生成 · 闭环接续",
        tailConnectTitle: "首尾接续",
        tailConnectLoopTitle: "首尾闭环",
        tailConnectInitBadge: "⏳ 即将生成 · 尾接新片头",
        tailConnectInitTitle: "尾部固定新片头",
        tailConnectInitSub: "零上文 · 另起新主线",
        tailConnectCutBadge: "⏳ 即将生成 · 尾接切镜",
        tailConnectCutTitle: "尾部固定新场景",
        tailConnectLeft: "片头接「{tag}」片尾",
        tailConnectLeftCut: "片头接「{tag}」{sec}s",
        tailConnectRight: "片尾接「{tag}」片头",
        tailConnectHint: "拖右端可改连 · 排队生成",
        tailConnectPortHint: "拖动连线或点击，指定尾部上下文镜头",
        tailConnectClearTitle: "取消尾部上下文",
        tailConnectPickBanner: "🎯 请点击任意镜头作为尾部接续目标（Esc 取消）",
        tailConnectPickCancel: "取消",
        tailConnectSidebarLabel: "🔗 尾部上下文 (首尾接续)",
        tailConnectSidebarNone: "无（普通续写）",
        tailConnectSidebarPick: "🎯 点选",
        tailConnectSidebarPickActive: "取消点选",
        tailConnectLoopTag: "闭环",
        tailConnectArmedToast: "已指定尾部上下文 · 接续至「{tag}」片头",
        tailConnectLoopToast: "已设为闭环接续 · 片尾接回「{tag}」片头",
        tailConnectClearedToast: "已取消尾部上下文，恢复普通续写",
        tailConnectSaved: "首尾接续已归档",
        tailConnectSnapBadge: "🎯 接续至「{tag}」片头",
        tailConnectLoopSnapBadge: "🔁 闭环接回「{tag}」片头",
        tailConnectCancelBtn: "取消尾接",
        modalEditOrderLabel: "剪辑串联",
        orderWireHint: "拖到下一个镜头，建立切镜串联",
        orderDetachHint: "拖到空白处松开，断开切镜串联",
        orderDetachRelease: "松开断开 · Esc 取消",
        orderDetached: "已断开「{tag}」的前置切镜",
        orderWireTarget: "切镜接到「{tag}」之后",
        orderWireSaved: "已串联 {from} → {to}",
        orderWireCycle: "不能连接自身或形成循环",
        orderWireSize: "分辨率不同 · {from} / {to}",
        orderWireUnknown: "无法确认分辨率，不能串联",
        modalOrderStandalone: "🌱 独立开篇 (不接在前镜头后)",
        modalOrderAfterClip: "✂️ 切镜接在 [{tag}] 之后",
        modalOrderContinuation: "无缝续写自「{tag}」",
        modalOrderLocked: "无缝续写沿用生成时的前置镜头",
        modalOrderNoAlternatives: "暂无可连接的前置镜头",
        modalOrderReset: "重置",
        modalOrderResetTitle: "恢复到第一次调整前的位置",
        modalOrderResetFailed: "恢复原串联失败",
        modalOrderUpdateFailed: "更新关联失败",
        starTitle: "评级: {star} 星 (点击修改)",
        modalCloseTitle: "关闭 (Esc)",
        renameClip: "重命名片段",
        renameSave: "保存名称",
        renameResetHint: "留空可恢复原名称",
        renameFailed: "重命名失败，请重试",
        modalProjectLabel: "归属项目:",
        modalSpecsLabel: "规格参数:",
        modalResolutionLabel: "视频分辨率",
        modalSpecsValue: "{frames} 帧 | {sec} 秒 ({fps} fps)",
        modalPaddingLabel: "尾部补帧",
        modalPaddingValue: "{frames} 帧（不计入正片）",
        modalBorrowLabel: "相邻镜头借帧",
        modalBorrowValue: "前借 {before} 帧 · 后借 {after} 帧",
        modalCreatedLabel: "生成时间:",
        modalUnknown: "未知",
        modalRatingLabel: "品质评级:",
        modalParentLabel: "父镜头血缘:",
        modalPromptLabel: "正向描述词 (Prompt):",
        modalCopyPromptBtn: "📋 复制提示词",
        modalCopyPromptDone: "✅ 已复制",
        modalCopyPromptFail: "❌ 复制失败",
        modalSelectBtn: "🎯 设为当前接力源",
        modalBranchBtnDefault: "✂️ 从当前画面续写",
        modalBranchBtnAt: "✂️ 从 {sec}s 处续写",
        modalDeleteBtn: "🗑️ 删除镜头",
        branchCutLabel: "下一段从哪接续",
        branchCutResetBtn: "↺ 回到片尾",
        branchCutAtEnd: "片尾 (完整 {sec}s)",
        branchCutAtMid: "{sec}s 处接续（舍弃后 {drop}s）",
        toastBranchCut: "已定在 {sec}s 处接续 · {tag}",
        toastBranchReset: "已恢复从片尾接续",
        errBackendOffline: "未连接到后台服务或素材库为空 (HTTP {status})",
        deckActiveBadge: "当前接力源",
        deckAutoTitle: "✨ Auto / 自动最新",
        deckAutoMetrics: "首段开辟 / 持续自动",
        deckAutoLineage: "自动识别上下文 | 续写最新片段",
        deckInitialTitle: "✨ 全新首段",
        deckInitialLineage: "无历史上下文（Auto 模式）",
        deckEmpty: "素材库暂无片段，执行生成后将自动收入...",
        deckPlayTitle: "视听播放",
        deckDeleteTitle: "删除该镜头及磁盘文件",
        deckFramesUnit: "{frames}帧",
        deckDerivedFrom: "↳ 衍生自: {id}",
        deckParentTitle: "父镜头: {id}",
        treeEmpty: "当前项目暂无镜头，执行一次生成后会自动呈现故事板血缘树",
        ghostBadgeContinue: "⏳ 即将生成 · 续写",
        ghostTitleContinue: "续写下一段",
        ghostSubContinue: "无缝接力「{tag}」片尾",
        ghostBadgeBranch: "⏳ 即将生成 · ✂️ {sec}s",
        ghostTitleBranch: "分叉新支线",
        ghostSubBranch: "从「{tag}」{sec}s 处分叉",
        ghostBadgeCut: "⏳ 即将生成 · 切镜",
        ghostTitleCut: "新场景首镜",
        ghostSubCut: "零继承 · 紧接「{tag}」后",
        ghostBadgeInitial: "⏳ 即将生成 · 新片头",
        ghostTitleInitial: "独立新片头",
        ghostSubInitial: "零上下文 · 另起新主线",
        ghostBadgeBlocked: "⚠ 缺少源镜头",
        ghostTitleBlocked: "无法严格接力",
        ghostSubBlocked: "请先切换为自动/切镜，或先生成首段",
        ghostHintContinue: "执行队列后将落盘于此",
        ghostHintCut: "拍完自动切回连续接力",
        ghostHintInitial: "与现有分支互不干扰",
        ghostHintBlocked: "当前库空 · 执行将报错",
        sectionStage: "采样阶段",
        stagePass1: "1采草稿",
        stagePass1Title: "跳过二采采样器，快速抽卡并仅保存一采 latent.safetensors",
        stageTwoPass: "1+2采高清",
        stageTwoPassTitle: "一采后无缝接二采，同时保存 latent.safetensors 与 pass2_latent.safetensors",
        stagePass2Only: "补跑2采",
        stagePass2OnlyTitle: "跳过一采，读取当前镜头一采草稿原地补跑二采高清",
        passFilterAll: "全部",
        passFilter1: "仅1采",
        passFilter2: "已2采",
        passBadge1: "1采",
        passBadge2: "2采 HD",
        passBadgeSplit: "分段",
        passBadge2Title: "已二采高清：{p1} → {p2}",
        passBadge1Title: "仅一采草稿：{p1}",
        passBadgeSplitTitle: "连续分段 1.0× (SplitWarmup)：{p1}",
        passStackCompareHint: "点击直接对比一采与二采高清（{p1} → {p2}）",
        passStackBackP1: "切看 1采 · {res}",
        passStackBackP1Derived: "切看 1采(派生) · {res}",
        passStackBackP2: "切看 2采 HD · {res}",
        passStackFlipToP1Hint: "点击翻出一采卡片（{res}）",
        passStackFlipToP2Hint: "点击切回二采高清卡片（{res}）",
        passCardP1LatentOverlay: "一采 Latent 已存档",
        passCardP1DecodeHint: "点「1采」或详情一键解码预览",
        passMixedWarn: "⚠ 含 {count} 段仅1采",
        ghostBadgePass1Suffix: " · 仅1采",
        ghostBadgePass2Suffix: " · 1+2采",
        ghostBadgeUpgrade: "⏳ 即将精修 · 补跑2采",
        ghostTitleUpgrade: "补跑二采「{tag}」",
        ghostSubUpgrade: "跳过一采 · 原地升级为二采高清",
        ghostHintUpgrade: "排队后直接补写 pass2_latent.safetensors",
        ghostTitleUpgradeBlocked: "无法补跑二采",
        ghostSubUpgradeBlocked: "请先在媒体库中选中一个已有镜头",
        pass2UpgradeSelectToast: "已切换至「补跑2采」· 排队即可升级「{tag}」",
        pass2UpgradeDoneToast: "✅ 「{tag}」已升级为二采高清",
        pass2NoClipToast: "当前库为空，请先生成一采镜头",
        passBadgeUpgrading: "1采 ➔ 2采",
        passBadgeUpgradeQuick: "↑ 补2采",
        passBadgeUpgradeQuickTitle: "点击一键切换至「补跑2采」并锁定当前镜头（再次点击取消）",
        pass2UpgradeCancelToast: "已取消补跑2采 · 恢复「1+2采高清」",
        passUpgradeRibbon: "⬆ 排队原地补跑二采",
        passRerunRibbon: "⬆ 排队原地重跑二采",
        stageUpgradeTargetHint: "🎯 原地升级「{tag}」（不新建镜头）",
        stageUpgradeNoTargetHint: "⚠ 请先选中一个已有镜头",
        modalPass1Res: "一采: {res}",
        modalPass2Res: "二采: {res} (HD)",
        modalPass1OnlyTag: "仅一采草稿",
        modalUpgradePass2Btn: "⬆ 补跑二采高清",
        modalDeletePass2Btn: "移除二采",
        modalRerunPass2Btn: "重跑二采",
        confirmDeletePass2: "确定移除「{tag}」的二采高清文件 (pass2_latent.safetensors) 并回退为一采吗？\n一采数据与血缘链接会完整保留。",
        toastDeletedPass2: "已移除二采并回退一采 · {tag}",
        deletePass2Failed: "移除二采失败",
        compareTabPass2: "二采 HD",
        compareTabPass1: "一采",
        compareTabWipe: "卷帘对比",
        compareTabSide: "并排对比",
        compareSameRes: "同分精修",
        compareReset50: "重置 50%",
        compareSliderTitle: "拖拽对比一采与二采画面",
        comparePass1Corner: "一采 · {res}",
        comparePass2Corner: "二采 HD · {res}",
        comparePlayBtn: "播放",
        comparePauseBtn: "暂停",
        compareMuteBtn: "静音",
        compareUnmuteBtn: "有声",
        comparePrevFrame: "◀ 1帧",
        compareNextFrame: "1帧 ▶",
        compareZoom1x: "1×",
        compareZoom2x: "2× 细节",
        compareHotkeysHint: "Space 播放 · ←/→ 逐帧 · 1-4 切视图",
        passCardP1Title: "一采 (Pass 1)",
        passCardP2Title: "二采 (Pass 2 HD)",
        passCardLatentSaved: "Latent 已存档",
        passCardLatentMissing: "缺失",
        passCardPreviewReady: "预览已就绪",
        passCardLatentOnly: "仅 Latent (未解码)",
        passCardHdReady: "高清已就绪",
        passCardNotRun: "尚未二采",
        passCardViewBtn: "查看",
        passCardDecodeBtn: "解码预览",
        passCardResLabel: "分辨率",
        passCardLatentLabel: "Latent",
        passCardVideoLabel: "视频",
        p1EmptyTitle: "一采 Latent 已存档，尚未生成预览视频",
        p1EmptySub: "已保留 {res} 原始一采 latent.safetensors（{size}），可一键按需解码为视频并与二采实时对比。",
        p1EmptySubDerived: "当前镜头来自截断 x0 二采，一采 Latent 为二采高清收敛后下采样派生的干净低清参考（{res} · {size}），可用于接续及对比。",
        twoPassModeFull: "完整一采 + 超分精修",
        twoPassModeTruncated: "截断 x0 + 超分精修（一采为高清派生低清）",
        twoPassModeSplit: "连续分段 1.0× (SplitWarmup)",
        passCardDerivedLowRes: "高清派生低清",
        passCardSplitNoP1: "连续轨迹（无独立一采）",
        p1DecodeBtn: "⚡ 一键解码一采视频并对比",
        p1Decoding: "正在解码一采预览...",
        p1DecodeDoneToast: "✅ 一采预览解码完成",
        p1DecodeFailed: "一采预览解码失败：{err}",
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
        sectionMode: "Generation mode",
        modeAutoLabel: "Auto Continue",
        modeCutLabel: "New Scene Cut",
        modeInitialLabel: "Independent Root",
        modeStrictLabel: "Strict Chain",
        modeAutoTitle: "Start fresh when empty, or auto-continue from the latest clip",
        modeCutTitle: "Start a fresh shot ordered cleanly after the selected clip (auto-resumes chaining after generating)",
        modeInitialTitle: "Generate a brand-new standalone root clip disconnected from previous shots",
        modeStrictTitle: "Require continuation from the selected/latest clip (errors if empty)",
        sectionViewFilter: "View & Filter",
        viewTree: "Tree",
        viewTreeTitle: "Branch lineage storyboard tree view",
        viewDeck: "Deck",
        viewDeckTitle: "Horizontal card deck view",
        searchPlaceholder: "Search name / prompt...",
        ratingAll: "All",
        ratingAllTitleValue: "All (1-5 ⭐)",
        rating3TitleValue: "3+ ⭐ (⭐⭐⭐+)",
        rating4TitleValue: "4+ ⭐ (⭐⭐⭐⭐+)",
        rating5TitleValue: "5 ⭐ (⭐⭐⭐⭐⭐)",
        ratingOnlyTitle: "Show only {value}",
        focusMainline: "Mainline Only",
        focusMainlineTitle: "Show only the active lineage path and hide unrelated branches",
        sortRootsNewest: "↓ Newest",
        sortRootsOldest: "↑ Oldest",
        sortNewestRootsTitle: "Toggle standalone root order: newest roots at top vs chronological",
        advPathPlaceholder: "External clip folder path...",
        btnRefresh: "Refresh",
        importVideo: "+ Import video",
        ghostImport: "Import",
        importAfter: "Import video after this shot",
        importVae: "Connect both H3 video and audio VAE loaders to the Clip Bin.",
        importRunning: "Queued or encoding…",
        importFailed: "Import failed or interrupted. Check the ComfyUI queue.",
        importTimeout: "Check the queue and library before retrying.",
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
        initialSelectionLabel: "✨ Independent Root (No Prior Context)",
        sceneCutSelectionBadge: "✂️ New Scene Cut",
        sceneCutSelectionLabel: "Fresh shot after \"{tag}\" (no latent carryover; auto-resumes chaining after run)",
        sceneCutNoTargetToast: "Project empty — armed as initial clip",
        sceneCutAutoSwitchedToast: "Scene cut \"{tag}\" saved — auto-resumed continuation",
        treeEdgeSceneCutBadge: "✂️ Cut",
        deckSceneCutFrom: "✂️ Cut from: {id}",
        bridgeLabel: "Two-Sided Regeneration",
        bridgeShortcut: "Retake",
        bridgeChoose: "Choose the next clip to rejoin",
        bridgePrepare: "Use Both Contexts",
        bridgeTitle: "Regenerate {clip}",
        bridgeLeft: "Lock the tail of {tag}",
        bridgeRight: "Lock the head of {tag}",
        bridgeHint: "Edit the prompt, then queue",
        bridgeCancel: "Cancel Regeneration Setup",
        bridgeSaved: "New take saved and linked to the original route",
        versionOriginal: "Original",
        versionRetake: "Retake",
        versionMaskEdit: "Repaint",
        repaintSource: "Repaint of {clip}",
        repaintAgain: "Repaint {clip} again",
        maskEditLabel: "Mask Edit",
        lockLeft: "Previous", lockRight: "Next",
        lockNone: "Unlocked", lockPrev: "Previous only", lockNext: "Next only", lockBoth: "Both locked",
        lockMissingLeft: "No previous shot", lockMissingRight: "No next shot",
        lockPrevHelp: "Lock the end of the preceding shot", lockNextHelp: "Lock and rejoin the start of the following shot",
        lockBranch: "Choose a rejoin shot", lockRejoin: "Save and rejoin the next shot",
        maskEditActive: "Edit source",
        maskEditLatest: "Repaint latest shot",
        maskEditEnd: "Repaint until",
        maskEditHere: "Repaint up to this frame",
        maskEditReset: "Full shot selected for repainting",
        maskEditChoose: "Select for repainting",
        maskEditTitle: "Repaint {clip}",
        maskEditSub: "Keep original and audio",
        maskEditCut: "Repaint first {sec}s, keep original",
        maskEditHint: "Queue to save a new version",
        maskEditMode: "Repaint the selected shot. Auto Continue skips the mask branch.",
        maskWireHint: "Connect the storyboard latent to the Applier context and connect its edit mask.",
        maskRestart: "Restart the ComfyUI server, then hard-refresh the page to load mask editing.",
        maskDirect: "Direct editing is active. Connect the storyboard latent to the Applier context to switch modes.",
        maskEditConflict: "Cancel the bridge or retake first",
        maskEditSelect: "Select an existing clip first",
        maskEditSaved: "Repaint saved as a new version",
        versionTailConnect: "Bridge",
        tailConnectBadge: "⏳ Next · Head-to-Tail",
        tailConnectLoopBadge: "⏳ Next · Seamless Loop",
        tailConnectTitle: "Head-to-Tail Bridge",
        tailConnectLoopTitle: "Seamless Loop",
        tailConnectInitBadge: "⏳ Next · Tail-Locked Root",
        tailConnectInitTitle: "Tail-Locked Opening",
        tailConnectInitSub: "Fresh start · Tail locked",
        tailConnectCutBadge: "⏳ Next · Tail-Locked Cut",
        tailConnectCutTitle: "Tail-Locked Scene Cut",
        tailConnectLeft: "Head ← {tag} tail",
        tailConnectLeftCut: "Head ← {tag} @ {sec}s",
        tailConnectRight: "Tail → {tag} head",
        tailConnectHint: "Drag port to re-link · Queue",
        tailConnectPortHint: "Drag wire or click to pick tail-context clip",
        tailConnectClearTitle: "Clear tail context",
        tailConnectPickBanner: "🎯 Click any clip as the tail-context target (Esc to cancel)",
        tailConnectPickCancel: "Cancel",
        tailConnectSidebarLabel: "🔗 Tail Context (Head-to-Tail)",
        tailConnectSidebarNone: "None (Normal Continue)",
        tailConnectSidebarPick: "🎯 Pick",
        tailConnectSidebarPickActive: "Cancel",
        tailConnectLoopTag: "Loop",
        tailConnectArmedToast: "Tail context locked → {tag} head",
        tailConnectLoopToast: "Loop armed → tail connects back to {tag} head",
        tailConnectClearedToast: "Tail context cleared",
        tailConnectSaved: "Head-to-tail clip saved",
        tailConnectSnapBadge: "🎯 Join {tag} head",
        tailConnectLoopSnapBadge: "🔁 Loop to {tag} head",
        tailConnectCancelBtn: "Clear Tail",
        modalEditOrderLabel: "Timeline order",
        orderWireHint: "Drag to the following shot to create a scene cut",
        orderDetachHint: "Drag to empty space to disconnect this scene cut",
        orderDetachRelease: "Release to disconnect · Esc to cancel",
        orderDetached: "Disconnected the preceding shot from “{tag}”",
        orderWireTarget: "Place after “{tag}”",
        orderWireSaved: "Linked {from} → {to}",
        orderWireCycle: "Cannot link a shot to itself or create a cycle",
        orderWireSize: "Resolution mismatch · {from} / {to}",
        orderWireUnknown: "Cannot link shots of unknown resolution",
        modalOrderStandalone: "🌱 Standalone Root (No Preceding Clip)",
        modalOrderAfterClip: "✂️ Cut after [{tag}]",
        modalOrderContinuation: "Seamless continuation of {tag}",
        modalOrderLocked: "Seamless continuation uses the original preceding clip",
        modalOrderNoAlternatives: "No eligible preceding clips",
        modalOrderReset: "Reset",
        modalOrderResetTitle: "Restore the original timeline order",
        modalOrderResetFailed: "Could not restore the original order",
        modalOrderUpdateFailed: "Failed to update link",
        starTitle: "Rating: {star} stars (click to update)",
        modalCloseTitle: "Close (Esc)",
        renameClip: "Rename clip",
        renameSave: "Save name",
        renameResetHint: "Clear the field to restore the original name",
        renameFailed: "Rename failed. Try again.",
        modalProjectLabel: "Project:",
        modalSpecsLabel: "Specs:",
        modalResolutionLabel: "Video resolution",
        modalSpecsValue: "{frames} frames | {sec}s ({fps} fps)",
        modalPaddingLabel: "End padding",
        modalPaddingValue: "{frames} frames (excluded from clip length)",
        modalBorrowLabel: "Borrowed frames",
        modalBorrowValue: "{before} before · {after} after",
        modalCreatedLabel: "Created:",
        modalUnknown: "Unknown",
        modalRatingLabel: "Rating:",
        modalParentLabel: "Parent Clip:",
        modalPromptLabel: "Prompt:",
        modalCopyPromptBtn: "📋 Copy Prompt",
        modalCopyPromptDone: "✅ Copied",
        modalCopyPromptFail: "❌ Copy Failed",
        modalSelectBtn: "🎯 Set as Active Source",
        modalBranchBtnDefault: "✂️ Continue from Here",
        modalBranchBtnAt: "✂️ Continue from {sec}s",
        modalDeleteBtn: "🗑️ Delete Clip",
        branchCutLabel: "Continue Next Clip From",
        branchCutResetBtn: "↺ End",
        branchCutAtEnd: "End (full {sec}s)",
        branchCutAtMid: "At {sec}s (drop last {drop}s)",
        toastBranchCut: "Branch from {sec}s · {tag}",
        toastBranchReset: "Restored continuation from clip end",
        errBackendOffline: "Backend unavailable or clip bin empty (HTTP {status})",
        deckActiveBadge: "Active Source",
        deckAutoTitle: "✨ Auto / Latest",
        deckAutoMetrics: "Initial / Auto-Continue",
        deckAutoLineage: "Auto Context | Continue Latest Clip",
        deckInitialTitle: "✨ Fresh Initial",
        deckInitialLineage: "No prior context (Auto mode)",
        deckEmpty: "No clips yet — run a generation to populate this project...",
        deckPlayTitle: "Play A/V preview",
        deckDeleteTitle: "Delete clip and disk files",
        deckFramesUnit: "{frames}f",
        deckDerivedFrom: "↳ Parent: {id}",
        deckParentTitle: "Parent clip: {id}",
        treeEmpty: "No clips in this project yet — run a generation to build the storyboard tree",
        ghostBadgeContinue: "⏳ Next · Continue",
        ghostTitleContinue: "Next Continuation",
        ghostSubContinue: "Seamlessly follows \"{tag}\" tail",
        ghostBadgeBranch: "⏳ Next · ✂️ {sec}s",
        ghostTitleBranch: "Mid-Clip Branch",
        ghostSubBranch: "Branch from \"{tag}\" at {sec}s",
        ghostBadgeCut: "⏳ Next · Cut",
        ghostTitleCut: "New Scene Shot",
        ghostSubCut: "Zero carryover · After \"{tag}\"",
        ghostBadgeInitial: "⏳ Next · Root",
        ghostTitleInitial: "Standalone Root",
        ghostSubInitial: "Fresh context · Separate storyline",
        ghostBadgeBlocked: "⚠ No Source Clip",
        ghostTitleBlocked: "Strict Chain Blocked",
        ghostSubBlocked: "Switch to Auto or New Scene Cut first",
        ghostHintContinue: "Will appear here after Queue",
        ghostHintCut: "Auto-resumes chaining after run",
        ghostHintInitial: "Independent from existing branches",
        ghostHintBlocked: "Bin empty · Queue will error",
        sectionStage: "Sampling Stage",
        stagePass1: "Pass 1",
        stagePass1Title: "Bypass Pass 2 and save Pass-1 latent.safetensors only",
        stageTwoPass: "1+2 HD",
        stageTwoPassTitle: "Run Pass 1 then Pass 2 and save both latent files",
        stagePass2Only: "Upgrade P2",
        stagePass2OnlyTitle: "Skip Pass 1 and upgrade the selected draft clip to Pass-2 HD in place",
        passFilterAll: "All",
        passFilter1: "P1 Only",
        passFilter2: "P2 HD",
        passBadge1: "P1",
        passBadge2: "P2 HD",
        passBadgeSplit: "Split",
        passBadge2Title: "Pass 2 HD: {p1} → {p2}",
        passBadge1Title: "Pass 1 draft: {p1}",
        passBadgeSplitTitle: "Continuous Split 1.0× (SplitWarmup): {p1}",
        passStackCompareHint: "Click to compare Pass 1 vs Pass 2 HD ({p1} → {p2})",
        passStackBackP1: "View P1 · {res}",
        passStackBackP1Derived: "View P1 (Derived) · {res}",
        passStackBackP2: "View P2 HD · {res}",
        passStackFlipToP1Hint: "Click to flip to Pass-1 card ({res})",
        passStackFlipToP2Hint: "Click to flip back to Pass-2 HD card ({res})",
        passCardP1LatentOverlay: "Pass-1 Latent Archived",
        passCardP1DecodeHint: "Click P1 badge or Details to decode",
        passMixedWarn: "⚠ {count} P1-only",
        ghostBadgePass1Suffix: " · P1",
        ghostBadgePass2Suffix: " · 1+2 HD",
        ghostBadgeUpgrade: "⏳ Upgrade · Pass 2",
        ghostTitleUpgrade: "Upgrade “{tag}”",
        ghostSubUpgrade: "Skip Pass 1 · Refine draft to HD in place",
        ghostHintUpgrade: "Writes pass2_latent.safetensors on Queue",
        ghostTitleUpgradeBlocked: "Cannot Upgrade",
        ghostSubUpgradeBlocked: "Select an existing clip first",
        pass2UpgradeSelectToast: "Switched to Upgrade P2 · Queue to refine “{tag}”",
        pass2UpgradeDoneToast: "✅ “{tag}” upgraded to Pass-2 HD",
        pass2NoClipToast: "No clips yet — generate a Pass-1 draft first",
        passBadgeUpgrading: "P1 ➔ P2",
        passBadgeUpgradeQuick: "↑ P2",
        passBadgeUpgradeQuickTitle: "Click to arm Upgrade P2 on this clip (click again to cancel)",
        pass2UpgradeCancelToast: "Canceled Upgrade P2 · Restored 1+2 HD",
        passUpgradeRibbon: "⬆ Queue to upgrade in place",
        passRerunRibbon: "⬆ Queue to re-run Pass 2",
        stageUpgradeTargetHint: "🎯 In-place upgrade: “{tag}” (no new shot)",
        stageUpgradeNoTargetHint: "⚠ Select an existing clip first",
        modalPass1Res: "P1: {res}",
        modalPass2Res: "P2: {res} (HD)",
        modalPass1OnlyTag: "Pass-1 draft only",
        modalUpgradePass2Btn: "⬆ Upgrade to Pass-2 HD",
        modalDeletePass2Btn: "Remove P2",
        modalRerunPass2Btn: "Re-run P2",
        confirmDeletePass2: "Remove pass2_latent.safetensors for “{tag}” and revert to Pass 1?\nPass-1 data and lineage links stay intact.",
        toastDeletedPass2: "Reverted to Pass 1 · {tag}",
        deletePass2Failed: "Failed to remove Pass-2 latent",
        compareTabPass2: "P2 HD",
        compareTabPass1: "P1",
        compareTabWipe: "Wipe",
        compareTabSide: "Side-by-Side",
        compareSameRes: "Same-Res",
        compareReset50: "Reset 50%",
        compareSliderTitle: "Drag to compare Pass 1 and Pass 2",
        comparePass1Corner: "P1 · {res}",
        comparePass2Corner: "P2 HD · {res}",
        comparePlayBtn: "Play",
        comparePauseBtn: "Pause",
        compareMuteBtn: "Muted",
        compareUnmuteBtn: "Sound",
        comparePrevFrame: "◀ 1f",
        compareNextFrame: "1f ▶",
        compareZoom1x: "1×",
        compareZoom2x: "2× Zoom",
        compareHotkeysHint: "Space play · ←/→ step · 1-4 views",
        passCardP1Title: "Pass 1",
        passCardP2Title: "Pass 2 HD",
        passCardLatentSaved: "Latent saved",
        passCardLatentMissing: "Missing",
        passCardPreviewReady: "Preview ready",
        passCardLatentOnly: "Latent only",
        passCardHdReady: "HD ready",
        passCardNotRun: "Not run",
        passCardViewBtn: "View",
        passCardDecodeBtn: "Decode",
        passCardResLabel: "Res",
        passCardLatentLabel: "Latent",
        passCardVideoLabel: "Video",
        p1EmptyTitle: "Pass-1 latent archived — preview not decoded yet",
        p1EmptySub: "Original {res} latent.safetensors ({size}) is preserved. Decode it on demand to compare with Pass 2.",
        p1EmptySubDerived: "This clip used Truncated x0 Two-Pass; the saved Pass-1 latent is a clean low-res reference derived from the converged HD result ({res} · {size}).",
        twoPassModeFull: "Full Pass-1 + Refine",
        twoPassModeTruncated: "Truncated x0 + Upscale (Pass-1 HD-derived)",
        twoPassModeSplit: "Continuous Split 1.0× (SplitWarmup)",
        passCardDerivedLowRes: "HD-derived low-res",
        passCardSplitNoP1: "Continuous trajectory (no standalone Pass-1)",
        p1DecodeBtn: "⚡ Decode Pass-1 Preview & Compare",
        p1Decoding: "Decoding Pass-1 preview...",
        p1DecodeDoneToast: "✅ Pass-1 preview decoded",
        p1DecodeFailed: "Pass-1 preview decode failed: {err}",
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

async function runLineageExportOnly(sourceNode, widgetOverrides = [], requireLineage = false) {
    const graph = sourceNode?.graph || app?.graph;
    if (!graph || !Array.isArray(graph._nodes)) {
        return { ok: false, reason: "graph_unavailable" };
    }
    const linksMap = graph.links || {};
    const nodeById = new Map(graph._nodes.map(n => [n.id, n]));

    // 1. Find downstream MiniMaxClipBinLineageDecode nodes connected to sourceNode
    const lineageDecoders = [];
    for (const out of (sourceNode.outputs || [])) {
        if (requireLineage && out.name !== "lineage") continue;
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

    const savedValues = widgetOverrides.map(([widget]) => [widget, widget.value]);
    try {
        for (const [widget, value] of widgetOverrides) widget.value = value;
        await app.queuePrompt(0, 1);
        return { ok: true, exportNodeCount: exportNodeIds.size };
    } finally {
        for (const [widget, value] of savedValues) widget.value = value;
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

// Follow the latent input to the actual picker. Merely previewing a SAM
// mask or connecting a different picker's frames does not arm a repaint.
function pickerMaskWiring(picker) {
    const graph = picker.graph || app.graph;
    const nodes = graph?._nodes || [];
    const type = n => n?.comfyClass || n?.type || "";
    function source(node, name) {
        const seen = new Set();
        let slot = node.inputs?.findIndex(i => i.name === name);
        const expected = node.inputs?.[slot]?.type || (name === "mask" ? "MASK" : "LATENT");
        while (node && !seen.has(node)) {
            seen.add(node);
            const id = node.inputs?.[slot]?.link;
            if (id == null) return null;
            const link = graph.links?.get?.(id) ?? graph.links?.[id];
            const output = Number(link?.origin_slot ?? 0);
            node = node.getInputNode?.(slot) || graph.getNodeById?.(link?.origin_id)
                || nodes.find(n => n.id === link?.origin_id);
            if (!node || node.mode === 2) return null;
            if (node.mode === 4) {
                const inputs = node.inputs || [];
                const outType = node.outputs?.[output]?.type || expected;
                const compatible = (a, b) => globalThis.LiteGraph?.isValidConnection?.(a, b)
                    ?? (a === b || a === "*" || b === "*");
                const accepts = i => i && compatible(i.type, expected) && compatible(i.type, outType);
                slot = accepts(inputs[output]) ? output : inputs.findIndex(i => i.type === expected);
                if (slot < 0) slot = inputs.findIndex(accepts);
            } else if (type(node) === "GetNode") {
                const variable = node.widgets?.[0]?.value;
                node = variable && nodes.find(n => n.mode !== 2 && type(n) === "SetNode" && n.widgets?.[0]?.value === variable);
                slot = 0;
            } else if (type(node) === "Reroute") {
                slot = 0;
            } else {
                return node === picker && output !== 0 ? null : node;
            }
        }
        return null;
    }
    let direct = false;
    const switchable = nodes.some(applier => {
        if (type(applier) !== "MiniMaxPrefixCacheApplier" || [2, 4].includes(applier.mode)
            || !source(applier, "mask")) return false;
        const prev = source(applier, "context_latent");
        const target = source(applier, "target_latent");
        if (target === picker) {
            direct ||= !prev || prev === picker;
            return false;
        }
        return prev === picker && (!target || type(target) === "MiniMaxH3ReferenceToVideo");
    });
    return switchable ? "switchable" : direct ? "direct" : "none";
}

function pickerHasTwoPass(picker) {
    const graph = picker?.graph || app?.graph;
    const nodes = graph?._nodes || [];
    const links = graph?.links || {};
    const getLink = (id) => (id == null ? null : (typeof links.get === "function" ? links.get(id) : links[id]));
    const byId = new Map(nodes.filter(Boolean).map(n => [n.id, n]));
    const type = n => n?.comfyClass || n?.type || "";
    const isBoundary = (n) => {
        const t = type(n);
        const low = t.toLowerCase();
        return t === "MiniMaxContextAVVAEDecode"
            || t === "PrefixStreamClipBinSaver"
            || t === "MiniMaxClipBinSaver"
            || low.includes("vaedecode")
            || t.startsWith("VHS_")
            || low.includes("save")
            || low.includes("export")
            || low.includes("preview");
    };
    const isDisableNoiseUpstream = (startId, visited = new Set()) => {
        const cur = byId.get(startId);
        if (!cur || visited.has(startId)) return false;
        visited.add(startId);
        if (["DisableNoise", "EmptyNoise"].includes(type(cur))) return true;
        for (const inp of (cur.inputs || [])) {
            const lnk = inp?.link != null ? getLink(inp.link) : null;
            const originId = lnk?.origin_id ?? lnk?.[1];
            if (originId != null && isDisableNoiseUpstream(originId, visited)) return true;
        }
        return false;
    };
    const usesDisableNoise = (p2Node) => {
        const seen = new Set();
        const queue = [p2Node];
        while (queue.length > 0) {
            const cur = queue.shift();
            if (!cur || seen.has(cur.id)) continue;
            if (cur !== p2Node && isBoundary(cur)) continue;
            seen.add(cur.id);
            const noiseInp = (cur.inputs || []).find(i => i?.name === "noise");
            if (noiseInp?.link != null) {
                const lnk = getLink(noiseInp.link);
                const originId = lnk?.origin_id ?? lnk?.[1];
                if (originId != null && isDisableNoiseUpstream(originId)) return true;
            }
            for (const out of (cur.outputs || [])) {
                for (const lid of (out?.links || [])) {
                    const lnk = getLink(lid);
                    const targetId = lnk?.target_id ?? lnk?.[3];
                    const nextNode = targetId != null ? byId.get(targetId) : null;
                    if (nextNode && !seen.has(nextNode.id)) queue.push(nextNode);
                }
            }
        }
        return false;
    };
    return nodes.some(n => type(n) === "MiniMaxSecondPassPrepare" && ![2, 4].includes(n.mode) && !usesDisableNoise(n));
}

app.registerExtension({
    name: "MiniMaxH3.ClipBinPicker",

    async beforeRegisterNodeDef(nodeType, nodeData, appInstance) {
        if (nodeData.name === "MiniMaxSecondPassPrepare") {
            for (const event of ["onAdded", "onConnectionsChange", "onRemoved", "onModeChange"]) {
                const original = nodeType.prototype[event];
                nodeType.prototype[event] = function (...args) {
                    const graph = this.graph || app?.graph;
                    const result = original?.apply(this, args);
                    setTimeout(() => {
                        for (const n of graph?._nodes || []) n._minimaxSyncTwoPassStage?.();
                    }, 0);
                    return result;
                };
            }
            return;
        }
        if (nodeData.name === "MiniMaxPrefixCacheApplier") {
            for (const event of ["onConnectionsChange", "onRemoved", "onModeChange"]) {
                const original = nodeType.prototype[event];
                nodeType.prototype[event] = function (...args) {
                    const graph = this.graph || app.graph;
                    const result = original?.apply(this, args);
                    // LiteGraph updates both ends of a link during the current event.
                    setTimeout(() => {
                        for (const n of graph?._nodes || []) n._minimaxSyncMaskRoute?.();
                    }, 0);
                    return result;
                };
            }
            return;
        }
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

        const missingBackend = nodeData.name === "MiniMaxClipBinTreePicker"
            && Array.isArray(nodeData.output_name) && !nodeData.output_name.includes("video_frames");
        const missingPass2Backend = Array.isArray(nodeData.output_name) && !nodeData.output_name.includes("pass2_latent");
        const onNodeCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const r = onNodeCreated ? onNodeCreated.apply(this, arguments) : undefined;
            this.imgs = null;
            this._minimaxMaskBackendMissing = missingBackend;
            setupClipBinPickerWidget(this);
            return r;
        };

        const onConfigure = nodeType.prototype.onConfigure;
        nodeType.prototype.onConfigure = function () {
            const r = onConfigure ? onConfigure.apply(this, arguments) : undefined;
            this.imgs = null;
            // Older serialized workflows may still supply exactly seven slots.
            if (!missingBackend && nodeData.name === "MiniMaxClipBinTreePicker" && this.outputs?.length === 7
                && !this.outputs.some(o => o.name === "video_frames")) {
                this.addOutput("video_frames", "IMAGE");
            }
            if (!missingPass2Backend && Array.isArray(this.outputs)
                && !this.outputs.some(o => o.name === "pass2_latent")) {
                this.addOutput("pass2_latent", "LATENT");
            }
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

const MASK_MODE = "Mask Edit (遮罩重绘)";
const MODE_OPTIONS = [
    { key: "auto", labelKey: "modeAutoLabel", value: "Auto (首段全新 / 后续自动接力)", titleKey: "modeAutoTitle" },
    { key: "cut", labelKey: "modeCutLabel", value: "Auto (首段全新 / 后续自动接力)", titleKey: "modeCutTitle" },
    { key: "initial", labelKey: "modeInitialLabel", value: "Auto (首段全新 / 后续自动接力)", titleKey: "modeInitialTitle" },
    { key: "strict", labelKey: "modeStrictLabel", value: "Strict Chaining (必须接力指定或最新镜头)", titleKey: "modeStrictTitle" },
];

const RATING_OPTIONS = [
    { key: "all", titleKey: "ratingAllTitleValue", value: "All (1-5 ⭐)", min: 1 },
    { key: "3", titleKey: "rating3TitleValue", value: "⭐⭐⭐+ (3+ ⭐)", min: 3 },
    { key: "4", titleKey: "rating4TitleValue", value: "⭐⭐⭐⭐+ (4+ ⭐)", min: 4 },
    { key: "5", titleKey: "rating5TitleValue", value: "⭐⭐⭐⭐⭐ (5 ⭐)", min: 5 },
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
            addBtn.className = "minimax-project-add-btn";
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

// Only include dependencies of the two VAE sockets. Never queue the picker,
// sampler, saver or other output branches of the user's workflow.
function buildImportPrompt(output, id, fields) {
    const prompt = Object.create(null);
    const inputs = output[id]?.inputs;
    function include(link) {
        const key = link[0];
        if (prompt[key]) return;
        const upstream = output[key];
        if (!upstream || String(key) === String(id) || /sampler|ClipBinSaver/i.test(upstream.class_type)) {
            throw Error(t("importVae"));
        }
        prompt[key] = upstream;
        for (const arg of Object.values(upstream.inputs)) {
            if (Array.isArray(arg) && arg.length === 2 && Number.isInteger(arg[1]) && output[arg[0]]) include(arg);
        }
    }
    for (const port of ["video_vae", "audio_vae"]) {
        if (!Array.isArray(inputs?.[port])) throw Error(t("importVae"));
        include(inputs[port]);
    }
    prompt.minimax_import = { class_type: "MiniMaxClipBinImportVideo",
        inputs: { ...fields, video_vae: inputs.video_vae, audio_vae: inputs.audio_vae } };
    return prompt;
}

async function queueVideoImport(prompt, status) {
    const res = await api.fetchApi("/prompt", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ prompt, client_id: api.clientId }),
    });
    const data = await res.json();
    if (!res.ok || !data.prompt_id) throw Error(data.error?.message || JSON.stringify(data));
    const id = data.prompt_id;
    const progress = ({ detail }) => {
        if (detail.prompt_id === id && detail.node === "minimax_import" && detail.max > 0)
            status.textContent = t("importRunning") + " " + Math.round(detail.value * 100 / detail.max) + "%";
    };
    api.addEventListener("progress", progress);
    try {
        for (let i = 0; i < 1200; i++) {
            await new Promise(resolve => setTimeout(resolve, 1500));
            const response = await api.fetchApi("/history/" + encodeURIComponent(id));
            if (!response.ok) continue;
            const job = (await response.json())[id];
            if (!job) continue;
            const clip = job.outputs?.minimax_import?.imported_clip?.at(-1);
            if (clip) return clip;
            const failure = job.status?.messages?.find(([type]) => type === "execution_error");
            throw Error(failure?.[1]?.exception_message || t("importFailed"));
        }
        throw Error(t("importTimeout"));
    } finally {
        api.removeEventListener("progress", progress);
    }
}

// Keep the estimate consistent with engine.video_import.canvas.
function importDimensions(width, height, edge, target) {
    const fit = !edge && target;
    let canvas;
    if (fit) {
        canvas = target;
    } else {
        let size = edge > 0 ? edge : Math.max(width, height);
        if (!edge && width * height > 768 * 1344)
            size = Math.floor(size * Math.sqrt(768 * 1344 / (width * height)) / 32) * 32;
        const scale = size / Math.max(width, height);
        const initial = [width, height].map(d => Math.max(1, Math.round(d * scale)));
        canvas = initial.map(d => Math.ceil(d / 32) * 32);
    }
    const cover = Math.max(canvas[0] / width, canvas[1] / height);
    const contain = Math.min(canvas[0] / width, canvas[1] / height);
    const picture = 1 - contain / cover <= 0.10
        ? [Math.max(canvas[0], Math.round(width * cover)), Math.max(canvas[1], Math.round(height * cover))]
        : [Math.min(canvas[0], Math.max(1, Math.round(width * contain))),
           Math.min(canvas[1], Math.max(1, Math.round(height * contain)))];
    return { picture, canvas };
}

function openImportDialog(node, project, parent, clips, onDone) {
    const zh = getComfyLocale() === "zh";
    const label = (cn, en) => zh ? cn : en;
    if (["video_vae", "audio_vae"].some(port => node.inputs?.find(i => i.name === port)?.link == null)) {
        alert(t("importVae"));
        return;
    }
    const dialog = document.createElement("dialog");
    dialog.className = "minimax-import";
    const add = (tag, text = "", container = dialog) => {
        const el = document.createElement(tag);
        el.textContent = text;
        container.appendChild(el);
        return el;
    };
    add("strong", parent ? t("importAfter") + " · " + clipName(parent) : t("importVideo") + " · " + project);
    const drop = add("label", label("选择或拖入视频 · 多选连续片段", "Choose or drop one video or a sequence"));
    const file = add("input", "", drop);
    file.type = "file";
    file.multiple = true;
    file.accept = ".mp4,.mov,.webm,.mkv,.avi,.m4v";
    file.hidden = true;
    const preview = add("video");
    preview.controls = true;
    preview.hidden = true;
    const range = add("section");
    range.hidden = true;
    const sliders = ["IN", "OUT"].map(title => {
        const slider = add("input", "", add("label", title, range));
        slider.type = "range";
        slider.min = 0;
        slider.step = "0.001";
        return slider;
    });
    const [first, last] = sliders;
    const summary = add("div", "", range);
    const shape = (parent ? [parent] : clips).find(c =>
        c.video_shape?.length === 5 && c.video_shape[1] === 24)?.video_shape;
    const target = shape ? [shape[4] * 16, shape[3] * 16] : null;
    const sizeLabel = add("label", label("分辨率", "Resolution"));
    const mode = add("select", "", sizeLabel);
    const option = (key, text) => { add("option", text, mode).value = key; };
    option(0, target ? label("自动 · 匹配镜头 ", "Auto · Match clip ") + target.join(" × ")
        : label("自动 · 等比缩放", "Auto · Fit source"));
    option(-1, label("原片尺寸", "Original size"));
    for (const n of [768, 1024, 1280, 1344, 1536, 1920])
        option(n, label("长边 ", "Long edge ") + n + " px");
    option("custom", label("自定义长边", "Custom long edge"));
    const customLabel = add("label", label("长边 (px)", "Long edge (px)"));
    const custom = add("input", "", customLabel);
    Object.assign(custom, { type: "number", min: 32, max: 4096, step: 1, value: 1280 });
    customLabel.hidden = true;
    const dimensions = add("div");
    dimensions.className = "minimax-import-dimensions";
    const edgeValue = () => mode.value === "custom" ? custom.valueAsNumber : Number(mode.value);
    const name = add("input", "", add("label", label("镜头名称", "Shot name")));
    name.maxLength = 60;
    const sound = add("input", "", add("label", label("保留原声", "Keep audio")));
    sound.type = "checkbox";
    sound.checked = true;
    const preserve = add("input", "", add("label", label("保留完整区间（多选时借用相邻帧）", "Keep full range (use adjacent frames for sequences)")));
    preserve.type = "checkbox";
    preserve.checked = true;
    const order = add("div");
    order.style.cssText = "max-height:120px;overflow:auto;white-space:pre-wrap;overflow-wrap:anywhere";
    const status = add("small", label("多选按文件名自然排序，整段入库。原片保存在 input/minimax_import。",
        "Sequences use natural filename order and whole files. Originals saved to input/minimax_import."));
    const hint = status.textContent;
    const actions = add("footer");
    const cancel = add("button", label("关闭", "Close"), actions);
    const submit = add("button", label("确认入库", "Import"), actions);
    let sources = [], url, busy = false, ready = false;
    submit.disabled = true;
    function refreshSize() {
        customLabel.hidden = mode.value !== "custom";
        const edge = edgeValue();
        submit.disabled = true;
        dimensions.textContent = label("自动适配：小幅比例差居中裁切（不补黑边），大比例差补黑边。",
            "Auto fit: center-crop small mismatches, pad large aspect gaps.");
        dimensions.classList.remove("invalid");
        if (!customLabel.hidden && (!Number.isInteger(edge) || edge < 32 || edge > 4096)) {
            dimensions.textContent = label("请输入 32 至 4096 的整数。", "Enter an integer from 32 to 4096.");
            dimensions.classList.add("invalid");
            return;
        }
        if (!range.hidden && preview.videoWidth && preview.videoHeight) {
            const { picture, canvas } = importDimensions(preview.videoWidth, preview.videoHeight, edge, target);
            const [w, h] = canvas;
            if (w > 4096 || h > 4096 || w * h > 2097152) {
                dimensions.textContent = canvas.join(" × ") + label(" 超出限制，请减小长边。",
                    " exceeds the limit. Choose a shorter edge.");
                dimensions.classList.add("invalid");
                return;
            }
            if (picture[0] > w || picture[1] > h) {
                dimensions.textContent = label("等比铺满 ", "Cover ") + picture.join(" × ") +
                    label(" · 居中裁切入库 ", " · Center-cropped to ") + canvas.join(" × ");
            } else if (picture[0] < w || picture[1] < h) {
                dimensions.textContent = label("等比画面 ", "Picture ") + picture.join(" × ") +
                    label(" · 比例差异较大，已补黑边至 ", " · Large aspect gap, padded to ") + canvas.join(" × ");
            } else {
                dimensions.textContent = label("等比画面 ", "Picture ") + picture.join(" × ");
            }
            if (target && (target[0] !== w || target[1] !== h))
                dimensions.textContent += label("。与项目尺寸不同，整链导出建议选自动。",
                    ". For a matching export size, choose Auto.");
        }
        submit.disabled = busy || !ready;
    }
    mode.onchange = custom.oninput = refreshSize;
    refreshSize();
    const update = moved => {
        let a = +first.value, b = +last.value;
        if (moved === first) b = Math.max(a, b);
        else a = Math.min(a, b);
        first.value = a;
        last.value = b;
        const count = Math.round((b - a) * 24);
        const frames = count < 5 ? 0 : preserve.checked ? count : 5 + 17 * Math.floor((count - 5) / 17);
        ready = frames > 0;
        refreshSize();
        summary.textContent = frames ? label("预计入库 ", "Estimated ") +
            Math.max(0, b - frames / 24).toFixed(3) + " – " + b.toFixed(3) + " s · " + frames + " f · 24 fps"
            : label("请至少选择 5 帧", "Select at least 5 frames");
        if (moved) preview.currentTime = +moved.value;
    };
    sliders.forEach(slider => slider.oninput = () => update(slider));
    preserve.onchange = () => { if (!range.hidden) update(); };
    function choose(items) {
        if (busy) return;
        const sorted = Array.from(items).sort((a, b) => a.name.localeCompare(b.name, undefined, {numeric: true}));
        const item = sorted[0];
        if (!item || busy) return;
        sources = sorted;
        const batch = sources.length > 1;
        preserve.disabled = name.disabled = batch;
        if (batch) preserve.checked = true;
        order.textContent = batch ? sources.map((f, i) => (i + 1) + ". " + f.name).join("\n") : "";
        status.textContent = hint;
        name.value = batch ? "" : item.name.replace(/\.[^.]+$/, "").slice(0, 60);
        if (url) URL.revokeObjectURL(url);
        range.hidden = true;
        ready = false;
        refreshSize();
        preview.pause();
        preview.hidden = batch;
        if (batch) {
            preview.removeAttribute("src");
            ready = true;
            refreshSize();
            return;
        }
        preview.src = url = URL.createObjectURL(item);
    }
    preview.onloadedmetadata = () => {
        if (sources.length !== 1) return;
        if (!Number.isFinite(preview.duration)) return preview.onerror();
        range.hidden = false;
        first.max = last.max = preview.duration;
        last.value = preview.duration;
        first.value = 0;
        update();
        preview.currentTime = +first.value;
    };
    preview.onerror = () => {
        range.hidden = preview.hidden = true;
        status.textContent = label("浏览器无法预览，将选择整段视频。", "No browser preview. Using the full video.");
        ready = true;
        refreshSize();
    };
    file.onchange = () => choose(file.files);
    dialog.ondragover = e => e.preventDefault();
    dialog.ondrop = e => { e.preventDefault(); e.stopPropagation(); choose(e.dataTransfer.files); };
    cancel.onclick = () => dialog.close();
    dialog.onclose = () => {
        preview.pause();
        if (url) URL.revokeObjectURL(url);
        dialog.remove();
    };
    submit.onclick = async () => {
        if (busy || !sources.length || submit.disabled) return;
        busy = true;
        preview.pause();
        for (const control of [file, name, sound, mode, custom, preserve, ...sliders]) control.disabled = true;
        submit.disabled = true;
        status.textContent = label("正在上传…", "Uploading…");
        try {
            const { output } = await app.graphToPrompt();
            const prompt = buildImportPrompt(output, node.id, {
                project, parent: parent?.clip_id || "", name: name.value, keep_audio: sound.checked,
                long_edge: edgeValue(),
                start: range.hidden ? 0 : +first.value,
                // Let FFmpeg read through EOF even when browser duration is rounded.
                end: range.hidden || +last.value >= preview.duration - 0.001 ? 0 : +last.value,
            });
            const filenames = [];
            for (const source of sources) {
                status.textContent = label("正在上传 ", "Uploading ") + (filenames.length + 1) + "/" + sources.length;
                const body = new FormData();
                body.append("image", source);
                body.append("subfolder", "minimax_import");
                body.append("type", "input");
                const upload = await api.fetchApi("/upload/image", { method: "POST", body });
                if (!upload.ok) throw Error(label("上传失败 ", "Upload failed ") + upload.status);
                filenames.push((await upload.json()).name);
            }
            prompt.minimax_import.inputs.filename = filenames[0];
            if (preserve.checked) prompt.minimax_import.inputs.sequence = JSON.stringify(filenames);
            status.textContent = t("importRunning");
            const id = await queueVideoImport(prompt, status);
            dialog.close();
            onDone(id);
        } catch (err) {
            busy = submit.disabled = false;
            for (const control of [file, name, sound, mode, custom, ...sliders]) control.disabled = false;
            name.disabled = preserve.disabled = sources.length > 1;
            refreshSize();
            status.textContent = err.message;
            if (!dialog.open) alert(err.message);
        }
    };
    document.body.appendChild(dialog);
    dialog.showModal();
}

function clipCanvasSize(clip) {
    const shape = clip?.video_shape;
    const valid = n => Number.isSafeInteger(n) && n > 0;
    if (Array.isArray(shape) && shape.length === 5 && shape[1] === 24 && shape.slice(3).every(valid))
        return [shape[4] * 16, shape[3] * 16];
    const size = clip?.resolution;
    return Array.isArray(size) && size.length === 2 && size.every(valid) ? size : null;
}

function orderSizeError(parent, child) {
    const from = clipCanvasSize(parent)?.join("×"), to = clipCanvasSize(child)?.join("×");
    if (!from || !to) return t("orderWireUnknown");
    return from === to ? "" : t("orderWireSize", {from, to});
}

function editableOrder(clip) {
    return clip.order_editable ?? !(clip.parent_clip_id && clip.link_type !== "scene_cut" &&
        Number(clip.minimax_prefix_frames || 0) > 0);
}

async function postClipOrder(project, clip_id, parent_clip_id, reset = false) {
    const link_type = parent_clip_id ? "scene_cut" : "continue";
    const r = await api.fetchApi("/minimax/clip_bin/reparent" + (reset ? "/reset" : ""), {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ project, clip_id, parent_clip_id, link_type }),
    });
    const d = r.ok ? await r.json() : null;
    if (!d?.success || (reset && !d.order)) throw new Error("Order update failed");
    return d.order || { parent_clip_id: parent_clip_id || null, link_type };
}

function setupClipBinPickerWidget(node) {
    let closeCurrentModal = null;
    let activeNameEditor = null;
    // Find relevant widgets
    const projectWidget = node.widgets?.find(w => w.name === "project_name");
    const modeWidget = node.widgets?.find(w => w.name === "mode");
    const selectionWidget = node.widgets?.find(w => w.name === "clip_selection");
    const ratingFilterWidget = node.widgets?.find(w => w.name === "filter_rating");
    const customPathWidget = node.widgets?.find(w => w.name === "custom_clip_path");
    const exportStartWidget = node.widgets?.find(w => w.name === "export_start_clip_id");
    const bridgeWidget = node.widgets?.find(w => w.name === "bridge_selection");
    const lockWidget = node.widgets?.find(w => w.name === "mask_locks");
    const exportReplacementWidget = node.widgets?.find(w => w.name === "export_replacement");
    const branchCutWidget = node.widgets?.find(w => w.name === "branch_cut_frames");
    const sceneCutAfterWidget = node.widgets?.find(w => w.name === "scene_cut_after_id");
    const viewModeWidget = node.widgets?.find(w => w.name === "view_mode");
    const samplingStageWidget = node.widgets?.find(w => w.name === "sampling_stage");

    function hideAllNativeWidgets() {
        [projectWidget, modeWidget, ratingFilterWidget, selectionWidget, customPathWidget, exportStartWidget, exportReplacementWidget, bridgeWidget, lockWidget, branchCutWidget, sceneCutAfterWidget, viewModeWidget, samplingStageWidget]
            .forEach(hideNativeWidget);
    }

    function setSceneCutAfter(clipId) {
        const val = String(clipId || "").trim();
        if (sceneCutAfterWidget) {
            sceneCutAfterWidget.value = val;
            sceneCutAfterWidget.callback?.(val);
        }
        return val;
    }

    function setBranchCutFrames(framesVal) {
        const cleanVal = Math.max(0, Math.round(Number(framesVal || 0)));
        if (cleanVal && bridgeWidget) {
            try {
                const cur = JSON.parse(bridgeWidget.value || "null");
                if (cur && cur.mode !== "tail_connect") bridgeWidget.value = "";
            } catch {
                bridgeWidget.value = "";
            }
        }
        if (branchCutWidget) {
            branchCutWidget.value = cleanVal;
            branchCutWidget.callback?.(cleanVal);
        }
        return cleanVal;
    }

    function selectSourceClip(nextSelection, cutBodyFrames = 0, sceneCutParentId = "") {
        if (bridgeWidget) bridgeWidget.value = "";
        setSceneCutAfter(sceneCutParentId);
        if (selectionWidget) {
            selectionWidget.value = nextSelection;
            selectionWidget.callback?.(nextSelection);
        }
        setBranchCutFrames(cutBodyFrames);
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
    let rootSortDesc = node.properties?.clip_bin_root_sort_desc !== false;
    let treeZoom = 1.0;
    const collapsedNodes = new Set();
    const flippedPass1Ids = new Set();
    const PASS_FLIP_ANIM_MS = 340;
    const passFlipAnims = new Map();
    let recentDeckFlip = null;
    const isFlippedPass1 = (clip) => Boolean(clip?.has_pass2 && flippedPass1Ids.has(clip.clip_id));
    const togglePassFlip = (clip) => {
        if (!clip?.has_pass2) return;
        if (flippedPass1Ids.has(clip.clip_id)) flippedPass1Ids.delete(clip.clip_id);
        else flippedPass1Ids.add(clip.clip_id);
        if (!reducedMotion?.matches) {
            const now = typeof performance !== "undefined" ? performance.now() : Date.now();
            passFlipAnims.set(clip.clip_id, { start: now, toP1: flippedPass1Ids.has(clip.clip_id) });
            recentDeckFlip = { id: clip.clip_id, at: now };
        }
        stopCanvasHoverVideo();
        if (currentView === "tree") requestCanvasDraw();
        else loadClips();
    };
    const passStackBackLabel = (clip, flipped) => {
        if (flipped) {
            return t("passStackBackP2", { res: formatRes(clip?.pass2_resolution || clip?.resolution) || "HD" });
        }
        const key = clip?.two_pass_mode === "truncated_x0" ? "passStackBackP1Derived" : "passStackBackP1";
        return t(key, { res: formatRes(clip?.pass1_resolution || clip?.resolution) || "P1" });
    };
    let cachedProjectCounts = new Map();
    let lastLoadedClips = [];
    const bridgeSuccessors = new Map();
    const versionRejoins = new Map();
    const maskOriginals = new Set();
    const repaintLabels = new Map();
    let maskWiring = pickerMaskWiring(node);
    const editingMask = () => isTreePickerNode && maskWiring !== "direct"
        ? modeWidget?.value === MASK_MODE : maskWiring !== "none";
    let maskRoute = editingMask();
    function versionLabel(clip) {
        if (clip.mask_original_clip_id) return t("versionMaskEdit");
        if (versionRejoins.has(clip.clip_id) && clip.bridge_rejoin_clip_id) {
            return t(clip.bridge_original_clip_id ? "versionRetake" : "versionTailConnect");
        }
        return versionRejoins.has(clip.clip_id) || maskOriginals.has(clip.clip_id) ? t("versionOriginal") : "";
    }
    let activeMergeChoices = new Map();
    const seenClipIds = new Set();
    const seenPass2Ids = new Set();
    let hasSeededPass2 = false;
    let passFilter = "all";
    let hasTwoPass = pickerHasTwoPass(node);
    const getSamplingStage = () => {
        const raw = String(samplingStageWidget?.value || "two_pass").trim();
        return (raw === "pass1_only" || raw === "pass2_only" || raw === "two_pass") ? raw : "two_pass";
    };
    const setSamplingStage = (stageVal) => {
        const clean = (stageVal === "pass1_only" || stageVal === "pass2_only") ? stageVal : "two_pass";
        if (samplingStageWidget) {
            samplingStageWidget.value = clean;
            samplingStageWidget.callback?.(clean);
        }
        return clean;
    };
    const canQuickUpgradePass2 = (clip) => Boolean(
        clip
        && hasTwoPass
        && !maskRoute
        && !clip.has_pass2
        && clip.two_pass_mode !== "split_warmup"
    );
    const toggleQuickPass2Upgrade = (clip) => {
        if (!canQuickUpgradePass2(clip)) return;
        const curSel = String(selectionWidget?.value || treeScene?.currentSelection || "").trim();
        const alreadyArmed = getSamplingStage() === "pass2_only" && curSel === clip.clip_id;
        if (alreadyArmed) {
            setSamplingStage("two_pass");
            syncToolbarState();
            showCanvasToast(t("pass2UpgradeCancelToast"));
            loadClips();
            return;
        }
        if (modeWidget && modeWidget.value !== MODE_OPTIONS[0].value) {
            modeWidget.value = MODE_OPTIONS[0].value;
            modeWidget.callback?.(modeWidget.value);
        }
        selectSourceClip(clip.clip_id, 0, "");
        setSamplingStage("pass2_only");
        updateSelectionDisplay(clipSelectionLabel(clip));
        pendingFocusGhost = true;
        syncToolbarState();
        showCanvasToast(t("pass2UpgradeSelectToast", { tag: clipName(clip) || clip.clip_id.slice(-6) }));
        loadClips();
    };
    const formatRes = (res) => (Array.isArray(res) && res.length === 2 && res.every(n => Number.isSafeInteger(n) && n > 0))
        ? `${res[0]}×${res[1]}` : "";
    const formatBytes = (bytes) => {
        const n = Number(bytes || 0);
        if (!(n > 0)) return "—";
        if (n < 1024) return `${n} B`;
        if (n < 1024 * 1024) return `${(n / 1024).toFixed(0)} KB`;
        return `${(n / (1024 * 1024)).toFixed(1)} MB`;
    };
    const formatResTag = (clip) => {
        const p1 = Array.isArray(clip?.pass1_resolution) && clip.pass1_resolution.length === 2 ? clip.pass1_resolution : null;
        const p2 = Array.isArray(clip?.pass2_resolution) && clip.pass2_resolution.length === 2 ? clip.pass2_resolution : null;
        const fallback = Array.isArray(clip?.resolution) && clip.resolution.length === 2 ? clip.resolution : null;
        if (clip?.has_pass2 && p1 && p2) {
            return (p1[0] !== p2[0] || p1[1] !== p2[1]) ? `${p1[0]}→${p2[0]}` : `${p2[0]}×${p2[1]}`;
        }
        const r = p1 || fallback;
        return r && r[0] > 0 && r[1] > 0 ? `${r[0]}×${r[1]}` : "";
    };
    const computeScaleLabel = (clip) => {
        const p1 = clip?.pass1_resolution;
        const p2 = clip?.pass2_resolution;
        if (!Array.isArray(p1) || !Array.isArray(p2) || !(p1[0] > 0) || !(p1[1] > 0)) return "";
        if (p1[0] === p2[0] && p1[1] === p2[1]) return t("compareSameRes");
        const sx = p2[0] / p1[0];
        return `×${sx.toFixed(2)}`;
    };
    const detectGraphVideoVaeName = () => {
        try {
            const graph = app?.graph;
            const nodes = Array.isArray(graph?._nodes) ? graph._nodes : [];
            const links = graph?.links || {};
            const getLink = (id) => (id == null ? null : (typeof links.get === "function" ? links.get(id) : links[id]));
            for (const n of nodes) {
                if (!n || !["MiniMaxContextAVVAEDecode", "MiniMaxClipBinLineageDecode", "MiniMaxClipBinTreePicker"].includes(n.type)) continue;
                const inp = (n.inputs || []).find(i => i?.name === "video_vae");
                const lnk = inp?.link != null ? getLink(inp.link) : null;
                if (!lnk) continue;
                const originId = lnk.origin_id ?? lnk[1];
                const src = nodes.find(x => x && x.id === originId);
                if (src?.type === "VAELoader") {
                    const w = (src.widgets || []).find(x => x?.name === "vae_name") || src.widgets?.[0];
                    if (w?.value) return String(w.value);
                }
            }
            const loaders = nodes.filter(n => n?.type === "VAELoader");
            const getLoaderName = (n) => String((n.widgets || []).find(x => x?.name === "vae_name")?.value || n.widgets?.[0]?.value || "").toLowerCase();
            const preferred = loaders.find(n => {
                const v = getLoaderName(n);
                return !v.includes("audio") && (v.includes("video") || v.includes("h3") || v.includes("minimax"));
            });
            const nonAudio = loaders.find(n => !getLoaderName(n).includes("audio"));
            const pick = preferred || nonAudio || loaders[0];
            if (pick) {
                const w = (pick.widgets || []).find(x => x?.name === "vae_name") || pick.widgets?.[0];
                if (w?.value) return String(w.value);
            }
        } catch (_) {}
        return "";
    };
    const clipPassTooltip = (clip) => {
        const p1 = formatRes(clip?.pass1_resolution || clip?.resolution);
        const p2 = formatRes(clip?.pass2_resolution || clip?.resolution);
        if (clip?.has_pass2) return t("passBadge2Title", { p1: p1 || "?", p2: p2 || "?" });
        if (clip?.two_pass_mode === "split_warmup") return t("passBadgeSplitTitle", { p1: p1 || "?" });
        return t("passBadge1Title", { p1: p1 || "?" });
    };
    const twoPassModeLabel = (mode) => {
        if (mode === "full_refine") return t("twoPassModeFull");
        if (mode === "truncated_x0") return t("twoPassModeTruncated");
        if (mode === "split_warmup") return t("twoPassModeSplit");
        return "";
    };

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
            setBranchCutFrames(0);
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
    modeGroup.className = "minimax-rail-mode-list" + (getComfyLocale() === "zh" ? "" : " is-stacked");
    const modeButtons = [];
    const RAIL_MODE_META = {
        auto: { icon: "⚡", labelKey: "modeAutoLabel", titleKey: "modeAutoTitle" },
        cut: { icon: "✂️", labelKey: "modeCutLabel", titleKey: "modeCutTitle" },
        initial: { icon: "✦", labelKey: "modeInitialLabel", titleKey: "modeInitialTitle" },
        strict: { icon: "⛓", labelKey: "modeStrictLabel", titleKey: "modeStrictTitle" },
    };
    const modes = [...MODE_OPTIONS];
    if (isTreePickerNode) modes.splice(1, 0, {
        key: "mask", value: MASK_MODE, labelKey: "maskEditLabel", titleKey: "maskEditMode",
    });
    modes.forEach(opt => {
        const meta = RAIL_MODE_META[opt.key] || { icon: "•", labelKey: opt.labelKey, titleKey: opt.titleKey };
        const btn = document.createElement("button");
        btn.className = "minimax-seg-btn minimax-rail-mode-btn";
        if (btn.dataset) btn.dataset.modeKey = opt.key;
        btn.innerText = `${meta.icon}  ${t(meta.labelKey || opt.labelKey)}`;
        btn.title = t(meta.titleKey || opt.titleKey);
        btn.onclick = (e) => {
            e?.stopPropagation?.();
            const wasEditing = maskRoute;
            if (opt.key === "mask" && node._minimaxMaskBackendMissing) return showCanvasToast(t("maskRestart"));
            if (isTreePickerNode && pickerMaskWiring(node) === "direct") return showCanvasToast(t("maskDirect"));
            if (opt.key === "mask") {
                if (pickerMaskWiring(node) !== "switchable") return showCanvasToast(t("maskWireHint"));
                if (!lastLoadedClips.length) return showCanvasToast(t("maskEditSelect"));
            }
            if (opt.key === "mask" || wasEditing) node.graph?.beforeChange?.();
            if (modeWidget) {
                modeWidget.value = opt.value;
                modeWidget.callback?.(opt.value);
            }
            if (opt.key === "cut") {
                const curSel = String(selectionWidget?.value || "latest").trim();
                const isLatestLike = ["latest", "auto", "", "0", "default", "initial"].includes(curSel.toLowerCase());
                const fallbackId = lastLoadedClips[0]?.clip_id || "";
                const activeClipId = !isLatestLike && lastLoadedClips.some(c => c.clip_id === curSel)
                    ? curSel
                    : fallbackId;
                if (!activeClipId) {
                    selectSourceClip("initial", 0, "");
                    updateSelectionDisplay("initial");
                    showCanvasToast(t("sceneCutNoTargetToast"));
                } else {
                    selectSourceClip("initial", 0, activeClipId);
                    updateSelectionDisplay("initial");
                }
            } else if (opt.key === "initial") {
                selectSourceClip("initial", 0, "");
                updateSelectionDisplay("initial");
            } else if (opt.key === "mask") {
                const clip = maskSourceClip(selectionWidget?.value) || maskSourceClip("latest");
                const sameShot = clip.clip_id === selectionWidget?.value;
                selectSourceClip(clip.clip_id, sameShot ? Number(branchCutWidget?.value || 0) : 0);
                updateSelectionDisplay(clipSelectionLabel(clip));
            } else if (opt.key === "auto") {
                const selected = wasEditing && selectionWidget?.value !== "initial"
                    ? selectionWidget?.value || "latest" : "latest";
                selectSourceClip(selected, 0, "");
                updateSelectionDisplay(selected);
            } else {
                setSceneCutAfter("");
                setBranchCutFrames(0);
            }
            pendingFocusGhost = true;
            syncToolbarState();
            if (opt.key === "mask" || wasEditing) {
                node.graph?.afterChange?.();
                node.setDirtyCanvas?.(true, true);
                loadClips();
                return;
            }
            refreshGhostPreview();
            if (currentView === "tree" && treeScene?.ghostNode) {
                focusCanvasOnGhost(true);
            } else if (currentView === "deck" && deckGhostCardEl) {
                deckGhostCardEl.scrollIntoView?.({ behavior: "smooth", block: "nearest", inline: "center" });
            }
            loadClips();
        };
        modeButtons.push({ btn, opt, meta });
        modeGroup.appendChild(btn);
    });
    modeSection.appendChild(modeGroup);
    studioRail.appendChild(modeSection);

    // 2.5 Sampling Stage 3-State Selector (visible only when MiniMaxSecondPassPrepare exists)
    const stageSection = document.createElement("div");
    stageSection.className = "minimax-rail-section minimax-rail-stage-section";
    stageSection.style.display = hasTwoPass ? "flex" : "none";
    const stageLabel = document.createElement("div");
    stageLabel.className = "minimax-rail-label";
    stageLabel.textContent = t("sectionStage");
    stageSection.appendChild(stageLabel);

    const stageGroup = document.createElement("div");
    stageGroup.className = "minimax-rail-stage-grid";
    const STAGE_OPTIONS = [
        { key: "pass1_only", labelKey: "stagePass1", titleKey: "stagePass1Title" },
        { key: "two_pass", labelKey: "stageTwoPass", titleKey: "stageTwoPassTitle" },
        { key: "pass2_only", labelKey: "stagePass2Only", titleKey: "stagePass2OnlyTitle" },
    ];
    const stageButtons = [];
    STAGE_OPTIONS.forEach(opt => {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "minimax-stage-btn";
        if (btn.dataset) btn.dataset.stageKey = opt.key;
        btn.innerText = t(opt.labelKey);
        btn.title = t(opt.titleKey);
        btn.onclick = (e) => {
            e?.stopPropagation?.();
            if (opt.key === "pass2_only") {
                const curSel = String(selectionWidget?.value || "latest").trim();
                const isInit = curSel.toLowerCase() === "initial" || String(modeWidget?.value || "").startsWith("Force Initial");
                if (isInit) {
                    const fallbackClip = lastLoadedClips.find(c => !c.has_pass2) || lastLoadedClips[0];
                    if (!fallbackClip) {
                        showCanvasToast(t("pass2NoClipToast"));
                        return;
                    }
                    if (modeWidget && modeWidget.value !== MODE_OPTIONS[0].value) {
                        modeWidget.value = MODE_OPTIONS[0].value;
                        modeWidget.callback?.(modeWidget.value);
                    }
                    selectSourceClip(fallbackClip.clip_id, 0, "");
                    updateSelectionDisplay(clipSelectionLabel(fallbackClip));
                }
            }
            setSamplingStage(opt.key);
            pendingFocusGhost = true;
            syncToolbarState();
            refreshGhostPreview();
            if (currentView === "tree" && treeScene?.ghostNode) {
                focusCanvasOnGhost(true);
            }
            loadClips();
        };
        stageButtons.push({ btn, opt });
        stageGroup.appendChild(btn);
    });
    stageSection.appendChild(stageGroup);
    const stageUpgradeHint = document.createElement("div");
    stageUpgradeHint.className = "minimax-stage-upgrade-hint";
    stageUpgradeHint.style.display = "none";
    stageSection.appendChild(stageUpgradeHint);
    studioRail.appendChild(stageSection);

    const locks = document.createElement("div");
    locks.className = "minimax-mask-locks";
    locks.style.display = "none";
    for (const event of ["pointerdown", "mousedown", "click", "dblclick", "keydown"]) {
        locks.addEventListener(event, e => e.stopPropagation());
    }
    const lockRows = ["left", "right"].map(side => {
        const group = document.createElement("div");
        group.className = "minimax-mask-side";
        const button = document.createElement("button");
        button.type = "button";
        button.className = "minimax-mask-lock";
        button.dataset.side = side;
        button.setAttribute("role", "switch");
        const glyph = document.createElement("span");
        glyph.className = "minimax-mask-glyph";
        button.appendChild(glyph);
        group.appendChild(button);
        locks.appendChild(group);
        return { side, group, button, glyph };
    });
    const neighborSelect = document.createElement("select");
    neighborSelect.className = "minimax-mask-neighbor";
    locks.appendChild(neighborSelect);

    // 3. View & Filter Controls (mounted into right-column Canvas Top Bar)
    const canvasTopBar = document.createElement("div");
    canvasTopBar.className = "minimax-canvas-topbar";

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
    canvasTopBar.appendChild(viewToggle);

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
    canvasTopBar.appendChild(searchInput);

    const ratingGroup = document.createElement("div");
    ratingGroup.className = "minimax-rail-rating-grid";
    const ratingButtons = [];
    const getRatingShortLabel = (key) => (key === "all" ? t("ratingAll") : `${key}★`);
    RATING_OPTIONS.forEach(opt => {
        const btn = document.createElement("button");
        btn.className = "minimax-filter-chip";
        if (btn.dataset) btn.dataset.ratingKey = opt.key;
        btn.innerText = getRatingShortLabel(opt.key);
        btn.title = t("ratingOnlyTitle", { value: t(opt.titleKey) });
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
    canvasTopBar.appendChild(ratingGroup);

    const passFilterGroup = document.createElement("div");
    passFilterGroup.className = "minimax-rail-pass-grid";
    const PASS_FILTER_OPTIONS = [
        { key: "all", labelKey: "passFilterAll" },
        { key: "pass1", labelKey: "passFilter1" },
        { key: "pass2", labelKey: "passFilter2" },
    ];
    const passFilterButtons = [];
    PASS_FILTER_OPTIONS.forEach(opt => {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "minimax-filter-chip" + (opt.key === passFilter ? " active" : "");
        if (btn.dataset) btn.dataset.passFilter = opt.key;
        btn.innerText = t(opt.labelKey);
        btn.onclick = (e) => {
            e?.stopPropagation?.();
            passFilter = opt.key;
            syncToolbarState();
            loadClips();
        };
        passFilterButtons.push({ btn, opt });
        passFilterGroup.appendChild(btn);
    });
    canvasTopBar.appendChild(passFilterGroup);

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
    ["pointerdown", "mousedown", "wheel"].forEach(evtName => {
        canvasTopBar.addEventListener(evtName, (e) => e?.stopPropagation?.());
    });

    // Flexible spacer pushes Branch Cut, Export Card & Utilities cleanly to bottom
    const railSpacer = document.createElement("div");
    railSpacer.className = "minimax-rail-spacer";
    studioRail.appendChild(railSpacer);

    // 3.5 "Continue Next Clip From" Scrub Card (hidden when Initial or too short)
    let activeScrubClip = null;
    let activeCutPoints = [];
    const deckCardRefs = new Map();
    const branchCutCard = document.createElement("div");
    branchCutCard.className = "minimax-branch-cut-card";
    branchCutCard.style.display = "none";

    const branchCutHead = document.createElement("div");
    branchCutHead.className = "minimax-branch-cut-head";
    const branchCutLabel = document.createElement("span");
    branchCutLabel.className = "minimax-branch-cut-label";
    branchCutLabel.textContent = t("branchCutLabel");
    const branchCutResetBtn = document.createElement("button");
    branchCutResetBtn.type = "button";
    branchCutResetBtn.className = "minimax-branch-cut-reset";
    branchCutResetBtn.innerText = t("branchCutResetBtn");
    branchCutResetBtn.style.display = "none";
    branchCutHead.appendChild(branchCutLabel);
    branchCutHead.appendChild(branchCutResetBtn);

    const branchCutSlider = document.createElement("input");
    branchCutSlider.type = "range";
    branchCutSlider.className = "minimax-branch-slider";
    branchCutSlider.min = "0";
    branchCutSlider.max = "0";
    branchCutSlider.step = "1";
    branchCutSlider.value = "0";
    branchCutSlider.addEventListener("keydown", (e) => e?.stopPropagation?.());

    const branchCutStatus = document.createElement("div");
    branchCutStatus.className = "minimax-branch-cut-status";

    branchCutCard.appendChild(branchCutHead);
    branchCutCard.appendChild(branchCutSlider);
    branchCutCard.appendChild(branchCutStatus);
    studioRail.appendChild(branchCutCard);

    // 4. Anchored Export Action Card (populated below with selectionInfo + clearStartBtn + exportOnlyBtn)
    const exportCard = document.createElement("div");
    exportCard.className = "minimax-studio-export-card";
    studioRail.appendChild(exportCard);

    const bridgeCard = document.createElement("div");
    bridgeCard.className = "minimax-studio-export-card minimax-bridge-card";
    bridgeCard.style.display = "none";
    const bridgeStatus = document.createElement("div");
    const bridgeChoice = document.createElement("select");
    bridgeChoice.className = "minimax-modal-reparent-select minimax-bridge-choice";
    bridgeChoice.setAttribute("aria-label", t("bridgeChoose"));
    const bridgePrepare = document.createElement("button");
    bridgePrepare.type = "button";
    bridgePrepare.className = "minimax-modal-branch-btn minimax-bridge-prepare";
    bridgePrepare.innerText = t("bridgePrepare");
    bridgeChoice.onchange = () => { bridgePrepare.disabled = !bridgeChoice.value; };
    const bridgeCancel = document.createElement("button");
    bridgeCancel.type = "button";
    bridgeCancel.className = "minimax-modal-branch-btn";
    bridgeCancel.innerText = t("bridgeCancel");
    bridgeCancel.onclick = () => {
        bridgeWidget.value = "";
        loadClips();
    };
    bridgeCard.appendChild(bridgeStatus);
    bridgeCard.appendChild(bridgeChoice);
    bridgeCard.appendChild(bridgePrepare);
    bridgeCard.appendChild(bridgeCancel);
    studioRail.appendChild(bridgeCard);

    const tailConnectCard = document.createElement("div");
    tailConnectCard.className = "minimax-studio-export-card minimax-tail-connect-card";
    tailConnectCard.style.display = "none";
    const tailConnectHead = document.createElement("div");
    tailConnectHead.className = "minimax-tail-connect-head";
    const tailConnectLabel = document.createElement("span");
    tailConnectLabel.innerText = t("tailConnectSidebarLabel");
    const tailConnectPickBtn = document.createElement("button");
    tailConnectPickBtn.type = "button";
    tailConnectPickBtn.className = "minimax-tail-pick-btn";
    tailConnectPickBtn.innerText = t("tailConnectSidebarPick");
    tailConnectHead.appendChild(tailConnectLabel);
    tailConnectHead.appendChild(tailConnectPickBtn);
    const tailConnectRow = document.createElement("div");
    tailConnectRow.className = "minimax-tail-connect-actions";
    const tailConnectSelect = document.createElement("select");
    tailConnectSelect.className = "minimax-modal-reparent-select";
    tailConnectSelect.style.flex = "1";
    tailConnectSelect.style.minWidth = "0";
    tailConnectSelect.setAttribute("aria-label", t("tailConnectSidebarLabel"));
    const tailConnectClearBtn = document.createElement("button");
    tailConnectClearBtn.type = "button";
    tailConnectClearBtn.className = "minimax-modal-branch-btn";
    tailConnectClearBtn.style.display = "none";
    tailConnectClearBtn.innerText = t("tailConnectCancelBtn");
    tailConnectRow.appendChild(tailConnectSelect);
    tailConnectRow.appendChild(tailConnectClearBtn);
    tailConnectCard.appendChild(tailConnectHead);
    tailConnectCard.appendChild(tailConnectRow);
    studioRail.appendChild(tailConnectCard);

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
    ["pointerdown", "mousedown", "wheel"].forEach(evtName => {
        advDrawer.addEventListener(evtName, (e) => e?.stopPropagation?.());
    });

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

    const importBtn = document.createElement("button");
    function startImport(parent = null) {
        const project = projectWidget?.value || "Default_Project";
        openImportDialog(node, project, parent, lastLoadedClips, id => {
            if (disposed || project !== (projectWidget?.value || "Default_Project")) return;
            searchInput.value = searchQuery = "";
            if (ratingFilterWidget) ratingFilterWidget.value = RATING_OPTIONS[0].value;
            if (modeWidget) modeWidget.value = MODE_OPTIONS[0].value;
            if (customPathWidget) customPathWidget.value = "";
            if (exportStartWidget) exportStartWidget.value = "";
            if (parent) collapsedNodes.delete(parent.clip_id);
            selectSourceClip(id);
            node.graph?.change?.();
            loadClips();
        });
    }
    if (isTreePickerNode) {
        importBtn.className = "minimax-util-btn";
        importBtn.innerText = t("importVideo");
        importBtn.onclick = () => startImport();
        utilRow.appendChild(importBtn);
    }
    utilRow.appendChild(refreshBtn);
    utilRow.appendChild(rescanBtn);
    utilRow.appendChild(advBtn);

    // Stop ComfyUI LiteGraph pointer/wheel events from stealing focus inside left studio rail
    ["pointerdown", "mousedown", "wheel"].forEach(evtName => {
        studioRail.addEventListener(evtName, (e) => e?.stopPropagation?.());
    });

    container.appendChild(studioRail);

    let hudControlsReady = false;
    let footerControlsReady = false;
    let isPickingTailTarget = false;
    let tailPickBannerText = null;
    let tailPickBannerCancel = null;

    function applyLocaleTexts() {
        projTriggerBtn.title = t("projTriggerTitle");
        modeLabel.textContent = t("sectionMode");
        stageLabel.textContent = t("sectionStage");
        stageButtons.forEach(({ btn, opt }) => {
            btn.innerText = t(opt.labelKey);
            btn.title = t(opt.titleKey);
        });
        passFilterButtons.forEach(({ btn, opt }) => {
            btn.innerText = t(opt.labelKey);
        });
        modeButtons.forEach(({ btn, opt, meta }) => {
            const editing = opt.key === "mask" || (maskRoute && opt.key === "auto" && !isTreePickerNode);
            btn.innerText = editing ? `⟳  ${t("maskEditLabel")}` : `${meta.icon}  ${t(meta.labelKey || opt.labelKey)}`;
            btn.title = t(editing ? (node._minimaxMaskBackendMissing ? "maskRestart" : "maskEditMode")
                : meta.titleKey || opt.titleKey);
        });
        treeBtn.innerText = t("viewTree");
        treeBtn.title = t("viewTreeTitle");
        deckBtn.innerText = t("viewDeck");
        deckBtn.title = t("viewDeckTitle");
        searchInput.placeholder = t("searchPlaceholder");
        ratingButtons.forEach(({ btn, opt }) => {
            btn.innerText = getRatingShortLabel(opt.key);
            btn.title = t("ratingOnlyTitle", { value: t(opt.titleKey) });
        });
        focusPathBtn.innerText = t("focusMainline");
        focusPathBtn.title = t("focusMainlineTitle");
        branchCutLabel.textContent = t(maskRoute ? "maskEditEnd" : "branchCutLabel");
        branchCutResetBtn.innerText = t("branchCutResetBtn");
        advInput.placeholder = t("advPathPlaceholder");
        refreshBtn.innerText = t("btnRefresh");
        importBtn.innerText = t("importVideo");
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
            rootSortHudBtn.innerText = t(rootSortDesc ? "sortRootsNewest" : "sortRootsOldest");
            rootSortHudBtn.title = t("sortNewestRootsTitle");
            zoomOutBtn.title = t("hudZoomOutTitle");
            zoomResetBtn.title = t("hudZoomResetTitle");
            zoomInBtn.title = t("hudZoomInTitle");
        }
        if (footerControlsReady) {
            clearStartBtn.innerText = t("clearStartBtn");
            clearStartBtn.title = t("clearStartTitle");
        }
        tailConnectLabel.innerText = t("tailConnectSidebarLabel");
        tailConnectClearBtn.innerText = t("tailConnectCancelBtn");
        tailConnectPickBtn.innerText = t(isPickingTailTarget ? "tailConnectSidebarPickActive" : "tailConnectSidebarPick");
        if (tailPickBannerText) tailPickBannerText.textContent = t("tailConnectPickBanner");
        if (tailPickBannerCancel) tailPickBannerCancel.textContent = t("tailConnectPickCancel");
    }

    function updateStageUpgradeHint(clipsList = null) {
        const isUpgrade = hasTwoPass && !maskRoute && getSamplingStage() === "pass2_only";
        if (!isUpgrade) {
            stageUpgradeHint.style.display = "none";
            return;
        }
        const list = clipsList || lastLoadedClips || [];
        const curSel = String(selectionWidget?.value || "latest").trim();
        const normSel = curSel.toLowerCase();
        const isInit = String(modeWidget?.value || "").startsWith("Force Initial") || normSel === "initial";
        const srcU = isInit ? null : (list.find(c => c.clip_id === curSel) || (["latest", "auto", "", "0", "default"].includes(normSel) ? list[0] : list[0]));
        stageUpgradeHint.style.display = "block";
        if (srcU) {
            stageUpgradeHint.className = "minimax-stage-upgrade-hint";
            stageUpgradeHint.textContent = t("stageUpgradeTargetHint", { tag: clipName(srcU) || srcU.clip_id.slice(-6) });
        } else {
            stageUpgradeHint.className = "minimax-stage-upgrade-hint is-warning";
            stageUpgradeHint.textContent = t("stageUpgradeNoTargetHint");
        }
    }

    function syncToolbarState() {
        maskRoute = editingMask();
        hasTwoPass = pickerHasTwoPass(node);
        stageSection.style.display = hasTwoPass && !maskRoute ? "flex" : "none";
        applyLocaleTexts();
        const activeStageKey = getSamplingStage();
        stageButtons.forEach(({ btn, opt }) => {
            btn.className = "minimax-stage-btn" + (opt.key === activeStageKey ? " active" : "");
        });
        updateStageUpgradeHint();
        passFilterButtons.forEach(({ btn, opt }) => {
            btn.className = "minimax-filter-chip" + (opt.key === passFilter ? " active" : "");
        });
        const showPassFilter = hasTwoPass
            || passFilter !== "all"
            || (Array.isArray(lastLoadedClips) && lastLoadedClips.some(c => c?.has_pass2 || c?.two_pass_mode));
        passFilterGroup.style.display = showPassFilter ? "inline-grid" : "none";
        const mVal = String(modeWidget?.value || "Auto");
        const sVal = String(selectionWidget?.value || "latest").trim().toLowerCase();
        const cutAfterVal = String(sceneCutAfterWidget?.value || "").trim();
        const activeModeKey = isTreePickerNode && maskRoute ? "mask" : mVal.startsWith("Strict")
            ? "strict"
            : ((mVal.startsWith("Force Initial") || sVal === "initial") ? (cutAfterVal ? "cut" : "initial") : "auto");
        modeGroup.className = "minimax-rail-mode-list" + (getComfyLocale() === "zh" ? "" : " is-stacked");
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
    treeCanvas.setAttribute("aria-keyshortcuts", "F2");
    treeContainer.appendChild(treeCanvas);

    // Subtle top-center micro-toast for instant action confirmation
    const canvasToast = document.createElement("div");
    canvasToast.className = "minimax-canvas-toast";
    canvasToast.setAttribute("role", "status");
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

    const rootSortHudBtn = document.createElement("button");
    rootSortHudBtn.className = "minimax-hud-btn" + (rootSortDesc ? " minimax-hud-toggle-on" : "");
    if (rootSortHudBtn.dataset) rootSortHudBtn.dataset.sortToggle = "roots";
    rootSortHudBtn.innerText = t(rootSortDesc ? "sortRootsNewest" : "sortRootsOldest");
    rootSortHudBtn.title = t("sortNewestRootsTitle");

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
    const TREE_POSTER_H = 118;
    const TREE_TITLE_H = 28;
    const TREE_META_H = 26;
    const TREE_CARD_H = TREE_POSTER_H + TREE_TITLE_H + TREE_META_H;
    const MASK_RAIL_W = 26;
    locks.style.setProperty?.("--mask-rail", MASK_RAIL_W + "px");
    const TREE_STAR_STEP = 15;
    const TREE_COL_GAP = 54;
    const TREE_ROW_GAP = 24;
    const TREE_PAD_X = 28;
    const TREE_PAD_Y = 24;
    const NAME_EDITOR_HEIGHT = 30;

    let camX = 0;
    let camY = 0;
    let hasInitializedCam = false;
    let lastCamProject = "";
    let treeScene = { placed: [], edges: [], projectName: "", currentSelection: "", customStartId: "", hasValidCustomStart: false, pathIds: new Set(), exportRangeIds: new Set() };
    let hoveredCardId = null;
    let hoveredAction = null;
    let foregroundCardId = null;
    const cardLifts = new Map();
    const reducedMotion = window.matchMedia?.("(prefers-reduced-motion: reduce)");
    let isPanningCanvas = false;
    let panStartClientX = 0;
    let panStartClientY = 0;
    let panOriginCamX = 0;
    let panOriginCamY = 0;
    let pointerMovedDist = 0;
    let rafId = null;
    let hoverVidTimer = null;
    let hoverVidPendingId = null;
    let hoverVidClipId = null;
    let scrubVidClipId = null;
    let pendingScrubSeekSec = null;
    let pulseStartTime = 0;
    let pulseTargetId = null;
    let pendingFocusGhost = false;

    // Interactive Head-to-Tail (Tail Context) Wire & Pick State
    let isDraggingTailWire = false;
    let orderWire = null;
    let savingWire = false;
    let tailWireWorldX = 0;
    let tailWireWorldY = 0;
    let tailWireSnapEntry = null;
    let tailDragStartClientX = 0;
    let tailDragStartClientY = 0;
    let tailDragMoved = 0;
    let tailEdgePanRaf = null;
    let tailLastLocalX = 0;
    let tailLastLocalY = 0;

    const tailPickBanner = document.createElement("div");
    tailPickBanner.className = "minimax-tail-pick-banner";
    tailPickBanner.style.display = "none";
    tailPickBannerText = document.createElement("span");
    tailPickBannerText.textContent = t("tailConnectPickBanner");
    tailPickBannerCancel = document.createElement("button");
    tailPickBannerCancel.type = "button";
    tailPickBannerCancel.className = "minimax-tail-pick-cancel";
    tailPickBannerCancel.textContent = t("tailConnectPickCancel");
    tailPickBanner.appendChild(tailPickBannerText);
    tailPickBanner.appendChild(tailPickBannerCancel);
    ["pointerdown", "mousedown", "wheel"].forEach(evtName => {
        tailPickBanner.addEventListener(evtName, (e) => e?.stopPropagation?.());
    });
    canvasStage.appendChild(tailPickBanner);

    function setTailPickMode(active) {
        const next = Boolean(active);
        if (isPickingTailTarget === next) return;
        isPickingTailTarget = next;
        tailWireSnapEntry = null;
        tailPickBanner.style.display = next ? "flex" : "none";
        tailConnectPickBtn.className = "minimax-tail-pick-btn" + (next ? " active" : "");
        tailConnectPickBtn.innerText = t(next ? "tailConnectSidebarPickActive" : "tailConnectSidebarPick");
        treeCanvas.style.cursor = next ? "crosshair" : "grab";
        if (next) {
            stopCanvasHoverVideo();
            if (treeScene?.ghostNode) {
                tailWireWorldX = treeScene.ghostNode.x + TREE_CARD_W + 48;
                tailWireWorldY = treeScene.ghostNode.y + TREE_CARD_H / 2;
            }
        }
        requestCanvasDraw();
    }

    tailPickBannerCancel.onclick = (e) => {
        e?.stopPropagation?.();
        setTailPickMode(false);
    };

    function stopTailEdgePan() {
        if (tailEdgePanRaf != null) {
            cancelAnimationFrame(tailEdgePanRaf);
            tailEdgePanRaf = null;
        }
    }

    function updateTailEdgePan() {
        if (!isDraggingTailWire) {
            stopTailEdgePan();
            return;
        }
        const { w: cssW, h: cssH } = getCanvasCssSize();
        const edgeMargin = 52;
        let dx = 0;
        let dy = 0;
        if (tailLastLocalX < edgeMargin) dx = ((edgeMargin - tailLastLocalX) / edgeMargin) * 14;
        else if (tailLastLocalX > cssW - edgeMargin) dx = -((tailLastLocalX - (cssW - edgeMargin)) / edgeMargin) * 14;
        if (tailLastLocalY < edgeMargin) dy = ((edgeMargin - tailLastLocalY) / edgeMargin) * 14;
        else if (tailLastLocalY > cssH - edgeMargin) dy = -((tailLastLocalY - (cssH - edgeMargin)) / edgeMargin) * 14;
        if (dx !== 0 || dy !== 0) {
            camX += dx;
            camY += dy;
            tailWireWorldX = (tailLastLocalX - camX) / treeZoom;
            tailWireWorldY = (tailLastLocalY - camY) / treeZoom;
            if (!orderWire?.detach) tailWireSnapEntry = findTailSnapEntry(tailWireWorldX, tailWireWorldY);
            requestCanvasDraw();
            tailEdgePanRaf = requestAnimationFrame(updateTailEdgePan);
        } else {
            tailEdgePanRaf = null;
        }
    }

    function computeGhostTailPort(ghost) {
        if (!ghost || !ghost.spec || !lastLoadedClips.length) return null;
        if (!["continue", "branch", "initial", "scene_cut", "tail_connect"].includes(ghost.spec.kind)) return null;
        return {
            cx: ghost.x + TREE_CARD_W,
            cy: ghost.y + TREE_CARD_H / 2,
            r: 12,
            hitR: 19,
        };
    }

    function ghostImportButton(ghost) {
        if (!isTreePickerNode || isPickingTailTarget ||
            !["continue", "scene_cut", "initial"].includes(ghost.spec.kind)) return null;
        const w = getComfyLocale() === "zh" ? 60 : 72;
        return {x: ghost.x + TREE_CARD_W - 10 - w, y: ghost.y + 10, w, h: 24};
    }

    function computeGhostTailClearBtn(ghost) {
        if (!ghost || ghost.spec?.kind !== "tail_connect") return null;
        return {
            x: ghost.x + TREE_CARD_W - 28,
            y: ghost.y + 10,
            w: 20,
            h: 20,
        };
    }

    function orderPort(entry) {
        return {cx: entry.x + TREE_CARD_W, cy: entry.y + 54};
    }

    function orderWireError(child) {
        if (orderWire.ancestors.has(child.clip_id)) return t("orderWireCycle");
        if (!editableOrder(child)) return t("modalOrderLocked");
        return orderSizeError(orderWire.parent, child);
    }

    async function linkShot(wire, child) {
        const {parent, project, detach} = wire;
        if (savingWire || project !== treeScene.projectName) return;
        if (detach ? child.parent_clip_id !== parent.clip_id : child.parent_clip_id === parent.clip_id) return;
        savingWire = true;
        try {
            await postClipOrder(project, child.clip_id, detach ? "" : parent.clip_id);
            if (disposed || project !== treeScene.projectName) return;
            collapsedNodes.delete(parent.clip_id);
            await loadClips();
            showCanvasToast(detach ? t("orderDetached", {tag: clipName(child)})
                : t("orderWireSaved", {from: clipName(parent), to: clipName(child)}));
        } catch {
            showCanvasToast(t("modalOrderUpdateFailed"));
        } finally {
            savingWire = false;
        }
    }

    function findTailSnapEntry(worldX, worldY) {
        const cards = cardsInPaintOrder();
        for (let i = cards.length - 1; i >= 0; i--) {
            const entry = cards[i];
            if (worldX >= entry.x - 22 && worldX <= entry.x + TREE_CARD_W && worldY >= entry.y - 8 && worldY <= entry.y + TREE_CARD_H + 8) {
                return entry;
            }
        }
        let best = null;
        let bestDist = 34;
        for (const entry of cards) {
            const d = Math.hypot(worldX - entry.x, worldY - (entry.y + TREE_CARD_H / 2));
            if (d < bestDist) {
                bestDist = d;
                best = entry;
            }
        }
        return best;
    }

    function drawSmartEdgePath(ctx, x1, y1, x2, y2) {
        ctx.beginPath();
        ctx.moveTo(x1, y1);
        if (x2 > x1 + 24) {
            const mx = (x1 + x2) / 2;
            ctx.bezierCurveTo(mx, y1, mx, y2, x2, y2);
        } else {
            const dist = Math.hypot(x2 - x1, y2 - y1);
            const arcOut = Math.max(78, Math.min(170, dist * 0.34 + 62));
            const sameRow = Math.abs(y2 - y1) < TREE_CARD_H * 0.65;
            const loopY = sameRow
                ? Math.max(y1, y2) + TREE_CARD_H * 0.78
                : (y1 + y2) / 2 + (y2 >= y1 ? 42 : -42);
            ctx.bezierCurveTo(x1 + arcOut, loopY, x2 - arcOut, loopY, x2, y2);
        }
    }

    function drawEdgeArrowHead(ctx, x2, y2, color, size = 7) {
        ctx.save();
        ctx.fillStyle = color;
        ctx.beginPath();
        ctx.moveTo(x2, y2);
        ctx.lineTo(x2 - size * 1.25, y2 - size * 0.65);
        ctx.lineTo(x2 - size * 1.25, y2 + size * 0.65);
        ctx.closePath();
        ctx.fill();
        ctx.restore();
    }

    function armTailConnect(rejoinClip) {
        if (!rejoinClip || !bridgeWidget) return;
        const currentProject = (projectWidget?.value || "Default_Project").trim();
        const liveSel = (selectionWidget?.value || "latest").trim();
        const spec = treeScene?.ghostNode?.spec || computeNextGhostSpec(lastLoadedClips, liveSel);
        if (!spec || spec.kind === "blocked") return;
        const isTailOnly = spec.kind === "initial" || spec.kind === "scene_cut" || (spec.kind === "tail_connect" && (!spec.parentClip || spec.isSceneCut));
        if (customPathWidget) customPathWidget.value = "";
        advInput.value = "";
        let isLoop = false;
        if (isTailOnly) {
            bridgeWidget.value = JSON.stringify({
                mode: "tail_connect",
                project: currentProject,
                left_clip_id: "",
                rejoin_clip_id: rejoinClip.clip_id,
            });
        } else {
            const parentClip = spec.parentClip;
            if (!parentClip) return;
            const preservedCut = Number(branchCutWidget?.value || 0);
            if (modeWidget && String(modeWidget.value).startsWith("Force Initial")) {
                modeWidget.value = MODE_OPTIONS[0].value;
                modeWidget.callback?.(modeWidget.value);
            }
            setSceneCutAfter("");
            if (selectionWidget) {
                selectionWidget.value = parentClip.clip_id;
                selectionWidget.callback?.(parentClip.clip_id);
            }
            if (branchCutWidget && preservedCut > 0) {
                branchCutWidget.value = preservedCut;
            }
            bridgeWidget.value = JSON.stringify({
                mode: "tail_connect",
                project: currentProject,
                left_clip_id: parentClip.clip_id,
                rejoin_clip_id: rejoinClip.clip_id,
            });
            isLoop = rejoinClip.clip_id === parentClip.clip_id;
        }
        isDraggingTailWire = false;
        stopTailEdgePan();
        setTailPickMode(false);
        showCanvasToast(t(isLoop ? "tailConnectLoopToast" : "tailConnectArmedToast", {
            tag: clipName(rejoinClip) || rejoinClip.clip_id.slice(-6),
        }));
        loadClips();
    }

    function clearTailConnect(silent = false) {
        if (bridgeWidget) bridgeWidget.value = "";
        isDraggingTailWire = false;
        stopTailEdgePan();
        setTailPickMode(false);
        if (!silent) showCanvasToast(t("tailConnectClearedToast"));
        loadClips();
    }

    tailConnectPickBtn.onclick = (e) => {
        e?.stopPropagation?.();
        if (currentView !== "tree") {
            currentView = "tree";
            syncToolbarState();
        }
        setTailPickMode(!isPickingTailTarget);
    };

    tailConnectClearBtn.onclick = (e) => {
        e?.stopPropagation?.();
        clearTailConnect(false);
    };

    tailConnectSelect.onchange = () => {
        const targetId = String(tailConnectSelect.value || "").trim();
        if (!targetId) {
            clearTailConnect(false);
            return;
        }
        const targetClip = lastLoadedClips.find(c => c.clip_id === targetId);
        if (targetClip) armTailConnect(targetClip);
    };
    let keepRouteInView = false;
    const GHOST_PULSE_ID = "__minimax_ghost_next__";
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
            hoverVidPendingId = null;
        }
        if (hoverVidClipId !== null) {
            hoverVidClipId = null;
            if (!scrubVidClipId) {
                try {
                    canvasHoverVideo.pause?.();
                    canvasHoverVideo.src = "";
                } catch (_) {}
            }
            requestCanvasDraw();
        }
    }

    function seekCanvasScrubFrame(clip, targetSec) {
        if (!clip?.has_video || !clip?.video_url) {
            scrubVidClipId = null;
            pendingScrubSeekSec = null;
            requestCanvasDraw();
            return;
        }
        if (hoverVidTimer) {
            clearTimeout(hoverVidTimer);
            hoverVidTimer = null;
            hoverVidPendingId = null;
        }
        hoverVidClipId = null;
        scrubVidClipId = clip.clip_id;
        const clampedSec = Math.max(0, Number(targetSec || 0));
        pendingScrubSeekSec = clampedSec;
        try {
            if (!canvasHoverVideo.src || !String(canvasHoverVideo.src).endsWith(clip.video_url)) {
                canvasHoverVideo.src = clip.video_url;
            }
            canvasHoverVideo.pause?.();
            if ((canvasHoverVideo.readyState || 0) >= 1) {
                const dur = Number(canvasHoverVideo.duration);
                const safeT = Number.isFinite(dur) && dur > 0.08 ? Math.min(dur - 0.04, clampedSec) : clampedSec;
                canvasHoverVideo.currentTime = Math.max(0, safeT);
                pendingScrubSeekSec = null;
            }
        } catch (_) {}
        requestCanvasDraw();
    }

    function clearCanvasScrubFrame() {
        if (!scrubVidClipId) return;
        scrubVidClipId = null;
        pendingScrubSeekSec = null;
        if (!hoverVidClipId) {
            try {
                canvasHoverVideo.pause?.();
                canvasHoverVideo.src = "";
            } catch (_) {}
        }
        requestCanvasDraw();
    }

    canvasHoverVideo.addEventListener("loadeddata", () => {
        if (scrubVidClipId && pendingScrubSeekSec != null) {
            try {
                const dur = Number(canvasHoverVideo.duration);
                const safeT = Number.isFinite(dur) && dur > 0.08 ? Math.min(dur - 0.04, pendingScrubSeekSec) : pendingScrubSeekSec;
                canvasHoverVideo.pause?.();
                canvasHoverVideo.currentTime = Math.max(0, safeT);
            } catch (_) {}
            pendingScrubSeekSec = null;
        }
        requestCanvasDraw();
    });
    canvasHoverVideo.addEventListener("seeked", () => requestCanvasDraw());
    canvasHoverVideo.addEventListener("playing", requestCanvasDraw);

    function scheduleCanvasHoverVideo(entry) {
        const clip = entry?.item?.clip;
        const flipped = isFlippedPass1(clip);
        const hoverUrl = flipped ? clip?.pass1_video_url : (clip?.has_video ? clip?.video_url : "");
        if (!hoverUrl) {
            stopCanvasHoverVideo();
            return;
        }
        if (hoverVidClipId === entry.item.id || hoverVidPendingId === entry.item.id) return;
        stopCanvasHoverVideo();
        hoverVidPendingId = entry.item.id;
        hoverVidTimer = setTimeout(() => {
            hoverVidTimer = null;
            hoverVidPendingId = null;
            if (disposed || isPanningCanvas || hoveredCardId !== entry.item.id) return;
            scrubVidClipId = null;
            pendingScrubSeekSec = null;
            hoverVidClipId = entry.item.id;
            canvasHoverVideo.src = hoverUrl;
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
        rafId = schedule((now) => {
            rafId = null;
            drawTreeCanvas(now);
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
        if (!maskRoute && bridgeSuccessors.has(clip.clip_id)) {
            const bridgeW = 58;
            cursorRight -= (isInPath ? 6 : 0) + bridgeW;
            btns.push({ type: "bridge", label: t("bridgeShortcut"), x: cursorRight, y: btnY, w: bridgeW, h: btnH });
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

    function activeTreeEntry() {
        return treeScene.placed.find(p => p.item.id === treeScene.currentSelection) ||
            treeScene.placed.find(p => p.item.id === treeScene.latestActiveId) || treeScene.placed[0];
    }

    function updateCardLifts(now) {
        const hasEditor = activeNameEditor || closeCurrentModal;
        const isDragging = isDraggingMinimap || (isPanningCanvas && pointerMovedDist > 4);
        const focusId = treeCanvas.matches?.(":focus-visible") ? activeTreeEntry()?.item.id : null;
        const targetId = hasEditor || isDragging ? null : (hoveredCardId || focusId);
        const targetScale = hoveredCardId ? 1.04 : 1.028;
        foregroundCardId = targetId;

        if (hasEditor || reducedMotion?.matches || now == null) {
            cardLifts.clear();
            if (targetId) cardLifts.set(targetId, { scale: targetScale, from: targetScale, to: targetScale, start: now ?? 0 });
            return;
        }
        if (targetId && !cardLifts.has(targetId)) {
            cardLifts.set(targetId, { scale: 1, from: 1, to: targetScale, start: now });
        }
        for (const [id, lift] of cardLifts) {
            const nextScale = id === targetId ? targetScale : 1;
            if (lift.to !== nextScale) {
                lift.from = lift.scale;
                lift.to = nextScale;
                lift.start = now;
            }
            const progress = Math.min(1, (now - lift.start) / 210);
            const ease = progress * progress * (3 - 2 * progress);
            lift.scale = lift.from + (lift.to - lift.from) * ease;
            if (progress < 1 && lift.from !== lift.to) requestCanvasDraw();
            else if (nextScale === 1) cardLifts.delete(id);
        }
    }

    function cardsInPaintOrder() {
        if (!cardLifts.size && !passFlipAnims.size) return treeScene.placed;
        const base = [];
        const raised = [];
        let foreground;
        for (const entry of treeScene.placed) {
            const id = entry.item.id;
            const isFlipping = passFlipAnims.has(entry.item.clip?.clip_id);
            if (id === foregroundCardId) foreground = entry;
            else if (cardLifts.has(id) || isFlipping) raised.push(entry);
            else base.push(entry);
        }
        if (foreground) raised.push(foreground);
        return base.concat(raised);
    }

    function hitTestCanvas(worldX, worldY) {
        const gNode = treeScene?.ghostNode;
        if (gNode) {
            const btn = ghostImportButton(gNode);
            if (btn && worldX >= btn.x && worldX <= btn.x + btn.w && worldY >= btn.y && worldY <= btn.y + btn.h) {
                return {kind: "ghost_import", ghost: gNode};
            }
            const gClear = computeGhostTailClearBtn(gNode);
            if (gClear && worldX >= gClear.x && worldX <= gClear.x + gClear.w && worldY >= gClear.y && worldY <= gClear.y + gClear.h) {
                return { kind: "ghost_tail_clear", ghost: gNode };
            }
            const gPort = computeGhostTailPort(gNode);
            if (gPort && Math.hypot(worldX - gPort.cx, worldY - gPort.cy) <= gPort.hitR) {
                return { kind: "ghost_tail_port", ghost: gNode, port: gPort };
            }
        }
        function hitTestEntry(entry, worldX, worldY) {
            const clip = entry.item.clip;
            if (isTreePickerNode && !isPickingTailTarget) {
                const port = orderPort(entry);
                if (Math.hypot(worldX - port.cx, worldY - port.cy) <= 12)
                    return {kind: "order_port", entry, port};
            }
            const scale = cardLifts.get(entry.item.id)?.scale || 1;
            if (scale !== 1) {
                const cx = entry.x + TREE_CARD_W / 2;
                const cy = entry.y + TREE_CARD_H / 2;
                worldX = cx + (worldX - cx) / scale;
                worldY = cy + (worldY - cy) / scale;
            }
            const cRect = computeCollapseRect(entry);
            if (cRect && worldX >= cRect.x && worldX <= cRect.x + cRect.w && worldY >= cRect.y && worldY <= cRect.y + cRect.h) {
                return { kind: "collapse", entry };
            }
            if (clip.has_pass2) {
                const flipCx = entry.x + TREE_CARD_W - 6;
                const flipCy = entry.y + TREE_CARD_H - 6;
                if (Math.hypot(worldX - flipCx, worldY - flipCy) <= 13) {
                    return { kind: "pass_stack", entry };
                }
                const inTopRim = worldX >= entry.x - 12 && worldX <= entry.x + TREE_CARD_W - 6 && worldY >= entry.y - 12 && worldY < entry.y;
                const inLeftRim = worldX >= entry.x - 12 && worldX < entry.x && worldY >= entry.y - 12 && worldY <= entry.y + TREE_CARD_H - 6;
                if (inTopRim || inLeftRim) {
                    return { kind: "pass_stack", entry };
                }
            }
            if (worldX >= entry.x && worldX <= entry.x + TREE_CARD_W && worldY >= entry.y && worldY <= entry.y + TREE_CARD_H) {
                if (worldX >= entry.x + TREE_CARD_W - 68 && worldX <= entry.x + TREE_CARD_W - 6 && worldY >= entry.y + 6 && worldY <= entry.y + 28) {
                    if (clip.has_pass2) return { kind: "pass_compare", entry };
                    if (canQuickUpgradePass2(clip)) return { kind: "pass_upgrade", entry };
                }
                const titleY = entry.y + TREE_POSTER_H;
                if (worldY >= titleY && worldY < titleY + TREE_TITLE_H) {
                    return { kind: "rename", entry };
                }
                // Check hover action buttons (always active if card is hovered or start-pinned)
                const isStartNode = treeScene.hasValidCustomStart && treeScene.customStartId === clip.clip_id;
                if (hoveredCardId === entry.item.id || isStartNode) {
                    const btns = computeEntryButtons(entry);
                    for (const b of btns) {
                        if (hoveredCardId !== entry.item.id && !b.activeStart) continue;
                        if (worldX >= b.x && worldX <= b.x + b.w && worldY >= b.y && worldY <= b.y + b.h) {
                            return { kind: b.type, entry, button: b };
                        }
                    }
                }
                // Check 5 individual stars in bottom metadata strip
                const starX = worldX - entry.x - 10;
                if (worldY >= titleY + TREE_TITLE_H && starX >= 0 && starX < TREE_STAR_STEP * 5) {
                    return { kind: "star", entry, star: Math.floor(starX / TREE_STAR_STEP) + 1 };
                }
                return { kind: "card", entry };
            }
            return null;
        }

        const cards = cardsInPaintOrder();
        for (let i = cards.length - 1; i >= 0; i--) {
            const hit = hitTestEntry(cards[i], worldX, worldY);
            if (hit) return hit;
        }
        if (isTreePickerNode && !isPickingTailTarget) {
            const edge = hitCutWire(worldX, worldY);
            if (edge) return {kind: "order_edge", edge};
        }
        return null;
    }

    function hitCutWire(x, y) {
        const pad = Math.min(12, 6 / treeZoom);
        let match = null;
        for (const edge of treeScene.edges) {
            if (!edge.isSceneCut || edge.isTailLink || edge.isMerge) continue;
            const x1 = edge.from.x + TREE_CARD_W, y1 = edge.from.y + TREE_CARD_H / 2;
            const x2 = edge.toX, y2 = edge.toY + TREE_CARD_H / 2;
            if (x < x1 - pad || x > x2 + pad || y < Math.min(y1,y2) - 10 || y > Math.max(y1,y2) + 10) continue;
            const ctx = treeCanvas.getContext("2d");
            if (!ctx) continue;
            ctx.save();
            ctx.resetTransform();
            ctx.setLineDash([]);
            ctx.lineWidth = pad * 2;
            drawSmartEdgePath(ctx, x1, y1, x2, y2);
            ctx.font = "700 10px 'PingFang SC', 'Microsoft YaHei', system-ui, sans-serif";
            const badge = Math.abs(y - (y1+y2)/2) <= 9 &&
                Math.abs(x - (x1+x2)/2) <= ctx.measureText(t("treeEdgeSceneCutBadge")).width / 2 + 6;
            const hit = badge || ctx.isPointInStroke(x, y);
            ctx.restore();
            if (!hit) continue;
            if (badge) return edge;
            if (match) return null; // Shared branch stem: require a distinct segment.
            match = edge;
        }
        return match;
    }

    function emptyDrop(x, y) {
        const ghost = treeScene.ghostNode;
        if (ghost && x >= ghost.x && x <= ghost.x + TREE_CARD_W && y >= ghost.y && y <= ghost.y + TREE_CARD_H) return false;
        return !hitTestCanvas(x, y);
    }

    function positionMaskControls() {
        if (currentView !== "tree" || locks.parentNode !== treeContainer) return;
        const ghost = treeScene?.ghostNode;
        if (ghost?.spec.kind !== "mask_edit") {
            locks.style.display = "none";
            return;
        }
        const x = camX + ghost.x * treeZoom;
        const y = camY + ghost.y * treeZoom;
        locks.style.transform = `translate(${x}px, ${y}px) scale(${treeZoom})`;
    }

    function drawMaskCard(ctx, { x, y, spec }) {
        ctx.save();
        ctx.translate(x, y);
        roundRectPath(ctx, 0, 0, TREE_CARD_W, TREE_CARD_H, 13);
        ctx.save();
        ctx.clip();
        ctx.fillStyle = "#181f2d";
        ctx.fillRect(0, 0, TREE_CARD_W, TREE_CARD_H);
        const poster = getCachedPoster(spec.originalClip.tail_frame_url || spec.originalClip.thumbnail_url);
        ctx.save();
        ctx.beginPath();
        ctx.rect(0, 0, TREE_CARD_W, TREE_POSTER_H);
        ctx.clip();
        if (poster) drawImageCover(ctx, poster, 0, 0, TREE_CARD_W, TREE_POSTER_H);
        const shade = ctx.createLinearGradient(0, 0, 0, TREE_POSTER_H);
        shade.addColorStop(0, poster ? "rgba(5,12,24,.18)" : "#293e60");
        shade.addColorStop(1, poster ? "rgba(5,12,24,.45)" : "#101726");
        ctx.fillStyle = shade;
        ctx.fillRect(0, 0, TREE_CARD_W, TREE_POSTER_H);
        ctx.restore();
        ctx.textBaseline = "middle";
        ctx.font = "600 11px system-ui, sans-serif";
        ctx.textAlign = "left";
        const inset = MASK_RAIL_W + 9;
        roundRectPath(ctx, inset, 9, ctx.measureText(spec.badge).width + 28, 23, 7);
        ctx.fillStyle = "rgba(10,16,30,.88)";
        ctx.fill();
        ctx.beginPath();
        ctx.arc(inset + 11, 20.5, 3, 0, Math.PI * 2);
        ctx.fillStyle = "#74b7ff";
        ctx.fill();
        ctx.fillStyle = "#eef5ff";
        ctx.fillText(spec.badge, inset + 19, 21);
        ctx.font = "600 14px system-ui, sans-serif";
        const width = TREE_CARD_W - 2 * inset;
        ctx.fillText(fitClipTitle(ctx, spec.title, width), inset, TREE_POSTER_H + 15);
        if (spec.neighbors.successors.length < 2) {
            ctx.font = "11px system-ui, sans-serif";
            ctx.fillStyle = "#aabdd7";
            ctx.fillText(spec.subtitle, inset, TREE_POSTER_H + 37, width);
        }
        ctx.restore();
        roundRectPath(ctx, 0, 0, TREE_CARD_W, TREE_CARD_H, 13);
        ctx.strokeStyle = "#69a4ff";
        ctx.setLineDash([6, 4]);
        ctx.lineWidth = 1.5;
        ctx.stroke();
        ctx.restore();
    }

    function drawGhostCanvasNode(ctx, ghost, pulseActive = false, pulseT = 1) {
        if (!ghost || !ghost.spec) return;
        const { x, y, spec } = ghost;
        if (spec.kind === "mask_edit") {
            drawMaskCard(ctx, ghost);
            return;
        }
        const R = 13;
        const isTwoSided = spec.kind === "bridge" || spec.kind === "tail_connect";

        ctx.save();
        // Soft tinted translucent base
        roundRectPath(ctx, x, y, TREE_CARD_W, TREE_CARD_H, R);
        ctx.fillStyle = spec.bg;
        ctx.fill();

        // Clipped interior
        ctx.save();
        roundRectPath(ctx, x, y, TREE_CARD_W, TREE_CARD_H, R);
        ctx.clip();

        // Top badge pill
        ctx.font = "700 11.5px 'PingFang SC', 'Microsoft YaHei', system-ui, sans-serif";
        const importButton = ghostImportButton(ghost);
        const badgeMaxW = importButton ? TREE_CARD_W - importButton.w - 26
            : spec.kind === "tail_connect" ? TREE_CARD_W - 44 : TREE_CARD_W - 20;
        const badgeW = Math.min(badgeMaxW, ctx.measureText(spec.badge).width + 18);
        roundRectPath(ctx, x + 10, y + 10, badgeW, 24, 6);
        ctx.fillStyle = spec.pillBg;
        ctx.fill();
        ctx.fillStyle = spec.pillText;
        ctx.textAlign = "left";
        ctx.textBaseline = "middle";
        ctx.fillText(spec.badge, x + 19, y + 22.5, badgeW - 14);

        if (importButton) {
            const {x: bx, y: by, w, h} = importButton;
            const hot = hoveredAction?.kind === "ghost_import";
            ctx.save();
            roundRectPath(ctx, bx, by, w, h, 6);
            ctx.fillStyle = hot ? "#1d4ed8" : "#11233c";
            ctx.fill();
            ctx.strokeStyle = hot ? "#93c5fd" : "#385b86";
            ctx.lineWidth = 1;
            ctx.stroke();
            ctx.beginPath();
            ctx.strokeStyle = hot ? "#fff" : "#93c5fd";
            ctx.lineWidth = 1.5;
            ctx.lineCap = ctx.lineJoin = "round";
            ctx.moveTo(bx + 15, by + 5);
            ctx.lineTo(bx + 15, by + 14);
            ctx.moveTo(bx + 11, by + 10);
            ctx.lineTo(bx + 15, by + 14);
            ctx.lineTo(bx + 19, by + 10);
            ctx.moveTo(bx + 9, by + 15);
            ctx.lineTo(bx + 9, by + 18);
            ctx.lineTo(bx + 21, by + 18);
            ctx.lineTo(bx + 21, by + 15);
            ctx.stroke();
            ctx.fillStyle = hot ? "#fff" : "#bfdbfe";
            ctx.fillText(t("ghostImport"), bx + 26, by + 12.5, w - 32);
            ctx.restore();
        }

        // Top-right clear button when tail_connect is armed
        const gClear = computeGhostTailClearBtn(ghost);
        if (gClear) {
            const isClearHot = hoveredAction?.kind === "ghost_tail_clear";
            roundRectPath(ctx, gClear.x, gClear.y, gClear.w, gClear.h, 6);
            ctx.fillStyle = isClearHot ? "rgba(239, 68, 68, 0.85)" : "rgba(15, 23, 42, 0.78)";
            ctx.fill();
            ctx.strokeStyle = isClearHot ? "#fca5a5" : "rgba(94, 234, 212, 0.45)";
            ctx.lineWidth = 1;
            ctx.stroke();
            ctx.fillStyle = "#f8fafc";
            ctx.font = "700 12px system-ui, sans-serif";
            ctx.textAlign = "center";
            ctx.textBaseline = "middle";
            ctx.fillText("×", gClear.x + gClear.w / 2, gClear.y + gClear.h / 2 + 0.5);
        }

        // Center icon & title inside virtual poster region
        ctx.fillStyle = spec.accent;
        ctx.font = "700 26px system-ui, sans-serif";
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(spec.icon, x + TREE_CARD_W / 2, y + TREE_POSTER_H * (isTwoSided ? 0.40 : 0.46));

        ctx.fillStyle = "#f8fafc";
        ctx.font = "700 14px 'PingFang SC', 'Microsoft YaHei', system-ui, sans-serif";
        ctx.fillText(spec.title, x + TREE_CARD_W / 2, y + TREE_POSTER_H * (isTwoSided ? 0.59 : 0.67), TREE_CARD_W - 24);

        ctx.fillStyle = "#cbd5e1";
        ctx.font = "500 11.5px 'PingFang SC', 'Microsoft YaHei', system-ui, sans-serif";
        if (isTwoSided) {
            ctx.fillText(spec.subtitle, x + TREE_CARD_W / 2, y + TREE_POSTER_H * 0.76, TREE_CARD_W - 24);
            ctx.fillText(spec.rejoinSubtitle, x + TREE_CARD_W / 2, y + TREE_POSTER_H * 0.90, TREE_CARD_W - 24);
        } else {
            let sub = String(spec.subtitle || "");
            while (sub.length > 4 && ctx.measureText(sub).width > TREE_CARD_W - 24) {
                sub = sub.slice(0, -1);
            }
            if (sub !== String(spec.subtitle || "")) sub += "…";
            ctx.fillText(sub, x + TREE_CARD_W / 2, y + TREE_POSTER_H * 0.83);
        }

        // Bottom metadata bar with dashed divider
        ctx.fillStyle = "rgba(15, 23, 42, 0.72)";
        ctx.fillRect(x, y + TREE_POSTER_H, TREE_CARD_W, TREE_CARD_H - TREE_POSTER_H);
        ctx.strokeStyle = "rgba(148, 163, 184, 0.25)";
        ctx.lineWidth = 1;
        ctx.setLineDash([4, 4]);
        ctx.beginPath();
        ctx.moveTo(x + 8, y + TREE_POSTER_H);
        ctx.lineTo(x + TREE_CARD_W - 8, y + TREE_POSTER_H);
        ctx.stroke();

        ctx.setLineDash([]);
        ctx.fillStyle = "#94a3b8";
        ctx.font = "600 11px 'PingFang SC', 'Microsoft YaHei', system-ui, sans-serif";
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(spec.hint, x + TREE_CARD_W / 2, y + TREE_POSTER_H + (TREE_CARD_H - TREE_POSTER_H) / 2, TREE_CARD_W - 18);
        ctx.restore();

        // Outer crisp dashed frame
        roundRectPath(ctx, x, y, TREE_CARD_W, TREE_CARD_H, R);
        ctx.setLineDash([7, 5]);
        ctx.strokeStyle = spec.accent;
        ctx.lineWidth = (pulseActive && pulseTargetId === GHOST_PULSE_ID) ? 2.8 : 2;
        ctx.stroke();

        // Right-edge interactive Tail-Context connector port
        const gPort = computeGhostTailPort(ghost);
        if (gPort) {
            const isPortHot = hoveredAction?.kind === "ghost_tail_port" || (isDraggingTailWire && !orderWire) || isPickingTailTarget;
            const isArmed = spec.kind === "tail_connect";
            const pr = isPortHot ? gPort.r + 2.5 : gPort.r;
            ctx.save();
            ctx.setLineDash([]);
            if (isPortHot || isArmed) {
                ctx.beginPath();
                ctx.arc(gPort.cx, gPort.cy, pr + 5, 0, Math.PI * 2);
                ctx.fillStyle = isArmed ? "rgba(45, 212, 191, 0.24)" : "rgba(56, 189, 248, 0.24)";
                ctx.fill();
            }
            ctx.beginPath();
            ctx.arc(gPort.cx, gPort.cy, pr, 0, Math.PI * 2);
            ctx.fillStyle = isArmed ? "#0f766e" : (isPortHot ? "#0284c7" : "#152238");
            ctx.fill();
            ctx.strokeStyle = isArmed ? "#5eead4" : (isPortHot ? "#7dd3fc" : "#60a5fa");
            ctx.lineWidth = isPortHot ? 2.2 : 1.7;
            ctx.stroke();
            ctx.fillStyle = "#f8fafc";
            ctx.font = "700 13px system-ui, sans-serif";
            ctx.textAlign = "center";
            ctx.textBaseline = "middle";
            ctx.fillText(isArmed ? "⇢" : "+", gPort.cx, gPort.cy + 0.5);
            ctx.restore();
        }

        if (pulseActive && pulseTargetId === GHOST_PULSE_ID) {
            const expand = pulseT * 12;
            const alpha = Math.max(0, (1 - pulseT) * 0.85);
            ctx.setLineDash([7, 5]);
            roundRectPath(ctx, x - expand, y - expand, TREE_CARD_W + expand * 2, TREE_CARD_H + expand * 2, R + expand * 0.5);
            ctx.strokeStyle = spec.accent;
            ctx.globalAlpha = alpha;
            ctx.lineWidth = 2.4;
            ctx.stroke();
        }
        ctx.restore();
    }

    function drawTreeCanvas(now) {
        positionMaskControls();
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

        if (treeScene.placed.length === 0 && !treeScene.ghostNode) return;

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
            if (orderWire?.detach === edge && tailDragMoved >= 6) continue;
            const x1 = edge.from.x + TREE_CARD_W;
            const y1 = edge.from.y + TREE_CARD_H / 2;
            const x2 = edge.toX;
            const y2 = edge.toY + TREE_CARD_H / 2;
            const mx = (x1 + x2) / 2;
            const isHoverPreviewEdge = !edge.inPath && hoverBranchIds.has(edge.from.item.id) && hoverBranchIds.has(edge.toId);

            ctx.save();
            drawSmartEdgePath(ctx, x1, y1, x2, y2);
            if (edge.isTailLink) {
                ctx.setLineDash([5, 4]);
                ctx.strokeStyle = isHoverPreviewEdge ? "#5eead4" : "rgba(45, 212, 191, 0.55)";
                ctx.lineWidth = isHoverPreviewEdge ? 2.4 : 1.8;
            } else if (edge.isMerge) {
                if (!edge.inPath) ctx.setLineDash([3, 4]);
                ctx.strokeStyle = edge.inPath ? "#3b82f6" : "#475569";
                ctx.lineWidth = edge.inPath ? 3 : 1.8;
            } else if (edge.isSceneCut) {
                ctx.setLineDash([6, 5]);
                ctx.strokeStyle = edge.inPath ? "#f59e0b" : (isHoverPreviewEdge ? "#fbbf24" : "#92400e");
                ctx.lineWidth = edge.inPath ? 2.8 : 2.0;
            } else if (edge.inPath) {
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
            if (edge.isTailLink) {
                drawEdgeArrowHead(ctx, x2, y2, isHoverPreviewEdge ? "#5eead4" : "rgba(45, 212, 191, 0.72)", 6.5);
            }

            // Traveling luminous confirmation flash along the newly selected storyline!
            if (edge.inPath && pulseActive && pulseIntensity > 0.02) {
                drawSmartEdgePath(ctx, x1, y1, x2, y2);
                ctx.strokeStyle = `rgba(191, 219, 254, ${Math.min(1, pulseIntensity * 1.15).toFixed(3)})`;
                ctx.lineWidth = 3 + pulseIntensity * 3.5;
                ctx.stroke();
            }

            // Crisp port anchor dots on active & hover-preview junctions
            if (edge.inPath || isHoverPreviewEdge) {
                const dotColor = edge.isSceneCut
                    ? (edge.inPath ? "#fbbf24" : "#f59e0b")
                    : (edge.inPath ? (pulseActive ? "#bfdbfe" : "#3b82f6") : "#94a3b8");
                ctx.fillStyle = dotColor;
                ctx.beginPath();
                ctx.arc(x1, y1, 3.5, 0, Math.PI * 2);
                ctx.arc(x2, y2, 3.5, 0, Math.PI * 2);
                ctx.fill();
            }

            // Scene-cut or mid-clip branch cut badge on edge
            if (edge.isSceneCut || edge.cutSec != null) {
                const badgeTxt = edge.isSceneCut ? t("treeEdgeSceneCutBadge") : `✂️ ${edge.cutSec.toFixed(1)}s`;
                ctx.setLineDash([]);
                ctx.font = "700 10px 'PingFang SC', 'Microsoft YaHei', system-ui, sans-serif";
                const bw = ctx.measureText(badgeTxt).width + 12;
                const bh = 18;
                const bx = mx - bw / 2;
                const by = (y1 + y2) / 2 - bh / 2;
                roundRectPath(ctx, bx, by, bw, bh, 5);
                if (edge.isSceneCut) {
                    ctx.fillStyle = edge.inPath ? "#78350f" : "#271b0c";
                    ctx.fill();
                    ctx.strokeStyle = edge.inPath ? "#fbbf24" : "#b45309";
                    ctx.lineWidth = 1;
                    ctx.stroke();
                    ctx.fillStyle = "#fde68a";
                } else {
                    ctx.fillStyle = edge.inPath ? "#1e3a8a" : "#181a20";
                    ctx.fill();
                    ctx.strokeStyle = edge.inPath ? "#60a5fa" : "#475569";
                    ctx.lineWidth = 1;
                    ctx.stroke();
                    ctx.fillStyle = edge.inPath ? "#e0f2fe" : "#cbd5e1";
                }
                ctx.textAlign = "center";
                ctx.textBaseline = "middle";
                ctx.fillText(badgeTxt, mx, (y1 + y2) / 2 + 0.5);
            }
            ctx.restore();
        }

        // Version links never enter the temporal / export path. A second take
        // branches around the first one instead of crossing its poster.
        for (const marker of treeScene.repaintMarkers || []) {
            const { x, top, bottom } = marker;
            const mid = bottom - TREE_ROW_GAP / 2;
            ctx.save();
            ctx.setLineDash([]);
            ctx.lineWidth = marker.pending && marker.routed ? 1.5 : 2;
            ctx.lineJoin = "round";
            ctx.strokeStyle = "#fbbf58";
            ctx.beginPath();
            ctx.moveTo(x, top);
            if (marker.routed) {
                const gutter = x - TREE_CARD_W / 2 - 13;
                ctx.lineTo(x, top + TREE_ROW_GAP / 2);
                ctx.lineTo(gutter, top + TREE_ROW_GAP / 2);
                ctx.lineTo(gutter, mid);
                ctx.lineTo(x, mid);
            }
            ctx.lineTo(x, bottom);
            ctx.stroke();
            ctx.translate(x, mid);
            ctx.rotate(Math.PI / 4);
            ctx.fillStyle = "#fbbf58";
            ctx.fillRect(-3.5, -3.5, 7, 7);
            ctx.restore();
        }

        // 3. Storyboard Poster Cards
        updateCardLifts(now);
        for (const entry of cardsInPaintOrder()) {
            const clip = entry.item.clip;
            const isHovered = hoveredCardId === entry.item.id;
            const scale = cardLifts.get(entry.item.id)?.scale || 1;
            const isRaised = scale > 1;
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
            const isUpgradeTarget = treeScene?.ghostSpec?.kind === "pass2_upgrade"
                && treeScene?.ghostSpec?.upgradeTargetClip?.clip_id === clip.clip_id;

            ctx.save();
            const sourceLabel = repaintLabels.get(clip.clip_id);
            if (!isInPath && treeScene.pathIds.size > 0 && !isHovered &&
                !treeScene.pathIds.has(clip.mask_original_clip_id) &&
                treeScene.activeRepaintSource !== clip.clip_id) {
                ctx.globalAlpha = isInHoverBranch ? 0.94 : 0.68;
            }

            const x = entry.x;
            const y = entry.y;
            const R = 13;
            if (isRaised) {
                const offset = 1 - scale;
                ctx.transform(scale, 0, 0, scale,
                    (x + TREE_CARD_W / 2) * offset, (y + TREE_CARD_H / 2) * offset);
                ctx.shadowColor = "rgba(0, 0, 0, 0.30)";
                ctx.shadowBlur = 14;
                ctx.shadowOffsetY = 3;
            }

            let flipped = isFlippedPass1(clip);
            const isDerivedStack = Boolean(clip.has_pass2 && clip.two_pass_mode === "truncated_x0");
            const isStackHot = Boolean(clip.has_pass2 && isHovered && hoveredAction?.kind === "pass_stack");
            const stackPeek = isStackHot ? 11 : (isHovered ? 9 : 7);
            let isFlipAnimating = false;
            let backTx = -stackPeek, backTy = -stackPeek, backRot = 0, backScale = 1;
            let frontTx = 0, frontTy = 0, frontRot = 0, frontScale = 1;
            let flipBtnRot = 0;
            if (clip.has_pass2) {
                const flipAnim = passFlipAnims.get(clip.clip_id);
                if (flipAnim) {
                    const nowMs = typeof performance !== "undefined" ? performance.now() : Date.now();
                    const p = Math.min(1, Math.max(0, (nowMs - flipAnim.start) / PASS_FLIP_ANIM_MS));
                    if (p >= 1) {
                        passFlipAnims.delete(clip.clip_id);
                    } else {
                        isFlipAnimating = true;
                        const outX = 18, outY = 10, outRot = 0.042;
                        const inX = -stackPeek - 14, inY = -stackPeek - 8, inRot = -0.042;
                        if (p < 0.5) {
                            const t1 = p * 2;
                            const u = 1 - Math.pow(1 - t1, 3);
                            flipped = !flipAnim.toP1;
                            frontTx = outX * u;
                            frontTy = outY * u;
                            frontRot = outRot * u;
                            frontScale = 1 - 0.025 * u;
                            backTx = -stackPeek + (inX + stackPeek) * u;
                            backTy = -stackPeek + (inY + stackPeek) * u;
                            backRot = inRot * u;
                            backScale = 0.985 + 0.03 * u;
                        } else {
                            const t2 = (p - 0.5) * 2;
                            const c1 = 1.35;
                            const c3 = c1 + 1;
                            const v = 1 + c3 * Math.pow(t2 - 1, 3) + c1 * Math.pow(t2 - 1, 2);
                            const vSmooth = 1 - Math.pow(1 - t2, 3);
                            flipped = flipAnim.toP1;
                            frontTx = inX * (1 - v);
                            frontTy = inY * (1 - v);
                            frontRot = inRot * (1 - v);
                            frontScale = 1 + 0.015 * (1 - t2);
                            backTx = outX + (-stackPeek - outX) * vSmooth;
                            backTy = outY + (-stackPeek - outY) * vSmooth;
                            backRot = outRot * (1 - vSmooth);
                            backScale = 0.975 + 0.015 * vSmooth;
                        }
                        flipBtnRot = (p < 0.5 ? 2 * p * p : 1 - Math.pow(-2 * p + 2, 2) / 2) * Math.PI;
                        requestCanvasDraw();
                    }
                }
            }
            if (clip.has_pass2) {
                const bx = isFlipAnimating ? x : (x + backTx);
                const by = isFlipAnimating ? y : (y + backTy);
                ctx.save();
                if (isFlipAnimating) {
                    const cx = x + TREE_CARD_W / 2;
                    const cy = y + TREE_CARD_H / 2;
                    ctx.translate(cx + backTx, cy + backTy);
                    ctx.rotate(backRot);
                    ctx.scale(backScale, backScale);
                    ctx.translate(-cx, -cy);
                }
                roundRectPath(ctx, bx, by, TREE_CARD_W, TREE_CARD_H, R);
                ctx.fillStyle = flipped ? "#132347" : (isDerivedStack ? "#241d11" : "#151c29");
                ctx.fill();
                ctx.save();
                roundRectPath(ctx, bx, by, TREE_CARD_W, TREE_CARD_H, R);
                ctx.clip();
                const backUrl = flipped
                    ? (clip.tail_frame_url || clip.thumbnail_url || "")
                    : (clip.pass1_tail_frame_url || clip.pass1_first_frame_url || clip.tail_frame_url || clip.thumbnail_url || "");
                const backImg = backUrl ? getCachedPoster(backUrl) : null;
                if (backImg) {
                    const hasRealP1 = Boolean(clip.pass1_tail_frame_url || clip.pass1_first_frame_url);
                    ctx.globalAlpha = flipped ? 0.72 : (hasRealP1 ? 0.62 : 0.28);
                    drawImageCover(ctx, backImg, bx, by, TREE_CARD_W, TREE_POSTER_H);
                    ctx.globalAlpha = 1;
                }
                ctx.restore();
                roundRectPath(ctx, bx, by, TREE_CARD_W, TREE_CARD_H, R);
                if (flipped) {
                    ctx.strokeStyle = isStackHot ? "#93c5fd" : "rgba(96, 165, 250, 0.80)";
                } else if (isDerivedStack) {
                    ctx.setLineDash([4, 3]);
                    ctx.strokeStyle = isStackHot ? "#fde68a" : "rgba(251, 191, 36, 0.75)";
                } else {
                    ctx.strokeStyle = isStackHot ? "#cbd5e1" : "rgba(148, 163, 184, 0.62)";
                }
                ctx.lineWidth = isStackHot ? 1.6 : 1.15;
                ctx.stroke();
                ctx.setLineDash([]);
                ctx.restore();
            }

            if (isFlipAnimating) {
                const cx = x + TREE_CARD_W / 2;
                const cy = y + TREE_CARD_H / 2;
                ctx.save();
                ctx.translate(cx + frontTx, cy + frontTy);
                ctx.rotate(frontRot);
                ctx.scale(frontScale, frontScale);
                ctx.translate(-cx, -cy);
            }

            // Flat Card Base (iOS separation shadow when stacked)
            if (clip.has_pass2) {
                ctx.shadowColor = "rgba(0, 0, 0, 0.52)";
                ctx.shadowBlur = 14;
                ctx.shadowOffsetX = -3;
                ctx.shadowOffsetY = -3;
            }
            roundRectPath(ctx, x, y, TREE_CARD_W, TREE_CARD_H, R);
            ctx.fillStyle = "#1b1e26";
            ctx.fill();
            if (isRaised || clip.has_pass2) {
                ctx.shadowColor = "transparent";
                ctx.shadowBlur = 0;
                ctx.shadowOffsetX = 0;
                ctx.shadowOffsetY = 0;
            }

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
            const isScrubbingThis = !isPlayingLiveVid &&
                scrubVidClipId === entry.item.id &&
                canvasHoverVideo &&
                (canvasHoverVideo.readyState || 0) >= 2;
            if (isPlayingLiveVid || isScrubbingThis) {
                const vw = canvasHoverVideo.videoWidth || 16;
                const vh = canvasHoverVideo.videoHeight || 9;
                const sc = isPlayingLiveVid ? Math.min(TREE_CARD_W / vw, TREE_POSTER_H / vh) :
                    Math.max(TREE_CARD_W / vw, TREE_POSTER_H / vh);
                const dw = vw * sc;
                const dh = vh * sc;
                ctx.drawImage(canvasHoverVideo, x + (TREE_CARD_W - dw) / 2, y + (TREE_POSTER_H - dh) / 2, dw, dh);
            } else if (flipped) {
                const p1PosterUrl = clip.pass1_tail_frame_url || clip.pass1_first_frame_url || "";
                const p1Img = p1PosterUrl ? getCachedPoster(p1PosterUrl) : null;
                if (p1Img) {
                    drawImageCover(ctx, p1Img, x, y, TREE_CARD_W, TREE_POSTER_H);
                } else {
                    const fallbackUrl = clip.tail_frame_url || clip.thumbnail_url;
                    const fbImg = fallbackUrl ? getCachedPoster(fallbackUrl) : null;
                    if (fbImg) {
                        ctx.save();
                        ctx.globalAlpha = 0.28;
                        drawImageCover(ctx, fbImg, x, y, TREE_CARD_W, TREE_POSTER_H);
                        ctx.restore();
                    } else {
                        ctx.fillStyle = "#0f1522";
                        ctx.fillRect(x, y, TREE_CARD_W, TREE_POSTER_H);
                    }
                    ctx.save();
                    ctx.fillStyle = "rgba(9, 13, 22, 0.56)";
                    ctx.fillRect(x, y, TREE_CARD_W, TREE_POSTER_H);
                    ctx.fillStyle = clip.two_pass_mode === "truncated_x0" ? "#fde68a" : "#e2e8f0";
                    ctx.font = "700 12px 'PingFang SC', 'Microsoft YaHei', system-ui, sans-serif";
                    ctx.textAlign = "center";
                    ctx.textBaseline = "middle";
                    ctx.fillText(t("passCardP1LatentOverlay"), x + TREE_CARD_W / 2, y + TREE_POSTER_H / 2 - 8, TREE_CARD_W - 20);
                    ctx.fillStyle = "#94a3b8";
                    ctx.font = "500 10px 'PingFang SC', 'Microsoft YaHei', system-ui, sans-serif";
                    ctx.fillText(t("passCardP1DecodeHint"), x + TREE_CARD_W / 2, y + TREE_POSTER_H / 2 + 12, TREE_CARD_W - 20);
                    ctx.restore();
                }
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

            if (sourceLabel && !isPlayingLiveVid && !isScrubbingThis) {
                ctx.save();
                ctx.font = "600 12px system-ui, sans-serif";
                const tag = fitClipTitle(ctx, sourceLabel, TREE_CARD_W - 48);
                const w = ctx.measureText(tag).width + 29;
                roundRectPath(ctx, x + 9, y + 9, w, 23, 6);
                ctx.fillStyle = "rgba(24, 19, 12, .91)";
                ctx.fill();
                ctx.fillStyle = "#fbbf58";
                ctx.textAlign = "left";
                ctx.textBaseline = "middle";
                ctx.fillText("◆", x + 16, y + 21);
                ctx.fillStyle = "#ffe2aa";
                ctx.fillText(tag, x + 29, y + 21);
                ctx.restore();
            }

            // Pass 1 / Pass 2 HD / Split status pill at top-right of poster
            {
                const isP2 = Boolean(clip.has_pass2);
                const isSplit = !isP2 && clip.two_pass_mode === "split_warmup";
                const canUp = canQuickUpgradePass2(clip);
                const showUpgradeBadge = isUpgradeTarget && !isP2;
                const isCmpHot = isP2 && isHovered && hoveredAction?.kind === "pass_compare";
                const isUpHot = canUp && isHovered && hoveredAction?.kind === "pass_upgrade";
                const showUpHint = canUp && !showUpgradeBadge && isHovered;
                const showP1Front = isP2 && flipped;
                const passText = t(
                    showUpgradeBadge ? "passBadgeUpgrading"
                    : (showUpHint ? "passBadgeUpgradeQuick"
                    : (showP1Front ? "passBadge1"
                    : (isP2 ? "passBadge2"
                    : (isSplit ? "passBadgeSplit" : "passBadge1"))))
                );
                ctx.save();
                ctx.font = "800 10px 'PingFang SC', 'Microsoft YaHei', system-ui, sans-serif";
                const pw = Math.ceil(ctx.measureText(passText).width) + 12;
                const ph = 18;
                const px = x + TREE_CARD_W - pw - 8;
                const py = y + 8;
                roundRectPath(ctx, px, py, pw, ph, 5);
                ctx.fillStyle = showUpgradeBadge ? (isUpHot ? "#115e59" : "#0f766e")
                    : (isUpHot ? "#0f766e"
                    : (showUpHint ? "rgba(15, 118, 110, 0.82)"
                    : (showP1Front ? (isCmpHot ? "rgba(71, 85, 105, 0.98)" : "rgba(30, 41, 59, 0.92)")
                    : (isCmpHot ? "rgba(37, 99, 235, 0.98)"
                    : (isP2 ? "rgba(29, 78, 216, 0.90)"
                    : (isSplit ? "rgba(109, 40, 217, 0.88)" : "rgba(15, 23, 42, 0.80)"))))));
                ctx.fill();
                ctx.strokeStyle = (showUpgradeBadge || isUpHot) ? "#5eead4"
                    : (showUpHint ? "rgba(45, 212, 191, 0.85)"
                    : (showP1Front ? (clip.two_pass_mode === "truncated_x0" ? "#fbbf24" : "#94a3b8")
                    : (isCmpHot ? "#93c5fd"
                    : (isP2 ? "rgba(147, 197, 253, 0.72)"
                    : (isSplit ? "rgba(196, 181, 253, 0.72)" : "rgba(148, 163, 184, 0.35)")))));
                ctx.lineWidth = (showUpgradeBadge || isCmpHot || isUpHot) ? 1.5 : 1;
                ctx.stroke();
                ctx.fillStyle = (showUpgradeBadge || showUpHint || isUpHot) ? "#f0fdfa"
                    : (showP1Front ? (clip.two_pass_mode === "truncated_x0" ? "#fef3c7" : "#f1f5f9")
                    : (isP2 ? "#eff6ff" : (isSplit ? "#f5f3ff" : "#cbd5e1")));
                ctx.textAlign = "center";
                ctx.textBaseline = "middle";
                ctx.fillText(passText, px + pw / 2, py + ph / 2 + 0.5);
                ctx.restore();
            }

            if (isUpgradeTarget && !isHovered) {
                const ribH = 22;
                const ribY = y + TREE_POSTER_H - ribH;
                ctx.save();
                ctx.fillStyle = "rgba(11, 46, 52, 0.88)";
                ctx.fillRect(x, ribY, TREE_CARD_W, ribH);
                ctx.fillStyle = "#2dd4bf";
                ctx.fillRect(x, ribY, TREE_CARD_W, 1.5);
                ctx.font = "700 10.5px 'PingFang SC', 'Microsoft YaHei', system-ui, sans-serif";
                ctx.fillStyle = "#ccfbf1";
                ctx.textAlign = "center";
                ctx.textBaseline = "middle";
                ctx.fillText(t(clip.has_pass2 ? "passRerunRibbon" : "passUpgradeRibbon"), x + TREE_CARD_W / 2, ribY + ribH / 2 + 0.5);
                ctx.restore();
            }

            // Visual Kept-vs-Discarded Track on Active Card when Mid-Clip Branching is Set
            const activeCutVal = Number(branchCutWidget?.value || 0);
            if (isActive && activeCutVal > 0 && activeScrubClip && activeScrubClip.clip_id === clip.clip_id && activeCutPoints.length >= 2) {
                const totalBodyF = activeCutPoints[activeCutPoints.length - 1].bodyFrames;
                const cutRatio = Math.max(0.05, Math.min(0.95, activeCutVal / Math.max(1, totalBodyF)));
                const splitX = x + cutRatio * TREE_CARD_W;
                const trackY = y + TREE_POSTER_H - 6;
                ctx.fillStyle = "rgba(15, 23, 42, 0.85)";
                ctx.fillRect(splitX, trackY, x + TREE_CARD_W - splitX, 6);
                ctx.fillStyle = "#3b82f6";
                ctx.fillRect(x, trackY, splitX - x, 6);
                ctx.fillStyle = "#fbbf24";
                ctx.fillRect(splitX - 1.5, trackY - 3, 3, 9);

                const cutFps = Number(clip.fps) > 0 ? Number(clip.fps) : 24;
                const cutSecTxt = `✂️ ${(activeCutVal / cutFps).toFixed(1)}s`;
                ctx.font = "700 11px 'PingFang SC', 'Microsoft YaHei', system-ui, sans-serif";
                const pillW = ctx.measureText(cutSecTxt).width + 12;
                const pillX = Math.max(x + 8, Math.min(x + TREE_CARD_W - pillW - 8, splitX - pillW / 2));
                const pillY = trackY - 24;
                roundRectPath(ctx, pillX, pillY, pillW, 20, 5);
                ctx.fillStyle = "#1e3a8a";
                ctx.fill();
                ctx.strokeStyle = "#60a5fa";
                ctx.lineWidth = 1;
                ctx.stroke();
                ctx.fillStyle = "#ffffff";
                ctx.textAlign = "center";
                ctx.textBaseline = "middle";
                ctx.fillText(cutSecTxt, pillX + pillW / 2, pillY + 10.5);
            }

            // Hover Action Buttons (Flat Solid High-Contrast Pills)
            if (isHovered || isStartNode) {
                const btns = computeEntryButtons(entry);
                for (const b of btns) {
                    if (!isHovered && !b.activeStart) continue;
                    const isBtnHot = hoveredAction && hoveredAction.entry === entry && hoveredAction.kind === b.type;
                    ctx.save();
                    const primaryAction = b.type === "detail" || b.type === "bridge";
                    if (!isBtnHot && !primaryAction && isPlayingLiveVid) ctx.globalAlpha *= 0.58;
                    roundRectPath(ctx, b.x, b.y, b.w, b.h, 6);
                    if (b.activeStart) {
                        ctx.fillStyle = "#d97706";
                    } else if (isBtnHot && b.danger) {
                        ctx.fillStyle = "#dc2626";
                    } else if (isBtnHot) {
                        ctx.fillStyle = "#2563eb";
                    } else if (b.type === "bridge") {
                        ctx.fillStyle = "#1e3a8a";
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
                    ctx.restore();
                }
            }

            const titleY = y + TREE_POSTER_H;
            const titleMidY = titleY + TREE_TITLE_H / 2 + 1;
            const isTitleHovered = hoveredAction?.kind === "rename" && hoveredAction.entry === entry;
            ctx.fillStyle = "#181c24";
            ctx.fillRect(x, titleY, TREE_CARD_W, TREE_TITLE_H + TREE_META_H);
            if (isTitleHovered) {
                ctx.fillStyle = "#232b37";
                roundRectPath(ctx, x + 4, titleY + 3, TREE_CARD_W - 8, TREE_TITLE_H - 4, 5);
                ctx.fill();
            }

            const shotLabel = (clip.import_info ? "📥 " : "") + String(clipName(clip) || t("shotFallback"));
            ctx.font = "600 14px 'PingFang SC', 'Microsoft YaHei', system-ui, sans-serif";
            const maxTitleW = TREE_CARD_W - (isTitleHovered ? 46 : 24);
            ctx.fillStyle = "#f8fafc";
            ctx.textAlign = "left";
            ctx.textBaseline = "middle";
            ctx.fillText(fitClipTitle(ctx, shotLabel, maxTitleW), x + 12, titleMidY);
            if (isTitleHovered) {
                ctx.font = "15px system-ui, sans-serif";
                ctx.fillStyle = "#aebcd0";
                ctx.textAlign = "center";
                ctx.fillText("✎", x + TREE_CARD_W - 17, titleMidY);
            }

            // 5 Interactive Stars
            const rating = Number(clip.rating || 3);
            ctx.font = "13px system-ui, sans-serif";
            ctx.textAlign = "center";
            const metaY = titleY + TREE_TITLE_H + TREE_META_H / 2 - 2;
            for (let s = 1; s <= 5; s++) {
                const sx = x + 10 + (s - 0.5) * TREE_STAR_STEP;
                ctx.fillStyle = s <= rating ? "#dfb963" : "#495361";
                ctx.fillText("★", sx, metaY);
            }

            ctx.font = "500 11px 'PingFang SC', 'Microsoft YaHei', system-ui, sans-serif";
            ctx.textAlign = "right";
            const status = isInExportRange && stepNum ? `#${stepNum}` : (isActive ? t("canvasActiveBadge") : "");
            let durationRight = x + TREE_CARD_W - (clip.has_pass2 ? 28 : 12);
            if (status) {
                ctx.fillStyle = isActive ? "#a7c9ff" : "#849bb9";
                ctx.fillText(status, durationRight, metaY);
                durationRight -= ctx.measureText(status).width + 12;
            }

            const durVal = Number(clip.duration_seconds);
            const durText = Number.isFinite(durVal) ? `${durVal.toFixed(1)}s` : `${clip.frames || 124}f`;
            const durationWidth = Math.min(40, ctx.measureText(durText).width);
            ctx.fillStyle = "#9eaab9";
            ctx.fillText(durText, durationRight, metaY, durationWidth);
            const resTag = flipped
                ? (formatRes(clip.pass1_resolution || clip.resolution) || "")
                : formatResTag(clip);
            const version = versionLabel(clip);
            if (version && !sourceLabel) {
                const versionX = x + 94;
                ctx.textAlign = "left";
                ctx.fillText(version, versionX, metaY, durationRight - durationWidth - versionX - 10);
            } else if (resTag) {
                const resX = x + 94;
                const availW = durationRight - durationWidth - resX - 6;
                if (availW >= 34) {
                    ctx.save();
                    ctx.font = "500 10px 'SFMono-Regular', Consolas, monospace";
                    ctx.fillStyle = flipped ? (clip.two_pass_mode === "truncated_x0" ? "#fcd34d" : "#cbd5e1") : (clip.has_pass2 ? "#93c5fd" : "#7c8899");
                    ctx.textAlign = "left";
                    ctx.fillText(resTag, resX, metaY, availW);
                    ctx.restore();
                }
            }
            ctx.restore(); // end clip

            // Crisp Flat Card Border + Expanding Selection Confirm Ring
            roundRectPath(ctx, x, y, TREE_CARD_W, TREE_CARD_H, R);
            if (isUpgradeTarget) {
                ctx.strokeStyle = "#2dd4bf";
                ctx.lineWidth = 2.2;
            } else if (flipped) {
                ctx.strokeStyle = clip.two_pass_mode === "truncated_x0" ? "rgba(251, 191, 36, 0.72)" : "rgba(148, 163, 184, 0.78)";
                ctx.lineWidth = 1.9;
            } else if (isActive) {
                ctx.strokeStyle = pulseActive ? "#93c5fd" : "#709bd9";
                ctx.lineWidth = pulseActive ? 2.6 : 1.8;
            } else if (isStartNode) {
                ctx.strokeStyle = "#f59e0b";
                ctx.lineWidth = 2.5;
            } else if (isInExportRange) {
                ctx.strokeStyle = pulseActive ? "#60a5fa" : "#45648e";
                ctx.lineWidth = pulseActive ? 2.2 : 1.3;
            } else if (isRaised || isHovered || isInHoverBranch) {
                ctx.strokeStyle = "#94a3b8";
                ctx.lineWidth = 1.6;
            } else {
                ctx.strokeStyle = "#2e3340";
                ctx.lineWidth = 1.2;
            }
            ctx.stroke();

            if (isUpgradeTarget) {
                ctx.save();
                ctx.setLineDash([6, 4]);
                roundRectPath(ctx, x - 4, y - 4, TREE_CARD_W + 8, TREE_CARD_H + 8, R + 3);
                ctx.strokeStyle = "rgba(45, 212, 191, 0.72)";
                ctx.lineWidth = 1.6;
                ctx.stroke();
                ctx.restore();
            }

            if (isFlipAnimating) {
                ctx.restore();
            }

            if (clip.has_pass2) {
                const fx = x + TREE_CARD_W - 6;
                const fy = y + TREE_CARD_H - 6;
                const fr = isStackHot ? 11.5 : 10.5;
                ctx.save();
                ctx.shadowColor = "rgba(0, 0, 0, 0.45)";
                ctx.shadowBlur = 8;
                ctx.shadowOffsetY = 2;
                ctx.beginPath();
                ctx.arc(fx, fy, fr, 0, Math.PI * 2);
                ctx.fillStyle = isStackHot ? "#2563eb" : (flipped ? "#1d4ed8" : "rgba(20, 26, 39, 0.94)");
                ctx.fill();
                ctx.shadowColor = "transparent";
                ctx.shadowBlur = 0;
                ctx.shadowOffsetY = 0;
                ctx.strokeStyle = isStackHot
                    ? "#bfdbfe"
                    : (flipped ? "#93c5fd" : (isDerivedStack ? "rgba(251, 191, 36, 0.85)" : "rgba(148, 163, 184, 0.75)"));
                ctx.lineWidth = isStackHot ? 1.6 : 1.25;
                ctx.stroke();
                if (isFlipAnimating) {
                    ctx.save();
                    ctx.translate(fx, fy);
                    ctx.rotate(flipBtnRot);
                    ctx.font = "700 11px system-ui, sans-serif";
                    ctx.fillStyle = (isStackHot || flipped) ? "#ffffff" : (isDerivedStack ? "#fde68a" : "#e2e8f0");
                    ctx.textAlign = "center";
                    ctx.textBaseline = "middle";
                    ctx.fillText("⇄", 0, 0.5);
                    ctx.restore();
                } else {
                    ctx.font = "700 11px system-ui, sans-serif";
                    ctx.fillStyle = (isStackHot || flipped) ? "#ffffff" : (isDerivedStack ? "#fde68a" : "#e2e8f0");
                    ctx.textAlign = "center";
                    ctx.textBaseline = "middle";
                    ctx.fillText("⇄", fx, fy + 0.5);
                }
                ctx.restore();

                if (isStackHot) {
                    const pillTxt = passStackBackLabel(clip, flipped);
                    ctx.save();
                    ctx.font = "700 10px 'PingFang SC', 'Microsoft YaHei', system-ui, sans-serif";
                    const pillW = Math.min(TREE_CARD_W - 16, Math.ceil(ctx.measureText(pillTxt).width) + 14);
                    const pillH = 19;
                    const pillX = fx + fr - pillW;
                    const pillY = fy - fr - pillH - 4;
                    roundRectPath(ctx, pillX, pillY, pillW, pillH, 6);
                    ctx.fillStyle = flipped ? "rgba(30, 58, 138, 0.94)" : (isDerivedStack ? "rgba(59, 44, 18, 0.94)" : "rgba(15, 23, 42, 0.92)");
                    ctx.fill();
                    ctx.strokeStyle = flipped ? "#93c5fd" : (isDerivedStack ? "#fde68a" : "#94a3b8");
                    ctx.lineWidth = 1.1;
                    ctx.stroke();
                    ctx.fillStyle = flipped ? "#eff6ff" : (isDerivedStack ? "#fef3c7" : "#f1f5f9");
                    ctx.textAlign = "center";
                    ctx.textBaseline = "middle";
                    ctx.fillText(pillTxt, pillX + pillW / 2, pillY + pillH / 2 + 0.5, pillW - 10);
                    ctx.restore();
                }
            }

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

        // 3.5 Pending shot and its context edges
        for (const ge of [treeScene.ghostEdge, treeScene.ghostRejoinEdge]) {
            if (!ge) continue;
            const isRejoin = ge === treeScene.ghostRejoinEdge;
            const x1 = ge.from.x + TREE_CARD_W;
            const y1 = ge.from.y + TREE_CARD_H / 2;
            const x2 = ge.toX;
            const y2 = ge.toY + TREE_CARD_H / 2;
            const mx = (x1 + x2) / 2;
            ctx.save();
            ctx.setLineDash([7, 5]);
            drawSmartEdgePath(ctx, x1, y1, x2, y2);
            ctx.strokeStyle = ge.accent;
            ctx.lineWidth = isRejoin ? 2.6 : 2.4;
            ctx.lineCap = "round";
            ctx.stroke();
            ctx.fillStyle = ge.accent;
            ctx.beginPath();
            ctx.arc(x1, y1, 3.5, 0, Math.PI * 2);
            if (!isRejoin) ctx.arc(x2, y2, 3.5, 0, Math.PI * 2);
            ctx.fill();
            if (isRejoin) {
                drawEdgeArrowHead(ctx, x2, y2, ge.accent, 8);
            }
            if (ge.isSceneCut || ge.cutSec != null) {
                const badgeTxt = ge.isSceneCut ? t("treeEdgeSceneCutBadge") : `✂️ ${ge.cutSec.toFixed(1)}s`;
                ctx.setLineDash([]);
                ctx.font = "700 10px 'PingFang SC', 'Microsoft YaHei', system-ui, sans-serif";
                const bw = ctx.measureText(badgeTxt).width + 12;
                const bh = 18;
                roundRectPath(ctx, mx - bw / 2, (y1 + y2) / 2 - bh / 2, bw, bh, 5);
                ctx.fillStyle = ge.isSceneCut ? "#78350f" : "#0369a1";
                ctx.fill();
                ctx.strokeStyle = ge.accent;
                ctx.lineWidth = 1;
                ctx.stroke();
                ctx.fillStyle = "#f8fafc";
                ctx.textAlign = "center";
                ctx.textBaseline = "middle";
                ctx.fillText(badgeTxt, mx, (y1 + y2) / 2 + 0.5);
            }
            ctx.restore();
        }
        if (treeScene.ghostNode) {
            drawGhostCanvasNode(ctx, treeScene.ghostNode, pulseActive, pulseT);
        }

        // Keep scene-cut handles separate from the ghost's tail-context port and collapse button.
        if (isTreePickerNode && !isPickingTailTarget && !isDraggingTailWire) {
            ctx.save();
            for (const entry of treeScene.placed) {
                const {cx, cy} = orderPort(entry);
                const hot = hoveredAction?.kind === "order_port" && hoveredAction.entry === entry;
                ctx.beginPath();
                ctx.arc(cx, cy, hot ? 10 : 8, 0, Math.PI * 2);
                ctx.fillStyle = hot ? "#fbbf24" : "#451a03";
                ctx.fill();
                ctx.strokeStyle = "#fbbf24";
                ctx.lineWidth = 1.6;
                ctx.stroke();
                ctx.beginPath();
                ctx.moveTo(cx - 2, cy - 4);
                ctx.lineTo(cx + 2, cy);
                ctx.lineTo(cx - 2, cy + 4);
                ctx.strokeStyle = hot ? "#451a03" : "#fde68a";
                ctx.lineWidth = 2;
                ctx.stroke();
            }
            ctx.restore();
        }
        // Both wires share edge panning, magnetic snapping and cancellation.
        if (orderWire?.detach) {
            const edge = orderWire.detach;
            const ready = tailDragMoved >= 6 && !isInsideMinimap(tailLastLocalX, tailLastLocalY) &&
                emptyDrop(tailWireWorldX, tailWireWorldY);
            ctx.save();
            ctx.strokeStyle = ready ? "#fb7185" : "#fbbf24";
            ctx.lineWidth = 2.5;
            ctx.setLineDash([6, 5]);
            drawSmartEdgePath(ctx, edge.from.x + TREE_CARD_W, edge.from.y + TREE_CARD_H / 2, tailWireWorldX, tailWireWorldY);
            ctx.stroke();
            ctx.font = "bold 12px system-ui";
            const label = t(ready ? "orderDetachRelease" : "orderDetachHint");
            const width = ctx.measureText(label).width + 16;
            ctx.fillStyle = "#161821";
            ctx.fillRect(tailWireWorldX - width / 2, tailWireWorldY - 34, width, 24);
            ctx.textAlign = "center";
            ctx.textBaseline = "middle";
            ctx.fillStyle = ctx.strokeStyle;
            ctx.fillText(label, tailWireWorldX, tailWireWorldY - 22);
            ctx.restore();
        } else if (orderWire || ((isDraggingTailWire || isPickingTailTarget) && treeScene.ghostNode)) {
            const gPort = orderWire?.port || computeGhostTailPort(treeScene.ghostNode);
            if (gPort) {
                const error = orderWire && tailWireSnapEntry ? orderWireError(tailWireSnapEntry.item.clip) : "";
                const accent = error ? "#fb7185" : "#2dd4bf";
                for (const entry of treeScene.placed) {
                    const isSnapped = tailWireSnapEntry === entry;
                    const tx = entry.x;
                    const ty = entry.y + TREE_CARD_H / 2;
                    ctx.save();
                    if (isSnapped) {
                        roundRectPath(ctx, entry.x - 3, entry.y - 3, TREE_CARD_W + 6, TREE_CARD_H + 6, 15);
                        ctx.strokeStyle = accent;
                        ctx.lineWidth = 2.8;
                        ctx.shadowColor = accent;
                        ctx.shadowBlur = 14;
                        ctx.stroke();
                    }
                    ctx.shadowBlur = 0;
                    ctx.beginPath();
                    ctx.arc(tx, ty, isSnapped ? 8.5 : 5.5, 0, Math.PI * 2);
                    ctx.fillStyle = isSnapped ? "#14b8a6" : "rgba(15, 23, 42, 0.85)";
                    ctx.fill();
                    ctx.strokeStyle = isSnapped ? "#ccfbf1" : "rgba(45, 212, 191, 0.7)";
                    ctx.lineWidth = isSnapped ? 2.4 : 1.6;
                    ctx.stroke();
                    if (isSnapped) {
                        const clip = entry.item.clip;
                        const isLoop = treeScene.ghostNode?.spec?.parentClip?.clip_id === clip.clip_id;
                        const snapTxt = orderWire ? error || t("orderWireTarget", {tag: clipName(orderWire.parent)})
                            : t(isLoop ? "tailConnectLoopSnapBadge" : "tailConnectSnapBadge", {
                            tag: clipName(clip) || clip.clip_id.slice(-6),
                        });
                        ctx.font = "700 11.5px 'PingFang SC', 'Microsoft YaHei', system-ui, sans-serif";
                        const bw = ctx.measureText(snapTxt).width + 18;
                        const bh = 24;
                        const bx = entry.x + TREE_CARD_W / 2 - bw / 2;
                        const by = entry.y - bh - 10;
                        roundRectPath(ctx, bx, by, bw, bh, 999);
                        ctx.fillStyle = error ? "#4c0519" : "rgba(13, 52, 56, 0.96)";
                        ctx.fill();
                        ctx.strokeStyle = accent;
                        ctx.lineWidth = 1.4;
                        ctx.stroke();
                        ctx.fillStyle = "#ccfbf1";
                        ctx.textAlign = "center";
                        ctx.textBaseline = "middle";
                        ctx.fillText(snapTxt, bx + bw / 2, by + bh / 2 + 0.5);
                    }
                    ctx.restore();
                }

                const destX = tailWireSnapEntry ? tailWireSnapEntry.x : tailWireWorldX;
                const destY = tailWireSnapEntry ? (tailWireSnapEntry.y + TREE_CARD_H / 2) : tailWireWorldY;
                ctx.save();
                ctx.setLineDash([8, 5]);
                drawSmartEdgePath(ctx, gPort.cx, gPort.cy, destX, destY);
                const wireColor = tailWireSnapEntry ? accent : orderWire ? "#fbbf24" : "#38bdf8";
                ctx.strokeStyle = wireColor;
                ctx.lineWidth = tailWireSnapEntry ? 3.2 : 2.5;
                ctx.lineCap = "round";
                ctx.shadowColor = tailWireSnapEntry ? "rgba(45, 212, 191, 0.5)" : "rgba(56, 189, 248, 0.4)";
                ctx.shadowBlur = 10;
                ctx.stroke();
                ctx.shadowBlur = 0;
                drawEdgeArrowHead(ctx, destX, destY, wireColor, 8.5);
                ctx.restore();
            }
        }

        ctx.restore();

        // 4. Auto-Appearing Flat Minimap (bottom-left corner when tree exceeds viewport!)
        const b = getTreeWorldBounds();
        const needsMinimap = shouldShowMinimap(b, treeZoom, cssW, cssH);
        if (needsMinimap) {
            const mmW = MINIMAP_W;
            const mmH = MINIMAP_H;
            const mmX = MINIMAP_MARGIN_LEFT;
            const mmY = cssH - mmH - MINIMAP_MARGIN_BOTTOM;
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
            if (treeScene.ghostNode) {
                const g = treeScene.ghostNode;
                ctx.strokeStyle = g.spec?.accent || "#60a5fa";
                ctx.lineWidth = 1;
                ctx.setLineDash([2, 2]);
                ctx.strokeRect(
                    offWorldX + g.x * scale,
                    offWorldY + g.y * scale,
                    Math.max(3, TREE_CARD_W * scale),
                    Math.max(2, TREE_CARD_H * scale)
                );
                ctx.setLineDash([]);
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
        if ((pulseActive || (hoverVidClipId && canvasHoverVideo.readyState >= 2 && !canvasHoverVideo.paused)) && !disposed && currentView === "tree") {
            requestCanvasDraw();
        }
    }

    function getTreeWorldBounds() {
        if (!treeScene.placed.length && !treeScene.ghostNode) return { minX: 0, minY: 0, maxX: 0, maxY: 0, width: 0, height: 0 };
        let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
        for (const p of treeScene.placed) {
            if (p.x < minX) minX = p.x;
            if (p.y < minY) minY = p.y;
            if (p.x + TREE_CARD_W > maxX) maxX = p.x + TREE_CARD_W;
            if (p.y + TREE_CARD_H > maxY) maxY = p.y + TREE_CARD_H;
        }
        if (treeScene.ghostNode) {
            const g = treeScene.ghostNode;
            if (g.x < minX) minX = g.x;
            if (g.y < minY) minY = g.y;
            if (g.x + TREE_CARD_W > maxX) maxX = g.x + TREE_CARD_W;
            if (g.y + TREE_CARD_H > maxY) maxY = g.y + TREE_CARD_H;
        }
        return { minX, minY, maxX, maxY, width: maxX - minX, height: maxY - minY };
    }

    const SNAP_MARGIN = 28;
    const MINIMAP_W = 148;
    const MINIMAP_H = 82;
    const MINIMAP_MARGIN_LEFT = 16;
    const MINIMAP_MARGIN_BOTTOM = 14;
    const HUD_SAFE_BOTTOM = 72;
    const MINIMAP_SAFE_BOTTOM = MINIMAP_H + MINIMAP_MARGIN_BOTTOM + 20;
    const MAGNET_ZONE = 18;
    let velX = 0;
    let velY = 0;
    let lastPanClientX = 0;
    let lastPanClientY = 0;
    let lastPanTime = 0;
    let physicsRafId = null;
    let camAnim = null;

    function shouldShowMinimap(bounds = getTreeWorldBounds(), zoomVal = treeZoom, cssW = getCanvasCssSize().w, cssH = getCanvasCssSize().h) {
        return treeScene.placed.length > 4 && (bounds.width * zoomVal > cssW + 40 || bounds.height * zoomVal > cssH + 40);
    }

    function getCanvasSafeInsets(zoomVal = treeZoom, bounds = getTreeWorldBounds(), cssSize = getCanvasCssSize()) {
        const { w: cssW, h: cssH } = cssSize;
        const hasMinimap = shouldShowMinimap(bounds, zoomVal, cssW, cssH);
        const rawBottom = hasMinimap ? MINIMAP_SAFE_BOTTOM : HUD_SAFE_BOTTOM;
        const maxSafeBottom = Math.max(SNAP_MARGIN, Math.floor(cssH * 0.42));
        return {
            top: SNAP_MARGIN,
            left: SNAP_MARGIN,
            right: SNAP_MARGIN,
            bottom: Math.min(rawBottom, maxSafeBottom),
        };
    }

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
        if (!treeScene.placed.length && !treeScene.ghostNode) return { minX: 0, maxX: 0, minY: 0, maxY: 0 };
        const cssSize = getCanvasCssSize();
        const { w: cssW, h: cssH } = cssSize;
        const b = getTreeWorldBounds();
        const insets = getCanvasSafeInsets(zoomVal, b, cssSize);
        const scaledW = b.width * zoomVal;
        const scaledH = b.height * zoomVal;

        let minX, maxX;
        if (scaledW + insets.left + insets.right <= cssW) {
            minX = maxX = insets.left - b.minX * zoomVal;
        } else {
            minX = cssW - insets.right - b.maxX * zoomVal;
            maxX = insets.left - b.minX * zoomVal;
        }

        let minY, maxY;
        if (scaledH + insets.top + insets.bottom <= cssH) {
            minY = maxY = insets.top - b.minY * zoomVal;
        } else {
            minY = cssH - insets.bottom - b.maxY * zoomVal;
            maxY = insets.top - b.minY * zoomVal;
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
        if (!treeScene.placed.length && !treeScene.ghostNode) return;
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

    function focusCanvasOnGhost(animate = true) {
        const g = treeScene?.ghostNode;
        if (!g) {
            centerCanvasOnActive(false, animate);
            return;
        }
        const { w: cssW, h: cssH } = getCanvasCssSize();
        const r = getCameraSnapRange(treeZoom);
        const anchorRatioX = treeScene.ghostEdge && !treeScene.ghostRejoinEdge ? 0.62 : 0.50;
        let tx = cssW * anchorRatioX - (g.x + TREE_CARD_W / 2) * treeZoom;
        let ty = cssH * 0.46 - (g.y + TREE_CARD_H / 2) * treeZoom;
        tx = Math.max(r.minX, Math.min(r.maxX, tx));
        ty = Math.max(r.minY, Math.min(r.maxY, ty));
        triggerSelectionPulse(GHOST_PULSE_ID);
        if (animate) {
            animateCameraTo(tx, ty, treeZoom, 210);
        } else {
            stopCameraPhysics();
            camX = tx;
            camY = ty;
            requestCanvasDraw();
        }
    }

    function centerCanvasOnActive(resetZoom = false, animate = true) {
        const targetZoom = resetZoom ? 1.0 : treeZoom;
        const { w: cssW, h: cssH } = getCanvasCssSize();
        const target = treeScene.placed.find(p => p.item.id === treeScene.currentSelection) ||
            treeScene.placed.find(p => p.item.id === treeScene.latestActiveId) ||
            treeScene.placed[0] ||
            treeScene.ghostNode;
        let tx = 0, ty = 0;
        if (target) {
            const r = getCameraSnapRange(targetZoom);
            tx = cssW * 0.50 - (target.x + TREE_CARD_W / 2) * targetZoom;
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
        if (!treeScene.placed.length && !treeScene.ghostNode) return;
        const cssSize = getCanvasCssSize();
        const { w: cssW, h: cssH } = cssSize;
        const b = getTreeWorldBounds();
        const padSide = 32;
        const padTop = 32;
        const padBottom = Math.min(HUD_SAFE_BOTTOM, Math.max(32, Math.floor(cssH * 0.25)));
        const fitX = (cssW - padSide * 2) / Math.max(1, b.width);
        const fitY = (cssH - padTop - padBottom) / Math.max(1, b.height);
        const targetZoom = Math.max(0.35, Math.min(1.05, +Math.min(fitX, fitY).toFixed(2)));
        const tx = (cssW - b.width * targetZoom) / 2 - b.minX * targetZoom;
        const ty = padTop + (cssH - padTop - padBottom - b.height * targetZoom) / 2 - b.minY * targetZoom;
        animateCameraTo(tx, ty, targetZoom, 220);
    }

    function ensureActiveTargetVisible() {
        const target = treeScene.placed.find(p => p.item.id === treeScene.currentSelection) ||
            treeScene.placed.find(p => p.item.id === treeScene.latestActiveId) ||
            treeScene.placed[0] ||
            treeScene.ghostNode;
        if (!target) return;
        const cssSize = getCanvasCssSize();
        const { w: cssW, h: cssH } = cssSize;
        const insets = getCanvasSafeInsets(treeZoom, getTreeWorldBounds(), cssSize);
        const sx = camX + target.x * treeZoom;
        const sy = camY + target.y * treeZoom;
        const sw = TREE_CARD_W * treeZoom;
        const sh = TREE_CARD_H * treeZoom;
        const outOfView = (sx + sw < 40) || (sx > cssW - 40) || (sy + sh < 40) || (sy + sh > cssH - insets.bottom + 16) || (sy > cssH - insets.bottom);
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
    rootSortHudBtn.onclick = (e) => {
        e?.stopPropagation?.();
        rootSortDesc = !rootSortDesc;
        if (!node.properties) node.properties = {};
        node.properties.clip_bin_root_sort_desc = rootSortDesc;
        rootSortHudBtn.className = "minimax-hud-btn" + (rootSortDesc ? " minimax-hud-toggle-on" : "");
        rootSortHudBtn.innerText = t(rootSortDesc ? "sortRootsNewest" : "sortRootsOldest");
        loadClips();
    };
    zoomOutBtn.onclick = (e) => { e?.stopPropagation?.(); applyTreeZoom(treeZoom - 0.15); };
    zoomInBtn.onclick = (e) => { e?.stopPropagation?.(); applyTreeZoom(treeZoom + 0.15); };
    zoomResetBtn.onclick = (e) => { e?.stopPropagation?.(); centerCanvasOnActive(true); };
    canvasHud.appendChild(focusActiveHudBtn);
    canvasHud.appendChild(fitAllHudBtn);
    canvasHud.appendChild(rootSortHudBtn);
    canvasHud.appendChild(hudSep);
    zoomGroup.appendChild(zoomOutBtn);
    zoomGroup.appendChild(zoomResetBtn);
    zoomGroup.appendChild(zoomInBtn);
    canvasHud.appendChild(zoomGroup);
    ["pointerdown", "mousedown", "wheel"].forEach(evtName => {
        canvasHud.addEventListener(evtName, (e) => e?.stopPropagation?.());
    });

    const canvasBottomBar = document.createElement("div");
    canvasBottomBar.className = "minimax-canvas-bottombar";
    const bottomLeft = document.createElement("div");
    bottomLeft.className = "minimax-bottombar-left";
    bottomLeft.appendChild(utilRow);
    const bottomRight = document.createElement("div");
    bottomRight.className = "minimax-bottombar-right";
    bottomRight.appendChild(focusPathBtn);
    bottomRight.appendChild(canvasHud);
    canvasBottomBar.appendChild(bottomLeft);
    canvasBottomBar.appendChild(bottomRight);
    ["pointerdown", "mousedown", "wheel"].forEach(evtName => {
        canvasBottomBar.addEventListener(evtName, (e) => e?.stopPropagation?.());
    });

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
        const { localX, localY, worldX, worldY } = eventToCanvasCoords(e);
        if (isInsideMinimap(localX, localY)) {
            isDraggingMinimap = true;
            stopCanvasHoverVideo();
            jumpCameraFromMinimap(localX, localY);
            treeCanvas.style.cursor = "crosshair";
            return;
        }
        if (e.button === 0) {
            const downHit = hitTestCanvas(worldX, worldY);
            if (downHit?.kind === "ghost_tail_clear") {
                clearTailConnect(false);
                return;
            }
            if (["ghost_tail_port", "order_port", "order_edge"].includes(downHit?.kind)) {
                if (downHit.kind === "order_edge") {
                    if (savingWire) return;
                    orderWire = {detach: downHit.edge, parent: downHit.edge.from.item.clip, project: treeScene.projectName};
                } else if (downHit.kind === "order_port") {
                    if (savingWire) return;
                    const parent = downHit.entry.item.clip;
                    const byId = new Map(lastLoadedClips.map(c => [c.clip_id, c]));
                    const ancestors = new Set();
                    for (let c = parent; c && !ancestors.has(c.clip_id); c = byId.get(c.parent_clip_id))
                        ancestors.add(c.clip_id);
                    orderWire = {parent, ancestors, project: treeScene.projectName, port: downHit.port};
                }
                stopCanvasHoverVideo();
                isDraggingTailWire = true;
                tailDragStartClientX = e.clientX;
                tailDragStartClientY = e.clientY;
                tailDragMoved = 0;
                tailLastLocalX = localX;
                tailLastLocalY = localY;
                tailWireWorldX = worldX;
                tailWireWorldY = worldY;
                tailWireSnapEntry = null;
                treeCanvas.style.cursor = "crosshair";
                requestCanvasDraw();
                return;
            }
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
        if (isDraggingTailWire) {
            const { localX, localY, worldX, worldY } = eventToCanvasCoords(e);
            tailDragMoved = Math.hypot(e.clientX - tailDragStartClientX, e.clientY - tailDragStartClientY);
            tailLastLocalX = localX;
            tailLastLocalY = localY;
            tailWireWorldX = worldX;
            tailWireWorldY = worldY;
            tailWireSnapEntry = orderWire?.detach || isInsideMinimap(localX, localY) ? null : findTailSnapEntry(worldX, worldY);
            const blocked = orderWire && tailWireSnapEntry && orderWireError(tailWireSnapEntry.item.clip);
            treeCanvas.style.cursor = blocked ? "not-allowed" : tailWireSnapEntry ? "pointer" : "crosshair";
            if (tailEdgePanRaf == null) {
                const { w: cssW, h: cssH } = getCanvasCssSize();
                if (localX < 52 || localX > cssW - 52 || localY < 52 || localY > cssH - 52) {
                    tailEdgePanRaf = requestAnimationFrame(updateTailEdgePan);
                }
            }
            requestCanvasDraw();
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
        const { localX, localY, worldX, worldY } = eventToCanvasCoords(e);
        if (isPickingTailTarget) {
            tailWireWorldX = worldX;
            tailWireWorldY = worldY;
            tailWireSnapEntry = isInsideMinimap(localX, localY) ? null : findTailSnapEntry(worldX, worldY);
            treeCanvas.style.cursor = tailWireSnapEntry ? "pointer" : "crosshair";
            treeCanvas.title = "";
            requestCanvasDraw();
            return;
        }
        if (isInsideMinimap(localX, localY)) {
            const hadHover = hoveredCardId !== null || hoveredAction !== null;
            hoveredCardId = null;
            hoveredAction = null;
            stopCanvasHoverVideo();
            treeCanvas.title = "";
            treeCanvas.style.cursor = "pointer";
            if (hadHover) requestCanvasDraw();
            return;
        }
        const hit = hitTestCanvas(worldX, worldY);
        const nextCardId = hit?.entry?.item?.id || null;
        const prevKey = `${hoveredCardId}|${hoveredAction?.kind}`;
        hoveredCardId = nextCardId;
        hoveredAction = hit;
        treeCanvas.style.cursor = ["ghost_tail_port", "order_port"].includes(hit?.kind) ? "crosshair" : (hit ? "pointer" : "grab");
        treeCanvas.title = hit?.kind === "ghost_import" ? t(hit.ghost.spec.parentClip ? "importAfter" : "importVideo")
            : hit?.kind === "pass_stack" ? t(isFlippedPass1(hit.entry.item.clip) ? "passStackFlipToP2Hint" : "passStackFlipToP1Hint", {
                res: formatRes(isFlippedPass1(hit.entry.item.clip)
                    ? (hit.entry.item.clip?.pass2_resolution || hit.entry.item.clip?.resolution)
                    : (hit.entry.item.clip?.pass1_resolution || hit.entry.item.clip?.resolution)) || "?",
            })
            : hit?.kind === "pass_compare" ? t("passStackCompareHint", {
                p1: formatRes(hit.entry.item.clip?.pass1_resolution || hit.entry.item.clip?.resolution) || "?",
                p2: formatRes(hit.entry.item.clip?.pass2_resolution || hit.entry.item.clip?.resolution) || "?",
            })
            : hit?.kind === "pass_upgrade" ? t("passBadgeUpgradeQuickTitle")
            : hit?.kind === "order_edge" ? t("orderDetachHint") : hit?.kind === "order_port" ? t("orderWireHint") : hit?.kind === "rename"
            ? `${clipName(hit.entry.item.clip) || t("shotFallback")}\n${t("renameClip")}`
            : (hit?.kind === "ghost_tail_port"
                ? t("tailConnectPortHint")
                : (hit?.kind === "ghost_tail_clear" ? t("tailConnectClearTitle") : ""));
        if (hit && hit.entry && hit.kind !== "order_port") {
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

        const { localX, localY, worldX, worldY } = eventToCanvasCoords(e);
        if (isInsideMinimap(localX, localY)) return;
        if (isPickingTailTarget) {
            const targetEntry = findTailSnapEntry(worldX, worldY);
            if (targetEntry) {
                armTailConnect(targetEntry.item.clip);
            } else {
                setTailPickMode(false);
            }
            return;
        }
        const hit = hitTestCanvas(worldX, worldY);
        if (e.button === 0 && hit?.kind === "ghost_import") {
            startImport(hit.ghost.spec.parentClip);
            return;
        }
        if (!hit || !hit.entry) return;

        const clip = hit.entry.item.clip;
        if (e.button === 0 && hit.kind === "rename") {
            editTreeClipName(hit.entry);
        } else if (hit.kind === "collapse") {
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
            showCanvasToast(isStartNode ? t("toastRestoreFullChain") : t("toastSetExportStart", { tag: clipName(clip) || clip.clip_id.slice(-6) }));
            loadClips();
        } else if (hit.kind === "pass_stack") {
            togglePassFlip(clip);
        } else if (hit.kind === "pass_compare") {
            stopCanvasHoverVideo();
            openVideoModal(clip, treeScene.projectName, { initialCompareMode: isFlippedPass1(clip) ? "pass1" : "wipe" });
        } else if (hit.kind === "pass_upgrade") {
            stopCanvasHoverVideo();
            toggleQuickPass2Upgrade(clip);
        } else if (hit.kind === "detail") {
            stopCanvasHoverVideo();
            openVideoModal(clip, treeScene.projectName, isFlippedPass1(clip) ? { initialCompareMode: "pass1" } : {});
        } else if (hit.kind === "bridge") {
            stopCanvasHoverVideo();
            openBridgeShortcut(clip, treeScene.projectName);
        } else if (hit.kind === "delete") {
            stopCanvasHoverVideo();
            const ok = confirm(t("confirmDeleteClip", { tag: clipName(clip) || clip.clip_id }));
            if (!ok) return;
            try {
                const resp = await api.fetchApi("/minimax/clip_bin/delete", {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({ project: treeScene.projectName, clip_id: clip.clip_id })
                });
                if (resp.ok && (await resp.json()).success) {
                    if (treeScene.currentSelection === clip.clip_id && selectionWidget) {
                        selectSourceClip("latest", 0);
                        updateSelectionDisplay("latest");
                    }
                    showCanvasToast(t("toastDeleted", { tag: clipName(clip) || clip.clip_id.slice(-6) }));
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
                    showCanvasToast(t("toastRated", { tag: clipName(clip) || t("shotFallback"), star: hit.star }));
                    requestCanvasDraw();
                }
            } catch (err) {
                console.error("[Clip Bin] Failed to update rating from canvas:", err);
            }
        } else if (hit.kind === "card") {
            if (selectVersionRoute(clip, treeScene.projectName)) return;
            selectSourceClip(clip.clip_id);
            updateSelectionDisplay(clipSelectionLabel(clip));
            triggerSelectionPulse(clip.clip_id);
            showCanvasToast(t("toastSelected", { tag: clipName(clip) || clip.clip_id.slice(-6) }));
            loadClips();
        }
    };

    const finishTailWireDrag = (event) => {
        stopTailEdgePan();
        isDraggingTailWire = false;
        const snapped = tailWireSnapEntry;
        tailWireSnapEntry = null;
        if (orderWire) {
            const wire = orderWire;
            if (wire.detach) {
                orderWire = null;
                treeCanvas.style.cursor = "grab";
                requestCanvasDraw();
                if (!event || tailDragMoved < 6 || !treeScene.edges.includes(wire.detach)) return;
                const {localX, localY, worldX, worldY} = eventToCanvasCoords(event);
                const {w, h} = getCanvasCssSize();
                if (localX < 0 || localY < 0 || localX >= w || localY >= h ||
                    isInsideMinimap(localX, localY) || !emptyDrop(worldX, worldY)) return;
                const child = lastLoadedClips.find(c => c.clip_id === wire.detach.toId);
                if (child?.link_type === "scene_cut" && editableOrder(child)) linkShot(wire, child);
                return;
            }
            let target = null;
            if (event && tailDragMoved >= 6) {
                const {localX, localY, worldX, worldY} = eventToCanvasCoords(event);
                if (!isInsideMinimap(localX, localY)) target = findTailSnapEntry(worldX, worldY)?.item.clip;
            }
            const error = target && orderWireError(target);
            orderWire = null;
            treeCanvas.style.cursor = "grab";
            requestCanvasDraw();
            if (error) showCanvasToast(error);
            else if (target) linkShot(wire, target);
            else if (event && tailDragMoved < 6) showCanvasToast(t("orderWireHint"));
            return;
        }
        if (tailDragMoved < 6) {
            setTailPickMode(!isPickingTailTarget);
            return;
        }
        if (snapped) {
            armTailConnect(snapped.item.clip);
            return;
        }
        treeCanvas.style.cursor = isPickingTailTarget ? "crosshair" : "grab";
        requestCanvasDraw();
    };

    const onWindowMouseUp = () => {
        if (isDraggingTailWire) {
            finishTailWireDrag();
            return;
        }
        if (isDraggingMinimap) {
            isDraggingMinimap = false;
            treeCanvas.style.cursor = "grab";
            return;
        }
        if (!isPanningCanvas) return;
        isPanningCanvas = false;
        treeCanvas.style.cursor = isPickingTailTarget ? "crosshair" : "grab";
        startInertiaAndMagneticSnap();
    };
    window.addEventListener("mouseup", onWindowMouseUp);

    treeCanvas.addEventListener("mouseup", (e) => {
        e?.stopPropagation?.();
        if (isDraggingTailWire) {
            finishTailWireDrag(e);
            return;
        }
        if (isDraggingMinimap) {
            isDraggingMinimap = false;
            treeCanvas.style.cursor = "grab";
            return;
        }
        handleCanvasPointerUp(e);
    });

    treeCanvas.addEventListener("focus", requestCanvasDraw);
    treeCanvas.addEventListener("blur", requestCanvasDraw);

    // Keyboard navigation when canvas is focused: arrows navigate, Space opens details, F2 renames.
    treeCanvas.addEventListener("keydown", (e) => {
        if (e.key === "Escape" && (isPickingTailTarget || isDraggingTailWire)) {
            e.preventDefault?.();
            e.stopPropagation?.();
            if (orderWire) return finishTailWireDrag();
            isDraggingTailWire = false;
            stopTailEdgePan();
            setTailPickMode(false);
            return;
        }
        if (currentView !== "tree" || !treeScene.placed.length) return;
        const activeEntry = activeTreeEntry();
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
        } else if (e.key === "F2") {
            e.preventDefault?.();
            e.stopPropagation?.();
            editTreeClipName(activeEntry);
            return;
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
            selectSourceClip(nextItem.id, 0);
            triggerSelectionPulse(nextItem.id);
            showCanvasToast(t("toastSelected", { tag: clipName(nextItem.clip) || nextItem.id.slice(-6) }));
            loadClips();
        }
    });
    treeCanvas.addEventListener("mouseleave", () => {
        hoveredCardId = null;
        hoveredAction = null;
        treeCanvas.title = "";
        stopCanvasHoverVideo();
        const cutVal = Number(branchCutWidget?.value || 0);
        if (cutVal > 0 && activeScrubClip) {
            const fps = Number(activeScrubClip.fps) > 0 ? Number(activeScrubClip.fps) : 24;
            seekCanvasScrubFrame(activeScrubClip, cutVal / fps);
        }
        if (!isPanningCanvas) requestCanvasDraw();
    });
    if (isTreePickerNode) treeCanvas.addEventListener("contextmenu", e => {
        const { localX, localY, worldX, worldY } = eventToCanvasCoords(e);
        if (isInsideMinimap(localX, localY)) return;
        const clip = hitTestCanvas(worldX, worldY)?.entry?.item?.clip;
        if (!clip?.clip_id || !lastLoadedClips.some(c => c.clip_id === clip.clip_id)) return;
        e.preventDefault();
        e.stopPropagation();
        stopCanvasHoverVideo();
        startImport(clip);
    });
    treeCanvas.addEventListener("dblclick", (e) => {
        e?.stopPropagation?.();
        const { localX, localY, worldX, worldY } = eventToCanvasCoords(e);
        if (isInsideMinimap(localX, localY)) return;
        const hit = hitTestCanvas(worldX, worldY);
        if (hit?.kind === "card" || hit?.kind === "detail") {
            stopCanvasHoverVideo();
            openVideoModal(hit.entry.item.clip, treeScene.projectName);
        }
    });
    treeCanvas.addEventListener("wheel", (e) => {
        e?.preventDefault?.();
        e?.stopPropagation?.();
        closeClipNameEditor();
        stopCanvasHoverVideo();
        const { localX, localY, worldX, worldY } = eventToCanvasCoords(e);
        const hit = isInsideMinimap(localX, localY) ? null : hitTestCanvas(worldX, worldY);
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

    const studioMain = document.createElement("div");
    studioMain.className = "minimax-studio-main";
    studioMain.appendChild(canvasTopBar);
    studioMain.appendChild(canvasStage);
    studioMain.appendChild(advDrawer);
    studioMain.appendChild(canvasBottomBar);
    container.appendChild(studioMain);

    function clearHoverPreview() {
        clearCanvasScrubFrame();
        syncDeckScrubPreview(null, null, 0);
        stopCanvasHoverVideo();
        for (const ref of deckCardRefs.values()) ref.stopHoverPreview?.();
    }

    function closeClipNameEditor() {
        const form = activeNameEditor;
        activeNameEditor = null;
        if (form) {
            form.remove();
            requestCanvasDraw();
        }
    }

    function editTreeClipName(entry) {
        stopCameraPhysics();
        zoomAnimTarget = null;
        stopCanvasHoverVideo();
        let restoreViewport;
        if (treeZoom < 0.8) {
            const previous = { x: camX, y: camY, zoom: treeZoom };
            const titleX = camX + (entry.x + TREE_CARD_W / 2) * treeZoom;
            const titleY = camY + (entry.y + TREE_POSTER_H) * treeZoom;
            applyTreeZoom(0.8, titleX, titleY, true);
            restoreViewport = () => {
                camX = previous.x;
                camY = previous.y;
                treeZoom = previous.zoom;
                zoomResetBtn.innerText = `${Math.round(treeZoom * 100)}%`;
                requestCanvasDraw();
            };
        }
        openClipNameEditor(entry.item.clip, treeScene.projectName, treeCanvas, {
            x: camX + (entry.x + 6) * treeZoom,
            y: camY + (entry.y + TREE_POSTER_H) * treeZoom + Math.max(0, (TREE_TITLE_H * treeZoom - NAME_EDITOR_HEIGHT) / 2),
            width: (TREE_CARD_W - 12) * treeZoom,
            restoreViewport,
        });
    }

    function openClipNameEditor(clip, projectName, trigger, {
        x, y, width: preferredWidth, restoreViewport, host = canvasStage, onRename,
    }) {
        closeClipNameEditor();
        const form = document.createElement("form");
        form.className = "minimax-clip-name-editor";
        const { w: stageWidth, h: stageHeight } = trigger === treeCanvas ? getCanvasCssSize() : {
            w: host.clientWidth || 250,
            h: host.clientHeight || 250,
        };
        const width = Math.min(preferredWidth, stageWidth - 8);
        const left = Math.max(4, Math.min(x, stageWidth - width - 4));
        const top = Math.max(4, Math.min(y, stageHeight - NAME_EDITOR_HEIGHT - 4));
        if (trigger === treeCanvas && (x !== left || y !== top)) {
            // Keep the input below the poster when a card sits against the viewport edge.
            camX += left - x;
            camY += top - y;
            requestCanvasDraw();
        }
        form.style.width = `${width}px`;
        form.style.height = `${NAME_EDITOR_HEIGHT}px`;
        form.style.left = `${left}px`;
        form.style.top = `${top}px`;

        const nameInput = document.createElement("input");
        const originalName = clipName(clip);
        nameInput.type = "text";
        nameInput.maxLength = 120;
        nameInput.value = originalName;
        nameInput.placeholder = clip.shot_tag || t("shotFallback");
        nameInput.setAttribute("aria-label", t("renameClip"));
        nameInput.title = t("renameResetHint");
        const saveBtn = document.createElement("button");
        saveBtn.type = "submit";
        saveBtn.textContent = "✓";
        saveBtn.title = t("renameSave");
        saveBtn.setAttribute("aria-label", saveBtn.title);
        form.appendChild(nameInput);
        form.appendChild(saveBtn);
        const inlineError = host !== canvasStage ? document.createElement("span") : null;
        if (inlineError) {
            inlineError.className = "minimax-modal-rename-error";
            inlineError.setAttribute("role", "status");
            form.appendChild(inlineError);
        }

        function finishEditing() {
            closeClipNameEditor();
            restoreViewport?.();
        }

        form.addEventListener("pointerdown", (e) => e.stopPropagation());
        form.addEventListener("keydown", (e) => {
            if (host === canvasStage || e.key !== "Tab") e.stopPropagation();
            if (e.key === "Escape" && !saveBtn.disabled && !e.isComposing) {
                e.preventDefault();
                finishEditing();
                trigger.focus?.();
            }
        });
        form.addEventListener("focusout", (e) => {
            if (activeNameEditor === form && !saveBtn.disabled && !form.contains(e.relatedTarget)) {
                closeClipNameEditor();
            }
        });
        form.onsubmit = async (e) => {
            e.preventDefault();
            if (activeNameEditor !== form || saveBtn.disabled) return;
            const name = nameInput.value;
            if (name === originalName) {
                finishEditing();
                trigger.focus?.();
                return;
            }
            nameInput.readOnly = saveBtn.disabled = true;
            if (inlineError) inlineError.textContent = "";
            try {
                const res = await api.fetchApi("/minimax/clip_bin/rename", {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({ project: projectName, clip_id: clip.clip_id, display_name: name }),
                });
                const data = res.ok ? await res.json() : null;
                if (!data?.success) throw new Error("Rename failed");

                const restoreFocus = activeNameEditor === form;
                if (restoreFocus) finishEditing();
                onRename?.(data.display_name);
                await loadClips();
                if (restoreFocus && document.activeElement === document.body) {
                    const currentTrigger = host !== canvasStage || trigger === treeCanvas
                        ? trigger : deckCardRefs.get(clip.clip_id)?.titleButton;
                    currentTrigger?.focus?.({ preventScroll: true });
                }
            } catch (_) {
                if (activeNameEditor === form) {
                    if (inlineError) inlineError.textContent = t("renameFailed");
                    else showCanvasToast(t("renameFailed"));
                    nameInput.focus?.();
                }
            } finally {
                nameInput.readOnly = saveBtn.disabled = false;
            }
        };
        if (inlineError) nameInput.addEventListener("input", () => { inlineError.textContent = ""; });
        activeNameEditor = form;
        host.appendChild(form);
        nameInput.focus?.({ preventScroll: true });
        nameInput.select?.();
        if (trigger === treeCanvas) requestCanvasDraw();
    }

    deck.addEventListener("scroll", closeClipNameEditor);

    function switchView(mode) {
        closeClipNameEditor();
        clearHoverPreview();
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

        if (mode === "tree" && (node.size[0] < 960 || node.size[1] < 720)) {
            node.setSize([Math.max(node.size[0], 1120), Math.max(node.size[1], 860)]);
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
            const overrides = [];
            if (bridgeWidget) overrides.push([bridgeWidget, ""]);
            const projectName = projectWidget?.value || "Default_Project";
            if (exportReplacementWidget) overrides.push([exportReplacementWidget, serializeMergeChoices(projectName, activeMergeChoices)]);
            const res = await runLineageExportOnly(node, overrides, activeMergeChoices.size > 0);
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

    function syncDeckScrubPreview(clip, pt, totalBodyFrames) {
        deckCardRefs.forEach((ref, cid) => {
            const isTarget = Boolean(clip && pt && !pt.isEnd && cid === clip.clip_id);
            if (ref.card) {
                const baseCls = String(ref.card.className || "").replace(/\bis-branch-cut\b/g, "").trim();
                ref.card.className = isTarget ? `${baseCls} is-branch-cut`.trim() : baseCls;
            }
            if (!isTarget) {
                if (ref.cutOverlay) ref.cutOverlay.style.display = "none";
                if (ref.scrubVideo) {
                    try {
                        ref.scrubVideo.pause?.();
                        ref.scrubVideo.src = "";
                        ref.scrubVideo.remove?.();
                    } catch (_) {}
                    ref.scrubVideo = null;
                }
                return;
            }
            const ratioPct = Math.max(5, Math.min(95, (pt.bodyFrames / Math.max(1, totalBodyFrames)) * 100));
            const pillPct = Math.max(18, Math.min(82, ratioPct));
            if (ref.cutOverlay) {
                ref.cutOverlay.style.display = "block";
                ref.cutFill.style.width = `${ratioPct.toFixed(2)}%`;
                ref.cutTick.style.left = `${ratioPct.toFixed(2)}%`;
                ref.cutPill.style.left = `${pillPct.toFixed(2)}%`;
                ref.cutPill.innerText = `✂️ ${pt.sec.toFixed(1)}s`;
            }
            if (clip.has_video && clip.video_url) {
                if (!ref.scrubVideo) {
                    const sv = document.createElement("video");
                    sv.className = "minimax-clip-scrub-video";
                    sv.src = clip.video_url;
                    sv.muted = true;
                    sv.playsInline = true;
                    sv.preload = "auto";
                    sv.addEventListener("loadeddata", () => {
                        if (ref.pendingSeekSec != null) {
                            try {
                                const dur = Number(sv.duration);
                                const safeT = Number.isFinite(dur) && dur > 0.08
                                    ? Math.min(dur - 0.04, ref.pendingSeekSec)
                                    : ref.pendingSeekSec;
                                sv.pause?.();
                                sv.currentTime = Math.max(0, safeT);
                            } catch (_) {}
                            ref.pendingSeekSec = null;
                        }
                    });
                    ref.thumbWrap.appendChild(sv);
                    ref.scrubVideo = sv;
                }
                ref.pendingSeekSec = Math.max(0, Number(pt.sec || 0));
                try {
                    ref.scrubVideo.pause?.();
                    if ((ref.scrubVideo.readyState || 0) >= 1) {
                        const dur = Number(ref.scrubVideo.duration);
                        const safeT = Number.isFinite(dur) && dur > 0.08
                            ? Math.min(dur - 0.04, ref.pendingSeekSec)
                            : ref.pendingSeekSec;
                        ref.scrubVideo.currentTime = Math.max(0, safeT);
                        ref.pendingSeekSec = null;
                    }
                } catch (_) {}
            }
        });
    }

    let deckGhostCardEl = null;

    function readBridgeSelection() {
        try { return JSON.parse(bridgeWidget?.value || "null"); } catch { return null; }
    }

    function maskSourceClip(selection) {
        const id = String(selection || "").trim();
        if (!["latest", "auto", "", "0", "default"].includes(id.toLowerCase())) {
            return lastLoadedClips.find(c => c.clip_id === id);
        }
        // Search text is display-only. Match the backend's latest-by-rating rule.
        const min = String(ratingFilterWidget?.value || "").split("⭐").length - 1;
        return lastLoadedClips.find(c => (c.rating ?? 3) >= min) || lastLoadedClips[0];
    }

    function maskNeighbors(clip) {
        const project = projectWidget?.value || "Default_Project";
        const left = clip.link_type !== "scene_cut" && Number(clip.minimax_prefix_frames) > 0
            ? lastLoadedClips.find(c => c.clip_id === clip.parent_clip_id) : null;
        const points = computeClipCutPoints(clip);
        const cut = Number(branchCutWidget?.value || 0);
        const end = points.find(p => p.bodyFrames === cut) || points.at(-1);
        const successors = lastLoadedClips.filter(c => (c.parent_clip_id === clip.clip_id ||
            (clip.mask_original_clip_id && clip.bridge_rejoin_clip_id === c.clip_id &&
             c.merge_parent_clip_ids?.includes(clip.clip_id))) &&
            c.link_type !== "scene_cut" && (c.parent_end_steps
                ? Number(c.parent_end_steps) === end?.endSteps : end?.isEnd !== false));
        let saved;
        try { saved = JSON.parse(lockWidget?.value || "null"); } catch { /* Old workflow */ }
        const match = saved?.source === clip.clip_id && saved.project === project;
        const right = match && successors.find(c => c.clip_id === (saved.right || saved.branch));
        return {
            project, left, successors, right: right || successors[0],
            lockLeft: Boolean(left && (!match || saved.left === left.clip_id)),
            lockRight: Boolean(match && right && saved.right),
        };
    }

    function syncMaskControls(spec, host) {
        if (spec.kind !== "mask_edit") {
            locks.style.display = "none";
            return;
        }
        const { originalClip, neighbors: n } = spec;
        const tree = host === treeContainer;
        if (locks.parentNode !== host) host.appendChild(locks);
        locks.style.display = "grid";
        locks.style.width = tree ? TREE_CARD_W + "px" : "100%";
        locks.style.height = tree ? TREE_CARD_H + "px" : "100%";
        locks.style.transform = "";
        const save = (left, right) => {
            if (!lockWidget) return;
            if (selectionWidget) selectionWidget.value = originalClip.clip_id;
            const value = JSON.stringify({
                project: n.project, source: originalClip.clip_id,
                left: left ? n.left.clip_id : "", right: right || "",
                branch: right || n.right?.clip_id || "",
            });
            if (value === lockWidget.value) return;
            lockWidget.value = value;
            lockWidget.callback?.(value);
            node.setDirtyCanvas?.(true, true);
        };
        const change = (left, right) => {
            save(left, right);
            refreshGhostPreview();
        };
        const rightId = n.lockRight ? n.right.clip_id : "";
        if (lockWidget?.value || n.lockLeft) save(n.lockLeft, rightId);
        for (const { side, group, button, glyph } of lockRows) {
            const isLeft = side === "left";
            const neighbor = isLeft ? n.left : n.right;
            const active = isLeft ? n.lockLeft : n.lockRight;
            const missing = t(isLeft ? "lockMissingLeft" : "lockMissingRight");
            const label = neighbor ? clipName(neighbor) || neighbor.clip_id.slice(-8) : missing;
            const title = t(isLeft ? "lockLeft" : "lockRight");
            glyph.innerHTML = `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor"
                stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
                <rect x="4" y="10" width="16" height="11" rx="3"/>
                <path d="${active ? "M7 10V7a5 5 0 0 1 10 0v3" : "M13 10V6a4.5 4.5 0 0 1 9 0"}M12 15v2"/></svg>`;
            group.dataset.side = side;
            group.dataset.state = !neighbor ? "disabled" : active ? "locked" : "open";
            button.disabled = !neighbor || !lockWidget;
            button.setAttribute("aria-checked", String(active));
            button.setAttribute("aria-label", title + " · " + label);
            group.title = button.title = neighbor ? t(isLeft ? "lockPrevHelp" : "lockNextHelp") + " · " + label : missing;
            button.onclick = () => {
                if (button.disabled) return;
                if (isLeft) change(!active, rightId);
                else change(n.lockLeft, active ? "" : neighbor.clip_id);
            };
        }
        const multiple = n.successors.length > 1;
        neighborSelect.style.display = multiple ? "block" : "none";
        if (!tree) host.dataset.branches = multiple ? "multiple" : "single";
        neighborSelect.setAttribute("aria-label", t("lockBranch"));
        neighborSelect.title = t("lockBranch");
        neighborSelect.innerHTML = "";
        for (const clip of n.successors) {
            const option = document.createElement("option");
            option.value = clip.clip_id;
            option.textContent = "↪  " + (clipName(clip) || clip.clip_id.slice(-8));
            option.title = clipSelectionLabel(clip);
            neighborSelect.appendChild(option);
        }
        neighborSelect.value = n.right?.clip_id || "";
        neighborSelect.onchange = () => change(n.lockLeft, neighborSelect.value);
        if (tree) positionMaskControls();
    }

    function computeNextGhostSpec(allClips, currentSelection) {
        const bridge = readBridgeSelection();
        const curStage = hasTwoPass && !maskRoute ? getSamplingStage() : "two_pass";
        const stageSuffix = !hasTwoPass || maskRoute
            ? ""
            : (curStage === "pass1_only" ? t("ghostBadgePass1Suffix") : (curStage === "two_pass" ? t("ghostBadgePass2Suffix") : ""));
        if (hasTwoPass && !maskRoute && !bridge && curStage === "pass2_only") {
            const listU = allClips || [];
            const normU = String(currentSelection || "").trim().toLowerCase();
            const isInitU = String(modeWidget?.value || "").startsWith("Force Initial") || normU === "initial";
            const srcU = isInitU ? null : (listU.find(c => c.clip_id === currentSelection) || (["latest", "auto", "", "0", "default"].includes(normU) ? listU[0] : listU[0]));
            if (!srcU) {
                return {
                    kind: "blocked",
                    accent: "#ef4444",
                    bg: "rgba(42, 16, 18, 0.88)",
                    pillBg: "#7f1d1d",
                    pillText: "#fecaca",
                    icon: "⚠️",
                    badge: t("ghostBadgeUpgrade"),
                    title: t("ghostTitleUpgradeBlocked"),
                    subtitle: t("ghostSubUpgradeBlocked"),
                    hint: t("ghostHintBlocked"),
                };
            }
            const tagU = clipName(srcU) || srcU.clip_id.slice(-6);
            return {
                kind: "pass2_upgrade",
                upgradeTargetClip: srcU,
                accent: "#2dd4bf",
                badge: t("passBadgeUpgrading"),
                title: t("ghostTitleUpgrade", { tag: tagU }),
                subtitle: t("ghostSubUpgrade"),
                hint: t("ghostHintUpgrade"),
            };
        }
        if (maskRoute) {
            const originalClip = maskSourceClip(currentSelection);
            if (maskWiring === "none" || bridge || !originalClip || String(modeWidget?.value).startsWith("Force Initial")) {
                return {
                    kind: "blocked", accent: "#ef4444", bg: "rgba(42, 16, 18, 0.88)",
                    pillBg: "#7f1d1d", pillText: "#fecaca", icon: "⚠",
                    badge: t("maskEditLabel"), title: t(maskWiring === "none" ? "maskWireHint" : bridge ? "maskEditConflict" : "maskEditSelect"),
                    subtitle: "", hint: "",
                };
            }
            const neighbors = maskNeighbors(originalClip);
            const { lockLeft, lockRight } = neighbors;
            const cut = Number(branchCutWidget?.value || 0);
            return {
                kind: "mask_edit", originalClip, neighbors,
                parentClip: lockLeft ? neighbors.left : null,
                rejoinClip: lockRight ? neighbors.right : null,
                accent: "#60a5fa", bg: "rgba(18, 26, 45, 0.90)", pillBg: "#1d4ed8", pillText: "#dbeafe",
                icon: "⟳", badge: t("maskEditLabel"),
                title: t(maskOriginals.has(originalClip.clip_id) ? "repaintAgain" : "maskEditTitle",
                    { clip: clipName(originalClip) || originalClip.clip_id.slice(-8) }),
                subtitle: (cut > 0 ? (cut / (originalClip.fps || 24)).toFixed(1) + "s · " : "") +
                    t(lockLeft ? (lockRight ? "lockBoth" : "lockPrev") : (lockRight ? "lockNext" : "lockNone")) +
                    " · " + t(lockRight ? "lockRejoin" : "maskEditSub"),
                hint: t("maskEditHint"),
            };
        }
        if (bridge?.project === (projectWidget?.value || "Default_Project") && bridge.left_clip_id === currentSelection) {
            if (bridge.mode === "tail_connect") {
                const parentClip = lastLoadedClips.find(c => c.clip_id === bridge.left_clip_id);
                const rejoinClip = lastLoadedClips.find(c => c.clip_id === bridge.rejoin_clip_id);
                if (parentClip && rejoinClip) {
                    const isLoop = parentClip.clip_id === rejoinClip.clip_id;
                    const rawCut = Number(branchCutWidget?.value || 0);
                    const fps = Number(parentClip.fps) > 0 ? Number(parentClip.fps) : 24;
                    const cutSec = rawCut > 0 ? rawCut / fps : null;
                    const pTag = clipName(parentClip) || parentClip.clip_id.slice(-8);
                    const rTag = clipName(rejoinClip) || rejoinClip.clip_id.slice(-8);
                    return {
                        kind: "tail_connect",
                        parentClip,
                        rejoinClip,
                        cutSec,
                        accent: "#2dd4bf",
                        bg: "rgba(11, 34, 42, 0.92)",
                        pillBg: "#0f766e",
                        pillText: "#ccfbf1",
                        icon: isLoop ? "🔁" : "🔗",
                        badge: t(isLoop ? "tailConnectLoopBadge" : "tailConnectBadge"),
                        title: t(isLoop ? "tailConnectLoopTitle" : "tailConnectTitle"),
                        subtitle: cutSec != null
                            ? t("tailConnectLeftCut", { tag: pTag, sec: cutSec.toFixed(1) })
                            : t("tailConnectLeft", { tag: pTag }),
                        rejoinSubtitle: t("tailConnectRight", { tag: rTag }),
                        hint: t("tailConnectHint"),
                    };
                }
            } else {
                const parentClip = lastLoadedClips.find(c => c.clip_id === bridge.left_clip_id);
                const originalClip = lastLoadedClips.find(c => c.clip_id === bridge.original_clip_id);
                const rejoinClip = lastLoadedClips.find(c => c.clip_id === bridge.rejoin_clip_id);
                if (parentClip && originalClip && rejoinClip) {
                    return {
                        kind: "bridge",
                        parentClip,
                        originalClip,
                        rejoinClip,
                        accent: "#60a5fa",
                        bg: "rgba(18, 26, 45, 0.90)",
                        pillBg: "#1d4ed8",
                        pillText: "#dbeafe",
                        icon: "⟳",
                        badge: t("bridgeLabel"),
                        title: t("bridgeTitle", { clip: clipName(originalClip) || originalClip.clip_id.slice(-8) }),
                        subtitle: t("bridgeLeft", { tag: clipName(parentClip) || parentClip.clip_id.slice(-8) }),
                        rejoinSubtitle: t("bridgeRight", { tag: clipName(rejoinClip) || rejoinClip.clip_id.slice(-8) }),
                        hint: t("bridgeHint"),
                    };
                }
            }
        }
        const list = allClips || [];
        const byId = new Map();
        list.forEach(c => {
            if (c && c.clip_id) byId.set(c.clip_id, c);
        });
        const mVal = String(modeWidget?.value || "Auto");
        const normSel = String(currentSelection || "").trim().toLowerCase();
        const isStrict = mVal.startsWith("Strict");
        const isForceInit = mVal.startsWith("Force Initial");
        const isInitialSel = isForceInit || normSel === "initial";
        const cutAfterId = String(sceneCutAfterWidget?.value || "").trim();
        const cutParent = cutAfterId ? byId.get(cutAfterId) : null;

        if (isInitialSel && cutParent) {
            const pTag = clipName(cutParent) || cutParent.clip_id.slice(-6);
            if (bridge?.project === (projectWidget?.value || "Default_Project") && bridge.mode === "tail_connect" && !bridge.left_clip_id) {
                const rejoinClip = lastLoadedClips.find(c => c.clip_id === bridge.rejoin_clip_id);
                if (rejoinClip) {
                    const rTag = clipName(rejoinClip) || rejoinClip.clip_id.slice(-8);
                    return {
                        kind: "tail_connect",
                        parentClip: cutParent,
                        rejoinClip,
                        isSceneCut: true,
                        cutSec: null,
                        accent: "#2dd4bf",
                        bg: "rgba(11, 34, 42, 0.92)",
                        pillBg: "#0f766e",
                        pillText: "#ccfbf1",
                        icon: "🔗",
                        badge: t("tailConnectCutBadge"),
                        title: t("tailConnectCutTitle"),
                        subtitle: t("ghostSubCut", { tag: pTag }),
                        rejoinSubtitle: t("tailConnectRight", { tag: rTag }),
                        hint: t("tailConnectHint"),
                    };
                }
            }
            return {
                kind: "scene_cut",
                parentClip: cutParent,
                isSceneCut: true,
                cutSec: null,
                accent: "#f59e0b",
                bg: "rgba(38, 27, 11, 0.88)",
                pillBg: "#78350f",
                pillText: "#fde68a",
                icon: "✂️",
                badge: t("ghostBadgeCut") + stageSuffix,
                title: t("ghostTitleCut"),
                subtitle: t("ghostSubCut", { tag: pTag }),
                hint: t("ghostHintCut"),
            };
        }
        if (isInitialSel || (list.length === 0 && !isStrict)) {
            if (bridge?.project === (projectWidget?.value || "Default_Project") && bridge.mode === "tail_connect" && !bridge.left_clip_id) {
                const rejoinClip = lastLoadedClips.find(c => c.clip_id === bridge.rejoin_clip_id);
                if (rejoinClip) {
                    const rTag = clipName(rejoinClip) || rejoinClip.clip_id.slice(-8);
                    return {
                        kind: "tail_connect",
                        parentClip: null,
                        rejoinClip,
                        isSceneCut: false,
                        cutSec: null,
                        accent: "#2dd4bf",
                        bg: "rgba(11, 34, 42, 0.92)",
                        pillBg: "#0f766e",
                        pillText: "#ccfbf1",
                        icon: "✨",
                        badge: t("tailConnectInitBadge"),
                        title: t("tailConnectInitTitle"),
                        subtitle: t("tailConnectInitSub"),
                        rejoinSubtitle: t("tailConnectRight", { tag: rTag }),
                        hint: t("tailConnectHint"),
                    };
                }
            }
            return {
                kind: "initial",
                parentClip: null,
                isSceneCut: false,
                cutSec: null,
                accent: "#10b981",
                bg: "rgba(12, 34, 27, 0.88)",
                pillBg: "#065f46",
                pillText: "#a7f3d0",
                icon: "✨",
                badge: t("ghostBadgeInitial") + stageSuffix,
                title: t("ghostTitleInitial"),
                subtitle: t("ghostSubInitial"),
                hint: t("ghostHintInitial"),
            };
        }
        if (list.length === 0 && isStrict) {
            return {
                kind: "blocked",
                parentClip: null,
                isSceneCut: false,
                cutSec: null,
                accent: "#ef4444",
                bg: "rgba(42, 16, 18, 0.88)",
                pillBg: "#7f1d1d",
                pillText: "#fecaca",
                icon: "⚠️",
                badge: t("ghostBadgeBlocked"),
                title: t("ghostTitleBlocked"),
                subtitle: t("ghostSubBlocked"),
                hint: t("ghostHintBlocked"),
            };
        }
        const isLatestSel = ["latest", "auto", "", "0", "default"].includes(normSel);
        const srcClip = byId.get(currentSelection) || (isLatestSel ? list[0] : list[0]);
        const srcTag = clipName(srcClip) || srcClip.clip_id.slice(-6);
        const rawCut = Number(branchCutWidget?.value || 0);
        const fps = Number(srcClip.fps) > 0 ? Number(srcClip.fps) : 24;
        if (rawCut > 0) {
            const cutSec = rawCut / fps;
            const secStr = cutSec.toFixed(1);
            return {
                kind: "branch",
                parentClip: srcClip,
                isSceneCut: false,
                cutSec,
                accent: "#38bdf8",
                bg: "rgba(14, 31, 51, 0.90)",
                pillBg: "#0369a1",
                pillText: "#e0f2fe",
                icon: "🌿",
                badge: t("ghostBadgeBranch", { sec: secStr }) + stageSuffix,
                title: t("ghostTitleBranch"),
                subtitle: t("ghostSubBranch", { tag: srcTag, sec: secStr }),
                hint: t("ghostHintContinue"),
            };
        }
        return {
            kind: "continue",
            parentClip: srcClip,
            isSceneCut: false,
            cutSec: null,
            accent: "#60a5fa",
            bg: "rgba(18, 26, 45, 0.90)",
            pillBg: "#1d4ed8",
            pillText: "#dbeafe",
            icon: "⚡",
            badge: t("ghostBadgeContinue") + stageSuffix,
            title: t("ghostTitleContinue"),
            subtitle: t("ghostSubContinue", { tag: srcTag }),
            hint: t("ghostHintContinue"),
        };
    }

    function buildGhostCanvasState(basePlaced, baseEdges, totalRows, allClips, currentSelection) {
        const spec = computeNextGhostSpec(allClips, currentSelection);
        let placed = basePlaced || [];
        let edges = baseEdges || [];
        if (spec?.kind === "pass2_upgrade") {
            return { placed, edges, ghostSpec: spec, ghostNode: null, ghostEdge: null, ghostRejoinEdge: null, repaintMarkers: [] };
        }
        let col = 0;
        let row = Math.max(0, totalRows);
        let parentEntry = null;
        if (spec.parentClip && placed.length > 0) {
            parentEntry = placed.find(p => p.item.id === spec.parentClip.clip_id) || null;
        }
        const originalEntry = spec.originalClip && placed.find(p => p.item.id === spec.originalClip.clip_id);
        if (originalEntry || parentEntry) {
            col = originalEntry?.col ?? parentEntry.col + 1;
            const occupiedRows = new Set(placed.filter(p => p.col === col).map(p => p.row));
            row = originalEntry ? originalEntry.row + 1 : parentEntry.row;
            if (spec.kind === "mask_edit" && originalEntry) {
                for (const take of placed) {
                    if (take.col === col && take.item.clip.mask_original_clip_id === originalEntry.item.id) {
                        row = Math.max(row, take.row + 1);
                    }
                }
            }
            while (occupiedRows.has(row)) {
                row += 1;
            }
        } else if (rootSortDesc && placed.length > 0) {
            // When newest roots are placed on top, a standalone root ghost belongs at row 0 above existing trees.
            const dy = TREE_CARD_H + TREE_ROW_GAP;
            const shiftedMap = new Map();
            placed = placed.map(entry => {
                const shifted = { ...entry, row: entry.row + 1, y: entry.y + dy };
                shiftedMap.set(entry, shifted);
                return shifted;
            });
            edges = edges.map(edge => ({
                ...edge,
                from: shiftedMap.get(edge.from) || edge.from,
                toY: edge.toY + dy,
            }));
            row = 0;
        }
        const rejoinEntry = spec.rejoinClip && placed.find(p => p.item.id === spec.rejoinClip.clip_id);
        const gx = TREE_PAD_X + col * (TREE_CARD_W + TREE_COL_GAP);
        const gy = TREE_PAD_Y + row * (TREE_CARD_H + TREE_ROW_GAP);
        const ghostNode = { x: gx, y: gy, col, row, spec };
        const repaintMarkers = [];
        const positions = new Map(placed.map(p => [p.item.id, p]));
        function markRepaint(source, take, pending) {
            if (!source || source.col !== take.col || source.row >= take.row) return;
            repaintMarkers.push({
                sourceId: source.item.id, takeId: take.item?.id, pending,
                x: take.x + TREE_CARD_W / 2, top: source.y + TREE_CARD_H, bottom: take.y,
                routed: take.row !== source.row + 1,
            });
        }
        for (const take of placed) {
            const sourceId = take.item.clip.mask_original_clip_id;
            if (sourceId) markRepaint(positions.get(sourceId), take, false);
        }
        if (spec.kind === "mask_edit") {
            markRepaint(originalEntry, ghostNode, true);
        }
        const ghostEdge = parentEntry ? {
            from: parentEntry,
            toX: gx,
            toY: gy,
            kind: spec.kind,
            accent: spec.accent,
            isSceneCut: spec.isSceneCut,
            cutSec: spec.cutSec,
        } : null;
        const ghostRejoinEdge = rejoinEntry ? {
            from: ghostNode,
            toX: rejoinEntry.x,
            toY: rejoinEntry.y,
            toId: rejoinEntry.item.id,
            kind: spec.kind,
            accent: spec.accent,
        } : null;
        return { placed, edges, ghostSpec: spec, ghostNode, ghostEdge, ghostRejoinEdge, repaintMarkers };
    }

    function applyDeckGhostContent(cardEl, spec) {
        if (!cardEl || !spec) return;
        if (spec.kind === "pass2_upgrade") {
            cardEl.style.display = "none";
            cardEl.className = "minimax-clip-card ghost-next-card kind-pass2_upgrade";
            return;
        }
        cardEl.style.display = "";
        cardEl.className = `minimax-clip-card ghost-next-card kind-${spec.kind}`;
        if (spec.kind === "mask_edit") {
            cardEl.innerHTML = `
                <div class="minimax-mask-head"><b>${escapeHTML(spec.badge)}</b></div>
                <strong>${escapeHTML(spec.title)}</strong>
                <small>${escapeHTML(spec.subtitle)}</small>`;
            const url = spec.originalClip.tail_frame_url || spec.originalClip.thumbnail_url;
            if (url) {
                const poster = document.createElement("img");
                poster.src = url;
                poster.alt = "";
                cardEl.querySelector(".minimax-mask-head").appendChild(poster);
            }
            syncMaskControls(spec, cardEl);
            return;
        }
        cardEl.innerHTML = `
            <div class="minimax-ghost-thumb">
                <div class="minimax-ghost-pill">${escapeHTML(spec.badge)}</div>
                <div class="minimax-ghost-icon">${escapeHTML(spec.icon)}</div>
                <div class="minimax-ghost-hint">${escapeHTML(spec.hint)}</div>
            </div>
            <div class="minimax-clip-body">
                <div class="minimax-clip-shot-name">${escapeHTML(spec.title)}</div>
                <div class="minimax-clip-lineage">${escapeHTML(spec.subtitle)}</div>
                ${spec.rejoinSubtitle ? `<div class="minimax-clip-lineage">${escapeHTML(spec.rejoinSubtitle)}</div>` : ""}
            </div>
        `;
    }

    function syncTailConnectCard(clips, currentSelection, activeBridge) {
        if (!tailConnectCard) return;
        const isRetake = Boolean(activeBridge && activeBridge.mode !== "tail_connect");
        const spec = computeNextGhostSpec(clips, currentSelection);
        const canTailConnect = !isRetake && ["continue", "branch", "initial", "scene_cut", "tail_connect"].includes(spec?.kind);
        if (!canTailConnect || !clips?.length) {
            tailConnectCard.style.display = "none";
            if (isPickingTailTarget) setTailPickMode(false);
            return;
        }
        tailConnectCard.style.display = "flex";
        tailConnectPickBtn.style.display = currentView === "tree" ? "" : "none";
        const armedRejoinId = activeBridge?.mode === "tail_connect" ? activeBridge.rejoin_clip_id : "";
        tailConnectClearBtn.style.display = armedRejoinId ? "" : "none";
        tailConnectSelect.innerHTML = "";
        const noneOpt = document.createElement("option");
        noneOpt.value = "";
        noneOpt.textContent = t("tailConnectSidebarNone");
        tailConnectSelect.appendChild(noneOpt);
        const loopSourceId = (spec?.parentClip && !spec?.isSceneCut) ? spec.parentClip.clip_id : "";
        for (const c of clips) {
            const opt = document.createElement("option");
            opt.value = c.clip_id;
            const isLoop = Boolean(loopSourceId) && c.clip_id === loopSourceId;
            const suffix = isLoop ? ` (${t("tailConnectLoopTag")})` : "";
            opt.textContent = `${clipName(c) || t("shotFallback")}${suffix} · ${c.clip_id.slice(-6)}`;
            tailConnectSelect.appendChild(opt);
        }
        tailConnectSelect.value = armedRejoinId || "";
    }

    function refreshGhostPreview() {
        const meta = treeScene?._ghostLayoutMeta;
        const liveSel = (selectionWidget?.value || "latest").trim();
        if (meta && currentView === "tree") {
            const gState = buildGhostCanvasState(meta.placed, meta.edges, meta.totalRows, meta.clips, liveSel);
            treeScene.currentSelection = liveSel;
            treeScene.placed = gState.placed;
            treeScene.edges = gState.edges;
            treeScene.ghostSpec = gState.ghostSpec;
            treeScene.ghostNode = gState.ghostNode;
            treeScene.ghostEdge = gState.ghostEdge;
            treeScene.ghostRejoinEdge = gState.ghostRejoinEdge;
            treeScene.repaintMarkers = gState.repaintMarkers;
            syncMaskControls(gState.ghostSpec, treeContainer);
            requestCanvasDraw();
        }
        if (deckGhostCardEl && currentView === "deck") {
            const clips = lastLoadedClips || [];
            applyDeckGhostContent(deckGhostCardEl, computeNextGhostSpec(clips, liveSel));
        }
    }

    function renderBranchCutCard(activeClip) {
        if (hasTwoPass && !maskRoute && getSamplingStage() === "pass2_only") {
            activeScrubClip = null;
            activeCutPoints = [];
            branchCutCard.style.display = "none";
            clearCanvasScrubFrame();
            syncDeckScrubPreview(null, null, 0);
            return;
        }
        activeScrubClip = activeClip || null;
        activeCutPoints = activeClip ? computeClipCutPoints(activeClip) : [];
        if (!activeClip || activeCutPoints.length < 2) {
            branchCutCard.style.display = "none";
            clearCanvasScrubFrame();
            syncDeckScrubPreview(null, null, 0);
            return;
        }
        branchCutCard.style.display = "flex";
        const maxIdx = activeCutPoints.length - 1;
        branchCutSlider.min = "0";
        branchCutSlider.max = String(maxIdx);

        const rawCut = Number(branchCutWidget?.value || 0);
        let chosenIdx = maxIdx;
        if (rawCut > 0 && rawCut < activeCutPoints[maxIdx].bodyFrames) {
            let bestDiff = Infinity;
            for (let i = 0; i < maxIdx; i++) {
                const diff = Math.abs(activeCutPoints[i].bodyFrames - rawCut);
                if (diff < bestDiff) {
                    bestDiff = diff;
                    chosenIdx = i;
                }
            }
        } else if (rawCut !== 0) {
            setBranchCutFrames(0);
        }

        branchCutSlider.value = String(chosenIdx);
        const pt = activeCutPoints[chosenIdx];
        const totalBody = activeCutPoints[maxIdx].bodyFrames;
        const totalSec = activeCutPoints[maxIdx].sec;
        if (pt.isEnd) {
            branchCutCard.className = "minimax-branch-cut-card";
            branchCutResetBtn.style.display = "none";
            branchCutStatus.textContent = t("branchCutAtEnd", { sec: totalSec.toFixed(1) });
            clearCanvasScrubFrame();
            syncDeckScrubPreview(null, null, totalBody);
        } else {
            const dropSec = Math.max(0.1, totalSec - pt.sec);
            branchCutCard.className = "minimax-branch-cut-card is-cut";
            branchCutResetBtn.style.display = "inline-flex";
            branchCutStatus.textContent = t(maskRoute ? "maskEditCut" : "branchCutAtMid", {
                sec: pt.sec.toFixed(1),
                drop: dropSec.toFixed(1),
            });
            if (currentView === "tree" && hoveredCardId == null) {
                seekCanvasScrubFrame(activeClip, pt.sec);
            }
            if (currentView === "deck") {
                syncDeckScrubPreview(activeClip, pt, totalBody);
            }
        }
    }

    branchCutSlider.oninput = (e) => {
        e?.stopPropagation?.();
        if (!activeScrubClip || activeCutPoints.length < 2) return;
        const maxIdx = activeCutPoints.length - 1;
        const idx = Math.max(0, Math.min(maxIdx, Math.round(Number(branchCutSlider.value || 0))));
        const pt = activeCutPoints[idx];
        const totalBody = activeCutPoints[maxIdx].bodyFrames;
        const totalSec = activeCutPoints[maxIdx].sec;
        if (pt.isEnd) {
            setBranchCutFrames(0);
            branchCutCard.className = "minimax-branch-cut-card";
            branchCutResetBtn.style.display = "none";
            branchCutStatus.textContent = t("branchCutAtEnd", { sec: totalSec.toFixed(1) });
            clearCanvasScrubFrame();
            syncDeckScrubPreview(null, null, totalBody);
        } else {
            setBranchCutFrames(pt.bodyFrames);
            const dropSec = Math.max(0.1, totalSec - pt.sec);
            branchCutCard.className = "minimax-branch-cut-card is-cut";
            branchCutResetBtn.style.display = "inline-flex";
            branchCutStatus.textContent = t(maskRoute ? "maskEditCut" : "branchCutAtMid", {
                sec: pt.sec.toFixed(1),
                drop: dropSec.toFixed(1),
            });
            if (currentView === "tree") {
                seekCanvasScrubFrame(activeScrubClip, pt.sec);
            } else {
                syncDeckScrubPreview(activeScrubClip, pt, totalBody);
            }
        }
        refreshGhostPreview();
    };

    branchCutResetBtn.onclick = (e) => {
        e?.stopPropagation?.();
        setBranchCutFrames(0);
        clearCanvasScrubFrame();
        syncDeckScrubPreview(null, null, 0);
        if (activeScrubClip) renderBranchCutCard(activeScrubClip);
        refreshGhostPreview();
        showCanvasToast(t(maskRoute ? "maskEditReset" : "toastBranchReset"));
        requestCanvasDraw();
    };

    function traceClipPath(byId, endClipId, choices = null) {
        const path = [];
        const seen = new Set();
        let cur = byId.get(endClipId);
        while (cur && !seen.has(cur.clip_id)) {
            seen.add(cur.clip_id);
            path.push(cur);
            const parentId = choices?.get(cur.clip_id) || cur.parent_clip_id;
            cur = byId.get(parentId);
        }
        return path.reverse();
    }

    function selectVersionRoute(clip, projectName) {
        if (maskRoute) return false; // Edit the clicked take, not its export endpoint.
        const rejoins = versionRejoins.get(clip.clip_id);
        if (!rejoins?.length) return false;

        const byId = new Map(lastLoadedClips.map(c => [c.clip_id, c]));
        const choices = readMergeChoices(byId, projectName);
        const currentPath = traceClipPath(byId, selectionWidget.value, choices);
        const originalPath = traceClipPath(byId, selectionWidget.value);
        const rejoin = currentPath.find(c => rejoins.includes(c)) || originalPath.find(c => rejoins.includes(c)) || rejoins[0];
        const endId = findRejoinEndpoint(byId, rejoin.clip_id, selectionWidget.value);

        if (rejoin.parent_clip_id === clip.clip_id) choices.delete(rejoin.clip_id);
        else choices.set(rejoin.clip_id, clip.clip_id);
        exportReplacementWidget.value = serializeMergeChoices(projectName, choices);
        selectSourceClip(endId);
        for (const step of [...traceClipPath(byId, endId), ...traceClipPath(byId, endId, choices)]) {
            collapsedNodes.delete(step.clip_id);
        }
        keepRouteInView = currentView === "tree";
        triggerSelectionPulse(clip.clip_id);
        loadClips();
        return true;
    }

    function findRejoinEndpoint(byId, rejoinId, preferredId) {
        if (traceClipPath(byId, preferredId).some(c => c.clip_id === rejoinId)) return preferredId;
        const parentIds = new Set(lastLoadedClips.map(c => c.parent_clip_id));
        // The media bin lists newest clips first, so the first matching leaf is the newest continuation.
        const leaf = lastLoadedClips.find(c => !parentIds.has(c.clip_id) &&
            traceClipPath(byId, c.clip_id).some(step => step.clip_id === rejoinId));
        return leaf?.clip_id || rejoinId;
    }

    function readMergeChoices(byId, projectName) {
        const choices = new Map();
        let route;
        try { route = JSON.parse(exportReplacementWidget?.value || "null"); } catch { return choices; }
        if (route?.project !== projectName) return choices;
        const pairs = route.replacements ? Object.entries(route.replacements) : [[route.merge_clip_id, route.replacement_clip_id]];
        for (const [sharedId, takeId] of pairs) {
            if (byId.get(sharedId)?.merge_parent_clip_ids?.includes(takeId) && byId.has(takeId)) {
                choices.set(sharedId, takeId);
            }
        }
        return choices;
    }

    function serializeMergeChoices(projectName, choices) {
        return choices.size ? JSON.stringify({ project: projectName, replacements: Object.fromEntries(choices) }) : "";
    }

    function syncFooterAndExportState(allClips, currentSelection, currentProject) {
        const normalizedSel = String(currentSelection || "").trim().toLowerCase();
        const isForceInit = String(modeWidget?.value || "").startsWith("Force Initial");
        const isInitialSel = isForceInit || normalizedSel === "initial";

        const byId = new Map(lastLoadedClips.map(c => [c.clip_id, c]));
        const isLatestSel = ["latest", "auto", "", "0", "default"].includes(normalizedSel);
        const activeLeafClip = isInitialSel ? null : (byId.get(currentSelection) || (isLatestSel ? allClips[0] : null));
        const choices = readMergeChoices(byId, currentProject);
        const pathClips = traceClipPath(byId, activeLeafClip?.clip_id, choices);
        activeMergeChoices = new Map(pathClips.filter(c => choices.has(c.clip_id)).map(c => [c.clip_id, choices.get(c.clip_id)]));
        renderBranchCutCard(activeLeafClip);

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
            const tags = rangeClips.map(c => escapeHTML(clipName(c) || c.clip_id.slice(-6)));
            const chainLabel = tags.length <= 5 ? tags.join(" → ") : `${tags[0]} → … → ${tags[tags.length - 1]}`;
            const approxFrames = rangeClips.reduce((acc, c, i) => {
                let f = Number(c.frames || 124);
                const lf = c.latent_frames != null ? Number(c.latent_frames) : null;
                const alreadyCropped = lf != null && f < lf;
                const overlap = (i > 0 && c.link_type !== "scene_cut" && !alreadyCropped) ? Number(c.minimax_prefix_frames || 22) : 0;
                const nextClip = i + 1 < rangeClips.length ? rangeClips[i + 1] : null;
                if (nextClip && nextClip.parent_end_frames != null) {
                    const pEnd = Number(nextClip.parent_end_frames);
                    if (pEnd > 0) {
                        f = alreadyCropped ? Math.max(1, pEnd - Number(c.minimax_prefix_frames || 22)) : pEnd;
                    }
                }
                return acc + Math.max(1, f - overlap);
            }, 0);
            const approxSec = (approxFrames / 24.0).toFixed(1);
            const modeTag = rangeClips.length === 1
                ? t("lineageModeSingle")
                : (hasValidCustomStart ? t("lineageModeRange") : t("lineageModeFull"));
            const statsLabel = t("lineageStats", { count: rangeClips.length, sec: approxSec });
            const p1OnlyCount = rangeClips.filter(c => !c.has_pass2).length;
            const hasMixedPass = p1OnlyCount > 0 && p1OnlyCount < rangeClips.length;
            const mixedWarnHtml = hasMixedPass
                ? ` <span class="minimax-lineage-pass-warn">${escapeHTML(t("passMixedWarn", { count: p1OnlyCount }))}</span>`
                : "";
            selectionInfo.innerHTML = `<span class="minimax-lineage-badge">${escapeHTML(modeTag)}</span> <span class="minimax-clip-bin-selected-target">${chainLabel}</span> <span class="minimax-lineage-stats">${escapeHTML(statsLabel)}</span>${mixedWarnHtml}`;

            lastExportEnabled = true;
            lastExportLabel = rangeClips.length === 1
                ? t("exportOnlySingle")
                : t("exportOnlyMulti", { count: rangeClips.length });
            lastExportTitle = t("exportOnlyTitleActive", { mode: modeTag, count: rangeClips.length, sec: approxSec });
        } else {
            const cutAfterId = String(sceneCutAfterWidget?.value || "").trim();
            const cutParentClip = cutAfterId ? byId.get(cutAfterId) : null;
            if (isInitialSel && cutParentClip) {
                const parentTag = clipName(cutParentClip) || cutAfterId.slice(-6);
                selectionInfo.innerHTML = `<span class="minimax-lineage-badge scene-cut">${escapeHTML(t("sceneCutSelectionBadge"))}</span> <span class="minimax-clip-bin-selected-target">${escapeHTML(t("sceneCutSelectionLabel", { tag: parentTag }))}</span>`;
                lastExportEnabled = true;
                lastExportLabel = t("exportOnlyBtn");
                lastExportTitle = t("exportOnlyTitleDefault");
            } else {
                updateSelectionDisplay(isInitialSel ? t("initialSelectionLabel") : currentSelection);
                lastExportEnabled = false;
                lastExportLabel = t("exportOnlyBtn");
                lastExportTitle = isInitialSel
                    ? t("exportOnlyTitleInitial")
                    : t("exportOnlyTitleEmpty");
            }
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
        if (node.size[0] < 960 || node.size[1] < 720) {
            node.setSize?.([Math.max(node.size[0], 1120), Math.max(node.size[1], 860)]);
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
    function openBridgeShortcut(clip, projectName) {
        const successors = bridgeSuccessors.get(clip.clip_id);
        if (!successors?.length) return;

        const byId = new Map(lastLoadedClips.map(c => [c.clip_id, c]));
        const endpoint = String(selectionWidget?.value || "");
        const armed = readBridgeSelection();
        const activeId = armed?.project === projectName && armed.left_clip_id === endpoint
            ? armed.export_end_clip_id
            : byId.has(endpoint) ? endpoint : lastLoadedClips[0]?.clip_id;
        const activePath = traceClipPath(byId, activeId, readMergeChoices(byId, projectName));
        const defaultNext = successors.find(c => activePath.some(p => p.clip_id === c.clip_id));

        function arm(next) {
            if (modeWidget && String(modeWidget.value).startsWith("Force Initial")) {
                modeWidget.value = MODE_OPTIONS[0].value;
                modeWidget.callback?.(modeWidget.value);
            }
            if (customPathWidget) customPathWidget.value = "";
            advInput.value = "";
            selectSourceClip(clip.parent_clip_id);
            bridgeWidget.value = JSON.stringify({
                project: projectName,
                left_clip_id: clip.parent_clip_id,
                original_clip_id: clip.clip_id,
                rejoin_clip_id: next.clip_id,
                export_end_clip_id: findRejoinEndpoint(byId, next.clip_id, activeId),
            });
            pendingFocusGhost = true;
            loadClips();
        }

        if (successors.length === 1) {
            arm(successors[0]);
            return;
        }
        bridgeChoice.innerHTML = "";
        const empty = document.createElement("option");
        empty.value = "";
        empty.textContent = t("bridgeChoose");
        bridgeChoice.appendChild(empty);
        for (const next of successors) {
            const option = document.createElement("option");
            option.value = next.clip_id;
            option.textContent = (clipName(next) || t("shotFallback")) + " · " + next.clip_id.slice(-8);
            bridgeChoice.appendChild(option);
        }
        bridgeChoice.value = defaultNext?.clip_id || "";
        bridgePrepare.disabled = !bridgeChoice.value;
        bridgePrepare.onclick = () => {
            const next = successors.find(c => c.clip_id === bridgeChoice.value);
            if (next) arm(next);
        };
        bridgeStatus.textContent = t("bridgeTitle", { clip: clipName(clip) || clip.clip_id.slice(-8) });
        bridgeChoice.style.display = "";
        bridgePrepare.style.display = "";
        bridgeCard.style.display = "";
        bridgeChoice.focus?.();
    }

    function openVideoModal(clip, projectName, opts = {}) {
        closeClipNameEditor();
        stopCanvasHoverVideo();
        hoveredCardId = null;
        hoveredAction = null;
        deckCardRefs.get(clip.clip_id)?.stopHoverPreview?.();
        const existing = document.getElementById("minimax-video-modal-overlay");
        if (existing) {
            existing.closePreview?.();
            existing.remove();
        }

        const overlay = document.createElement("div");
        overlay.id = "minimax-video-modal-overlay";
        overlay.className = "minimax-video-modal-overlay";

        const returnFocus = document.activeElement;
        const hasPreview = Boolean(clip.video_url || clip.thumbnail_url);
        const modal = document.createElement("div");
        modal.className = `minimax-video-modal${hasPreview ? "" : " no-preview"}`;
        modal.tabIndex = -1;
        modal.setAttribute("role", "dialog");
        modal.setAttribute("aria-modal", "true");
        modal.setAttribute("aria-labelledby", "minimax-modal-shot-title");

        const mHeader = document.createElement("div");
        mHeader.className = "minimax-modal-header";
        const renameBtn = document.createElement("button");
        renameBtn.type = "button";
        renameBtn.className = "minimax-modal-title";
        const title = document.createElement("span");
        title.id = "minimax-modal-shot-title";
        title.className = "minimax-modal-shot-title";
        const pencil = document.createElement("span");
        pencil.textContent = "✎";
        pencil.setAttribute("aria-hidden", "true");
        renameBtn.appendChild(title);
        renameBtn.appendChild(pencil);
        function updateTitle() {
            title.textContent = clipName(clip) || t("shotFallback");
            renameBtn.title = `${title.textContent}\n${t("renameClip")}`;
            renameBtn.setAttribute("aria-label", `${t("renameClip")} · ${title.textContent}`);
        }
        updateTitle();
        mHeader.appendChild(renameBtn);

        const closeBtn = document.createElement("button");
        closeBtn.type = "button";
        closeBtn.className = "minimax-modal-close-btn";
        closeBtn.textContent = "✕";
        closeBtn.title = t("modalCloseTitle");
        closeBtn.setAttribute("aria-label", closeBtn.title);
        closeBtn.onclick = closeModal;
        mHeader.appendChild(closeBtn);

        // Modal Body
        const mBody = document.createElement("div");
        mBody.className = "minimax-modal-body";

        const videoWrap = document.createElement("div");
        videoWrap.className = "minimax-modal-video-wrap";

        const stage = document.createElement("div");
        stage.className = "minimax-modal-stage";
        const compareBar = document.createElement("div");
        compareBar.className = "minimax-modal-compare-bar";
        const tabGroup = document.createElement("div");
        tabGroup.className = "minimax-compare-tabs";
        const scalePill = document.createElement("span");
        scalePill.className = "minimax-compare-scale-pill";

        const compareViewport = document.createElement("div");
        compareViewport.className = "minimax-modal-compare-stage is-pass2";
        compareViewport.style?.setProperty?.("--wipe-pct", "50%");

        const video = document.createElement("video");
        let p1Video = null;
        let wipeDivider = null;
        let wipeHandle = null;
        let cornerP1 = null;
        let cornerP2 = null;
        let compareControls = null;
        let p1EmptyState = null;
        let p1DecodeBtn = null;
        let p1DecodeStatus = null;
        const reqCmp = opts?.initialCompareMode;
        let compareMode = (clip.has_pass2 && clip.video_url && ["pass2", "pass1", "wipe", "side"].includes(reqCmp))
            ? reqCmp
            : "pass2";
        let wipePct = 50;
        let isDraggingWipe = false;
        let isZoom2x = false;
        const p1DecodeKey = `${projectName}::${clip.clip_id}`;
        let isDecodingP1 = inFlightPass1DecodeKeys.has(p1DecodeKey);
        let lastP1DecodeClickAt = 0;
        let syncRAF = null;
        let modalClosed = false;
        const tabButtons = {};
        let renderPassCard = () => {};

        const syncP1DecodeLoadingUI = () => {
            const busy = isDecodingP1 && !clip.pass1_video_url;
            if (p1DecodeBtn) {
                p1DecodeBtn.disabled = busy;
                p1DecodeBtn.className = "minimax-p1-decode-btn" + (busy ? " is-loading" : "");
                p1DecodeBtn.setAttribute?.("aria-busy", busy ? "true" : "false");
                p1DecodeBtn.textContent = busy ? t("p1Decoding") : t("p1DecodeBtn");
            }
            if (p1EmptyState) {
                p1EmptyState.className = "minimax-p1-empty-state" + (busy ? " is-loading" : "");
            }
            renderPassCard();
        };

        const p1ResStr = () => formatRes(clip.pass1_resolution || clip.resolution) || "—";
        const p2ResStr = () => formatRes(clip.pass2_resolution || clip.resolution) || "—";
        const updateScalePill = () => {
            if (clip.has_pass2) {
                const sc = computeScaleLabel(clip);
                const p1t = formatRes(clip.pass1_resolution || clip.resolution);
                const p2t = formatRes(clip.pass2_resolution);
                scalePill.textContent = (p1t && p2t) ? `${p1t} → ${p2t}${sc ? ` · ${sc}` : ""}` : (sc || t("passBadge2"));
            } else {
                const p1t = formatRes(clip.pass1_resolution || clip.resolution);
                scalePill.textContent = p1t ? `${t("passBadge1")} · ${p1t}` : t("passBadge1");
            }
        };

        const setWipePct = (pct) => {
            wipePct = Math.max(0, Math.min(100, pct));
            compareViewport.style?.setProperty?.("--wipe-pct", `${wipePct.toFixed(1)}%`);
            if (wipeDivider && wipeDivider.style) wipeDivider.style.left = `${wipePct.toFixed(1)}%`;
        };

        const ensureP1VideoSrc = () => {
            if (!p1Video || !clip.pass1_video_url) return;
            if (p1Video.getAttribute?.("src") !== clip.pass1_video_url && p1Video.src !== clip.pass1_video_url) {
                p1Video.src = clip.pass1_video_url;
            }
        };

        const syncP1Time = (force = false) => {
            if (!p1Video || !clip.video_url || !clip.pass1_video_url) return;
            if (compareMode === "pass2") return;
            const drift = Math.abs((p1Video.currentTime || 0) - (video.currentTime || 0));
            if (force || drift > 0.08) {
                try { p1Video.currentTime = video.currentTime || 0; } catch (_) {}
            }
        };

        const formatSec = (s) => {
            const val = Number.isFinite(s) && s >= 0 ? s : 0;
            const m = Math.floor(val / 60);
            const r = Math.floor(val % 60);
            return `${m}:${String(r).padStart(2, "0")}`;
        };

        let cmpPlayBtn = null;
        let cmpScrub = null;
        let cmpTime = null;
        let cmpMuteBtn = null;
        let cmpResetBtn = null;
        let cmpZoomBtn = null;

        const stepFrame = (delta) => {
            const fps = Number(clip.fps) > 0 ? Number(clip.fps) : 24;
            const activeVid = (compareMode === "pass1" && p1Video && clip.pass1_video_url) ? p1Video : video;
            const dur = Number(activeVid.duration) || Number(video.duration) || 0;
            video.pause?.();
            if (p1Video) p1Video.pause?.();
            const rawNext = (Number(activeVid.currentTime) || 0) + delta / fps;
            const nextTime = dur > 0 ? Math.max(0, Math.min(dur, rawNext)) : Math.max(0, rawNext);
            try { activeVid.currentTime = nextTime; } catch (_) {}
            if (activeVid === video) {
                syncP1Time(true);
            } else {
                try { video.currentTime = nextTime; } catch (_) {}
            }
            updateTransportUI();
        };

        const togglePlayAll = () => {
            const activeVid = (compareMode === "pass1" && p1Video && clip.pass1_video_url) ? p1Video : video;
            if (activeVid.paused) {
                activeVid.play?.().catch?.(() => {});
                if (activeVid === video && p1Video && (compareMode === "wipe" || compareMode === "side") && clip.pass1_video_url) {
                    syncP1Time(true);
                    p1Video.play?.().catch?.(() => {});
                }
            } else {
                video.pause?.();
                if (p1Video) p1Video.pause?.();
            }
            updateTransportUI();
        };

        const toggleZoom2x = () => {
            isZoom2x = !isZoom2x;
            compareViewport.classList.toggle("is-zoom-2x", isZoom2x);
            if (!isZoom2x) {
                compareViewport.style?.setProperty?.("--zoom-x", "50%");
                compareViewport.style?.setProperty?.("--zoom-y", "50%");
            }
            if (cmpZoomBtn) {
                cmpZoomBtn.classList.toggle("is-active", isZoom2x);
                cmpZoomBtn.textContent = isZoom2x ? t("compareZoom2x") : t("compareZoom1x");
            }
        };

        const updateTransportUI = () => {
            if (!cmpPlayBtn) return;
            cmpPlayBtn.textContent = video.paused ? t("comparePlayBtn") : t("comparePauseBtn");
            const dur = Number(video.duration) || 0;
            const cur = Number(video.currentTime) || 0;
            if (cmpScrub && dur > 0) cmpScrub.value = String(Math.round((cur / dur) * 1000));
            if (cmpTime) cmpTime.textContent = `${formatSec(cur)} / ${formatSec(dur)}`;
            if (cmpMuteBtn) cmpMuteBtn.textContent = video.muted ? t("compareMuteBtn") : t("compareUnmuteBtn");
        };

        const stopSyncLoop = () => {
            if (syncRAF != null && typeof cancelAnimationFrame === "function") {
                cancelAnimationFrame(syncRAF);
            }
            syncRAF = null;
        };

        const tickSyncLoop = () => {
            if (modalClosed || (compareMode !== "wipe" && compareMode !== "side") || !clip.pass1_video_url) {
                syncRAF = null;
                return;
            }
            syncP1Time(false);
            updateTransportUI();
            if (typeof requestAnimationFrame === "function") {
                syncRAF = requestAnimationFrame(tickSyncLoop);
            }
        };

        const applyCompareMode = (mode) => {
            const valid = ["pass2", "pass1", "wipe", "side"];
            compareMode = (clip.has_pass2 && valid.includes(mode)) ? mode : "pass2";
            const needP1 = compareMode !== "pass2";
            const hasP1 = Boolean(clip.pass1_video_url);
            const isDual = (compareMode === "wipe" || compareMode === "side") && hasP1;

            compareViewport.className = `minimax-modal-compare-stage is-${compareMode}${needP1 && !hasP1 ? " is-p1-missing" : ""}`;
            modal.classList.toggle("is-compare-side", compareMode === "side" && hasP1);
            Object.entries(tabButtons).forEach(([k, btn]) => {
                btn.classList.toggle("is-active", k === compareMode);
            });

            if (p1EmptyState) {
                p1EmptyState.hidden = !(needP1 && !hasP1);
            }
            if (wipeDivider) wipeDivider.hidden = !(compareMode === "wipe" && hasP1);
            if (compareControls) compareControls.hidden = !isDual;
            if (cmpResetBtn) cmpResetBtn.hidden = compareMode !== "wipe";
            if (cornerP1) {
                cornerP1.textContent = t("comparePass1Corner", { res: p1ResStr() });
                cornerP1.hidden = !((compareMode === "pass1" || compareMode === "wipe" || compareMode === "side") && hasP1);
            }
            if (cornerP2) {
                cornerP2.textContent = t("comparePass2Corner", { res: p2ResStr() });
                cornerP2.hidden = !((compareMode === "wipe" || compareMode === "side") && hasP1);
            }

            if (clip.video_url) {
                video.controls = !(isDual || (compareMode === "pass1" && !hasP1));
            }
            if (p1Video) {
                p1Video.hidden = !(needP1 && hasP1);
                p1Video.controls = compareMode === "pass1" && hasP1;
                if (hasP1) {
                    ensureP1VideoSrc();
                    if (isDual) {
                        p1Video.muted = true;
                        syncP1Time(true);
                        if (!video.paused) p1Video.play?.().catch?.(() => {});
                        else p1Video.pause?.();
                        stopSyncLoop();
                        if (typeof requestAnimationFrame === "function") syncRAF = requestAnimationFrame(tickSyncLoop);
                    } else if (compareMode === "pass1") {
                        stopSyncLoop();
                        p1Video.muted = Boolean(video.muted);
                        syncP1Time(true);
                        video.pause?.();
                    } else {
                        stopSyncLoop();
                        p1Video.pause?.();
                    }
                } else {
                    stopSyncLoop();
                }
            }
            updateTransportUI();
            updateScalePill();
        };

        async function decodePass1Preview(targetModeAfter = "wipe") {
            if (clip.pass1_video_url) {
                applyCompareMode(targetModeAfter);
                return;
            }
            const now = Date.now();
            if (isDecodingP1 || inFlightPass1DecodeKeys.has(p1DecodeKey) || (now - lastP1DecodeClickAt < P1_DECODE_COOLDOWN_MS)) {
                return;
            }
            lastP1DecodeClickAt = now;
            isDecodingP1 = true;
            inFlightPass1DecodeKeys.add(p1DecodeKey);
            syncP1DecodeLoadingUI();
            if (p1DecodeStatus) {
                p1DecodeStatus.className = "minimax-p1-decode-status is-info";
                p1DecodeStatus.textContent = t("p1Decoding");
            }
            try {
                const resp = await api.fetchApi("/minimax/clip_bin/render_pass1_preview", {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({
                        project: projectName,
                        clip_id: clip.clip_id,
                        vae_name: detectGraphVideoVaeName(),
                    }),
                });
                const payload = await resp.json().catch(() => ({}));
                if (!resp.ok || !payload.success) {
                    throw new Error(payload.error || `HTTP ${resp.status}`);
                }
                clip = {
                    ...clip,
                    ...(payload.clip || {}),
                    has_pass1_video: Boolean(payload.pass1_video_url),
                    pass1_video_url: payload.pass1_video_url || "",
                    pass1_first_frame_url: payload.pass1_first_frame_url || clip.pass1_first_frame_url || "",
                    pass1_tail_frame_url: payload.pass1_tail_frame_url || clip.pass1_tail_frame_url || "",
                    pass1_video_bytes: Number(payload.pass1_video_bytes || 0),
                };
                if (p1DecodeStatus) {
                    p1DecodeStatus.className = "minimax-p1-decode-status";
                    p1DecodeStatus.textContent = "";
                }
                showCanvasToast(t("p1DecodeDoneToast"));
                renderPassCard();
                applyCompareMode(targetModeAfter);
                loadClips();
            } catch (err) {
                const msg = t("p1DecodeFailed", { err: err?.message || String(err) });
                if (p1DecodeStatus) {
                    p1DecodeStatus.className = "minimax-p1-decode-status";
                    p1DecodeStatus.textContent = msg;
                }
                showCanvasToast(msg);
            } finally {
                inFlightPass1DecodeKeys.delete(p1DecodeKey);
                isDecodingP1 = false;
                syncP1DecodeLoadingUI();
            }
        }

        if (clip.video_url) {
            video.className = "minimax-modal-video";
            video.src = clip.video_url;
            video.controls = true;
            video.autoplay = true;
            video.playsInline = true;
            video.addEventListener("playing", () => {
                modal.classList.add("is-playing");
                if (p1Video && (compareMode === "wipe" || compareMode === "side") && clip.pass1_video_url) {
                    syncP1Time(true);
                    p1Video.play?.().catch?.(() => {});
                }
                updateTransportUI();
            });
            video.addEventListener("pause", () => {
                modal.classList.remove("is-playing");
                if (p1Video && (compareMode === "wipe" || compareMode === "side")) p1Video.pause?.();
                updateTransportUI();
            });
            video.addEventListener("ended", () => {
                modal.classList.remove("is-playing");
                if (p1Video && (compareMode === "wipe" || compareMode === "side")) p1Video.pause?.();
                updateTransportUI();
            });
            video.addEventListener("seeked", () => {
                if (compareMode === "wipe" || compareMode === "side") syncP1Time(true);
                updateTransportUI();
            });
            video.addEventListener("timeupdate", updateTransportUI);
            compareViewport.appendChild(video);

            if (clip.has_pass2) {
                p1Video = document.createElement("video");
                p1Video.className = "minimax-modal-video-p1";
                p1Video.muted = true;
                p1Video.playsInline = true;
                p1Video.hidden = true;
                compareViewport.appendChild(p1Video);

                cornerP1 = document.createElement("span");
                cornerP1.className = "minimax-compare-corner is-p1";
                cornerP1.hidden = true;
                cornerP2 = document.createElement("span");
                cornerP2.className = "minimax-compare-corner is-p2";
                cornerP2.hidden = true;
                compareViewport.appendChild(cornerP1);
                compareViewport.appendChild(cornerP2);

                wipeDivider = document.createElement("div");
                wipeDivider.className = "minimax-compare-divider";
                wipeDivider.hidden = true;
                wipeDivider.title = t("compareSliderTitle");
                wipeHandle = document.createElement("div");
                wipeHandle.className = "minimax-compare-handle";
                wipeHandle.textContent = "◀ | ▶";
                wipeDivider.appendChild(wipeHandle);
                compareViewport.appendChild(wipeDivider);

                const updateWipeFromClientX = (clientX) => {
                    const rect = compareViewport.getBoundingClientRect?.();
                    if (!rect || !(rect.width > 0)) return;
                    setWipePct(((clientX - rect.left) / rect.width) * 100);
                };
                const onPointerMove = (e) => {
                    if (isZoom2x && !isDraggingWipe) {
                        const rect = compareViewport.getBoundingClientRect?.();
                        if (rect && rect.width > 0 && rect.height > 0) {
                            const zx = Math.max(0, Math.min(100, ((e.clientX - rect.left) / rect.width) * 100));
                            const zy = Math.max(0, Math.min(100, ((e.clientY - rect.top) / rect.height) * 100));
                            compareViewport.style?.setProperty?.("--zoom-x", `${zx.toFixed(1)}%`);
                            compareViewport.style?.setProperty?.("--zoom-y", `${zy.toFixed(1)}%`);
                        }
                    }
                    if (!isDraggingWipe) return;
                    updateWipeFromClientX(e.clientX);
                };
                const onPointerUp = () => {
                    isDraggingWipe = false;
                };
                wipeDivider.addEventListener?.("pointerdown", (e) => {
                    e.preventDefault?.();
                    isDraggingWipe = true;
                    wipeDivider.setPointerCapture?.(e.pointerId);
                    updateWipeFromClientX(e.clientX);
                });
                wipeDivider.addEventListener?.("pointermove", onPointerMove);
                wipeDivider.addEventListener?.("pointerup", onPointerUp);
                wipeDivider.addEventListener?.("pointercancel", onPointerUp);
                compareViewport.addEventListener?.("mousedown", (e) => {
                    if (compareMode !== "wipe" || !clip.pass1_video_url) return;
                    if (e.target === wipeDivider || e.target === wipeHandle || e.target === compareViewport || e.target === p1Video || e.target === video) {
                        isDraggingWipe = true;
                        updateWipeFromClientX(e.clientX);
                    }
                });
                window.addEventListener?.("mousemove", onPointerMove);
                window.addEventListener?.("mouseup", onPointerUp);
                modal._cleanupCompareListeners = () => {
                    window.removeEventListener?.("mousemove", onPointerMove);
                    window.removeEventListener?.("mouseup", onPointerUp);
                };

                p1EmptyState = document.createElement("div");
                p1EmptyState.className = "minimax-p1-empty-state";
                p1EmptyState.hidden = true;
                const p1EmptyTitle = document.createElement("div");
                p1EmptyTitle.className = "minimax-p1-empty-title";
                p1EmptyTitle.textContent = t("p1EmptyTitle");
                const p1EmptySub = document.createElement("div");
                p1EmptySub.className = "minimax-p1-empty-sub";
                p1EmptySub.textContent = t(clip.two_pass_mode === "truncated_x0" ? "p1EmptySubDerived" : "p1EmptySub", {
                    res: p1ResStr(),
                    size: formatBytes(clip.pass1_latent_bytes),
                });
                p1DecodeBtn = document.createElement("button");
                p1DecodeBtn.type = "button";
                p1DecodeBtn.className = "minimax-p1-decode-btn" + (isDecodingP1 ? " is-loading" : "");
                p1DecodeBtn.disabled = isDecodingP1;
                p1DecodeBtn.setAttribute?.("aria-busy", isDecodingP1 ? "true" : "false");
                p1DecodeBtn.textContent = isDecodingP1 ? t("p1Decoding") : t("p1DecodeBtn");
                p1DecodeBtn.onclick = () => decodePass1Preview(compareMode === "pass2" ? "wipe" : compareMode);
                p1DecodeStatus = document.createElement("div");
                p1DecodeStatus.className = "minimax-p1-decode-status" + (isDecodingP1 ? " is-info" : "");
                if (isDecodingP1) p1DecodeStatus.textContent = t("p1Decoding");
                p1EmptyState.appendChild(p1EmptyTitle);
                p1EmptyState.appendChild(p1EmptySub);
                p1EmptyState.appendChild(p1DecodeBtn);
                p1EmptyState.appendChild(p1DecodeStatus);
                compareViewport.appendChild(p1EmptyState);

                // Segmented top tabs
                [
                    ["pass2", t("compareTabPass2")],
                    ["pass1", t("compareTabPass1")],
                    ["wipe", t("compareTabWipe")],
                    ["side", t("compareTabSide")],
                ].forEach(([key, label]) => {
                    const btn = document.createElement("button");
                    btn.type = "button";
                    btn.className = "minimax-compare-tab" + (key === compareMode ? " is-active" : "");
                    btn.textContent = label;
                    btn.onclick = () => applyCompareMode(key);
                    tabButtons[key] = btn;
                    tabGroup.appendChild(btn);
                });
                compareBar.appendChild(tabGroup);
                compareBar.appendChild(scalePill);

                // Synced dual-video transport bar
                compareControls = document.createElement("div");
                compareControls.className = "minimax-compare-controls";
                compareControls.hidden = true;
                cmpPlayBtn = document.createElement("button");
                cmpPlayBtn.type = "button";
                cmpPlayBtn.className = "minimax-compare-ctrl-btn";
                cmpPlayBtn.textContent = t("comparePlayBtn");
                cmpPlayBtn.onclick = togglePlayAll;
                const cmpPrevBtn = document.createElement("button");
                cmpPrevBtn.type = "button";
                cmpPrevBtn.className = "minimax-compare-ctrl-btn";
                cmpPrevBtn.textContent = t("comparePrevFrame");
                cmpPrevBtn.onclick = () => stepFrame(-1);
                const cmpNextBtn = document.createElement("button");
                cmpNextBtn.type = "button";
                cmpNextBtn.className = "minimax-compare-ctrl-btn";
                cmpNextBtn.textContent = t("compareNextFrame");
                cmpNextBtn.onclick = () => stepFrame(1);
                cmpScrub = document.createElement("input");
                cmpScrub.type = "range";
                cmpScrub.min = "0";
                cmpScrub.max = "1000";
                cmpScrub.value = "0";
                cmpScrub.className = "minimax-compare-scrub";
                cmpScrub.oninput = () => {
                    const dur = Number(video.duration) || 0;
                    if (dur > 0) {
                        const target = (Number(cmpScrub.value) / 1000) * dur;
                        try { video.currentTime = target; } catch (_) {}
                        syncP1Time(true);
                        updateTransportUI();
                    }
                };
                cmpTime = document.createElement("span");
                cmpTime.className = "minimax-compare-time";
                cmpTime.textContent = "0:00 / 0:00";
                cmpZoomBtn = document.createElement("button");
                cmpZoomBtn.type = "button";
                cmpZoomBtn.className = "minimax-compare-ctrl-btn";
                cmpZoomBtn.textContent = t("compareZoom1x");
                cmpZoomBtn.title = t("compareHotkeysHint");
                cmpZoomBtn.onclick = toggleZoom2x;
                cmpResetBtn = document.createElement("button");
                cmpResetBtn.type = "button";
                cmpResetBtn.className = "minimax-compare-ctrl-btn";
                cmpResetBtn.textContent = t("compareReset50");
                cmpResetBtn.onclick = () => setWipePct(50);
                cmpMuteBtn = document.createElement("button");
                cmpMuteBtn.type = "button";
                cmpMuteBtn.className = "minimax-compare-ctrl-btn";
                cmpMuteBtn.textContent = video.muted ? t("compareMuteBtn") : t("compareUnmuteBtn");
                cmpMuteBtn.onclick = () => {
                    video.muted = !video.muted;
                    updateTransportUI();
                };
                compareControls.appendChild(cmpPlayBtn);
                compareControls.appendChild(cmpPrevBtn);
                compareControls.appendChild(cmpNextBtn);
                compareControls.appendChild(cmpScrub);
                compareControls.appendChild(cmpTime);
                compareControls.appendChild(cmpZoomBtn);
                compareControls.appendChild(cmpResetBtn);
                compareControls.appendChild(cmpMuteBtn);
                compareControls.title = t("compareHotkeysHint");

                stage.appendChild(compareBar);
                stage.appendChild(compareViewport);
                stage.appendChild(compareControls);
                videoWrap.appendChild(stage);
                updateScalePill();
                applyCompareMode(compareMode);
            } else {
                updateScalePill();
                compareBar.appendChild(scalePill);
                stage.appendChild(compareBar);
                stage.appendChild(compareViewport);
                videoWrap.appendChild(stage);
            }
        } else if (clip.thumbnail_url) {
            const preview = document.createElement("img");
            preview.className = "minimax-modal-video";
            preview.src = clip.thumbnail_url;
            preview.alt = "";
            compareViewport.appendChild(preview);
            stage.appendChild(compareViewport);
            videoWrap.appendChild(stage);
        }
        renameBtn.onclick = () => {
            const wrap = modal.getBoundingClientRect();
            const anchor = renameBtn.getBoundingClientRect();
            const sx = modal.clientWidth / wrap.width;
            openClipNameEditor(clip, projectName, renameBtn, {
                x: (anchor.left - wrap.left) * sx,
                y: (anchor.top - wrap.top) * modal.clientHeight / wrap.height,
                width: Math.max(160, anchor.width * sx),
                host: modal,
                onRename: (name) => {
                    clip = { ...clip, display_name: name };
                    updateTitle();
                },
            });
        };

        const metaPanel = document.createElement("div");
        metaPanel.className = "minimax-modal-meta";
        const passCard = document.createElement("div");
        passCard.className = "minimax-modal-pass-card";
        renderPassCard = () => {
            const p1Res = formatRes(clip.pass1_resolution || clip.resolution) || t("modalUnknown");
            const p2Res = clip.has_pass2 ? (formatRes(clip.pass2_resolution || clip.resolution) || t("modalUnknown")) : "—";
            const sc = clip.has_pass2 ? computeScaleLabel(clip) : "";
            const hasP1Lat = clip.has_pass1_latent !== false;
            const p1LatText = hasP1Lat
                ? `${t("passCardLatentSaved")}${clip.pass1_latent_bytes ? ` · ${formatBytes(clip.pass1_latent_bytes)}` : ""}`
                : t("passCardLatentMissing");
            const tpMode = clip.two_pass_mode || (clip.has_pass2 ? "full_refine" : "");
            const tpModeText = twoPassModeLabel(tpMode);
            const isDerivedP1 = tpMode === "truncated_x0";
            const isSplitWarmup = tpMode === "split_warmup";
            const hasP1Vid = Boolean(clip.pass1_video_url || (!clip.has_pass2 && clip.video_url));
            const p1VidText = hasP1Vid
                ? t("passCardPreviewReady")
                : (isDerivedP1 ? t("passCardDerivedLowRes") : t("passCardLatentOnly"));
            const p2LatText = clip.has_pass2
                ? `${t("passCardLatentSaved")}${clip.pass2_latent_bytes ? ` · ${formatBytes(clip.pass2_latent_bytes)}` : ""}`
                : (isSplitWarmup ? t("passCardSplitNoP1") : t("passCardNotRun"));
            const p2VidText = clip.has_pass2
                ? `${t("passCardHdReady")}${clip.video_bytes ? ` · ${formatBytes(clip.video_bytes)}` : ""}`
                : (isSplitWarmup ? t("passCardPreviewReady") : "—");
            const modeBannerHtml = tpModeText
                ? `<div class="minimax-pass-mode-banner is-${escapeHTML(tpMode)}">${escapeHTML(tpModeText)}</div>`
                : "";
            passCard.innerHTML = `
                ${modeBannerHtml}
                <div class="minimax-pass-card-grid">
                    <div class="minimax-pass-col is-p1">
                        <div class="minimax-pass-col-title">${escapeHTML(t("passCardP1Title"))}</div>
                        <div class="minimax-pass-kv"><span>${escapeHTML(t("passCardResLabel"))}</span><strong>${escapeHTML(p1Res)}</strong></div>
                        <div class="minimax-pass-kv"><span>${escapeHTML(t("passCardLatentLabel"))}</span><span>${escapeHTML(p1LatText)}</span></div>
                        <div class="minimax-pass-kv"><span>${escapeHTML(t("passCardVideoLabel"))}</span><span class="minimax-pass-vid-cell">${escapeHTML(p1VidText)}</span></div>
                    </div>
                    <div class="minimax-pass-col ${clip.has_pass2 ? "is-p2" : "is-empty"}">
                        <div class="minimax-pass-col-title">${escapeHTML(t("passCardP2Title"))}${sc ? ` <span class="minimax-pass-scale-chip">${escapeHTML(sc)}</span>` : ""}</div>
                        <div class="minimax-pass-kv"><span>${escapeHTML(t("passCardResLabel"))}</span><strong>${escapeHTML(p2Res)}</strong></div>
                        <div class="minimax-pass-kv"><span>${escapeHTML(t("passCardLatentLabel"))}</span><span>${escapeHTML(p2LatText)}</span></div>
                        <div class="minimax-pass-kv"><span>${escapeHTML(t("passCardVideoLabel"))}</span><span>${escapeHTML(p2VidText)}</span></div>
                    </div>
                </div>
                <div class="minimax-pass-summary-strip">${escapeHTML(t("modalSpecsValue", { frames: clip.frames || 124, sec: clip.duration_seconds || 5.2, fps: clip.fps || 24 }))}</div>
            `;
            const p1Cell = passCard.querySelector?.(".minimax-pass-vid-cell");
            if (p1Cell && clip.has_pass2 && clip.video_url) {
                const micro = document.createElement("button");
                const microBusy = isDecodingP1 && !clip.pass1_video_url;
                micro.type = "button";
                micro.className = "minimax-pass-micro-btn" + (microBusy ? " is-loading" : "");
                micro.textContent = clip.pass1_video_url ? t("passCardViewBtn") : (microBusy ? t("p1Decoding") : t("passCardDecodeBtn"));
                micro.disabled = microBusy;
                micro.setAttribute?.("aria-busy", microBusy ? "true" : "false");
                micro.onclick = () => {
                    if (clip.pass1_video_url) applyCompareMode("pass1");
                    else decodePass1Preview("wipe");
                };
                p1Cell.appendChild(micro);
            }
        };
        renderPassCard();
        metaPanel.appendChild(passCard);
        const metaContent = document.createElement("div");
        metaContent.className = "minimax-modal-meta-content";
        const { padded_after: padded, borrowed_before: before, borrowed_after: after } = clip.import_info || {};
        const frameCount = n => Number.isSafeInteger(n) && n >= 0;
        metaContent.innerHTML = `
            ${clip.prompt ? `
            <div class="minimax-modal-prompt-wrap">
                <div class="minimax-modal-prompt-header">
                    <div class="label">${escapeHTML(t("modalPromptLabel"))}</div>
                    <button type="button" class="minimax-modal-copy-prompt-btn" id="minimax-modal-copy-prompt-btn">${escapeHTML(t("modalCopyPromptBtn"))}</button>
                </div>
                <div class="prompt-content">${escapeHTML(clip.prompt)}</div>
            </div>` : ""}
            <div class="minimax-modal-row">
                <span class="label">ID</span>
                <span class="value minimax-modal-clip-id">${escapeHTML(clip.clip_id)}</span>
            </div>
            <div class="minimax-modal-row">
                <span class="label">${escapeHTML(t("modalProjectLabel"))}</span>
                <span class="value">${escapeHTML(projectName)}</span>
            </div>
            <div class="minimax-modal-row">
                <span class="label">${escapeHTML(t("modalSpecsLabel"))}</span>
                <span class="value">${escapeHTML(t("modalSpecsValue", { frames: clip.frames || 124, sec: clip.duration_seconds || 5.2, fps: clip.fps || 24 }))}</span>
            </div>
            ${frameCount(padded) ? `
            <div class="minimax-modal-row">
                <span class="label">${escapeHTML(t("modalPaddingLabel"))}</span>
                <span class="value">${escapeHTML(t("modalPaddingValue", {frames: padded}))}</span>
            </div>` : ""}
            ${frameCount(before) && frameCount(after) && (before || after) ? `
            <div class="minimax-modal-row">
                <span class="label">${escapeHTML(t("modalBorrowLabel"))}</span>
                <span class="value">${escapeHTML(t("modalBorrowValue", {before, after}))}</span>
            </div>` : ""}
            <div class="minimax-modal-row">
                <span class="label">${escapeHTML(t("modalCreatedLabel"))}</span>
                <span class="value">${escapeHTML(clip.created_at || t("modalUnknown"))}</span>
            </div>
            <div class="minimax-modal-row">
                <span class="label">${escapeHTML(t("modalRatingLabel"))}</span>
                <span class="value" id="minimax-modal-stars-container"></span>
            </div>
        `;
        const resolutionRow = document.createElement("div");
        resolutionRow.className = "minimax-modal-row";
        const resolutionLabel = document.createElement("span");
        resolutionLabel.className = "label";
        resolutionLabel.textContent = t("modalResolutionLabel");
        const resolutionValue = document.createElement("span");
        resolutionValue.className = "value minimax-modal-resolution";
        function updateResolution() {
            let width = video.videoWidth, height = video.videoHeight;
            if (!width || !height) {
                [width, height] = clipCanvasSize(clip) || [];
            }
            const baseText = [width, height].every(n => Number.isSafeInteger(n) && n > 0)
                ? `${width} × ${height}` : t("modalUnknown");
            const p1Text = formatRes(clip.pass1_resolution || clip.resolution);
            const p2Text = formatRes(clip.pass2_resolution);
            if (clip.has_pass2 && p1Text && p2Text) {
                resolutionValue.textContent = `${t("modalPass1Res", { res: p1Text })}  →  ${t("modalPass2Res", { res: p2Text })}`;
            } else if (clip.has_pass2) {
                resolutionValue.textContent = `${baseText} (${t("passBadge2")})`;
            } else {
                resolutionValue.textContent = baseText;
            }
        }
        updateResolution();
        video.addEventListener("loadedmetadata", updateResolution);
        resolutionRow.appendChild(resolutionLabel);
        resolutionRow.appendChild(resolutionValue);
        metaContent.appendChild(resolutionRow);
        const parentRow = document.createElement("div");
        parentRow.className = "minimax-modal-row";
        const parentLabel = document.createElement("span");
        parentLabel.className = "label";
        parentLabel.textContent = t("modalParentLabel");
        const parentLink = document.createElement("span");
        parentLink.className = "value parent-link";
        function updateParentRow() {
            parentRow.hidden = !clip.parent_clip_id;
            parentLink.textContent = parentLink.title = clip.parent_clip_id || "";
        }
        updateParentRow();
        parentRow.appendChild(parentLabel);
        parentRow.appendChild(parentLink);
        metaContent.appendChild(parentRow);

        // Interactive rating inside modal
        const starsContainer = metaContent.querySelector("#minimax-modal-stars-container");
        if (starsContainer) {
            starsContainer.appendChild(renderStars(clip.rating || 3, clip.clip_id, projectName));
        }

        // Show the current timeline link even when generation context fixes its predecessor.
        {
            const orderRow = document.createElement("div");
            orderRow.className = "minimax-modal-order";
            const orderHeader = document.createElement("div");
            orderHeader.className = "minimax-modal-order-header";
            const orderLbl = document.createElement("label");
            orderLbl.htmlFor = "minimax-modal-order-select";
            orderLbl.textContent = t("modalEditOrderLabel");
            const orderSelect = document.createElement("select");
            orderSelect.id = orderLbl.htmlFor;
            orderSelect.className = "minimax-modal-reparent-select";
            const resetBtn = document.createElement("button");
            resetBtn.type = "button";
            resetBtn.className = "minimax-modal-order-reset";
            resetBtn.textContent = t("modalOrderReset");
            resetBtn.title = t("modalOrderResetTitle");
            resetBtn.setAttribute("aria-label", resetBtn.title);
            const orderHint = document.createElement("span");
            orderHint.className = "minimax-modal-order-hint";
            orderHint.id = "minimax-modal-order-hint";
            orderSelect.setAttribute("aria-describedby", orderHint.id);
            const orderStatus = document.createElement("span");
            orderStatus.className = "minimax-modal-order-status";
            orderStatus.setAttribute("role", "status");

            // Prevent creating cycles: exclude clip itself and any descendants
            const childMap = new Map();
            const clipsById = new Map();
            lastLoadedClips.forEach(c => {
                clipsById.set(c.clip_id, c);
                const p = c.parent_clip_id || "";
                if (!childMap.has(p)) childMap.set(p, []);
                childMap.get(p).push(c.clip_id);
            });
            const descendantIds = new Set([clip.clip_id]);
            const queue = [clip.clip_id];
            while (queue.length > 0) {
                const curId = queue.shift();
                for (const cid of (childMap.get(curId) || [])) {
                    if (!descendantIds.has(cid)) {
                        descendantIds.add(cid);
                        queue.push(cid);
                    }
                }
            }
            const candidates = lastLoadedClips.filter(c => !descendantIds.has(c.clip_id)).sort((a, b) =>
                String(a.created_at || a.clip_id).localeCompare(String(b.created_at || b.clip_id))
            );
            let savingOrder = false;
            function addOrderOption(id, label) {
                const opt = document.createElement("option");
                opt.value = id;
                const error = id && id !== clip.parent_clip_id && orderSizeError(clipsById.get(id), clip);
                opt.disabled = !!error;
                opt.textContent = error ? label + " · " + error : label;
                orderSelect.appendChild(opt);
            }
            function syncOrderControls() {
                const parentId = clip.parent_clip_id || "";
                const editable = editableOrder(clip);
                const hasAlternatives = Boolean(parentId || candidates.length);
                const orderOptionLabel = (id) => t(id === parentId && clip.link_type !== "scene_cut"
                    ? "modalOrderContinuation" : "modalOrderAfterClip", { tag: clipName(clipsById.get(id)) || id });
                orderSelect.innerHTML = "";
                if (editable || !parentId) addOrderOption("", t("modalOrderStandalone"));
                if (editable) candidates.forEach(cand => addOrderOption(cand.clip_id, orderOptionLabel(cand.clip_id)));
                if (parentId && (!editable || !candidates.some(cand => cand.clip_id === parentId))) {
                    addOrderOption(parentId, orderOptionLabel(parentId));
                }
                orderSelect.value = parentId;
                orderSelect.disabled = !editable || !hasAlternatives;
                resetBtn.disabled = !clip.original_order;
                orderHint.textContent = !editable ? t("modalOrderLocked") : (!hasAlternatives ? t("modalOrderNoAlternatives") : "");
            }
            async function saveOrder(nextParent, reset = false) {
                if (savingOrder || (reset ? !clip.original_order : orderSelect.disabled)) return;
                savingOrder = true;
                orderSelect.disabled = resetBtn.disabled = true;
                orderStatus.textContent = "";
                try {
                    clip = { ...clip, ...await postClipOrder(projectName, clip.clip_id, nextParent, reset) };
                    updateParentRow();
                    loadClips();
                } catch (_) {
                    orderStatus.textContent = t(reset ? "modalOrderResetFailed" : "modalOrderUpdateFailed");
                } finally {
                    savingOrder = false;
                    syncOrderControls();
                }
            }
            orderSelect.onchange = () => saveOrder(orderSelect.value || "");
            resetBtn.onclick = () => saveOrder("", true);
            orderHeader.appendChild(orderLbl);
            orderHeader.appendChild(resetBtn);
            orderRow.appendChild(orderHeader);
            orderRow.appendChild(orderSelect);
            orderRow.appendChild(orderHint);
            orderRow.appendChild(orderStatus);
            metaPanel.appendChild(orderRow);
            syncOrderControls();
        }
        metaPanel.appendChild(metaContent);

        const copyPromptBtn = metaContent.querySelector("#minimax-modal-copy-prompt-btn");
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
        selectBtn.innerHTML = escapeHTML(t(maskRoute ? "maskEditChoose" : "modalSelectBtn"));
        selectBtn.onclick = () => {
            selectSourceClip(clip.clip_id, 0);
            updateSelectionDisplay(clipSelectionLabel(clip));
            closeModal();
            loadClips();
        };

        const modalCutPoints = computeClipCutPoints(clip);
        let branchHereBtn = null;
        if (modalCutPoints.length >= 2) {
            branchHereBtn = document.createElement("button");
            branchHereBtn.className = "minimax-modal-branch-btn";
            const resolveModalCutPoint = () => {
                const curT = Number(video.currentTime || 0);
                if (!(curT > 0.05)) return null;
                return snapCutPointForSeconds(modalCutPoints, curT);
            };
            const syncModalBranchBtn = () => {
                const pt = resolveModalCutPoint();
                branchHereBtn.innerText = pt && !pt.isEnd
                    ? t(maskRoute ? "maskEditCut" : "modalBranchBtnAt", { sec: pt.sec.toFixed(1) })
                    : t(maskRoute ? "maskEditHere" : "modalBranchBtnDefault");
            };
            syncModalBranchBtn();
            video.addEventListener("timeupdate", syncModalBranchBtn);
            video.addEventListener("seeked", syncModalBranchBtn);
            video.addEventListener("pause", syncModalBranchBtn);
            branchHereBtn.onclick = () => {
                const pt = resolveModalCutPoint();
                const cutFrames = pt && !pt.isEnd ? pt.bodyFrames : 0;
                selectSourceClip(clip.clip_id, cutFrames);
                updateSelectionDisplay(clipSelectionLabel(clip));
                triggerSelectionPulse(clip.clip_id);
                showCanvasToast(cutFrames > 0
                    ? t(maskRoute ? "maskEditCut" : "toastBranchCut", { sec: pt.sec.toFixed(1), tag: clipName(clip) || clip.clip_id.slice(-6) })
                    : t("toastSelected", { tag: clipName(clip) || clip.clip_id.slice(-6) }));
                closeModal();
                loadClips();
            };
        }

        const modalDelBtn = document.createElement("button");
        modalDelBtn.className = "minimax-modal-delete-btn";
        modalDelBtn.innerHTML = escapeHTML(t("modalDeleteBtn"));
        modalDelBtn.onclick = async () => {
            const ok = confirm(t("confirmDeleteClip", { tag: clipName(clip) || clip.clip_id }));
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

        let pass2ActionBtn = null;
        let pass2RerunBtn = null;
        if (clip.has_pass2) {
            pass2ActionBtn = document.createElement("button");
            pass2ActionBtn.type = "button";
            pass2ActionBtn.className = "minimax-modal-revert-pass2-btn";
            pass2ActionBtn.textContent = t("modalDeletePass2Btn");
            pass2ActionBtn.onclick = async () => {
                const ok = confirm(t("confirmDeletePass2", { tag: clipName(clip) || clip.clip_id }));
                if (!ok) return;
                try {
                    const resp = await api.fetchApi("/minimax/clip_bin/delete_pass2", {
                        method: "POST",
                        headers: { "Content-Type": "application/json" },
                        body: JSON.stringify({ project: projectName, clip_id: clip.clip_id }),
                    });
                    if (resp.ok && (await resp.json()).success) {
                        showCanvasToast(t("toastDeletedPass2", { tag: clipName(clip) || clip.clip_id.slice(-6) }));
                        closeModal();
                        loadClips();
                    } else {
                        showCanvasToast(t("deletePass2Failed"));
                    }
                } catch (err) {
                    console.error("[Clip Bin] Failed to remove Pass-2 latent:", err);
                    showCanvasToast(t("deletePass2Failed"));
                }
            };
            if (hasTwoPass && !maskRoute) {
                pass2RerunBtn = document.createElement("button");
                pass2RerunBtn.type = "button";
                pass2RerunBtn.className = "minimax-modal-rerun-pass2-btn";
                pass2RerunBtn.textContent = t("modalRerunPass2Btn");
                pass2RerunBtn.onclick = () => {
                    if (modeWidget && modeWidget.value !== MODE_OPTIONS[0].value) {
                        modeWidget.value = MODE_OPTIONS[0].value;
                        modeWidget.callback?.(modeWidget.value);
                    }
                    selectSourceClip(clip.clip_id, 0, "");
                    setSamplingStage("pass2_only");
                    updateSelectionDisplay(clipSelectionLabel(clip));
                    pendingFocusGhost = true;
                    syncToolbarState();
                    showCanvasToast(t("pass2UpgradeSelectToast", { tag: clipName(clip) || clip.clip_id.slice(-6) }));
                    closeModal();
                    loadClips();
                };
            }
        } else if (hasTwoPass && !maskRoute) {
            pass2ActionBtn = document.createElement("button");
            pass2ActionBtn.type = "button";
            pass2ActionBtn.className = "minimax-modal-upgrade-btn";
            pass2ActionBtn.textContent = t("modalUpgradePass2Btn");
            pass2ActionBtn.onclick = () => {
                if (modeWidget && modeWidget.value !== MODE_OPTIONS[0].value) {
                    modeWidget.value = MODE_OPTIONS[0].value;
                    modeWidget.callback?.(modeWidget.value);
                }
                selectSourceClip(clip.clip_id, 0, "");
                setSamplingStage("pass2_only");
                updateSelectionDisplay(clipSelectionLabel(clip));
                pendingFocusGhost = true;
                syncToolbarState();
                showCanvasToast(t("pass2UpgradeSelectToast", { tag: clipName(clip) || clip.clip_id.slice(-6) }));
                closeModal();
                loadClips();
            };
        }

        mFooter.appendChild(modalDelBtn);
        if (pass2RerunBtn) {
            mFooter.appendChild(pass2RerunBtn);
        }
        if (pass2ActionBtn) {
            mFooter.appendChild(pass2ActionBtn);
        }
        if (branchHereBtn) {
            mFooter.appendChild(branchHereBtn);
        }
        mFooter.appendChild(selectBtn);

        modal.appendChild(mHeader);
        modal.appendChild(mBody);
        modal.appendChild(mFooter);
        overlay.appendChild(modal);
        document.body.appendChild(overlay);

        function closeModal() {
            modalClosed = true;
            stopSyncLoop();
            modal._cleanupCompareListeners?.();
            if (modal.contains(activeNameEditor)) closeClipNameEditor();
            video.pause();
            video.src = "";
            if (p1Video) {
                p1Video.pause?.();
                p1Video.src = "";
            }
            overlay.classList.add("closing");
            setTimeout(() => overlay.remove(), 180);
            window.removeEventListener("keydown", onKeyDown);
            closeCurrentModal = null;
            returnFocus?.focus?.({ preventScroll: true });
            requestCanvasDraw();
        }
        closeCurrentModal = closeModal;
        overlay.closePreview = closeModal;

        function onKeyDown(e) {
            if (e.key === "Escape") {
                e.preventDefault();
                closeModal();
            } else if (e.key === "F2") {
                e.preventDefault();
                renameBtn.click();
            } else if (e.key === "Tab") {
                const controls = [...modal.querySelectorAll("button:not([disabled]), input:not([disabled]), select:not([disabled]), video[controls]")]
                    .filter(control => control.getClientRects().length);
                const first = controls[0];
                const last = controls.at(-1);
                const active = document.activeElement;
                if (first && (!modal.contains(active) || (e.shiftKey ? active === first || active === modal : active === last))) {
                    e.preventDefault();
                    (e.shiftKey ? last : first).focus();
                }
            } else if (
                clip.video_url
                && !activeNameEditor?.parentNode
                && !["INPUT", "TEXTAREA", "SELECT"].includes(e.target?.tagName || "")
                && !e.target?.isContentEditable
            ) {
                if (e.key === " " || e.code === "Space") {
                    e.preventDefault();
                    togglePlayAll();
                } else if (e.key === "ArrowLeft") {
                    e.preventDefault();
                    stepFrame(-1);
                } else if (e.key === "ArrowRight") {
                    e.preventDefault();
                    stepFrame(1);
                } else if (clip.has_pass2 && ["1", "2", "3", "4"].includes(e.key)) {
                    const map = { "1": "pass2", "2": "pass1", "3": "wipe", "4": "side" };
                    applyCompareMode(map[e.key]);
                }
            }
        }
        window.addEventListener("keydown", onKeyDown);
        modal.focus?.({ preventScroll: true });
        requestCanvasDraw();
        overlay.onclick = (e) => {
            if (e.target === overlay) closeModal();
        };
    }

    // Function to load and render clips
    let disposed = false;
    let loadVersion = 0;
    async function loadClips() {
        if (disposed) return;
        maskWiring = pickerMaskWiring(node);
        const version = ++loadVersion;
        const currentProject = projectWidget?.value || "Default_Project";
        let currentSelection = (selectionWidget?.value || "latest").trim();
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
            const previousSource = maskRoute && maskSourceClip(currentSelection)?.clip_id;
            lastLoadedClips = clips;
            const byId = new Map(clips.map(c => [c.clip_id, c]));
            const selNorm = currentSelection.toLowerCase();
            if (!["latest", "auto", "", "0", "default", "initial"].includes(selNorm) && !byId.has(currentSelection)) {
                currentSelection = "latest";
                if (selectionWidget) {
                    selectionWidget.value = currentSelection;
                    updateSelectionDisplay(currentSelection);
                }
                if (branchCutWidget && Number(branchCutWidget.value || 0) > 0) {
                    branchCutWidget.value = 0;
                }
            }
            versionRejoins.clear();
            maskOriginals.clear();
            repaintLabels.clear();
            for (const clip of clips) {
                const sourceId = clip.mask_original_clip_id;
                if (!sourceId) continue;
                maskOriginals.add(sourceId);
                repaintLabels.set(clip.clip_id, t("repaintSource", {
                    clip: clipName(byId.get(sourceId)) || sourceId.slice(-8),
                }));
            }
            if (previousSource && seenClipIds.size && clips.some(c => c.mask_original_clip_id === previousSource
                && !seenClipIds.has(c.clip_id))) showCanvasToast(t("maskEditSaved"));
            if (exportReplacementWidget && selectionWidget) {
                for (const shared of clips) {
                    const alternatives = shared.merge_parent_clip_ids?.filter(id => byId.has(id));
                    if (!alternatives?.length) continue;
                    const ids = byId.has(shared.parent_clip_id) ? [shared.parent_clip_id, ...alternatives] : [...alternatives];
                    for (const id of ids) {
                        if (!versionRejoins.has(id)) versionRejoins.set(id, []);
                        versionRejoins.get(id).push(shared);
                    }
                }
            }
            bridgeSuccessors.clear();
            if (bridgeWidget && selectionWidget) {
                for (const next of clips) {
                    const original = byId.get(next.parent_clip_id);
                    if (next.link_type === "scene_cut" || !original || original.link_type === "scene_cut" || !byId.has(original.parent_clip_id)) continue;
                    if (!bridgeSuccessors.has(original.clip_id)) bridgeSuccessors.set(original.clip_id, []);
                    bridgeSuccessors.get(original.clip_id).push(next);
                }
            }

            let bridge = readBridgeSelection();
            if (bridge?.project !== currentProject) bridge = null;
            if (bridge && bridge.mode === "tail_connect") {
                const isTailOnlyBridge = !bridge.left_clip_id;
                const isInitialSelNow = String(modeWidget?.value || "").startsWith("Force Initial") ||
                    String(currentSelection || "").trim().toLowerCase() === "initial";
                const leftClip = isTailOnlyBridge ? null : byId.get(bridge.left_clip_id);
                const rejoinClip = byId.get(bridge.rejoin_clip_id);
                const completed = seenClipIds.size > 0 && clips.find(c =>
                    !seenClipIds.has(c.clip_id) &&
                    !c.bridge_original_clip_id &&
                    c.bridge_rejoin_clip_id === bridge.rejoin_clip_id &&
                    (isTailOnlyBridge ? true : c.parent_clip_id === bridge.left_clip_id)
                );
                const sourceMismatch = isTailOnlyBridge
                    ? !isInitialSelNow
                    : (!leftClip || currentSelection !== bridge.left_clip_id);
                if (completed || !rejoinClip || sourceMismatch) {
                    bridgeWidget.value = "";
                    if (completed) {
                        if (isTailOnlyBridge && modeWidget && String(modeWidget.value).startsWith("Force Initial")) {
                            modeWidget.value = MODE_OPTIONS[0].value;
                            modeWidget.callback?.(modeWidget.value);
                        }
                        if (rejoinClip?.merge_parent_clip_ids?.includes(completed.clip_id)) {
                            currentSelection = findRejoinEndpoint(byId, rejoinClip.clip_id, rejoinClip.clip_id);
                            selectionWidget.value = currentSelection;
                            updateSelectionDisplay(currentSelection);
                            if (exportReplacementWidget) {
                                const choices = readMergeChoices(byId, currentProject);
                                choices.set(rejoinClip.clip_id, completed.clip_id);
                                exportReplacementWidget.value = serializeMergeChoices(currentProject, choices);
                            }
                        } else {
                            currentSelection = completed.clip_id;
                            selectionWidget.value = currentSelection;
                            updateSelectionDisplay(currentSelection);
                        }
                        showCanvasToast(t("tailConnectSaved"));
                    }
                    bridge = null;
                }
            } else if (bridge) {
                const original = clips.find(c => c.clip_id === bridge.original_clip_id);
                const next = bridgeSuccessors.get(bridge.original_clip_id)?.find(c => c.clip_id === bridge.rejoin_clip_id);
                const completed = seenClipIds.size > 0 && clips.find(c =>
                    !seenClipIds.has(c.clip_id) && c.bridge_original_clip_id === bridge.original_clip_id &&
                    next?.merge_parent_clip_ids?.includes(c.clip_id)
                );
                if (completed || !next || original.parent_clip_id !== bridge.left_clip_id || currentSelection !== bridge.left_clip_id) {
                    bridgeWidget.value = "";
                    if (completed) {
                        currentSelection = findRejoinEndpoint(byId, next.clip_id, bridge.export_end_clip_id);
                        // First update the selection, then choose the alternate export path.
                        selectionWidget.value = currentSelection;
                        updateSelectionDisplay(currentSelection);
                        if (exportReplacementWidget) {
                            const choices = readMergeChoices(byId, currentProject);
                            choices.set(next.clip_id, completed.clip_id);
                            exportReplacementWidget.value = serializeMergeChoices(currentProject, choices);
                        }
                        showCanvasToast(t("bridgeSaved"));
                    }
                    bridge = null;
                } else {
                    bridgeStatus.textContent = t("bridgeTitle", { clip: clipName(original) || original.clip_id.slice(-8) });
                }
            }
            bridgeChoice.style.display = "none";
            bridgePrepare.style.display = "none";
            bridgePrepare.onclick = null;
            if (bridge && maskRoute) bridgeStatus.textContent = t("maskEditConflict");
            bridgeCancel.innerText = t(bridge?.mode === "tail_connect" ? "tailConnectCancelBtn" : "bridgeCancel");
            bridgeCard.style.display = (bridge && (maskRoute || bridge.mode !== "tail_connect")) ? "" : "none";
            syncTailConnectCard(clips, currentSelection, bridge);

            // Auto-resume Auto Continue right after generating a armed Scene-Cut clip
            const armedCutParent = String(sceneCutAfterWidget?.value || "").trim();
            if (armedCutParent && seenClipIds.size > 0) {
                const newCutChild = clips.find(
                    c => c.parent_clip_id === armedCutParent && c.link_type === "scene_cut" && !seenClipIds.has(c.clip_id)
                );
                if (newCutChild) {
                    setSceneCutAfter("");
                    if (modeWidget) {
                        modeWidget.value = MODE_OPTIONS[0].value;
                        modeWidget.callback?.(modeWidget.value);
                    }
                    selectSourceClip(newCutChild.clip_id, 0, "");
                    currentSelection = newCutChild.clip_id;
                    syncToolbarState();
                    showCanvasToast(t("sceneCutAutoSwitchedToast", { tag: clipName(newCutChild) || newCutChild.clip_id.slice(-6) }));
                }
            }
            // Auto-resume two_pass after pass2_only finishes upgrading the selected clip
            if (hasSeededPass2 && getSamplingStage() === "pass2_only") {
                const upgradedClip = clips.find(
                    c => c?.clip_id && c.has_pass2 && !seenPass2Ids.has(c.clip_id) && (currentSelection === c.clip_id || ["latest", "auto", "", "0", "default"].includes(String(currentSelection || "").toLowerCase()))
                );
                if (upgradedClip) {
                    setSamplingStage("two_pass");
                    syncToolbarState();
                    showCanvasToast(t("pass2UpgradeDoneToast", { tag: clipName(upgradedClip) || upgradedClip.clip_id.slice(-6) }));
                }
            }
            seenPass2Ids.clear();
            clips.forEach(c => {
                if (c?.clip_id) {
                    seenClipIds.add(c.clip_id);
                    if (c.has_pass2) seenPass2Ids.add(c.clip_id);
                }
            });
            hasSeededPass2 = true;

            // Filter clips by rating, pass status, and optional search query
            let minRating = 1;
            const rfVal = ratingFilterWidget?.value || "";
            if (rfVal.includes("⭐⭐⭐⭐⭐")) minRating = 5;
            else if (rfVal.includes("⭐⭐⭐⭐")) minRating = 4;
            else if (rfVal.includes("⭐⭐⭐")) minRating = 3;

            const bridgeIds = bridge ? new Set([bridge.left_clip_id, bridge.original_clip_id, bridge.rejoin_clip_id]) : null;
            const editSource = maskRoute && maskSourceClip(currentSelection);
            const filteredClips = clips.filter(c => {
                if (bridgeIds?.has(c.clip_id)) return true;
                if (editSource && (c === editSource || c.clip_id === editSource.parent_clip_id
                    || c.parent_clip_id === editSource.clip_id || c.clip_id === editSource.bridge_rejoin_clip_id)) return true;
                if ((c.rating || 3) < minRating) return false;
                if (passFilter === "pass1" && c.has_pass2) return false;
                if (passFilter === "pass2" && !c.has_pass2) return false;
                if (!searchQuery) return true;
                const hay = `${c.display_name || ""} ${c.shot_tag || ""} ${c.prompt || ""} ${c.clip_id || ""}`.toLowerCase();
                return hay.includes(searchQuery);
            });

            syncFooterAndExportState(filteredClips, currentSelection, currentProject);
            updateStageUpgradeHint(clips);

            if (currentView === "tree") {
                deck.style.display = "none";
                treeContainer.style.display = "block";
                renderTree(filteredClips, currentSelection, currentProject, bridge);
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
        for (const ref of deckCardRefs.values()) ref.stopHoverPreview?.();
        deck.innerHTML = "";
        deckCardRefs.clear();

        // Latest and a context-free root are distinct selections.
        const autoCard = document.createElement("div");
        const isAutoActive = currentSelection.toLowerCase() === "latest" || currentSelection.toLowerCase() === "auto" || currentSelection === "";
        autoCard.className = `minimax-clip-card auto-card ${isAutoActive ? "active" : ""}`;
        autoCard.innerHTML = `
            <div class="minimax-clip-thumb-wrap">
                <div class="minimax-clip-thumb-placeholder">⚡</div>
                ${isAutoActive ? `<div class="minimax-clip-active-badge">${escapeHTML(t(maskRoute ? "maskEditActive" : "deckActiveBadge"))}</div>` : ""}
            </div>
            <div class="minimax-clip-body">
                <div class="minimax-clip-shot-name">${escapeHTML(t("deckAutoTitle"))}</div>
                <div class="minimax-clip-metrics">
                    <span>${escapeHTML(t(maskRoute ? "maskEditLatest" : "deckAutoMetrics"))}</span>
                </div>
                <div class="minimax-clip-lineage">${escapeHTML(t(maskRoute ? "maskEditSub" : "deckAutoLineage"))}</div>
            </div>
        `;
        autoCard.onclick = () => {
            const selected = maskRoute ? maskSourceClip("latest")?.clip_id || "latest" : "latest";
            selectSourceClip(selected, 0);
            updateSelectionDisplay(selected);
            loadClips();
        };
        deck.appendChild(autoCard);

        const initialCard = document.createElement("div");
        initialCard.className = "minimax-clip-card initial-card" + (currentSelection.toLowerCase() === "initial" ? " active" : "");
        initialCard.innerHTML = `<div class="minimax-clip-body"><div class="minimax-clip-shot-name">${escapeHTML(t("deckInitialTitle"))}</div><div class="minimax-clip-lineage">${escapeHTML(t("deckInitialLineage"))}</div></div>`;
        initialCard.onclick = () => {
            if (modeWidget?.value === MASK_MODE) modeWidget.value = MODE_OPTIONS[0].value;
            selectSourceClip("initial", 0);
            updateSelectionDisplay("initial");
            loadClips();
        };
        deck.appendChild(initialCard);

        const ghostCard = document.createElement("div");
        const spec = computeNextGhostSpec(filteredClips, currentSelection);
        applyDeckGhostContent(ghostCard, spec);
        deckGhostCardEl = ghostCard;
        const afterId = spec.originalClip?.clip_id;
        if (!afterId) deck.appendChild(ghostCard);

        if (filteredClips.length === 0) {
            const emptyMsg = document.createElement("div");
            emptyMsg.style.cssText = "padding: 20px 10px; color: #64748b; font-size: 11px; white-space: nowrap;";
            emptyMsg.innerText = t("deckEmpty");
            deck.appendChild(emptyMsg);
            return;
        }

        const deckClipById = new Map();
        filteredClips.forEach(c => {
            if (c && c.clip_id) deckClipById.set(c.clip_id, c);
        });

        filteredClips.forEach(clip => {
            const card = document.createElement("div");
            const isActive = currentSelection === clip.clip_id || (isAutoActive && filteredClips[0]?.clip_id === clip.clip_id);
            const isUpgradeTarget = spec?.kind === "pass2_upgrade" && spec?.upgradeTargetClip?.clip_id === clip.clip_id;
            const isDerivedStack = Boolean(clip.has_pass2 && clip.two_pass_mode === "truncated_x0");
            const flipped = isFlippedPass1(clip);
            const nowDeck = typeof performance !== "undefined" ? performance.now() : Date.now();
            const isDeckFlipAnim = Boolean(clip.has_pass2 && recentDeckFlip && recentDeckFlip.id === clip.clip_id && (nowDeck - recentDeckFlip.at) < 420);
            if (isDeckFlipAnim) recentDeckFlip = null;
            card.className = `minimax-clip-card ${isActive ? "active" : ""}${isUpgradeTarget ? " is-pass2-upgrade-target" : ""}${clip.has_pass2 ? " is-pass2-stack" : ""}${isDerivedStack ? " is-truncated-stack" : ""}${flipped ? " is-flipped-p1" : ""}${isDeckFlipAnim ? " is-flip-animating" : ""}`;

            let frontSurface = card;
            let flipBtn = null;
            if (clip.has_pass2) {
                const backLabel = passStackBackLabel(clip, flipped);
                const flipHint = t(flipped ? "passStackFlipToP2Hint" : "passStackFlipToP1Hint", {
                    res: formatRes(flipped ? (clip.pass2_resolution || clip.resolution) : (clip.pass1_resolution || clip.resolution)) || "?",
                });
                const backCard = document.createElement("button");
                backCard.type = "button";
                backCard.className = "minimax-ios-back-card " + (flipped ? "is-back-p2" : (isDerivedStack ? "is-back-p1 is-derived" : "is-back-p1"));
                backCard.title = `${backLabel} — ${flipHint}`;
                backCard.setAttribute("aria-label", backLabel);
                const backPosterUrl = flipped
                    ? (clip.tail_frame_url || clip.thumbnail_url || "")
                    : (clip.pass1_tail_frame_url || clip.pass1_first_frame_url || clip.tail_frame_url || clip.thumbnail_url || "");
                if (backPosterUrl) {
                    const backImg = document.createElement("img");
                    backImg.src = backPosterUrl;
                    backImg.alt = "";
                    backImg.loading = "lazy";
                    backCard.appendChild(backImg);
                }
                backCard.onclick = (e) => {
                    e.stopPropagation();
                    togglePassFlip(clip);
                };
                backCard.ondblclick = (e) => e.stopPropagation();
                card.appendChild(backCard);

                frontSurface = document.createElement("div");
                frontSurface.className = "minimax-ios-front-surface";
                card.appendChild(frontSurface);

                flipBtn = document.createElement("button");
                flipBtn.type = "button";
                flipBtn.className = "minimax-ios-flip-btn" + (flipped ? " is-flipped-p1" : (isDerivedStack ? " is-derived" : ""));
                flipBtn.innerText = "⇄";
                flipBtn.title = `${backLabel} — ${flipHint}`;
                flipBtn.setAttribute("aria-label", backLabel);
                flipBtn.onclick = (e) => {
                    e.stopPropagation();
                    togglePassFlip(clip);
                };
                flipBtn.ondblclick = (e) => e.stopPropagation();
            }

            // Thumbnail
            const thumbWrap = document.createElement("div");
            thumbWrap.className = "minimax-clip-thumb-wrap";

            const p1PosterUrl = flipped ? (clip.pass1_tail_frame_url || clip.pass1_first_frame_url || "") : "";
            const displayThumbUrl = flipped ? (p1PosterUrl || clip.thumbnail_url || "") : (clip.thumbnail_url || "");
            if (displayThumbUrl) {
                const img = document.createElement("img");
                img.className = "minimax-clip-thumb" + (flipped && !p1PosterUrl ? " is-dimmed" : "");
                img.src = displayThumbUrl;
                img.loading = "lazy";
                img.onerror = () => {
                    thumbWrap.innerHTML = `<div class="minimax-clip-thumb-placeholder">🎬</div>`;
                };
                thumbWrap.appendChild(img);
            } else {
                thumbWrap.innerHTML = `<div class="minimax-clip-thumb-placeholder">🎬</div>`;
            }
            if (flipped && !p1PosterUrl) {
                const p1Overlay = document.createElement("div");
                p1Overlay.className = "minimax-p1-card-overlay" + (isDerivedStack ? " is-derived" : "");
                p1Overlay.innerHTML = `<strong>${escapeHTML(t("passCardP1LatentOverlay"))}</strong><span>${escapeHTML(t("passCardP1DecodeHint"))}</span>`;
                thumbWrap.appendChild(p1Overlay);
            }

            // Hover preview and corner play control
            let stopHoverPreview;
            const hoverVideoUrl = flipped ? clip.pass1_video_url : (clip.has_video ? clip.video_url : "");
            if (clip.has_video && clip.video_url) {
                const playOverlay = document.createElement("button");
                playOverlay.type = "button";
                playOverlay.className = "minimax-clip-play-overlay";
                playOverlay.innerHTML = "▶";
                playOverlay.title = t("deckPlayTitle");
                playOverlay.setAttribute("aria-label", playOverlay.title);
                playOverlay.onclick = (e) => {
                    e.stopPropagation();
                    openVideoModal(clip, currentProject, flipped ? { initialCompareMode: "pass1" } : {});
                };
                thumbWrap.appendChild(playOverlay);

                if (hoverVideoUrl) {
                    // Hover-to-Play dynamic preview (muted, lightweight loop)
                    let hoverVideo = null;
                    let hoverTimer = null;

                    card.addEventListener("mouseenter", () => {
                        hoverTimer = setTimeout(() => {
                            if (!hoverVideo) {
                                hoverVideo = document.createElement("video");
                                hoverVideo.className = "minimax-clip-hover-video";
                                hoverVideo.src = hoverVideoUrl;
                                hoverVideo.muted = true;
                                hoverVideo.loop = true;
                                hoverVideo.playsInline = true;
                                hoverVideo.autoplay = true;
                                const currentVideo = hoverVideo;
                                currentVideo.addEventListener("playing", () => {
                                    if (hoverVideo === currentVideo) card.classList.add("is-previewing");
                                });
                                thumbWrap.appendChild(hoverVideo);
                            }
                            hoverVideo.play().catch(() => {});
                            hoverVideo.style.opacity = "1";
                        }, 180);
                    });

                    stopHoverPreview = () => {
                        card.classList.remove("is-previewing");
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
                    };
                    card.addEventListener("mouseleave", stopHoverPreview);
                }
            }
            card.ondblclick = (e) => {
                e.stopPropagation();
                openVideoModal(clip, currentProject, flipped ? { initialCompareMode: "pass1" } : {});
            };

            if (isActive) {
                const badge = document.createElement("div");
                badge.className = "minimax-clip-active-badge";
                badge.innerText = t(maskRoute ? "maskEditActive" : "deckActiveBadge");
                thumbWrap.appendChild(badge);
            }

            {
                const isUpgradeTarget = spec?.kind === "pass2_upgrade" && spec?.upgradeTargetClip?.clip_id === clip.clip_id;
                const isSplit = !clip.has_pass2 && clip.two_pass_mode === "split_warmup";
                const showUpgradeBadge = isUpgradeTarget && !clip.has_pass2;
                const canClickCompare = Boolean(clip.has_pass2);
                const canClickUpgrade = canQuickUpgradePass2(clip);
                const isInteractiveBadge = canClickCompare || canClickUpgrade;
                const passBadge = document.createElement(isInteractiveBadge ? "button" : "div");
                if (isInteractiveBadge) passBadge.type = "button";
                passBadge.className = "minimax-pass-badge "
                    + (showUpgradeBadge ? "is-upgrading" : (flipped ? "is-pass1" : (clip.has_pass2 ? "is-pass2" : (isSplit ? "is-split" : "is-pass1"))))
                    + (canClickCompare ? " is-clickable" : "")
                    + (canClickUpgrade ? " is-upgrade-action" : "");
                const restingLabel = t(showUpgradeBadge ? "passBadgeUpgrading" : (flipped ? "passBadge1" : (clip.has_pass2 ? "passBadge2" : (isSplit ? "passBadgeSplit" : "passBadge1"))));
                passBadge.innerText = restingLabel;
                passBadge.title = canClickCompare
                    ? t("passStackCompareHint", {
                        p1: formatRes(clip.pass1_resolution || clip.resolution) || "?",
                        p2: formatRes(clip.pass2_resolution || clip.resolution) || "?",
                    })
                    : (canClickUpgrade ? t("passBadgeUpgradeQuickTitle") : clipPassTooltip(clip));
                if (canClickCompare) {
                    passBadge.onclick = (e) => {
                        e.stopPropagation();
                        openVideoModal(clip, currentProject, { initialCompareMode: flipped ? "pass1" : "wipe" });
                    };
                    passBadge.ondblclick = (e) => e.stopPropagation();
                } else if (canClickUpgrade) {
                    passBadge.onclick = (e) => {
                        e.stopPropagation();
                        toggleQuickPass2Upgrade(clip);
                    };
                    passBadge.ondblclick = (e) => e.stopPropagation();
                    if (!showUpgradeBadge) {
                        card.addEventListener("mouseenter", () => {
                            passBadge.innerText = t("passBadgeUpgradeQuick");
                        });
                        card.addEventListener("mouseleave", () => {
                            passBadge.innerText = restingLabel;
                        });
                    }
                }
                thumbWrap.appendChild(passBadge);
                if (isUpgradeTarget) {
                    const ribbon = document.createElement("div");
                    ribbon.className = "minimax-pass-upgrade-ribbon";
                    ribbon.innerText = t(clip.has_pass2 ? "passRerunRibbon" : "passUpgradeRibbon");
                    thumbWrap.appendChild(ribbon);
                }
            }

            // Visual Kept-vs-Discarded Trim Overlay on Deck card thumbnail
            const cutOverlay = document.createElement("div");
            cutOverlay.className = "minimax-deck-cut-overlay";
            cutOverlay.style.display = "none";
            const cutTrack = document.createElement("div");
            cutTrack.className = "minimax-deck-cut-track";
            const cutFill = document.createElement("div");
            cutFill.className = "minimax-deck-cut-fill";
            cutTrack.appendChild(cutFill);
            const cutTick = document.createElement("div");
            cutTick.className = "minimax-deck-cut-tick";
            const cutPill = document.createElement("div");
            cutPill.className = "minimax-deck-cut-pill";
            cutOverlay.appendChild(cutTrack);
            cutOverlay.appendChild(cutTick);
            cutOverlay.appendChild(cutPill);
            thumbWrap.appendChild(cutOverlay);
            deckCardRefs.set(clip.clip_id, {
                card,
                thumbWrap,
                clip,
                scrubVideo: null,
                pendingSeekSec: null,
                cutOverlay,
                cutFill,
                cutTick,
                cutPill,
                stopHoverPreview,
            });
            frontSurface.appendChild(thumbWrap);

            // Delete button on card
            const delBtn = document.createElement("button");
            delBtn.className = "minimax-clip-delete-btn";
            delBtn.innerHTML = "✕";
            delBtn.title = t("deckDeleteTitle");
            delBtn.onclick = async (e) => {
                e.stopPropagation();
                const ok = confirm(t("confirmDeleteClip", { tag: clipName(clip) || clip.clip_id }));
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
                                selectSourceClip("latest", 0);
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

            const titleButton = document.createElement("button");
            titleButton.type = "button";
            titleButton.className = "minimax-clip-title-button";
            const shotName = document.createElement("span");
            shotName.className = "minimax-clip-shot-name";
            shotName.innerText = (clip.import_info ? "📥 " : "") + (clipName(clip) || t("shotFallback"));
            const version = versionLabel(clip);
            if (version) shotName.innerText += ` · ${version}`;
            titleButton.title = `${shotName.innerText}\n${t("renameClip")}`;
            const pencil = document.createElement("span");
            pencil.className = "minimax-clip-title-pencil";
            pencil.textContent = "✎";
            pencil.setAttribute("aria-hidden", "true");
            titleButton.setAttribute("aria-label", `${t("renameClip")} · ${shotName.innerText}`);
            titleButton.appendChild(shotName);
            titleButton.appendChild(pencil);
            titleButton.onclick = (e) => {
                e.stopPropagation();
                const stage = canvasStage.getBoundingClientRect();
                const title = titleButton.getBoundingClientRect();
                const scaleX = canvasStage.clientWidth / stage.width;
                openClipNameEditor(clip, currentProject, titleButton, {
                    x: (title.left - stage.left) * scaleX,
                    y: (title.top - stage.top) * canvasStage.clientHeight / stage.height,
                    width: title.width * scaleX,
                });
            };
            titleButton.ondblclick = (e) => e.stopPropagation();
            deckCardRefs.get(clip.clip_id).titleButton = titleButton;
            body.appendChild(titleButton);

            // Metrics
            const metrics = document.createElement("div");
            metrics.className = "minimax-clip-metrics with-details";
            const deckResTag = flipped
                ? (formatRes(clip.pass1_resolution || clip.resolution) || "")
                : formatResTag(clip);
            metrics.innerHTML = `<span>${escapeHTML(t("deckFramesUnit", { frames: clip.frames || 124 }))}</span><span>${escapeHTML(clip.duration_seconds || 5.2)}s</span>${deckResTag ? `<span class="minimax-clip-res-tag${clip.has_pass2 && !flipped ? " is-pass2" : ""}">${escapeHTML(deckResTag)}</span>` : ""}`;
            const detailsBtn = document.createElement("button");
            detailsBtn.type = "button";
            detailsBtn.className = "minimax-clip-detail-btn";
            detailsBtn.textContent = t("canvasBtnDetail");
            detailsBtn.onclick = (e) => {
                e.stopPropagation();
                openVideoModal(clip, currentProject);
            };
            detailsBtn.ondblclick = (e) => e.stopPropagation();
            metrics.appendChild(detailsBtn);
            body.appendChild(metrics);

            if (!maskRoute && bridgeSuccessors.has(clip.clip_id)) {
                const bridgeBtn = document.createElement("button");
                bridgeBtn.type = "button";
                bridgeBtn.className = "minimax-modal-branch-btn minimax-clip-bridge-btn";
                bridgeBtn.innerText = t("bridgeLabel");
                bridgeBtn.onclick = (e) => {
                    e.stopPropagation();
                    openBridgeShortcut(clip, currentProject);
                };
                bridgeBtn.ondblclick = (e) => e.stopPropagation();
                body.appendChild(bridgeBtn);
            }

            if (repaintLabels.has(clip.clip_id)) {
                const source = document.createElement("div");
                source.className = "minimax-clip-lineage minimax-repaint-source";
                source.textContent = "◆ " + repaintLabels.get(clip.clip_id);
                source.title = source.textContent;
                body.appendChild(source);
            }
            // Lineage / Parent
            if (clip.parent_clip_id) {
                const lineage = document.createElement("div");
                lineage.className = "minimax-clip-lineage";
                if (clip.link_type === "scene_cut") {
                    const pClip = deckClipById.get(clip.parent_clip_id);
                    const pLabel = clipName(pClip) || clip.parent_clip_id.slice(-8);
                    lineage.innerHTML = `<span class="minimax-clip-lineage-scenecut">${escapeHTML(t("deckSceneCutFrom", { id: pLabel }))}</span>`;
                } else {
                    let cutTagHtml = "";
                    if (clip.parent_end_frames != null && Number(clip.parent_end_frames) > 0) {
                        const pClip = deckClipById.get(clip.parent_clip_id);
                        const pFull = Number(pClip?.latent_frames || pClip?.frames || 0);
                        const pEnd = Number(clip.parent_end_frames);
                        if (!pFull || pEnd < pFull) {
                            const pPrefix = Math.max(0, Number(pClip?.minimax_prefix_frames || 0));
                            const pFps = Number(pClip?.fps) > 0 ? Number(pClip.fps) : 24;
                            const cutSec = Math.max(0.1, (pEnd - pPrefix) / pFps);
                            cutTagHtml = `<span class="minimax-clip-lineage-cut">✂️ ${cutSec.toFixed(1)}s</span>`;
                        }
                    }
                    lineage.innerHTML = `${escapeHTML(t("deckDerivedFrom", { id: clip.parent_clip_id.slice(-8) }))}${cutTagHtml}`;
                }
                lineage.title = t("deckParentTitle", { id: clip.parent_clip_id });
                body.appendChild(lineage);
            }

            frontSurface.appendChild(body);
            if (flipBtn) card.appendChild(flipBtn);

            // Click to select
            card.onclick = () => {
                if (selectVersionRoute(clip, currentProject)) return;
                selectSourceClip(clip.clip_id);
                updateSelectionDisplay(clipSelectionLabel(clip));
                loadClips();
            };

            deck.appendChild(card);
            if (clip.clip_id === afterId) deck.appendChild(ghostCard);
        });
        if (pendingFocusGhost) {
            pendingFocusGhost = false;
            ghostCard.scrollIntoView?.({ behavior: "smooth", block: "nearest", inline: "center" });
        }

        // Apply active mid-clip cut overlay & scrub preview immediately after Deck cards mount
        if (activeScrubClip && activeCutPoints.length >= 2) {
            const rawCut = Number(branchCutWidget?.value || 0);
            const maxIdx = activeCutPoints.length - 1;
            if (rawCut > 0 && rawCut < activeCutPoints[maxIdx].bodyFrames) {
                const matchPt = activeCutPoints.slice(0, maxIdx).reduce((best, p) =>
                    Math.abs(p.bodyFrames - rawCut) < Math.abs(best.bodyFrames - rawCut) ? p : best
                );
                syncDeckScrubPreview(activeScrubClip, matchPt, activeCutPoints[maxIdx].bodyFrames);
            }
        }
    }

    function renderTree(filteredClips, currentSelection, currentProject, bridge) {
        const previousEdit = treeScene?.ghostSpec?.kind === "mask_edit"
            ? treeScene.ghostSpec.originalClip.clip_id : null;
        const keepCamera = keepRouteInView;
        keepRouteInView = false;
        stopCanvasHoverVideo();

        if (!filteredClips || filteredClips.length === 0) {
            const gEmpty = buildGhostCanvasState([], [], 0, [], currentSelection);
            syncMaskControls(gEmpty.ghostSpec, treeContainer);
            treeScene = {
                placed: [], edges: [], projectName: currentProject, currentSelection,
                latestActiveId: null, customStartId: "", hasValidCustomStart: false,
                pathIds: new Set(), exportRangeIds: new Set(),
                ghostSpec: gEmpty.ghostSpec, ghostNode: gEmpty.ghostNode, ghostEdge: gEmpty.ghostEdge,
                ghostRejoinEdge: gEmpty.ghostRejoinEdge,
                _ghostLayoutMeta: { placed: [], edges: [], totalRows: 0, clips: [], selection: currentSelection },
            };
            node._minimaxTreeScene = treeScene;
            node._minimaxHitTestTree = hitTestCanvas;
            node._minimaxGetCanvasSnapRange = getCameraSnapRange;
            node._minimaxGetCanvasSafeInsets = getCanvasSafeInsets;
            treeEmptyOverlay.style.display = "none";
            if (pendingFocusGhost) {
                pendingFocusGhost = false;
                if (!hasInitializedCam || lastCamProject !== currentProject) {
                    hasInitializedCam = true;
                    lastCamProject = currentProject;
                    focusCanvasOnGhost(false);
                } else {
                    focusCanvasOnGhost(true);
                }
            } else if (!hasInitializedCam || lastCamProject !== currentProject) {
                hasInitializedCam = true;
                lastCamProject = currentProject;
                centerCanvasOnActive(false);
            } else {
                requestCanvasDraw();
            }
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
        const routeById = new Map(lastLoadedClips.map(c => [c.clip_id, c]));
        const originalPath = traceClipPath(routeById, latestActiveId);
        const selectedParents = new Map();
        const routePath = traceClipPath(routeById, latestActiveId, activeMergeChoices);
        for (const [i, clip] of routePath.entries()) {
            if (i > 0) selectedParents.set(clip.clip_id, routePath[i - 1].clip_id);
            const item = clipMap.get(clip.clip_id);
            if (!item) continue;
            pathIds.add(item.id);
            pathNodes.push(item);
        }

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

        // Stable chronological order: newer standalone roots at top by default (toggleable via rootSortDesc),
        // while keeping child branches in deterministic chronological order.
        function compareChronologicalAsc(a, b) {
            const ta = String(a.clip.created_at || "");
            const tb = String(b.clip.created_at || "");
            const cmp = ta.localeCompare(tb);
            if (cmp !== 0) return cmp;
            return String(a.id || "").localeCompare(String(b.id || ""));
        }
        // Keep repaints beside their source without creating playback edges.
        const sources = new Map();
        function sortTakes(items, descending = false) {
            if (items.length < 2) return;
            for (const item of items) {
                const chain = [item];
                const seen = new Set(chain);
                for (let take = item; take.clip.mask_original_clip_id;) {
                    const source = clipMap.get(take.clip.mask_original_clip_id);
                    if (!source || source.parent !== item.parent || seen.has(source)) break;
                    chain.push(source);
                    seen.add(source);
                    take = source;
                }
                sources.set(item, chain.reverse());
            }
            items.sort((a, b) => {
                const left = sources.get(a), right = sources.get(b);
                for (let i = 0; i < Math.min(left.length, right.length); i++) {
                    if (left[i] === right[i]) continue;
                    // Newest retake first, but a source always precedes its own edits.
                    return (i || descending) ? compareChronologicalAsc(right[i], left[i])
                        : compareChronologicalAsc(left[i], right[i]);
                }
                return left.length - right.length;
            });
        }
        sortTakes(roots, rootSortDesc);
        clipMap.forEach(item => sortTakes(item.children));

        // The shared node is laid out under its original parent, even when the alternate route is selected.
        const layoutPathIds = new Set([...pathIds, ...originalPath.map(c => c.clip_id)]);
        for (const shared of originalPath) {
            for (const id of shared.merge_parent_clip_ids || []) layoutPathIds.add(id);
        }
        const bridgePathIds = new Set(traceClipPath(routeById, bridge?.rejoin_clip_id).map(c => c.clip_id));
        const pendingEdit = maskRoute ? computeNextGhostSpec(filteredClips, currentSelection).originalClip : null;
        if (pendingEdit) {
            for (const clip of traceClipPath(routeById, pendingEdit.clip_id)) bridgePathIds.add(clip.clip_id);
            for (const clip of maskNeighbors(pendingEdit).successors) bridgePathIds.add(clip.clip_id);
        }
        for (const id of bridgePathIds) layoutPathIds.add(id);
        const visibleRoots = focusPathOnly && pathIds.size > 0
            ? roots.filter(r => layoutPathIds.has(r.id))
            : roots;

        const placed = [];
        const edges = [];

        function getVisibleChildren(item) {
            if (focusPathOnly && pathIds.size > 0) {
                return item.children.filter(ch => layoutPathIds.has(ch.id));
            }
            if (collapsedNodes.has(item.id)) return item.children.filter(ch => bridgePathIds.has(ch.id));
            return item.children;
        }

        // Reserve the next edit slot after saved versions, never between a
        // newly completed take and the shot it came from.
        const editItem = pendingEdit && clipMap.get(pendingEdit.clip_id);
        let reserveAfter = editItem;
        if (editItem) {
            const siblings = editItem.parent ? getVisibleChildren(editItem.parent) : visibleRoots;
            for (const sibling of siblings) {
                if (sources.get(sibling)?.includes(editItem)) reserveAfter = sibling;
            }
        }

        function layoutSubtree(item, col, startRow) {
            const x = TREE_PAD_X + col * (TREE_CARD_W + TREE_COL_GAP);
            const y = TREE_PAD_Y + startRow * (TREE_CARD_H + TREE_ROW_GAP);
            const entry = { item, col, row: startRow, x, y, descCount: countDescendants(item) };
            placed.push(entry);

            const children = getVisibleChildren(item);
            const reserve = item === reserveAfter ? 1 : 0;
            if (children.length === 0) return startRow + 1 + reserve;

            let cursorRow = startRow;
            children.forEach(ch => {
                const childStart = cursorRow;
                cursorRow = layoutSubtree(ch, col + 1, childStart);
                let cutSec = null;
                if (ch.clip && ch.clip.parent_end_frames != null) {
                    const pEndFrames = Number(ch.clip.parent_end_frames);
                    const pFullFrames = Number(item.clip?.latent_frames || item.clip?.frames || 0);
                    if (pEndFrames > 0 && (!pFullFrames || pEndFrames < pFullFrames)) {
                        const pPrefix = Math.max(0, Number(item.clip?.minimax_prefix_frames || 0));
                        const pFps = Number(item.clip?.fps) > 0 ? Number(item.clip.fps) : 24;
                        cutSec = Math.max(0.1, (pEndFrames - pPrefix) / pFps);
                    }
                }
                edges.push({
                    from: entry,
                    toId: ch.id,
                    toX: TREE_PAD_X + (col + 1) * (TREE_CARD_W + TREE_COL_GAP),
                    toY: TREE_PAD_Y + childStart * (TREE_CARD_H + TREE_ROW_GAP),
                    inPath: selectedParents.get(ch.id) === item.id && exportRangeIds.has(item.id) && exportRangeIds.has(ch.id),
                    isSceneCut: ch.clip?.link_type === "scene_cut",
                    cutSec,
                });
            });
            return cursorRow + reserve;
        }

        let totalRows = 0;
        visibleRoots.forEach(rootItem => {
            totalRows = layoutSubtree(rootItem, 0, totalRows);
        });

        const placedById = new Map(placed.map(entry => [entry.item.id, entry]));
        const mergeEdgeKeys = new Set();
        for (const to of placed) {
            for (const parentId of to.item.clip.merge_parent_clip_ids || []) {
                const from = placedById.get(parentId);
                if (!from) continue;
                mergeEdgeKeys.add(`${parentId}->${to.item.id}`);
                edges.push({
                    from, toId: to.item.id, toX: to.x, toY: to.y, isMerge: true,
                    inPath: selectedParents.get(to.item.id) === parentId && exportRangeIds.has(parentId) && exportRangeIds.has(to.item.id),
                });
            }
        }
        for (const from of placed) {
            const rejoinId = from.item.clip.bridge_rejoin_clip_id;
            if (!rejoinId || from.item.clip.bridge_original_clip_id) continue;
            if (mergeEdgeKeys.has(`${from.item.id}->${rejoinId}`)) continue;
            const to = placedById.get(rejoinId);
            if (!to) continue;
            edges.push({
                from, toId: to.item.id, toX: to.x, toY: to.y, isTailLink: true, inPath: false,
            });
        }

        const exportOrderMap = new Map();
        rangeNodes.forEach((rn, idx) => exportOrderMap.set(rn.id, idx + 1));

        const gPopulated = buildGhostCanvasState(placed, edges, totalRows, filteredClips, currentSelection);

        treeScene = {
            placed: gPopulated.placed,
            edges: gPopulated.edges,
            projectName: currentProject,
            currentSelection,
            latestActiveId,
            customStartId,
            hasValidCustomStart,
            pathIds,
            exportRangeIds,
            exportOrderMap,
            ghostSpec: gPopulated.ghostSpec,
            ghostNode: gPopulated.ghostNode,
            ghostEdge: gPopulated.ghostEdge,
            ghostRejoinEdge: gPopulated.ghostRejoinEdge,
            repaintMarkers: gPopulated.repaintMarkers,
            activeRepaintSource: curr?.clip.mask_original_clip_id,
            _ghostLayoutMeta: { placed, edges, totalRows, clips: filteredClips, selection: currentSelection },
        };
        syncMaskControls(gPopulated.ghostSpec, treeContainer);
        node._minimaxTreeScene = treeScene;
        node._minimaxHitTestTree = hitTestCanvas;
        node._minimaxGetCanvasSnapRange = getCameraSnapRange;
        node._minimaxGetCanvasSafeInsets = getCanvasSafeInsets;

        if (activeNameEditor) {
            requestCanvasDraw();
            return;
        }
        // Keep the original and pending take in view together when the source changes.
        const original = pendingEdit && placedById.get(pendingEdit.clip_id);
        if (original && (pendingFocusGhost || previousEdit !== original.item.id || lastCamProject !== currentProject)) {
            pendingFocusGhost = false;
            hasInitializedCam = true;
            lastCamProject = currentProject;
            const { w, h } = getCanvasCssSize();
            const { top, bottom } = getCanvasSafeInsets();
            const pairHeight = Math.min(treeScene.ghostNode.y - original.y + TREE_CARD_H,
                                        2 * TREE_CARD_H + TREE_ROW_GAP);
            const zoom = Math.max(0.35, Math.min(treeZoom, (h - top - bottom) / pairHeight));
            const bounds = getCameraSnapRange(zoom);
            const x = w / 2 - (original.x + TREE_CARD_W / 2) * zoom;
            const y = (h + top - bottom) / 2 - (original.y + pairHeight / 2) * zoom;
            animateCameraTo(Math.max(bounds.minX, Math.min(bounds.maxX, x)),
                Math.max(bounds.minY, Math.min(bounds.maxY, y)), zoom, 210);
            return;
        }
        if (pendingFocusGhost) {
            pendingFocusGhost = false;
            if (!hasInitializedCam || lastCamProject !== currentProject) {
                hasInitializedCam = true;
                lastCamProject = currentProject;
                focusCanvasOnGhost(false);
            } else {
                focusCanvasOnGhost(true);
            }
        } else if (!hasInitializedCam || lastCamProject !== currentProject) {
            hasInitializedCam = true;
            lastCamProject = currentProject;
            centerCanvasOnActive(false);
        } else if (keepCamera) {
            clampCamera();
            requestCanvasDraw();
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
            closeClipNameEditor();
            if (bridgeWidget) bridgeWidget.value = "";
            if (exportReplacementWidget) exportReplacementWidget.value = "";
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
    node._minimaxSyncMaskRoute = () => {
        if (!disposed && maskWiring !== pickerMaskWiring(node)) loadClips();
    };
    node._minimaxSyncTwoPassStage = () => {
        if (!disposed && hasTwoPass !== pickerHasTwoPass(node)) {
            syncToolbarState();
            refreshGhostPreview();
            requestCanvasDraw();
        }
    };
    api.addEventListener("graphChanged", node._minimaxSyncMaskRoute);
    api.addEventListener("graphChanged", node._minimaxSyncTwoPassStage);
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
        api.removeEventListener("graphChanged", node._minimaxSyncMaskRoute);
        api.removeEventListener("graphChanged", node._minimaxSyncTwoPassStage);
        closeClipNameEditor();
        stopCameraPhysics();
        stopTailEdgePan();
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
