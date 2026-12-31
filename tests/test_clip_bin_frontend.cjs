// Exercise actual gallery/modal rendering with hostile metadata, without ComfyUI.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const TREE_POSTER_HEIGHT = 118;
const TREE_TITLE_HEIGHT = 28;
const TREE_CARD_WIDTH = 224;
const TREE_CARD_HEIGHT = 172;
const elements = [];
const htmlWrites = [];
class Element {
    constructor(tag) {
        this.tag = tag;
        this.children = [];
        this.style = {};
        this._dataset = {};
        const added = new Set();
        this.classList = {
            add: name => added.add(name),
            remove: name => added.delete(name),
            contains: name => added.has(name) || this.className?.split(/\s+/).includes(name),
            toggle: (name, force) => {
                const has = added.has(name) || Boolean(this.className?.split(/\s+/).includes(name));
                const next = force === undefined ? !has : Boolean(force);
                if (next) added.add(name); else added.delete(name);
                return next;
            },
        };
        elements.push(this);
    }
    get dataset() { return this._dataset; }
    set innerHTML(value) { htmlWrites.push(value); this.children = []; }
    appendChild(child) { this.children.push(child); child.parentNode = this; }
    addEventListener(type, fn) {
        this._listeners = this._listeners || {};
        (this._listeners[type] = this._listeners[type] || []).push(fn);
    }
    dispatch(type, evt = {}) {
        for (const fn of (this._listeners?.[type] || [])) fn(evt);
    }
    setAttribute(name, value) { this[name] = value; }
    contains(element) { return element === this || this.children.some(child => child.contains(element)); }
    querySelector() { return new Element('placeholder'); }
    querySelectorAll() { return []; }
    remove() {
        const siblings = this.parentNode?.children;
        const index = siblings?.indexOf(this);
        if (index >= 0) siblings.splice(index, 1);
        this.parentNode = null;
    }
    play() {
        this.paused = false;
        this.dispatch('playing');
        return Promise.resolve();
    }
    pause() { this.paused = true; }
}

(async () => {
    const hostile = '<img src=x onerror="globalThis.pwned=true"> & \'quoted\'';
    const clip1 = { clip_id: 'shot1_id', shot_tag: 'Shot 1', prompt: hostile, parent_clip_id: '',
        created_at: '2026-09-08 12:00:00', frames: 124, duration_seconds: 5.16, fps: 24,
        rating: 4, has_video: true, video_url: '/view?filename=shot1.mp4' };
    const clip2 = { clip_id: hostile, shot_tag: hostile, prompt: hostile, parent_clip_id: 'shot1_id',
        video_shape: [1, 24, 37, 48, 84], resolution: [672, 384],
        created_at: hostile, frames: hostile, duration_seconds: hostile, fps: hostile,
        rating: 3, has_video: true, video_url: '/view?filename=video.mp4' };
    let clips = [{ ...clip1, has_video: false, video_url: '' }, clip2];
    let renameRequest;
    const timers = [];
    const listeners = new Map();
    let currentLocale = 'zh';
    const context = vm.createContext({
        document: { createElement: tag => new Element(tag), getElementById: () => null,
            head: new Element('head'), body: new Element('body') },
        window: { addEventListener() {}, removeEventListener() {} },
        app: {
            registerExtension(e) { this.extension = e; },
            extensionManager: { setting: { get: (k) => (k === 'Comfy.Locale' ? currentLocale : null) } },
        },
        api: { fetchApi: async (url, opts) => {
            if (url === '/minimax/clip_bin/rename') {
                renameRequest = JSON.parse(opts.body);
                const display_name = renameRequest.display_name.trim();
                clips = clips.map(c => c.clip_id === renameRequest.clip_id ? { ...c, display_name } : c);
                return { ok: true, json: async () => ({ success: true, display_name }) };
            }
            return { ok: true, json: async () => ({ clips }) };
        },
            addEventListener: (key, fn) => listeners.set(key, fn),
            removeEventListener: key => listeners.delete(key) },
        setTimeout: fn => { timers.push(fn); return timers.length; }, clearTimeout() {},
        URL, console, encodeURIComponent,
    });
    const source = fs.readFileSync(path.join(__dirname, '../web/clip_bin_picker.js'), 'utf8')
        .replace(/^import .*;\r?\n/gm, '')
        .replaceAll('import.meta.url', '"https://localhost/extensions/clip_bin_picker.js"');
    vm.runInContext(source, context);
    class OldTree {
        outputs = Array.from({length: 7}, (_, i) => ({name: String(i), links: [i]}));
        addOutput(name, type) { this.outputs.push({name, type}); }
    }
    await context.app.extension.beforeRegisterNodeDef(OldTree, {name: 'MiniMaxClipBinTreePicker'});
    const restored = new OldTree();
    const oldSlots = restored.outputs.slice();
    restored.onConfigure();
    restored.onConfigure();
    assert.deepEqual(restored.outputs, [
        ...oldSlots,
        {name: 'video_frames', type: 'IMAGE'},
        {name: 'pass2_latent', type: 'LATENT'},
    ]);
    for (const [edge, picture, canvas] of [
        [0, [432, 768], [1344, 768]],
        [-1, [1088, 1934], [1088, 1920]],
        [1280, [736, 1308], [736, 1280]],
    ]) {
        const size = context.importDimensions(1080, 1920, edge, [1344, 768]);
        assert.deepEqual([...size.picture], picture);
        assert.deepEqual([...size.canvas], canvas);
    }
    const graph = {
        1: {class_type: 'VAELoader', inputs: {vae_name: 'video'}},
        2: {class_type: 'VAELoader', inputs: {vae_name: 'audio'}},
        3: {class_type: 'MiniMaxClipBinTreePicker', inputs: {video_vae: ['1', 0], audio_vae: ['2', 0]}},
        4: {class_type: 'KSampler', inputs: {latent_image: ['3', 0]}},
        5: {class_type: 'MiniMaxClipBinSaver', inputs: {latent: ['4', 0]}},
    };
    const isolated = context.buildImportPrompt(graph, 3, {project: 'A', parent: 'clip1'});
    assert.deepEqual(Object.keys(isolated), ['1', '2', 'minimax_import']);
    assert.equal(isolated.minimax_import.inputs.parent, 'clip1');
    assert.throws(() => context.buildImportPrompt(graph, 4, {}));
    const longTitle = 'S03_SH02 小巷深处的那扇门 · 第二版';
    const textMetrics = { measureText: text => ({ width: Array.from(text).length * 8 }) };
    assert.match(context.fitClipTitle(textMetrics, longTitle, 128), /^S03.*….*第二版$/,
        'the compressed title preserves both the storyboard number and revision');

    async function drainTimers() {
        await new Promise(resolve => setImmediate(resolve));
        while (timers.length > 0) {
            await timers.shift()();
            await new Promise(resolve => setImmediate(resolve));
        }
    }

    // Test 1: Deck View with MiniMaxClipBinPicker
    const node = { id: 1, size: [520, 380], addDOMWidget() {}, widgets: [
        { name: 'project_name', value: hostile }, { name: 'mode', value: 'Auto (首段全新 / 后续自动接力)' },
        { name: 'clip_selection', value: hostile }, { name: 'filter_rating', value: 'All (1-5 ⭐)' },
        { name: 'custom_clip_path', value: '' }, { name: 'view_mode', value: 'Deck (卡片流)' },
    ] };
    context.setupClipBinPickerWidget(node);
    // Verify native dropdown/input widgets are hidden so the visual control bar replaces them
    for (const w of node.widgets) {
        assert.equal(w.type, 'hidden', `native widget ${w.name} should be hidden`);
    }
    const strictBtn = elements.find(e => e.className?.includes('minimax-seg-btn') && e.dataset?.modeKey === 'strict');
    assert.ok(strictBtn, 'mode segmented button renders');
    strictBtn.onclick({ stopPropagation() {} });
    assert.ok(node.widgets.find(w => w.name === 'mode').value.startsWith('Strict Chaining'), 'mode pill updates mode widget');
    const star4Btn = elements.find(e => e.className?.includes('minimax-filter-chip') && e.dataset?.ratingKey === '4');
    assert.ok(star4Btn, 'star filter chip renders');
    star4Btn.onclick({ stopPropagation() {} });
    assert.ok(node.widgets.find(w => w.name === 'filter_rating').value.includes('⭐⭐⭐⭐'), 'rating chip updates filter_rating widget');
    // Reset rating back to All so both hostile clips render for XSS verification
    const starAllBtn = elements.find(e => e.className?.includes('minimax-filter-chip') && e.dataset?.ratingKey === 'all');
    starAllBtn.onclick({ stopPropagation() {} });
    await drainTimers();
    const cornerPlay = elements.find(e => e.className === 'minimax-clip-play-overlay');
    assert.ok(cornerPlay, 'gallery renders the corner video control');
    const videoCard = cornerPlay.parentNode.parentNode;
    videoCard.dispatch('mouseenter');
    await drainTimers();
    assert.ok(videoCard.classList.contains('is-previewing'), 'gallery dims controls only when playback starts');
    videoCard.dispatch('mouseleave');
    await drainTimers();
    assert.ok(!videoCard.classList.contains('is-previewing'), 'gallery returns controls to normal after playback');
    const details = elements.find(e => e.className?.includes('minimax-clip-detail-btn'));
    assert.ok(details, 'gallery details are available without a video preview');
    const videoDetails = videoCard.children.flatMap(child => child.children).flatMap(row => row.children)
        .find(button => button.className === 'minimax-clip-detail-btn');
    assert.ok(videoDetails, 'a video card also offers direct details');
    const stage = elements.find(e => e.className === 'minimax-canvas-stage');
    stage.clientWidth = 780;
    stage.clientHeight = 560;
    stage.getBoundingClientRect = () => ({ left: 0, top: 0, width: 780, height: 560 });
    const editGalleryTitle = (name) => {
        const title = elements.findLast(e => e.className === 'minimax-clip-title-button' && e.children[0].innerText === name);
        title.getBoundingClientRect = () => ({ left: 80, top: 80, width: 186 });
        title.onclick({ stopPropagation() {} });
        return stage.children.find(e => e.className === 'minimax-clip-name-editor');
    };
    const form = editGalleryTitle('Shot 1');
    const nameInput = form.children.find(e => e.tag === 'input');
    assert.equal(form.style.width, '186px', 'the gallery editor fits its title row');
    assert.equal(nameInput.value, 'Shot 1', 'clicking the name edits the legacy shot tag in place');
    assert.ok(!elements.some(e => e.className === 'minimax-modal-meta'), 'renaming does not open details');
    const newName = `S03_SH02 ${hostile}`;
    nameInput.value = ` ${newName} `;
    await form.onsubmit({ preventDefault() {} });
    await drainTimers();
    assert.deepEqual(renameRequest, { project: hostile, clip_id: 'shot1_id', display_name: ` ${newName} ` });
    assert.equal(node.widgets.find(w => w.name === 'clip_selection').value, hostile, 'renaming preserves the selected clip');
    const gallerySearch = elements.find(e => e.className?.includes('minimax-rail-search'));
    for (const query of ['s03_sh02', 'shot 1']) {
        const before = elements.length;
        gallerySearch.value = query;
        gallerySearch.dispatch('input');
        await drainTimers();
        assert.ok(elements.slice(before).some(e => e.className === 'minimax-clip-shot-name' && e.innerText === newName),
            'gallery shows the new name and can find the clip under either name');
    }
    const canceled = editGalleryTitle(newName);
    canceled.children[0].value = 'Canceled name';
    canceled.dispatch('keydown', { key: 'Escape', stopPropagation() {}, preventDefault() {} });
    assert.equal(canceled.parentNode, null, 'Escape closes the editor');
    assert.equal(renameRequest.display_name, ` ${newName} `, 'Escape does not submit the draft');
    const resetForm = editGalleryTitle(newName);
    resetForm.children[0].value = '';
    const beforeReset = elements.length;
    await resetForm.onsubmit({ preventDefault() {} });
    await drainTimers();
    assert.ok(elements.slice(beforeReset).some(e => e.className === 'minimax-clip-shot-name' && e.innerText === 'Shot 1'),
        'clearing the custom name restores the original title');

    const beforeDetails = htmlWrites.length;
    videoDetails.onclick({ stopPropagation() {} });
    const resolution = elements.find(e => e.className === 'value minimax-modal-resolution');
    assert.equal(resolution.textContent, '1344 × 768');
    const detailVideo = elements.find(e => e.className === 'minimax-modal-video');
    detailVideo.videoWidth = 1080;
    detailVideo.videoHeight = 1920;
    detailVideo.dispatch('loadedmetadata');
    assert.equal(resolution.textContent, '1080 × 1920');
    assert.ok(elements.find(e => e.className === 'minimax-modal-video'), 'Details opens the video and information together');
    const renderedDetails = htmlWrites.slice(beforeDetails).find(value => value.includes('prompt-content'));
    assert.ok(!renderedDetails.includes('尾部补帧'), 'no invented padding for clips without import metadata');
    assert.ok(renderedDetails, 'one Details click renders the prompt');
    assert.ok(renderedDetails.indexOf('prompt-content') < renderedDetails.indexOf('minimax-modal-clip-id'),
        'the prompt appears before technical metadata');
    for (const value of htmlWrites) {
        assert.ok(!value.includes('<img'), 'metadata must never become an HTML image element');
        assert.ok(!value.includes(hostile), 'metadata must be escaped in every HTML sink');
    }
    assert.ok(htmlWrites.some(value => value.includes('&lt;img')), 'hostile text remains visible as text');
    assert.equal(context.pwned, undefined);
    const initialCard = elements.find(e => e.className?.includes('initial-card'));
    initialCard.onclick();
    assert.equal(node.widgets.find(w => w.name === 'clip_selection').value, 'initial');
    await drainTimers();
    assert.equal(listeners.size, 3);
    node.onRemoved();
    await drainTimers();
    assert.equal(listeners.size, 0, 'deleted nodes release API subscriptions');
    clips = [clip1, clip2];

    // Test 2: Tree View with MiniMaxClipBinTreePicker
    const beforeCount = elements.length;
    const maskLocks = {name: 'mask_locks', value: ''};
    const treeNode = { id: 2, type: 'MiniMaxClipBinTreePicker', size: [680, 440], addDOMWidget() {}, setSize() {}, widgets: [
        maskLocks,
        { name: 'project_name', value: hostile }, { name: 'mode', value: 'Auto (首段全新 / 后续自动接力)' },
        { name: 'clip_selection', value: hostile }, { name: 'filter_rating', value: 'All' },
        { name: 'view_mode', value: 'Tree (关系树)' },
    ] };
    context.setupClipBinPickerWidget(treeNode);
    await drainTimers();
    const treeEls = elements.slice(beforeCount);
    assert.ok(treeEls.some(e => e.className === 'minimax-tree-canvas'), 'tree renders on dedicated 2D canvas');
    assert.ok(treeNode._minimaxTreeScene && treeNode._minimaxTreeScene.placed.length === 2, 'canvas scene places both clips');
    const firstCard = treeNode._minimaxTreeScene.placed[0];
    for (const x of [firstCard.x + 2, firstCard.x + TREE_CARD_WIDTH - 2]) {
        const titleHit = treeNode._minimaxHitTestTree(x, firstCard.y + TREE_POSTER_HEIGHT + TREE_TITLE_HEIGHT / 2);
        assert.equal(titleHit?.kind, 'rename', 'the full title row under the preview offers direct rename');
    }
    const topOfPoster = treeNode._minimaxHitTestTree(firstCard.x + 20, firstCard.y + 20);
    assert.equal(topOfPoster?.kind, 'card', 'the preview no longer contains the rename target');
    const cardHit = treeNode._minimaxHitTestTree(firstCard.x + 50, firstCard.y + 40);
    assert.equal(cardHit?.kind, 'card', 'canvas hitTest detects card body');
    const starHit = treeNode._minimaxHitTestTree(firstCard.x + 15, firstCard.y + TREE_CARD_HEIGHT - 18);
    assert.equal(starHit?.kind, 'star', 'canvas hitTest detects star rating');
    assert.equal(starHit?.star, 1, 'canvas hitTest identifies star index');
    const treeCanvas = treeEls.find(e => e.className === 'minimax-tree-canvas');
    treeCanvas.dispatch('keydown', { key: 'F2' });
    const treeEditor = elements.findLast(e => e.className === 'minimax-clip-name-editor');
    assert.equal(treeEditor.children[0].value, hostile, 'F2 starts editing the selected tree clip');
    treeEditor.children[0].value = 'Tree take';
    await treeEditor.onsubmit({ preventDefault() {} });
    assert.ok(treeNode._minimaxTreeScene.placed.some(entry => entry.item.clip.display_name === 'Tree take'));
    assert.equal(treeNode.widgets.find(w => w.name === 'clip_selection').value, hostile, 'tree rename preserves the source clip');
    const initSegBtn = treeEls.find(e => e.className?.includes('minimax-seg-btn') && e.dataset?.modeKey === 'initial');
    const autoSegBtn = treeEls.find(e => e.className?.includes('minimax-seg-btn') && e.dataset?.modeKey === 'auto');
    const exportBtn = treeEls.find(e => e.className === 'minimax-export-only-btn');
    assert.ok(exportBtn, 'export-only button renders in footer');
    assert.equal(exportBtn.disabled, false, 'export-only button enabled when clip selected');
    assert.ok(exportBtn.innerText.includes('段'), 'export-only button displays clip count');
    initSegBtn.onclick({ stopPropagation() {} });
    assert.equal(treeNode.widgets.find(w => w.name === 'clip_selection').value, 'initial', 'initial pill starts without context');
    await drainTimers();
    assert.equal(exportBtn.disabled, true, 'export-only button disabled in initial mode');
    autoSegBtn.onclick({ stopPropagation() {} });
    assert.equal(treeNode.widgets.find(w => w.name === 'clip_selection').value, 'latest', 'auto pill switches back to latest');
    await drainTimers();
    assert.equal(exportBtn.disabled, false, 'export-only button re-enabled in latest mode');
    const maskBtn = treeEls.find(e => e.dataset?.modeKey === 'mask');
    assert.ok(maskBtn && maskBtn.style.display !== 'none');
    assert.match(maskBtn.innerText, /遮罩重绘/);
    assert.equal(maskBtn.parentNode.children[1], maskBtn);
    const treeMode = treeNode.widgets.find(w => w.name === 'mode');
    maskBtn.onclick();
    assert.match(treeMode.value, /^Auto/, 'missing mask inputs cannot arm generation');
    const applier = {
        id: 3, type: 'MiniMaxPrefixCacheApplier',
        inputs: [{name: 'context_latent', link: 1}, {name: 'target_latent', link: 2}, {name: 'mask', link: 3}],
    };
    treeNode.graph = {
        _nodes: [treeNode, applier, {id: 4, type: 'MiniMaxH3ReferenceToVideo'}, {id: 5, type: 'VideoMaskGenerator'}],
        links: {1: {origin_id: treeNode.id, origin_slot:0}, 2: {origin_id: 4}, 3: {origin_id: 5}},
    };
    listeners.get('graphChanged')();
    await drainTimers();
    assert.equal(treeNode._minimaxTreeScene.ghostSpec.kind, 'continue');
    maskBtn.onclick();
    await drainTimers();
    assert.equal(treeMode.value, 'Mask Edit (遮罩重绘)');
    assert.match(maskBtn.className, /active/);
    const maskScene = treeNode._minimaxTreeScene;
    assert.equal(maskScene.ghostSpec.kind, 'mask_edit');
    assert.equal(maskScene.repaintMarkers[0].sourceId, clip1.clip_id);
    const [leftLock, rightLock] = treeEls.filter(e => e.className === 'minimax-mask-lock');
    assert.equal(leftLock.disabled, true);
    assert.equal(rightLock.disabled, false);
    rightLock.onclick();
    assert.equal(JSON.parse(maskLocks.value).right, hostile);
    assert.equal(maskScene.ghostRejoinEdge.toId, hostile);
    autoSegBtn.onclick();
    await drainTimers();
    assert.equal(treeNode._minimaxTreeScene.ghostSpec.kind, 'continue');
    assert.equal(applier.inputs[2].link, 3);
    for (const value of htmlWrites) {
        assert.ok(!value.includes('<img'), 'metadata in tree must never become an HTML image element');
        assert.ok(!value.includes(hostile), 'metadata in tree must be escaped in every HTML sink');
    }
    treeNode.onRemoved();
    await drainTimers();

    // Test 3: Export-Only button isolates LineageDecode branch without triggering Sampler
    const queuedSnapshots = [];
    context.app.queuePrompt = async () => {
        queuedSnapshots.push(new Map(mockGraph._nodes.map(n => [n.id, n.mode])));
    };
    const mockGraph = {
        links: {
            1: { id: 1, origin_id: 10, target_id: 20 }, // TreePicker -> LineageDecode
            2: { id: 2, origin_id: 30, target_id: 20 }, // GetNode(vedio_vae) -> LineageDecode
            3: { id: 3, origin_id: 20, target_id: 21 }, // LineageDecode -> VHS Export
            4: { id: 4, origin_id: 40, target_id: 41 }, // VAELoader -> SetNode(vedio_vae)
            5: { id: 5, origin_id: 50, target_id: 51 }, // UNETLoader -> Sampler
            6: { id: 6, origin_id: 51, target_id: 52 }, // Sampler -> VHS Preview
        },
        _nodes: [
            { id: 10, type: 'MiniMaxClipBinTreePicker', mode: 0, inputs: [], outputs: [{ name: 'lineage', links: [1] }] },
            { id: 20, type: 'MiniMaxClipBinLineageDecode', mode: 2, inputs: [{ link: 1 }, { link: 2 }], outputs: [{ links: [3] }] },
            { id: 21, type: 'VHS_VideoCombine', mode: 2, inputs: [{ link: 3 }], outputs: [] },
            { id: 30, type: 'GetNode', mode: 0, widgets_values: ['vedio_vae'], inputs: [], outputs: [{ links: [2] }] },
            { id: 40, type: 'VAELoader', mode: 0, inputs: [], outputs: [{ links: [4] }] },
            { id: 41, type: 'SetNode', mode: 0, widgets_values: ['vedio_vae'], inputs: [{ link: 4 }], outputs: [] },
            { id: 50, type: 'UNETLoader', mode: 0, inputs: [], outputs: [{ links: [5] }] },
            { id: 51, type: 'SamplerCustomAdvanced', mode: 0, inputs: [{ link: 5 }], outputs: [{ links: [6] }] },
            { id: 52, type: 'VHS_VideoCombine', mode: 0, inputs: [{ link: 6 }], outputs: [] },
        ],
        setDirtyCanvas() {},
    };
    const pickerInGraph = mockGraph._nodes[0];
    pickerInGraph.graph = mockGraph;
    const exportRes = await context.runLineageExportOnly(pickerInGraph);
    assert.equal(exportRes.ok, true, 'export-only succeeds when LineageDecode is connected');
    assert.equal(queuedSnapshots.length, 1, 'queuePrompt called once');
    const snap = queuedSnapshots[0];
    assert.equal(snap.get(10), 0, 'TreePicker active during export');
    assert.equal(snap.get(20), 0, 'LineageDecode temporarily unmuted');
    assert.equal(snap.get(21), 0, 'VHS Export temporarily unmuted');
    assert.equal(snap.get(30), 0, 'GetNode(vedio_vae) active');
    assert.equal(snap.get(40), 0, 'VAELoader active via SetNode');
    assert.equal(snap.get(41), 0, 'SetNode(vedio_vae) active');
    assert.equal(snap.get(50), 2, 'UNETLoader muted during export');
    assert.equal(snap.get(51), 2, 'Sampler muted during export');
    assert.equal(snap.get(52), 2, 'Single-clip VHS muted during export');
    // Verify original modes restored immediately after queuePrompt
    assert.equal(mockGraph._nodes.find(n => n.id === 20).mode, 2, 'LineageDecode restored to muted');
    assert.equal(mockGraph._nodes.find(n => n.id === 21).mode, 2, 'VHS Export restored to muted');
    assert.equal(mockGraph._nodes.find(n => n.id === 51).mode, 0, 'Sampler restored to active');

    // Arm two-sided sampling from the original middle clip, then simulate the saver completing it.
    const middle = { ...clip2, clip_id: 'middle', shot_tag: 'Shot 2', has_video: false };
    const shared = { ...clip1, clip_id: 'shared', shot_tag: 'Shot 3', parent_clip_id: middle.clip_id };
    const laterOriginal = { ...clip1, clip_id: 'later-original', shot_tag: 'Shot 4', parent_clip_id: shared.clip_id };
    const endpoint = { ...clip1, clip_id: 'end', shot_tag: 'Shot 5', parent_clip_id: laterOriginal.clip_id };
    const laterReplacement = { ...laterOriginal, clip_id: 'later-replacement',
        bridge_original_clip_id: laterOriginal.clip_id, bridge_rejoin_clip_id: endpoint.clip_id };
    const replacement = { ...clip1, clip_id: 'replacement', parent_clip_id: clip1.clip_id,
        bridge_original_clip_id: middle.clip_id, bridge_rejoin_clip_id: shared.clip_id };
    const cut = { ...clip1, clip_id: 'cut', parent_clip_id: middle.clip_id, link_type: 'scene_cut' };
    clips = [clip1, middle, shared, laterOriginal, endpoint, cut];
    const clipSelection = { name: 'clip_selection', value: endpoint.clip_id };
    const exportStart = { name: 'export_start_clip_id', value: '' };
    const exportReplacement = { name: 'export_replacement', value: '' };
    const bridgeSelection = { name: 'bridge_selection', value: '' };
    const viewMode = { name: 'view_mode', value: 'Deck (卡片流)' };
    const bridgePicker = Object.assign(pickerInGraph, {
        type: 'MiniMaxClipBinPicker', size: [540, 380], addDOMWidget() {}, setSize() {},
        widgets: [clipSelection, exportStart, exportReplacement, bridgeSelection, viewMode],
    });
    const beforeBridgeCount = elements.length;
    context.setupClipBinPickerWidget(bridgePicker);
    await drainTimers();
    const bridgeEls = () => elements.slice(beforeBridgeCount);
    const bridgeButtons = bridgeEls().filter(e => e.className?.includes('minimax-clip-bridge-btn'));
    assert.equal(bridgeButtons.length, 3, 'only clips with two valid context clips offer a retake');
    const bridgeButton = bridgeButtons.find(e => e.parentNode.children.some(child =>
        child.className === 'minimax-clip-title-button' && child.children[0].innerText === 'Shot 2'));
    assert.ok(bridgeButton, 'the original middle clip offers regeneration on its card');
    const promptCount = queuedSnapshots.length;
    bridgeButton.onclick({ stopPropagation() {} });
    await drainTimers();
    assert.equal(queuedSnapshots.length, promptCount, 'arming the action leaves time to edit the prompt');
    assert.equal(clipSelection.value, clip1.clip_id);
    const expectedBridge = {
        project: 'Default_Project', left_clip_id: clip1.clip_id, original_clip_id: middle.clip_id,
        rejoin_clip_id: shared.clip_id, export_end_clip_id: endpoint.clip_id,
    };
    assert.deepEqual(JSON.parse(bridgeSelection.value), expectedBridge);
    assert.ok(htmlWrites.some(value => value.includes('锁定 Shot 1 片尾') && value.includes('锁定 Shot 3 片头')));
    assert.ok(!bridgeEls().some(e => e.className === 'minimax-modal-meta'), 'the shortcut works without opening details');

    const bridgeCanvas = bridgeEls().find(e => e.className === 'minimax-tree-canvas');
    const drawnText = new Map();
    const curves = [];
    const raisedScales = [];
    const liftFrames = [];
    let camera, zoom, dash, start;
    let keyboardFocused = false;
    bridgeCanvas.matches = selector => selector === ':focus-visible' && keyboardFocused;
    bridgeCanvas.getContext = () => new Proxy({
        clearRect() {
            drawnText.clear();
            curves.length = 0;
            if (raisedScales.length) liftFrames.push([...raisedScales]);
            raisedScales.length = 0;
        },
        translate(x, y) { camera = { x, y }; },
        scale(x) { zoom = x; },
        transform(x) { raisedScales.push(x); },
        setLineDash(value) { dash = value; },
        moveTo(x, y) { start = [x, y]; },
        bezierCurveTo(...args) { curves.push({ start, end: args.slice(-2), dash: Array.from(dash || []) }); },
        measureText(text) { return { width: text.length * 7 }; },
        fillText(text, x, y) { drawnText.set(text, { x, y }); },
        createLinearGradient() { return { addColorStop() {} }; },
    }, { get: (target, key) => target[key] ?? (() => {}) });
    function pointer(kind, point) {
        bridgeCanvas.dispatch(kind, { button: 0, clientX: camera.x + point.x * zoom, clientY: camera.y + point.y * zoom });
    }
    function clickTree(point) {
        pointer('mousedown', point);
        pointer('mouseup', point);
    }
    function assertPendingBridge() {
        const scene = bridgePicker._minimaxTreeScene;
        const original = scene.placed.find(p => p.item.id === middle.clip_id);
        const next = scene.placed.find(p => p.item.id === shared.clip_id);
        assert.equal(scene.ghostNode.col, original.col);
        assert.ok(scene.ghostNode.row > original.row);
        assert.equal(scene.ghostEdge.from.item.id, clip1.clip_id);
        assert.equal(scene.ghostRejoinEdge.from, scene.ghostNode);
        assert.equal(scene.ghostRejoinEdge.toId, shared.clip_id);
        assert.ok(curves.some(c => c.dash.join(',') === '7,5' && c.start[0] === scene.ghostEdge.from.x + 224 &&
            c.end[0] === scene.ghostNode.x && c.end[1] === scene.ghostNode.y + TREE_CARD_HEIGHT / 2), 'draws a dashed line into the pending card');
        assert.ok(curves.some(c => c.dash.join(',') === '7,5' && c.start[0] === scene.ghostNode.x + 224 &&
            c.end[0] === next.x && c.end[1] === next.y + TREE_CARD_HEIGHT / 2), 'draws a dashed line back to Shot 3');
        for (const text of ['重生成 Shot 2', '锁定 Shot 1 片尾', '锁定 Shot 3 片头', '调整提示词后排队']) {
            assert.ok(drawnText.has(text), `pending card shows ${text}`);
        }
    }
    viewMode.callback('Tree (关系树)');
    await drainTimers();
    assertPendingBridge();

    const cancel = bridgeEls().find(e => e.innerText === '取消重生成设置');
    cancel.onclick();
    const alternative = { ...clip1, clip_id: 'other', shot_tag: 'Shot 3B', parent_clip_id: middle.clip_id };
    clips = [...clips, alternative];
    clipSelection.value = endpoint.clip_id;
    clipSelection.callback(endpoint.clip_id);
    await drainTimers();
    assert.equal(bridgePicker._minimaxTreeScene.ghostRejoinEdge, null, 'ordinary continuation keeps only its input edge');
    bridgeEls().find(e => e.innerText === '⛶ 全览').onclick();
    await drainTimers();
    keyboardFocused = true;
    bridgeCanvas.dispatch('focus');
    await drainTimers();
    assert.ok(raisedScales.some(scale => scale > 1), 'the selected tree card enlarges on keyboard focus');
    keyboardFocused = false;
    bridgeCanvas.dispatch('blur');
    await drainTimers();
    assert.equal(raisedScales.length, 0, 'the tree card returns to its normal size on blur');
    const originalCard = () => bridgePicker._minimaxTreeScene.placed.find(p => p.item.id === middle.clip_id);
    const originalTitle = drawnText.get('Shot 2');
    assert.ok(originalTitle, 'the tree draws the clip title');
    assert.ok(!drawnText.has('✎'), 'the compact footer hides the pencil at rest');
    let frameTime = 0;
    context.requestAnimationFrame = (fn) => {
        timers.push(() => fn(frameTime += 16));
        return timers.length;
    };
    liftFrames.length = 0;
    pointer('mousemove', originalTitle);
    await drainTimers();
    assert.ok(drawnText.has('✎'), 'the pencil appears when hovering the title');
    assert.ok(raisedScales.some(scale => scale > 1), 'pointer hover enlarges the tree card');
    assert.ok(liftFrames.flat().some(scale => scale > 1 && scale < 1.03), 'hover lift eases over several frames');
    liftFrames.length = 0;
    pointer('mousemove', drawnText.get('Shot 3'));
    await drainTimers();
    assert.ok(liftFrames.some(scales => scales.length === 2), 'the outgoing card settles while the next one lifts');
    pointer('mousemove', originalTitle);
    await drainTimers();
    assert.equal(bridgePicker._minimaxHitTestTree(originalCard().x - 4, originalCard().y + 50)?.entry.item.id,
        middle.clip_id, 'the enlarged card is clickable along its visible outer edge');
    delete context.requestAnimationFrame;
    const overviewZoom = zoom;
    clickTree(originalTitle);
    await drainTimers();
    const clickedNameEditor = bridgeEls().findLast(e => e.className === 'minimax-clip-name-editor');
    assert.equal(clickedNameEditor.children[0].value, 'Shot 2', 'clicking the drawn title edits that clip');
    const posterBottom = camera.y + (originalCard().y + TREE_POSTER_HEIGHT) * zoom;
    assert.ok(parseFloat(clickedNameEditor.style.top) >= posterBottom - 0.01, 'the editor starts below the preview');
    assert.ok(parseFloat(clickedNameEditor.style.width) >= 160, 'the editor remains usable in overview');
    assert.ok(parseFloat(clickedNameEditor.style.width) <= TREE_CARD_WIDTH * zoom, 'the editor fits the card width');
    assert.equal(clipSelection.value, endpoint.clip_id, 'the direct edit leaves the active source selected');
    clickedNameEditor.dispatch('keydown', { key: 'Escape', stopPropagation() {}, preventDefault() {} });
    await drainTimers();
    assert.equal(zoom, overviewZoom, 'canceling the edit restores the browsing zoom');
    function toggleOriginalCollapse() {
        const { x, y } = originalCard();
        clickTree({ x: x + 224 + 6, y: y + TREE_CARD_HEIGHT / 2 });
    }
    toggleOriginalCollapse();
    await drainTimers();
    assert.ok(!bridgePicker._minimaxTreeScene.placed.some(p => p.item.id === shared.clip_id), 'the old branch is collapsed');
    pointer('mousemove', { x: originalCard().x + 20, y: originalCard().y + 50 });
    await drainTimers();
    const shortcut = drawnText.get('重生成');
    assert.ok(shortcut, 'hovering the middle clip draws a shortcut');
    assert.equal(bridgePicker._minimaxHitTestTree(shortcut.x, shortcut.y).kind, 'bridge');
    clickTree(shortcut);
    const choice = bridgeEls().find(e => e.className?.includes('minimax-bridge-choice'));
    const prepare = bridgeEls().find(e => e.className?.includes('minimax-bridge-prepare'));
    assert.equal(choice.style.display, '');
    assert.equal(choice.value, shared.clip_id, 'preselects the next clip on the active route');
    assert.ok(choice.children.some(e => e.value === alternative.clip_id));
    assert.ok(!choice.children.some(e => e.value === cut.clip_id), 'scene cuts are excluded from the choices');
    assert.equal(bridgeSelection.value, '', 'multiple candidates require a choice before arming');
    prepare.onclick();
    await drainTimers();
    assert.deepEqual(JSON.parse(bridgeSelection.value), expectedBridge);
    assertPendingBridge();

    const focusPath = bridgeEls().find(e => e.innerText === '仅看当前主线');
    const search = bridgeEls().find(e => e.className?.includes('minimax-rail-search'));
    focusPath.onclick();
    search.value = 'no search matches';
    search.dispatch('input');
    await drainTimers();
    assertPendingBridge();
    focusPath.onclick();
    await drainTimers();
    toggleOriginalCollapse();
    search.value = '';
    search.dispatch('input');
    await drainTimers();

    // Simulate a saved workflow with a legacy selection at a different rejoin point.
    exportReplacement.value = JSON.stringify({ project: 'Default_Project', merge_clip_id: endpoint.clip_id,
        replacement_clip_id: laterReplacement.clip_id });
    clips = [{ ...shared, merge_parent_clip_ids: [replacement.clip_id] }, { ...endpoint, merge_parent_clip_ids: [laterReplacement.clip_id] },
        laterOriginal, laterReplacement, replacement, middle, clip1];
    bridgeEls().find(e => e.innerText === '⛶ 全览').onclick();
    await bridgePicker._minimaxReloadClips();
    await drainTimers();
    assert.equal(bridgeSelection.value, '', 'arming clears after a new take is saved');
    assert.equal(bridgePicker._minimaxTreeScene.ghostRejoinEdge, null);
    assert.equal(clipSelection.value, endpoint.clip_id, 'export endpoint is restored');
    const chosenTakes = () => JSON.parse(exportReplacement.value).replacements;
    assert.deepEqual(chosenTakes(), { [shared.clip_id]: replacement.clip_id, [endpoint.clip_id]: laterReplacement.clip_id });
    assert.equal(bridgePicker._minimaxTreeScene.placed.filter(e => e.item.id === shared.clip_id).length, 1);
    function clickVersionCard(clipId) {
        const entry = bridgePicker._minimaxTreeScene.placed.find(p => p.item.id === clipId);
        assert.ok(entry, `${clipId} has a visible card`);
        clickTree({ x: entry.x + 20, y: entry.y + 50 });
    }
    function assertFullRoute(version, later = laterReplacement) {
        const scene = bridgePicker._minimaxTreeScene;
        assert.equal(clipSelection.value, endpoint.clip_id);
        assert.deepEqual(Array.from(scene.exportOrderMap.keys()), [clip1.clip_id, version.clip_id, shared.clip_id, later.clip_id, endpoint.clip_id]);
        assert.equal(scene.edges.filter(e => e.inPath).length, 4);
        assert.ok(scene.edges.some(e => e.inPath && e.from.item.id === version.clip_id && e.toId === shared.clip_id));
    }
    assertFullRoute(replacement);
    assert.ok(drawnText.has('原版') && drawnText.has('新版'), 'both versions are identified on their cards');
    focusPath.onclick();
    await drainTimers();
    clickVersionCard(middle.clip_id);
    await drainTimers();
    assert.deepEqual(chosenTakes(), { [endpoint.clip_id]: laterReplacement.clip_id }, 'clicking the original card clears only its own choice');
    assertFullRoute(middle);
    clickVersionCard(replacement.clip_id);
    await drainTimers();
    assertFullRoute(replacement);
    clickVersionCard(laterOriginal.clip_id);
    await drainTimers();
    assertFullRoute(replacement, laterOriginal);
    clickVersionCard(laterReplacement.clip_id);
    await drainTimers();
    assertFullRoute(replacement);
    clickVersionCard(shared.clip_id);
    await drainTimers();
    assert.equal(clipSelection.value, shared.clip_id, 'a shared card still selects the endpoint');
    assert.equal(chosenTakes()[shared.clip_id], replacement.clip_id);
    assert.equal(chosenTakes()[endpoint.clip_id], laterReplacement.clip_id, 'selecting an earlier endpoint remembers the later choice');
    focusPath.onclick();
    clipSelection.value = clip1.clip_id;
    clipSelection.callback(clip1.clip_id);
    await drainTimers();
    clickVersionCard(replacement.clip_id);
    await drainTimers();
    assertFullRoute(replacement);
    assert.equal(queuedSnapshots.length, promptCount, 'switching routes does not queue generation or export');
    const bridgeExport = elements.slice(beforeBridgeCount).find(e => e.className === 'minimax-export-only-btn');
    let bridgeExportQueued = false;
    context.app.queuePrompt = async () => {
        bridgeExportQueued = true;
        assert.equal(clipSelection.value, endpoint.clip_id);
        assert.deepEqual(chosenTakes(), { [shared.clip_id]: replacement.clip_id, [endpoint.clip_id]: laterReplacement.clip_id });
        assert.equal(mockGraph._nodes.find(n => n.id === 51).mode, 2, 'merge export skips sampling');
    };
    await bridgeExport.onclick();
    assert.ok(bridgeExportQueued);
    bridgePicker.onRemoved();
    await drainTimers();
    clips = [clip1, clip2];

    // Test 4: Saver hides entire project bar when clip_context is linked
    const beforeSaverCount = elements.length;
    const saverNode = {
        id: 3,
        type: 'PrefixStreamClipBinSaver',
        inputs: [{ name: 'clip_context', link: 564 }],
        widgets: [{ name: 'project_name', value: 'Default_Project' }],
        addDOMWidget() {},
    };
    context.setupCompactProjectBarWidget(saverNode, 'project_name');
    await drainTimers();
    const saverEls = elements.slice(beforeSaverCount);
    const saverWrap = saverEls.find(e => e.className === 'minimax-compact-project-wrap');
    assert.ok(saverWrap && saverWrap.style.display === 'none', 'Saver hides project bar completely when clip_context linked');
    saverNode.inputs[0].link = null;
    saverNode.onConnectionsChange();
    await drainTimers();
    assert.equal(saverWrap.style.display, 'flex', 'Saver shows project bar when clip_context unlinked');
    saverNode.onRemoved();

    // Test 5: Live Comfy.Locale switching (en vs zh)
    currentLocale = 'en';
    const beforeEnCount = elements.length;
    const enNode = { id: 4, type: 'MiniMaxClipBinTreePicker', size: [1060, 620], addDOMWidget() {}, setSize() {}, widgets: [
        { name: 'project_name', value: 'Proj_EN' }, { name: 'mode', value: 'Auto (首段全新 / 后续自动接力)' },
        { name: 'clip_selection', value: 'latest' }, { name: 'filter_rating', value: 'All' },
        { name: 'view_mode', value: 'Tree (关系树)' },
    ] };
    context.setupClipBinPickerWidget(enNode);
    await drainTimers();
    const enEls = elements.slice(beforeEnCount);
    const enAutoBtn = enEls.find(e => e.className?.includes('minimax-seg-btn') && e.dataset?.modeKey === 'auto');
    const enExportBtn = enEls.find(e => e.className === 'minimax-export-only-btn');
    const enHudFocus = enEls.find(e => e.className?.includes('minimax-hud-accent'));
    assert.ok(enAutoBtn.innerText.includes('Auto Continue'), 'en locale renders English mode button');
    assert.ok(enExportBtn.innerText.includes('Export Only') && enExportBtn.innerText.includes('clip'), 'en locale renders English export button');
    assert.ok(enHudFocus.innerText.includes('Focus'), 'en locale renders English HUD button');
    // Switch back to zh dynamically and reload
    currentLocale = 'zh';
    enNode._minimaxReloadClips();
    await drainTimers();
    assert.ok(enAutoBtn.innerText.includes('自动续写'), 'switching Comfy.Locale to zh updates mode button');
    assert.ok(enExportBtn.innerText.includes('仅导出') && enExportBtn.innerText.includes('段'), 'switching Comfy.Locale to zh updates export button');
    assert.ok(enHudFocus.innerText.includes('聚焦'), 'switching Comfy.Locale to zh updates HUD button');
    enNode.onRemoved();

    // Test 6: Zero-manual mid-clip continue-from slider, modal cut button, and tree edge cut badge
    currentLocale = 'zh';
    const branchClip1 = {
        clip_id: 'bclip_root', shot_tag: 'Shot 1', prompt: 'root', parent_clip_id: '',
        created_at: '2026-09-08 12:00:00', frames: 124, latent_frames: 124, duration_seconds: 5.17, fps: 24,
        rating: 4, has_video: true, video_url: '/view?filename=root.mp4',
    };
    const branchClip2 = {
        clip_id: 'bclip_cut_child', shot_tag: 'Shot 2B', prompt: 'branch', parent_clip_id: 'bclip_root',
        parent_end_steps: 22, parent_end_frames: 73, minimax_prefix_frames: 22,
        created_at: '2026-09-08 12:01:00', frames: 102, latent_frames: 124, duration_seconds: 4.25, fps: 24,
        rating: 5, has_video: true, video_url: '/view?filename=branch.mp4',
    };
    const beforeBranchCount = elements.length;
    const branchApiContext = {
        fetchApi: async (url, opts) => {
            if (url === '/minimax/clip_bin/rename') {
                const { clip_id, display_name } = JSON.parse(opts.body);
                assert.equal(clip_id, branchClip2.clip_id);
                return { ok: true, json: async () => ({ success: true, display_name }) };
            }
            return { ok: true, json: async () => ({ clips: [branchClip2, branchClip1] }) };
        },
        addEventListener: (key, fn) => listeners.set(key, fn),
        removeEventListener: key => listeners.delete(key),
    };
    context.api.fetchApi = branchApiContext.fetchApi;
    const branchNode = {
        id: 5, type: 'MiniMaxClipBinTreePicker', size: [1060, 620], addDOMWidget() {}, setSize() {},
        widgets: [
            { name: 'project_name', value: 'BranchProj' },
            { name: 'mode', value: 'Auto (首段全新 / 后续自动接力)' },
            { name: 'clip_selection', value: 'bclip_root' },
            { name: 'filter_rating', value: 'All' },
            { name: 'branch_cut_frames', value: 0 },
            { name: 'view_mode', value: 'Tree (关系树)' },
        ],
    };
    context.setupClipBinPickerWidget(branchNode);
    await drainTimers();
    const branchEls = elements.slice(beforeBranchCount);
    const cutWidget = branchNode.widgets.find(w => w.name === 'branch_cut_frames');
    assert.equal(cutWidget.type, 'hidden', 'branch_cut_frames widget is hidden behind Studio UI');
    const slider = branchEls.find(e => e.className === 'minimax-branch-slider');
    const cutCard = branchEls.find(e => e.className?.includes('minimax-branch-cut-card'));
    const resetBtn = branchEls.find(e => e.className === 'minimax-branch-cut-reset');
    assert.ok(slider && cutCard && resetBtn, 'continue-from slider card renders in left rail');
    assert.equal(cutCard.style.display, 'flex', 'slider visible for multi-point clip');
    // Move slider to index 4 -> 73 frames (3.0s)
    slider.value = '4';
    slider.oninput({ stopPropagation() {} });
    assert.equal(cutWidget.value, 73, 'dragging slider updates branch_cut_frames to snapped grid point');
    assert.equal(resetBtn.style.display, 'inline-flex', 'reset button appears when mid-clip cut is active');
    resetBtn.onclick({ stopPropagation() {} });
    assert.equal(cutWidget.value, 0, 'reset button restores continuation from end');

    // Tree edge records cutSec for mid-clip branched child
    const cutEdge = branchNode._minimaxTreeScene.edges.find(e => e.toId === 'bclip_cut_child');
    assert.ok(cutEdge && Math.abs(cutEdge.cutSec - 73 / 24) < 0.05, 'tree edge carries cutSec timestamp');

    // Switching to another clip resets branch_cut_frames back to 0
    slider.value = '4';
    slider.oninput({ stopPropagation() {} });
    assert.equal(cutWidget.value, 73);
    const treeCanvasEl = branchEls.find(e => e.className === 'minimax-tree-canvas');
    treeCanvasEl.dispatch('keydown', { key: 'ArrowRight', preventDefault() {}, stopPropagation() {} });
    await drainTimers();
    assert.equal(branchNode.widgets.find(w => w.name === 'clip_selection').value, 'bclip_cut_child');
    assert.equal(cutWidget.value, 0, 'switching clip resets branch_cut_frames to 0');

    // Open detail modal on child clip and click "Continue from Here" at 2.83s -> snaps to 68f
    const beforeModalCount = elements.length;
    treeCanvasEl.dispatch('keydown', { key: ' ', preventDefault() {}, stopPropagation() {} });
    const modalEls = elements.slice(beforeModalCount);
    const modalVideo = modalEls.find(e => e.className === 'minimax-modal-video');
    const branchHereBtn = modalEls.find(e => e.className === 'minimax-modal-branch-btn');
    assert.ok(modalVideo && branchHereBtn, 'modal renders Continue from Here button');
    const modal = modalEls.find(e => e.className === 'minimax-video-modal');
    const metadata = modalEls.find(e => e.className === 'minimax-modal-meta');
    const modalBody = modalEls.find(e => e.className === 'minimax-modal-body');
    const isInside = (root, target) => {
        for (let cur = target; cur; cur = cur.parentNode) {
            if (cur === root) return true;
        }
        return false;
    };
    assert.ok(isInside(modalBody.children[0], modalVideo), 'the preview is in the left column');
    assert.equal(modalBody.children[1], metadata, 'details are in the right column from the first frame');
    assert.ok(!metadata.hidden, 'the prompt and metadata are visible immediately');
    assert.ok(!modalEls.some(e => e.className === 'minimax-modal-details-btn'), 'the preview does not require another Details click');
    const continuationOrder = modalEls.find(e => e.id === 'minimax-modal-order-select');
    const continuationHint = modalEls.find(e => e.id === 'minimax-modal-order-hint');
    assert.equal(continuationOrder.disabled, true, 'a seamless continuation shows its order as read-only');
    assert.deepEqual(continuationOrder.children.map(option => option.value), ['bclip_root']);
    assert.match(continuationOrder.children[0].textContent, /无缝续写自「Shot 1」/);
    assert.match(continuationHint.textContent, /生成时的前置镜头/);
    await modalVideo.play();
    assert.ok(modal.classList.contains('is-playing'), 'the modal tracks preview playback');
    modalVideo.currentTime = 2.83;
    modalVideo.dispatch('timeupdate');
    modal.clientWidth = 1000;
    modal.clientHeight = 600;
    modal.getBoundingClientRect = () => ({ left: 30, top: 20, width: 1000, height: 600 });
    const modalTitle = modalEls.find(e => e.className === 'minimax-modal-title');
    modalTitle.getBoundingClientRect = () => ({ left: 40, top: 30, width: 180 });
    modalTitle.onclick();
    const modalEditor = modal.children.find(e => e.className === 'minimax-clip-name-editor');
    modalEditor.children[0].value = 'Cut child preview';
    await modalEditor.onsubmit({ preventDefault() {} });
    assert.equal(modalTitle.children[0].textContent, 'Cut child preview', 'preview title updates after rename');
    assert.equal(modalVideo.currentTime, 2.83, 'renaming keeps the preview playhead');
    assert.equal(modalVideo.paused, false, 'renaming keeps playback running');
    assert.ok(branchHereBtn.innerText.includes('2.8s'), 'modal branch button shows snapped seconds');
    branchHereBtn.onclick();
    await drainTimers();
    assert.equal(cutWidget.value, 68, 'modal branch button snaps 2.83s on 22f-prefix clip to 68 body frames');
    branchNode.onRemoved();

    // Test 7: Deck view Mid-Clip Branching overlay, live scrub video, and cut badge on child card
    const beforeDeckBranch = elements.length;
    const deckBranchNode = {
        id: 6, type: 'MiniMaxClipBinPicker', size: [760, 460], addDOMWidget() {}, setSize() {},
        widgets: [
            { name: 'project_name', value: 'BranchProj' },
            { name: 'mode', value: 'Auto (首段全新 / 后续自动接力)' },
            { name: 'clip_selection', value: 'latest' },
            { name: 'filter_rating', value: 'All' },
            { name: 'branch_cut_frames', value: 0 },
            { name: 'view_mode', value: 'Deck (卡片流)' },
        ],
    };
    context.setupClipBinPickerWidget(deckBranchNode);
    await drainTimers();
    const deckEls = elements.slice(beforeDeckBranch);
    const deckCutWidget = deckBranchNode.widgets.find(w => w.name === 'branch_cut_frames');
    const deckSlider = deckEls.find(e => e.className === 'minimax-branch-slider');
    const deckCutOverlays = deckEls.filter(e => e.className === 'minimax-deck-cut-overlay');
    const deckCutPills = deckEls.filter(e => e.className === 'minimax-deck-cut-pill');
    assert.ok(deckSlider && deckCutOverlays.length >= 2, 'Deck view renders cut overlays and rail slider');
    // Child card (branchClip2) has parent_end_frames=73 -> displays ✂️ 3.0s badge in lineage row
    assert.ok(htmlWrites.some(h => h.includes('minimax-clip-lineage-cut') && h.includes('3.0s')), 'Deck child card shows mid-clip cut badge');
    // Drag slider on Deck view (latest = branchClip2, 102f body) to index 3 -> 68f (2.8s)
    deckSlider.value = '3';
    deckSlider.oninput({ stopPropagation() {} });
    assert.equal(deckCutWidget.value, 68, 'Deck slider updates branch_cut_frames');
    assert.equal(deckCutOverlays[0].style.display, 'block', 'Active Deck card displays trim bar overlay');
    assert.ok(deckCutPills[0].innerText.includes('2.8s'), 'Active Deck card trim pill displays snapped seconds');
    assert.ok(elements.slice(beforeDeckBranch).some(e => e.className === 'minimax-clip-scrub-video'), 'Active Deck card mounts live scrub video');
    deckBranchNode.onRemoved();

    // Test 8: Node combo option localization (web/node_i18n.js) & Timeline I18N (web/video_timeline.js)
    const nodeI18nSrc = fs.readFileSync(path.join(__dirname, '../web/node_i18n.js'), 'utf8')
        .replace(/^import .*;\r?\n/gm, '')
        .replace(/export\s+(?=const|function)/g, '');
    const i18nCtx = vm.createContext({
        document: context.document,
        navigator: { language: 'en-US' },
        app: context.app,
        console,
    });
    vm.runInContext(nodeI18nSrc, i18nCtx);
    const cfgNode = {
        comfyClass: 'MiniMaxPrefixCacheConfig',
        widgets: [
            { name: 'cache_mode', type: 'combo', value: 'Native Masked AV (Recommended)' },
            { name: 'continuation_frames', type: 'combo', value: '39' },
            { name: 'audio_tail_carryover', type: 'combo', value: 'Match Video Handover' },
            { name: 'audio_continuation_mode', type: 'combo', value: 'Auto (Recommended)' },
            { name: 'anchor_sink_mode', type: 'combo', value: 'Fixed Shot Keystone (固定机位防劣化)' },
        ],
    };
    i18nCtx.attachComboLocalization(cfgNode);
    currentLocale = 'zh';
    assert.equal(cfgNode.widgets[0].options.getOptionLabel(cfgNode.widgets[0].value), '原生 AV 遮罩 (推荐)');
    assert.equal(cfgNode.widgets[1].options.getOptionLabel(cfgNode.widgets[1].value), '39 (推荐)');
    assert.equal(cfgNode.widgets[2].options.getOptionLabel(cfgNode.widgets[2].value), '对齐视频交接点');
    assert.equal(cfgNode.widgets[3].options.getOptionLabel(cfgNode.widgets[3].value), '自动选择 (推荐)');
    assert.equal(cfgNode.widgets[4].options.getOptionLabel(cfgNode.widgets[4].value), '固定机位首帧锁定 (防劣化)');
    assert.equal(cfgNode.widgets[4].options.getOptionLabel('Origin 1f (Global RoPE)'), '首帧锚点 1f (全局 RoPE)');
    currentLocale = 'en';
    assert.equal(cfgNode.widgets[0].options.getOptionLabel(cfgNode.widgets[0].value), 'Native Masked AV (Recommended)');
    assert.equal(cfgNode.widgets[4].options.getOptionLabel(cfgNode.widgets[4].value), 'Fixed Shot Keystone');
    assert.equal(cfgNode.widgets[4].value, 'Fixed Shot Keystone (固定机位防劣化)', 'raw widget value must remain unchanged for workflow compat');

    // Also verify video_timeline.js TIMELINE_I18N zh/en key parity & dynamic locale switching
    const timelineSrc = fs.readFileSync(path.join(__dirname, '../web/video_timeline.js'), 'utf8')
        .replace(/^import .*;\r?\n/gm, '')
        .replaceAll('import.meta.url', '"https://localhost/extensions/video_timeline.js"');
    const timelineCtx = vm.createContext({
        document: context.document,
        window: context.window,
        navigator: { language: 'en-US' },
        app: context.app,
        api: context.api,
        setTimeout: context.setTimeout,
        clearTimeout: context.clearTimeout,
        URL, console, encodeURIComponent,
    });
    vm.runInContext(timelineSrc, timelineCtx);
    const timelineI18n = vm.runInContext('TIMELINE_I18N', timelineCtx);
    const zhTimelineKeys = Object.keys(timelineI18n.zh);
    const enTimelineKeys = Object.keys(timelineI18n.en);
    assert.deepEqual(zhTimelineKeys.sort(), enTimelineKeys.sort(), 'TIMELINE_I18N zh and en must share exact keys');
    for (const [k, v] of Object.entries(timelineI18n.en)) {
        assert.ok(!/[\u4e00-\u9fff]/.test(String(v)), `TIMELINE_I18N.en.${k} must not contain Chinese characters`);
    }

    // Verify gap-aware Next Unedited target selection never overwrites custom edits
    const selectNextUneditedTarget = vm.runInContext('selectNextUneditedTarget', timelineCtx);
    const customGapMeta = {
        total_frames: 96,
        chunk_length: 24,
        chunks: [
            { chunk_index: 0, start_frame: 0, end_frame: 24, status: 'unprocessed' },
            { chunk_index: 1, start_frame: 24, end_frame: 48, status: 'unprocessed' },
            { chunk_index: 2, start_frame: 48, end_frame: 72, status: 'unprocessed' },
            { chunk_index: 3, start_frame: 72, end_frame: 96, status: 'unprocessed' },
        ],
        edits: [{ edit_id: 'e1', start_frame: 8, end_frame: 16 }],
        gaps: [
            { chunk_index: 0, start_frame: 0, end_frame: 8, frame_count: 8 },
            { chunk_index: 0, start_frame: 16, end_frame: 96, frame_count: 80 },
        ],
    };
    const plain = (v) => v == null ? v : JSON.parse(JSON.stringify(v));
    const nextAfterCustomWrap = selectNextUneditedTarget(customGapMeta, { startFrame: 0, endFrame: 24 }, 24);
    assert.deepEqual(plain(nextAfterCustomWrap), { mode: 'custom', chunkIndex: 0, startFrame: 0, endFrame: 8 });
    const nextAfterCustomRange = selectNextUneditedTarget(customGapMeta, { startFrame: 8, endFrame: 16 }, 24);
    assert.deepEqual(plain(nextAfterCustomRange), { mode: 'custom', chunkIndex: 0, startFrame: 16, endFrame: 40 });
    const gridMeta = {
        total_frames: 48,
        chunk_length: 24,
        chunks: [
            { chunk_index: 0, start_frame: 0, end_frame: 24, status: 'completed' },
            { chunk_index: 1, start_frame: 24, end_frame: 48, status: 'unprocessed' },
        ],
        gaps: [{ chunk_index: 1, start_frame: 24, end_frame: 48, frame_count: 24 }],
    };
    assert.deepEqual(
        plain(selectNextUneditedTarget(gridMeta, { startFrame: 0, endFrame: 24 }, 24)),
        { mode: 'grid', chunkIndex: 1, startFrame: 24, endFrame: 48 }
    );
    assert.equal(selectNextUneditedTarget({ ...gridMeta, gaps: [] }, { startFrame: 0, endFrame: 24 }, 24), null);

    // End-to-end onExecuted chain: Reassembler executed event updates linked Slicer meta and triggers auto-advance
    const makeWidget = (name, value) => ({
        name, value,
        callback(v) { this.value = v; },
    });
    const slicerWidgets = [
        makeWidget('project_name', 'ChainProj'),
        makeWidget('video_file', 'none'),
        makeWidget('chunk_length', 24),
        makeWidget('chunk_index', 0),
        makeWidget('slice_mode', 'Auto Chunk Grid (网格切分)'),
        makeWidget('custom_start_frame', 0),
        makeWidget('custom_end_frame', 24),
        makeWidget('auto_advance', 'Next Unedited (跳至下一未编辑)'),
    ];
    const reasmWidgets = [
        makeWidget('project_name', 'ChainProj'),
        makeWidget('chunk_index', 0),
    ];
    const makeMockDomEl = () => ({
        innerHTML: '', innerText: '', className: '', style: {}, value: '', disabled: false,
        title: '', children: [],
        appendChild(c) { this.children.push(c); return c; },
        removeChild(c) { this.children = this.children.filter(x => x !== c); },
        remove() {},
        play() {},
        pause() {},
        load() {},
        querySelector() { return makeMockDomEl(); },
        querySelectorAll() { return []; },
        addEventListener() {},
        getBoundingClientRect() { return { left: 0, width: 100 }; },
    });
    const chainGraph = { _nodes: [], links: {} };
    const slicerNode = {
        id: 1, type: 'MiniMaxVideoChunkSlicer', graph: chainGraph,
        size: [520, 480],
        widgets: slicerWidgets, inputs: [], outputs: [{ links: [10] }],
        addDOMWidget() { return {}; },
        setSize() {},
    };
    const reasmNode = {
        id: 2, type: 'MiniMaxVideoPatchReassembler', graph: chainGraph,
        size: [520, 480],
        widgets: reasmWidgets, inputs: [{ link: 10 }], outputs: [],
        addDOMWidget() { return {}; },
        setSize() {},
    };
    chainGraph._nodes.push(slicerNode, reasmNode);
    chainGraph.links[10] = { id: 10, origin_id: 1, target_id: 2 };

    const registeredTimelineExt = [];
    const chainTimelineCtx = vm.createContext({
        document: {
            ...context.document,
            createElement: () => makeMockDomEl(),
            getElementById: () => ({}),
            head: { appendChild() {} },
        },
        window: context.window,
        navigator: { language: 'en-US' },
        app: {
            ...context.app,
            graph: chainGraph,
            registerExtension: (ext) => registeredTimelineExt.push(ext),
        },
        api: context.api,
        setTimeout: () => 0,
        clearTimeout: () => {},
        URL, console, encodeURIComponent,
    });
    vm.runInContext(timelineSrc, chainTimelineCtx);
    const tlExt = registeredTimelineExt[registeredTimelineExt.length - 1];
    const SlicerCtor = function () {};
    const ReasmCtor = function () {};
    SlicerCtor.prototype = {};
    ReasmCtor.prototype = {};
    tlExt.beforeRegisterNodeDef(SlicerCtor, { name: 'MiniMaxVideoChunkSlicer' }, chainTimelineCtx.app);
    tlExt.beforeRegisterNodeDef(ReasmCtor, { name: 'MiniMaxVideoPatchReassembler' }, chainTimelineCtx.app);
    Object.assign(slicerNode, { onExecuted: SlicerCtor.prototype.onExecuted });
    Object.assign(reasmNode, { onExecuted: ReasmCtor.prototype.onExecuted });
    vm.runInContext('setupTimelineWidget', chainTimelineCtx)(slicerNode, 'MiniMaxVideoChunkSlicer');
    vm.runInContext('setupTimelineWidget', chainTimelineCtx)(reasmNode, 'MiniMaxVideoPatchReassembler');

    // Reassembler saves [8, 16) and emits ComfyUI executed UI payload
    reasmNode.onExecuted({
        timeline_state: [{
            role: 'reassembler',
            saved: true,
            project_name: 'ChainProj',
            chunk_index: 0,
            start_frame: 8,
            end_frame: 16,
            meta: customGapMeta,
        }],
    });
    assert.equal(slicerWidgets.find(w => w.name === 'slice_mode').value, 'Custom Range (自由区间)');
    assert.equal(slicerWidgets.find(w => w.name === 'custom_start_frame').value, 0);
    assert.equal(slicerWidgets.find(w => w.name === 'custom_end_frame').value, 8);

    // v2.11.0 regression: Map-backed graph.links resolves linked project cleanly on multi-slicer graphs
    const slicerA = { id: 101, type: 'MiniMaxVideoChunkSlicer', widgets: [{ name: 'project_name', value: 'ProjA' }] };
    const slicerB = { id: 102, type: 'MiniMaxVideoChunkSlicer', widgets: [{ name: 'project_name', value: '  ProjB  ' }] };
    const mapLinks = new Map([[77, { origin_id: 102 }]]);
    const mapGraph = { _nodes: [slicerA, slicerB], links: mapLinks, getNodeById: id => (id === 101 ? slicerA : id === 102 ? slicerB : null) };
    const capturedUrls = [];
    const mapTimelineCtx = vm.createContext({
        document: context.document,
        navigator: { language: 'en-US' },
        window: { location: { origin: 'http://localhost' } },
        app: { graph: mapGraph, registerExtension() {}, ui: { settings: { getSettingValue: () => 'en' } } },
        api: { fetchApi: async (url) => { capturedUrls.push(url); return { ok: true, json: async () => ({ success: true, meta: { total_frames: 0 } }) }; } },
        URL, URLSearchParams, console, setTimeout, clearTimeout, alert() {}, confirm: () => false,
    });
    vm.runInContext(timelineSrc, mapTimelineCtx);
    const reasmB = {
        id: 202, type: 'MiniMaxVideoPatchReassembler', graph: mapGraph, size: [560, 520],
        inputs: [{ name: 'slice_context', link: 77 }], widgets: [],
        addDOMWidget() {}, setSize() {}, setDirtyCanvas() {},
    };
    vm.runInContext('setupTimelineWidget', mapTimelineCtx)(reasmB, 'MiniMaxVideoPatchReassembler');
    reasmB._refreshTimeline();
    await Promise.resolve();
    assert.ok(capturedUrls.some(u => u.includes('project=ProjB')), 'Map-backed graph.links must resolve trimmed ProjB instead of falling back to ProjA');
    // Verify slicer renders with whitespace project name and chunk_length < 16 without looping probe calls
    let slicerProbes = 0;
    mapTimelineCtx.api.fetchApi = async () => { slicerProbes += 1; return { ok: true, json: async () => ({ success: true, meta: { total_frames: 48, fps: 24, chunk_length: 16, project_name: 'ProjB', chunks: [], gaps: [], edits: [] } }) }; };
    const slicerLoopTest = {
        id: 303, type: 'MiniMaxVideoChunkSlicer', graph: mapGraph, size: [560, 520], _isConfigured: true,
        widgets: [{ name: 'project_name', value: '  ProjB  ' }, { name: 'chunk_length', value: 8 }, { name: 'video_file', value: 'clip.mp4' }],
        addDOMWidget() {}, setSize() {}, setDirtyCanvas() {},
    };
    vm.runInContext('setupTimelineWidget', mapTimelineCtx)(slicerLoopTest, 'MiniMaxVideoChunkSlicer');
    slicerLoopTest._applyTimelineMeta({ total_frames: 48, fps: 24, chunk_length: 16, project_name: 'ProjB', chunks: [], gaps: [], edits: [] });
    assert.equal(slicerProbes, 0, 'normalized project_name & chunk_length must not trigger infinite probe loop');
    assert.equal(typeof slicerLoopTest.onRemoved, 'function', 'slicer attaches onRemoved media cleanup hook');
    slicerLoopTest.onRemoved();
    const pickerI18n = vm.runInContext('I18N', context);
    const i18nZhKeys = Object.keys(pickerI18n.zh);
    const i18nEnKeys = Object.keys(pickerI18n.en);
    assert.deepEqual(i18nZhKeys.sort(), i18nEnKeys.sort(), 'clip_bin_picker I18N zh and en must share exact keys');

    // Test 9: MiniMaxPrefixCacheConfig visual Studio UI (web/config_studio.js)
    const configStudioSrc = fs.readFileSync(path.join(__dirname, '../web/config_studio.js'), 'utf8')
        .replace(/^import .*;\r?\n/gm, '')
        .replaceAll('import.meta.url', '"https://localhost/extensions/config_studio.js"');
    const cfgCtx = vm.createContext({
        document: context.document,
        navigator: { language: 'zh-CN' },
        app: context.app,
        URL, console,
    });
    vm.runInContext(configStudioSrc, cfgCtx);
    const cfgI18n = vm.runInContext('CONFIG_I18N', cfgCtx);
    assert.deepEqual(Object.keys(cfgI18n.zh).sort(), Object.keys(cfgI18n.en).sort(), 'CONFIG_I18N zh and en must share exact keys');
    for (const [k, v] of Object.entries(cfgI18n.en)) {
        assert.ok(!/[\u4e00-\u9fff]/.test(String(v)), `CONFIG_I18N.en.${k} must not contain CJK characters`);
    }

    currentLocale = 'zh';
    const beforeCfgEls = elements.length;
    const cfgStudioNode = {
        id: 99,
        size: [390, 420],
        addDOMWidget() {},
        setSize(sz) { this.size = sz; },
        setDirtyCanvas() {},
        widgets: [
            { name: 'cache_mode', type: 'combo', value: 'Native Masked AV (Recommended)' },
            { name: 'continuation_frames', type: 'combo', value: '39' },
            { name: 'audio_tail_carryover', type: 'combo', value: 'Match Video Handover' },
            { name: 'audio_feather_ticks', type: 'number', value: 0 },
            { name: 'video_context_denoise', type: 'number', value: 0.0 },
            { name: 'audio_continuation_mode', type: 'combo', value: 'Auto (Recommended)' },
            { name: 'anchor_sink_mode', type: 'combo', value: 'Off (Default)' },
            { name: 'tail_noise_aug', type: 'number', value: 0.0 },
            { name: 'spectral_clamp_strength', type: 'number', value: 0.55 },
            { name: 'dit_feature_guard', type: 'number', value: 0.55 },
            { name: 'ref_lighting_balance', type: 'number', value: 1.5 },
        ],
    };
    cfgCtx.setupCacheConfigWidget(cfgStudioNode);
    for (const w of cfgStudioNode.widgets) {
        assert.equal(w.type, 'hidden', `config widget ${w.name} should be hidden by Studio card`);
    }
    const cfgEls = elements.slice(beforeCfgEls);
    const fixedPresetBtn = cfgEls.find(e => e.dataset?.presetKey === 'fixed');
    const ropePresetBtn = cfgEls.find(e => e.dataset?.presetKey === 'rope');
    const stdPresetBtn = cfgEls.find(e => e.dataset?.presetKey === 'std');
    assert.ok(fixedPresetBtn && ropePresetBtn && stdPresetBtn, 'all three preset buttons render');
    for (const [btn, expectedAnchor, expectedAug, expectedRefLight] of [
        [fixedPresetBtn, 'Talking Head (口播模式)', 0, 1.6],
        [ropePresetBtn, 'Deep Sink (60s+ 相对锚定)', 0.05, 1.6],
        [stdPresetBtn, 'One-Take (智能刷新)', 0.0, 1.6],
    ]) {
        btn.onclick({ stopPropagation() {} });
        assert.equal(cfgStudioNode.widgets.find(w => w.name === 'anchor_sink_mode').value, expectedAnchor);
        assert.equal(cfgStudioNode.widgets.find(w => w.name === 'tail_noise_aug').value, expectedAug);
        assert.equal(cfgStudioNode.widgets.find(w => w.name === 'spectral_clamp_strength').value, 0.0);
        assert.equal(cfgStudioNode.widgets.find(w => w.name === 'dit_feature_guard').value, 0.55);
        assert.equal(cfgStudioNode.widgets.find(w => w.name === 'ref_lighting_balance').value, expectedRefLight);
    }
    const offBtn = cfgEls.find(e => e.dataset?.anchorKey === 'off');
    const smartBtn = cfgEls.find(e => e.dataset?.anchorKey === 'smart');
    assert.ok(smartBtn.className.includes('active'));
    offBtn.onclick({ stopPropagation() {} });
    assert.equal(cfgStudioNode.widgets.find(w => w.name === 'anchor_sink_mode').value, 'Off (Default)');
    assert.ok(!stdPresetBtn.className.includes('active'));
    smartBtn.onclick({ stopPropagation() {} });
    assert.equal(cfgStudioNode.widgets.find(w => w.name === 'anchor_sink_mode').value, 'One-Take (智能刷新)');
    const chip22 = cfgEls.find(e => e.dataset?.frames === '22');
    assert.ok(chip22, '22-frame overlap chip renders');
    chip22.onclick({ stopPropagation() {} });
    assert.equal(cfgStudioNode.widgets.find(w => w.name === 'continuation_frames').value, '22');
    const clamp55 = cfgEls.find(e => e.dataset?.spectralClamp === '0.55');
    assert.ok(clamp55, '0.55 spectral clamp quick chip renders');
    clamp55.onclick({ stopPropagation() {} });
    assert.equal(cfgStudioNode.widgets.find(w => w.name === 'spectral_clamp_strength').value, 0.55);
    const guard55 = cfgEls.find(e => e.dataset?.featureGuard === '0.55');
    assert.ok(guard55, '0.55 DiT feature guard quick chip renders');
    guard55.onclick({ stopPropagation() {} });
    assert.equal(cfgStudioNode.widgets.find(w => w.name === 'dit_feature_guard').value, 0.55);
    const refLight16 = cfgEls.find(e => e.dataset?.refLight === '1.6');
    assert.ok(refLight16, '1.6 ref lighting tilt quick chip renders');
    refLight16.onclick({ stopPropagation() {} });
    assert.equal(cfgStudioNode.widgets.find(w => w.name === 'ref_lighting_balance').value, 1.6);
    // Switching locale updates labels cleanly
    currentLocale = 'en';
    cfgStudioNode._syncConfigStudio();
    assert.ok(!/[\u4e00-\u9fff]/.test(fixedPresetBtn.textContent), 'English mode must render pure English preset button');

    // Test 9b: MiniMaxSecondPassPrepare Studio Card UI (web/config_studio.js)
    currentLocale = 'zh';
    const beforeP2Els = elements.length;
    const p2Node = {
        id: 381,
        type: 'MiniMaxSecondPassPrepare',
        size: [380, 290],
        inputs: [
            { name: 'model', type: 'MODEL', link: 1 },
            { name: 'conditioning', type: 'CONDITIONING', link: 2 },
            { name: 'first_pass_latent', type: 'LATENT', link: 3 },
            { name: 'clip_context', type: 'MINIMAX_CLIP_CONTEXT', link: 4 },
            { name: 'upscale_model', type: 'LATENT_UPSCALE_MODEL', link: 5 },
            { name: 'pass2_model', type: 'MODEL', link: null },
        ],
        addDOMWidget() {},
        setSize(sz) { this.size = sz; },
        setDirtyCanvas() {},
        widgets: [
            { name: 'upscale_factor', type: 'number', value: 1.5 },
            { name: 'width', type: 'number', value: 0 },
            { name: 'height', type: 'number', value: 0 },
            { name: 'audio_mode', type: 'combo', value: 'Auto (Recommended)' },
        ],
    };
    cfgCtx.setupSecondPassPrepareWidget(p2Node);
    for (const w of p2Node.widgets) {
        assert.equal(w.type, 'hidden', `second pass widget ${w.name} should be hidden by Studio card`);
    }
    assert.ok(p2Node.size[0] >= 396 && p2Node.size[1] >= 460, `second pass node size should expand for Studio card, got ${p2Node.size}`);
    const p2Els = elements.slice(beforeP2Els);
    const p2LinkChip = p2Els.find(e => e.className === 'minimax-p2-link-chip');
    assert.ok(p2LinkChip && p2LinkChip.textContent.includes('超分已接') && p2LinkChip.textContent.includes('复用主模'), 'link chip reflects connected upscaler and single model');

    // Quick presets 1.5x, 2.0x, 1.0x
    const p2Preset20 = p2Els.find(e => e.dataset?.p2Preset === '2.0');
    const p2Preset10 = p2Els.find(e => e.dataset?.p2Preset === '1.0');
    const p2Preset15 = p2Els.find(e => e.dataset?.p2Preset === '1.5');
    assert.ok(p2Preset15 && p2Preset20 && p2Preset10, 'all three pass2 presets render');
    p2Preset20.onclick({ stopPropagation() {} });
    assert.equal(p2Node.widgets.find(w => w.name === 'upscale_factor').value, 2.0);
    assert.equal(p2Node.widgets.find(w => w.name === 'width').value, 0);
    assert.equal(p2Node.widgets.find(w => w.name === 'height').value, 0);
    assert.equal(p2Node.widgets.find(w => w.name === 'audio_mode').value, 'Auto (Recommended)');
    p2Preset10.onclick({ stopPropagation() {} });
    assert.equal(p2Node.widgets.find(w => w.name === 'upscale_factor').value, 1.0);
    p2Preset15.onclick({ stopPropagation() {} });
    assert.equal(p2Node.widgets.find(w => w.name === 'upscale_factor').value, 1.5);

    // Fixed W×H tab, 1344×768 preset, and Swap button
    const p2FixedTab = p2Els.find(e => e.dataset?.p2Tab === 'fixed');
    assert.ok(p2FixedTab, 'fixed WxH tab button renders');
    p2FixedTab.onclick({ stopPropagation() {} });
    const wh1344 = p2Els.find(e => e.dataset?.p2WhPreset === '1344x768');
    assert.ok(wh1344, '1344x768 preset button renders');
    wh1344.onclick({ stopPropagation() {} });
    assert.equal(p2Node.widgets.find(w => w.name === 'width').value, 1344);
    assert.equal(p2Node.widgets.find(w => w.name === 'height').value, 768);
    const swapBtn = p2Els.find(e => e.dataset?.p2Swap === '1');
    assert.ok(swapBtn, 'swap W/H button renders');
    swapBtn.onclick({ stopPropagation() {} });
    assert.equal(p2Node.widgets.find(w => w.name === 'width').value, 768);
    assert.equal(p2Node.widgets.find(w => w.name === 'height').value, 1344);
    // Input snapping to multiple of 32
    const wInput = p2Els.find(e => e.dataset?.p2Wh === 'width');
    wInput.value = '1000';
    wInput.onchange();
    assert.equal(p2Node.widgets.find(w => w.name === 'width').value, 992, 'non-zero width snaps to multiple of 32');

    // Audio policy buttons write exact PASS2_AUDIO_MODES strings
    const audioLockBtn = p2Els.find(e => e.dataset?.p2Audio === 'lock');
    const audioJointBtn = p2Els.find(e => e.dataset?.p2Audio === 'joint');
    const audioAutoBtn = p2Els.find(e => e.dataset?.p2Audio === 'auto');
    audioLockBtn.onclick({ stopPropagation() {} });
    assert.equal(p2Node.widgets.find(w => w.name === 'audio_mode').value, 'Lock Pass 1 Audio (Video Refine Only)');
    audioJointBtn.onclick({ stopPropagation() {} });
    assert.equal(p2Node.widgets.find(w => w.name === 'audio_mode').value, 'Continue Audio Denoise (Split / Joint Refine)');
    audioAutoBtn.onclick({ stopPropagation() {} });
    assert.equal(p2Node.widgets.find(w => w.name === 'audio_mode').value, 'Auto (Recommended)');

    // Connection change updates link chip live + English locale has zero CJK
    p2Node.inputs.find(i => i.name === 'pass2_model').link = 99;
    currentLocale = 'en';
    p2Node._syncSecondPassStudio();
    assert.ok(p2LinkChip.textContent.includes('2-Model'), 'link chip updates to 2-Model when pass2_model linked');
    assert.ok(!/[\u4e00-\u9fff]/.test(p2Preset15.textContent), 'English mode must render pure English pass2 preset');
    assert.ok(!/[\u4e00-\u9fff]/.test(p2LinkChip.textContent), 'English mode must render pure English link chip');

    // Test 10: Scene Cut (切镜新场景) rail pill, tree dashed edge, auto-resume, and reparent dropdown
    currentLocale = 'zh';
    let sceneClipsPayload = [
        { clip_id: 's1', shot_tag: 'Scene 1', prompt: 'scene1', parent_clip_id: '', link_type: 'continue',
          created_at: '2026-09-08 12:00:00', frames: 124, duration_seconds: 5.16, fps: 24, rating: 4, has_video: false },
    ];
    const origFetchApi = context.api.fetchApi;
    const apiRequests = [];
    context.api.fetchApi = async (url, init) => {
        apiRequests.push({ url, init });
        if (url.startsWith('/minimax/clip_bin/list')) {
            return { ok: true, json: async () => ({ clips: sceneClipsPayload }) };
        }
        if (url === '/minimax/clip_bin/reparent' || url === '/minimax/clip_bin/reparent/reset') {
            const payload = JSON.parse(init.body);
            const clip = sceneClipsPayload.find(c => c.clip_id === payload.clip_id);
            const original = clip.original_order || { parent_clip_id: clip.parent_clip_id, link_type: clip.link_type };
            const order = url.endsWith('/reset') ? { ...original, original_order: null }
                : { parent_clip_id: payload.parent_clip_id, link_type: payload.link_type, original_order: original };
            sceneClipsPayload = sceneClipsPayload.map(c => c === clip ? { ...clip, ...order } : c);
            return { ok: true, json: async () => ({ success: true, order }) };
        }
        return origFetchApi(url, init);
    };
    const beforeSceneEls = elements.length;
    const sceneNode = {
        id: 101,
        type: 'MiniMaxClipBinTreePicker',
        size: [720, 480],
        addDOMWidget() {},
        setSize() {},
        widgets: [
            { name: 'project_name', value: 'SceneProj' },
            { name: 'mode', value: 'Auto (首段全新 / 后续自动接力)' },
            { name: 'clip_selection', value: 's1' },
            { name: 'filter_rating', value: 'All' },
            { name: 'view_mode', value: 'Tree (关系树)' },
            { name: 'scene_cut_after_id', value: '' },
        ],
    };
    context.setupClipBinPickerWidget(sceneNode);
    await drainTimers();
    const sceneEls = elements.slice(beforeSceneEls);
    const sceneCanvas = sceneEls.find(e => e.className === 'minimax-tree-canvas');
    sceneCanvas.getContext = bridgeCanvas.getContext;
    const originalImport = context.openImportDialog;
    const imports = [];
    context.openImportDialog = (node, project, parent) => imports.push([node.id, project, parent?.clip_id || ""]);
    function clickGhostImport(parentId) {
        const ghost = sceneNode._minimaxTreeScene.ghostNode;
        const x = ghost.x + 184, y = ghost.y + 22;
        assert.equal(sceneNode._minimaxHitTestTree(x, y)?.kind, 'ghost_import');
        assert.ok(drawnText.has('导入'));
        for (const event of ['mousedown', 'mouseup']) {
            sceneCanvas.dispatch(event, {button: 0, clientX: camera.x + x * zoom, clientY: camera.y + y * zoom});
        }
        assert.deepEqual(imports.pop(), [101, 'SceneProj', parentId]);
    }
    await sceneNode._minimaxReloadClips();
    await drainTimers();
    clickGhostImport('s1');
    // Virtual ghost placeholder starts as continuation of active clip s1
    assert.ok(sceneNode._minimaxTreeScene.ghostNode, 'tree places virtual next-shot ghost placeholder');
    assert.equal(sceneNode._minimaxTreeScene.ghostNode.spec.kind, 'continue', 'ghost starts as continuation of active clip');
    assert.equal(sceneNode._minimaxTreeScene.ghostEdge?.from?.item?.id, 's1', 'ghost edge originates from active clip s1');

    const cutBtn = sceneEls.find(e => e.className?.includes('minimax-seg-btn') && e.dataset?.modeKey === 'cut');
    assert.ok(cutBtn, 'scene cut segmented button renders in rail');
    cutBtn.onclick({ stopPropagation() {} });
    assert.equal(sceneNode.widgets.find(w => w.name === 'clip_selection').value, 'initial', 'cut pill switches clip_selection to initial');
    assert.equal(sceneNode.widgets.find(w => w.name === 'scene_cut_after_id').value, 's1', 'cut pill remembers preceding clip in scene_cut_after_id');
    await drainTimers();
    assert.equal(sceneNode._minimaxTreeScene.ghostNode.spec.kind, 'scene_cut', 'ghost switches to scene_cut preview');
    assert.equal(sceneNode._minimaxTreeScene.ghostEdge?.isSceneCut, true, 'ghost edge renders dashed scene_cut connection from s1');
    const initialBtn = sceneEls.find(e => e.className?.includes('minimax-seg-btn') && e.dataset?.modeKey === 'initial');
    initialBtn.onclick({ stopPropagation() {} });
    await drainTimers();
    assert.equal(sceneNode._minimaxTreeScene.ghostNode.spec.kind, 'initial', 'initial pill switches ghost preview immediately');
    assert.equal(sceneNode._minimaxTreeScene.ghostNode.row, 0, 'initial ghost placed cleanly on top row when newest-roots-top is active');
    clickGhostImport('');
    assert.equal(sceneNode._minimaxTreeScene.placed[0].row, 1, 'existing root shifts down one row below top initial ghost');
    cutBtn.onclick({ stopPropagation() {} });
    await drainTimers();
    assert.equal(sceneNode._minimaxTreeScene.ghostNode.spec.kind, 'scene_cut', 'cut pill switches ghost back to scene_cut');
    clickGhostImport('s1');
    context.openImportDialog = originalImport;
    const cutSelectionInfo = sceneEls.find(e => e.className === 'minimax-clip-bin-selection-info');
    assert.ok(cutSelectionInfo, 'selection info footer element exists');
    assert.ok(htmlWrites.some(h => h.includes('minimax-lineage-badge scene-cut') && h.includes('Scene 1')), 'footer shows armed scene-cut banner referencing preceding Scene 1');

    // Simulate newly saved Scene 2 child arriving after execution -> auto-resumes 'auto' continuation on s2
    sceneClipsPayload = [
        sceneClipsPayload[0],
        { clip_id: 's2', shot_tag: 'Scene 2', prompt: 'scene2', parent_clip_id: 's1', link_type: 'scene_cut',
          import_info: {borrowed_before: 9, borrowed_after: 3, padded_after: 5},
          created_at: '2026-09-08 12:01:00', frames: 124, duration_seconds: 5.16, fps: 24, rating: 5,
          minimax_prefix_frames: 22, has_video: false },
    ];
    listeners.get('executed')?.({ detail: { node: '101', output: { clip_id: ['s2'] } } });
    await drainTimers();
    assert.equal(sceneNode.widgets.find(w => w.name === 'scene_cut_after_id').value, '', 'auto-resume clears armed scene_cut_after_id');
    assert.equal(sceneNode.widgets.find(w => w.name === 'clip_selection').value, 's2', 'auto-resume selects newly created scene_cut child s2');
    assert.ok(sceneNode._minimaxTreeScene.edges.some(e => e.isSceneCut && e.from?.item?.id === 's1' && e.toId === 's2'), 'tree records dashed scene_cut edge between s1 and s2');
    assert.equal(sceneNode._minimaxTreeScene.ghostNode.spec.kind, 'continue', 'ghost updates to continue from new child s2');
    assert.equal(sceneNode._minimaxTreeScene.ghostEdge?.from?.item?.id, 's2', 'ghost edge moves cleanly to s2');

    sceneClipsPayload.push({ clip_id: 's7', shot_tag: 'Scene 7', parent_clip_id: '', link_type: 'continue' });
    for (const c of sceneClipsPayload) c.resolution = [1344, 768];
    await sceneNode._minimaxReloadClips();
    function openOrderEditor() {
        const before = elements.length;
        sceneCanvas.dispatch('keydown', { key: ' ' });
        const modalEls = elements.slice(before);
        const sidebar = modalEls.find(e => e.className === 'minimax-modal-meta');
        const order = modalEls.find(e => e.className === 'minimax-modal-order');
        assert.deepEqual(sidebar.children.map(e => e.className), [
            'minimax-modal-pass-card',
            'minimax-modal-order',
            'minimax-modal-meta-content',
        ], 'pass telemetry and timeline controls are above and outside the scrolling details');
        return {
            select: order.children.find(e => e.tag === 'select'),
            reset: modalEls.find(e => e.className === 'minimax-modal-order-reset'),
            parentRow: modalEls.find(e => e.children.some(child => child.className === 'value parent-link')),
            close: modalEls.find(e => e.className === 'minimax-modal-close-btn'),
        };
    }
    const detailsStart = htmlWrites.length;
    const editor = openOrderEditor();
    const importDetails = htmlWrites.slice(detailsStart).find(h => h.includes('尾部补帧'));
    assert.ok(importDetails?.includes('5 帧（不计入正片）'));
    assert.ok(importDetails.includes('前借 9 帧 · 后借 3 帧'));
    assert.ok(importDetails.includes('124 帧 | 5.16 秒'), 'padding does not change displayed clip duration');
    assert.equal(editor.select.value, 's1');
    assert.equal(editor.select.disabled, false, 'an already-linked scene cut remains editable');
    assert.equal(editor.reset.disabled, true, 'reset is disabled before changing the order');
    editor.select.value = 's7';
    await editor.select.onchange();
    assert.equal(editor.select.value, 's7');
    editor.select.value = '';
    await editor.select.onchange();
    assert.equal(editor.select.value, '');
    assert.equal(editor.select.disabled, false, 'detaching a scene cut does not lock its order');
    assert.equal(editor.reset.disabled, false);
    editor.close.onclick();
    await drainTimers();
    const reopened = openOrderEditor();
    assert.equal(reopened.select.value, '');
    await reopened.reset.onclick();
    assert.ok(apiRequests.some(r => r.url === '/minimax/clip_bin/reparent/reset'), 'reset uses the stored original order');
    assert.equal(reopened.select.value, 's1', 'reset restores the preceding clip from before editing');
    assert.equal(reopened.parentRow.children[1].textContent, 's1', 'the details panel reflects the restored link');
    assert.equal(reopened.reset.disabled, true);
    await drainTimers();
    assert.ok(sceneNode._minimaxTreeScene.edges.some(e => e.from?.item?.id === 's1' && e.toId === 's2'));
    reopened.close.onclick();
    sceneCanvas.getContext = bridgeCanvas.getContext;
    sceneClipsPayload[0].video_shape = [1, 24, 37, 48, 84];
    sceneClipsPayload[0].resolution = [672, 384];
    sceneClipsPayload.push({clip_id: 'portrait', shot_tag: 'Portrait', resolution: [768, 1344]});
    await sceneNode._minimaxReloadClips();
    await drainTimers();
    const posts = () => apiRequests.filter(r => r.url === '/minimax/clip_bin/reparent');
    const beforeWires = posts().length;
    function dragOrder(from, to, cancel = false) {
        const entry = id => sceneNode._minimaxTreeScene.placed.find(p => p.item.id === id);
        const a = entry(from), b = entry(to);
        const send = (kind, x, y) => sceneCanvas.dispatch(kind,
            {button: 0, clientX: camera.x + x * zoom, clientY: camera.y + y * zoom});
        assert.equal(sceneNode._minimaxHitTestTree(a.x + 224, a.y + 54).kind, 'order_port');
        send('mousedown', a.x + 224, a.y + 54);
        send('mousemove', b.x + 80, b.y + 86);
        if (cancel) sceneCanvas.dispatch('keydown', {key: 'Escape'});
        send('mouseup', b.x + 80, b.y + 86);
    }
    context.requestAnimationFrame = () => 1;
    context.cancelAnimationFrame = () => {};
    dragOrder('s1', 'portrait');
    dragOrder('s2', 's1');
    dragOrder('s1', 's7', true);
    assert.equal(posts().length, beforeWires, 'wrong size, cycles and cancelled drags do not write');
    dragOrder('s1', 's7');
    delete context.requestAnimationFrame;
    delete context.cancelAnimationFrame;
    await drainTimers();
    assert.equal(posts().length, beforeWires + 1);
    assert.deepEqual(JSON.parse(posts().at(-1).init.body),
        {project: 'SceneProj', clip_id: 's7', parent_clip_id: 's1', link_type: 'scene_cut'});
    assert.ok(sceneNode._minimaxTreeScene.edges.some(e => e.from?.item?.id === 's1' && e.toId === 's7'));
    const manualEdge = sceneNode._minimaxTreeScene.edges.find(e => e.toId === 's7');
    const badge = {x: (manualEdge.from.x + 224 + manualEdge.toX) / 2, y: (manualEdge.from.y + manualEdge.toY) / 2 + 86};
    assert.equal(sceneNode._minimaxHitTestTree(badge.x, badge.y)?.kind, 'order_edge');
    const empty = {x: manualEdge.from.x + 90, y: manualEdge.from.y - 12};
    function dragCut(to, cancel = false) {
        const send = (kind, p) => sceneCanvas.dispatch(kind, {
            button: 0, clientX: camera.x + p.x * zoom, clientY: camera.y + p.y * zoom
        });
        send('mousedown', badge);
        send('mousemove', to);
        if (cancel) sceneCanvas.dispatch('keydown', {key: 'Escape'});
        send('mouseup', to);
    }
    context.requestAnimationFrame = () => 1;
    context.cancelAnimationFrame = () => {};
    dragCut(badge);
    dragCut(empty, true);
    dragCut({x: manualEdge.toX + 60, y: manualEdge.toY + 70});
    assert.equal(posts().length, beforeWires + 1, 'click, escape and dropping on a card keep the cut');
    dragCut(empty);
    delete context.requestAnimationFrame;
    delete context.cancelAnimationFrame;
    await drainTimers();
    assert.equal(posts().length, beforeWires + 2);
    assert.deepEqual(JSON.parse(posts().at(-1).init.body),
        {project: 'SceneProj', clip_id: 's7', parent_clip_id: '', link_type: 'continue'});
    assert.ok(!sceneNode._minimaxTreeScene.edges.some(e => e.toId === 's7'));
    assert.ok(sceneNode._minimaxTreeScene.edges.some(e => e.toId === 's2'), 'sibling cut stays connected');
    sceneNode.onRemoved();
    await drainTimers();
    context.api.fetchApi = origFetchApi;

    // Deck view also renders dashed ghost placeholder card with escaped metadata
    assert.ok(elements.some(e => String(e.className || '').includes('ghost-next-card')), 'Deck renders ghost-next-card virtual placeholder');

    // Test 11: Canvas safe bottom padding clears bottom-left minimap & bottom-right HUD
    const tallClips = [];
    for (let i = 1; i <= 8; i++) {
        tallClips.push({
            clip_id: `t_${i}`,
            shot_tag: `Shot ${i}`,
            prompt: `shot ${i}`,
            parent_clip_id: i === 1 ? '' : 't_1',
            created_at: `2026-09-08 12:0${i}:00`,
            frames: 124,
            duration_seconds: 5.16,
            fps: 24,
            rating: 4,
            has_video: false,
        });
    }
    const origFetchTall = context.api.fetchApi;
    context.api.fetchApi = async (url) => {
        if (url.startsWith('/minimax/clip_bin/list')) {
            return { ok: true, json: async () => ({ clips: tallClips }) };
        }
        return origFetchTall(url);
    };
    const tallNode = {
        id: 102,
        type: 'MiniMaxClipBinTreePicker',
        size: [980, 560],
        addDOMWidget() {},
        setSize() {},
        widgets: [
            { name: 'project_name', value: 'TallProj' },
            { name: 'mode', value: 'Auto (首段全新 / 后续自动接力)' },
            { name: 'clip_selection', value: 't_8' },
            { name: 'filter_rating', value: 'All' },
            { name: 'view_mode', value: 'Tree (关系树)' },
        ],
    };
    context.setupClipBinPickerWidget(tallNode);
    await drainTimers();
    const insets = tallNode._minimaxGetCanvasSafeInsets(1.0);
    assert.equal(insets.bottom, 116, 'tall tree with minimap reserves 116px bottom safe inset');
    const snapRange = tallNode._minimaxGetCanvasSnapRange(1.0);
    const maxCardY = Math.max(...tallNode._minimaxTreeScene.placed.map(p => p.y + TREE_CARD_HEIGHT));
    const bottomMostCardScreenY = snapRange.minY + maxCardY;
    assert.ok(bottomMostCardScreenY <= 560 - 96 - 16, `bottom-most card (${bottomMostCardScreenY}) must scroll cleanly above minimap (top=464)`);
    tallNode.onRemoved();
    await drainTimers();
    context.api.fetchApi = origFetchTall;

    // Test 12: Newer root clips render at top by default, toggleable via root sort button
    const multiRootClips = [
        { clip_id: 'root_old', shot_tag: 'Root Old', prompt: 'old', parent_clip_id: '', created_at: '2026-09-08 10:00:00', frames: 124, duration_seconds: 5.16, fps: 24, rating: 4, has_video: false },
        { clip_id: 'child_old_1', shot_tag: 'Child Old 1', prompt: 'c1', parent_clip_id: 'root_old', created_at: '2026-09-08 10:01:00', frames: 124, duration_seconds: 5.16, fps: 24, rating: 4, has_video: false },
        { clip_id: 'root_new', shot_tag: 'Root New', prompt: 'new', parent_clip_id: '', created_at: '2026-09-08 12:00:00', frames: 124, duration_seconds: 5.16, fps: 24, rating: 5, has_video: false },
    ];
    const origFetchSort = context.api.fetchApi;
    context.api.fetchApi = async (url) => {
        if (url.startsWith('/minimax/clip_bin/list')) {
            return { ok: true, json: async () => ({ clips: multiRootClips }) };
        }
        return origFetchSort(url);
    };
    const beforeSortEls = elements.length;
    const sortNode = {
        id: 103,
        type: 'MiniMaxClipBinTreePicker',
        size: [980, 560],
        addDOMWidget() {},
        setSize() {},
        widgets: [
            { name: 'project_name', value: 'SortProj' },
            { name: 'mode', value: 'Auto (首段全新 / 后续自动接力)' },
            { name: 'clip_selection', value: 'latest' },
            { name: 'filter_rating', value: 'All' },
            { name: 'view_mode', value: 'Tree (关系树)' },
        ],
    };
    context.setupClipBinPickerWidget(sortNode);
    await drainTimers();
    const sortEls = elements.slice(beforeSortEls);
    const sortBtn = sortEls.find(e => e.dataset?.sortToggle === 'roots');
    assert.ok(sortBtn, 'root sort toggle button renders in bottom-right canvas HUD');
    assert.ok(sortBtn.className.includes('minimax-hud-toggle-on'), 'newest-roots-top is active by default');
    assert.ok(sortBtn.innerText.includes('新片头'), 'HUD sort button shows newest-roots label by default');
    const rowOf = (id) => sortNode._minimaxTreeScene.placed.find(p => p.item.id === id)?.row;
    assert.ok(rowOf('root_new') < rowOf('root_old'), 'newer root renders above older root by default');
    sortBtn.onclick({ stopPropagation() {} });
    await drainTimers();
    assert.equal(sortNode.properties.clip_bin_root_sort_desc, false, 'toggling sort persists root sort preference');
    assert.ok(!sortBtn.className.includes('minimax-hud-toggle-on'), 'toggling sort clears active HUD highlight');
    assert.ok(sortBtn.innerText.includes('早片头'), 'HUD sort button updates label to oldest-roots');
    assert.ok(rowOf('root_old') < rowOf('root_new'), 'toggling sort places older root above newer root');
    // Switching to Fresh Initial mode follows root sort order for the standalone ghost placeholder too
    const initialSortBtn = sortEls.find(e => e.className?.includes('minimax-seg-btn') && e.dataset?.modeKey === 'initial');
    initialSortBtn.onclick({ stopPropagation() {} });
    await drainTimers();
    assert.equal(sortNode._minimaxTreeScene.ghostNode.row, 2, 'initial ghost goes to bottom row when oldest-roots-top is active');
    sortBtn.onclick({ stopPropagation() {} });
    await drainTimers();
    assert.equal(sortNode._minimaxTreeScene.ghostNode.row, 0, 'initial ghost moves to row 0 when newest-roots-top is toggled back on');
    assert.equal(rowOf('root_new'), 1, 'newest existing root shifts directly below top initial ghost');
    assert.equal(rowOf('root_old'), 2, 'older existing root shifts to row 2 below newest root');
    sortNode.onRemoved();
    await drainTimers();
    context.api.fetchApi = origFetchSort;

    // Test 13: Project pill list wraps inside the rail and "+ New" uses the styled class
    const pickerCssSrc = fs.readFileSync(path.join(__dirname, '../web/clip_bin_picker.css'), 'utf8');
    for (const selector of ['.minimax-project-pills', '.minimax-project-pill-name', '.minimax-project-add-btn']) {
        assert.ok(pickerCssSrc.includes(selector), `${selector} is styled`);
    }
    assert.ok(/\.minimax-project-pills\s*\{[^}]*flex-wrap:\s*wrap/s.test(pickerCssSrc), 'project pills wrap inside the popover');
    assert.ok(elements.some(e => e.className === 'minimax-project-add-btn'), 'add-project button uses the styled class');
    assert.ok(pickerCssSrc.includes('.minimax-rail-pass-grid .minimax-filter-chip'), 'pass filter chips have base button styling');
    assert.ok(pickerCssSrc.includes('.minimax-rail-pass-grid .minimax-filter-chip.active'), 'pass filter chips have active button styling');
    assert.ok(pickerCssSrc.includes('.minimax-p1-decode-btn.is-loading'), 'stage Pass-1 decode button has loading style');
    assert.ok(pickerCssSrc.includes('.minimax-pass-micro-btn.is-loading'), 'micro Pass-1 decode button has loading style');
    assert.ok(pickerCssSrc.includes('@keyframes minimax-p1-spin'), 'Pass-1 decode spinner keyframes exist');
    assert.ok(pickerCssSrc.includes('.minimax-ios-back-card'), 'iOS peeking back card is styled');
    assert.ok(pickerCssSrc.includes('.minimax-ios-back-card.is-back-p1.is-derived'), 'truncated_x0 dashed peeking back card is styled');
    assert.ok(pickerCssSrc.includes('.minimax-ios-front-surface'), 'iOS front surface wrapper is styled');
    assert.ok(pickerCssSrc.includes('.minimax-ios-flip-btn'), 'iOS bottom-right flip button is styled');
    assert.ok(pickerCssSrc.includes('@keyframes minimax-ios-front-in'), 'iOS front-in swap animation exists');
    assert.ok(pickerCssSrc.includes('@keyframes minimax-ios-back-tuck'), 'iOS back-tuck swap animation exists');
    assert.ok(pickerCssSrc.includes('@keyframes minimax-ios-flip-spin'), 'iOS flip-spin icon animation exists');
    assert.ok(pickerCssSrc.includes('.minimax-p1-card-overlay'), 'undecoded Pass-1 card overlay is styled');
    assert.ok(pickerCssSrc.includes('.minimax-pass-badge.is-clickable'), 'clickable 2-pass compare badge is styled');

    // Test 14: Head-to-Tail (Tail Context) ghost port hit-test, sidebar arming, loop badge, and clear
    const origFetchTail = context.api.fetchApi;
    context.api.fetchApi = async (url) => {
        if (url.startsWith('/minimax/clip_bin/list')) {
            return {
                ok: true,
                async json() {
                    return {
                        project: 'TailProj',
                        available_projects: ['TailProj'],
                        clips: [
                            { clip_id: 'clip_201', shot_tag: 'Shot 201', rating: 4, duration_seconds: 6.6, created_at: '2026-04-10 12:00:00', parent_clip_id: null, frames: 158 },
                            { clip_id: 'clip_17', shot_tag: 'Shot 17', rating: 4, duration_seconds: 4.3, created_at: '2026-04-10 11:00:00', parent_clip_id: null, frames: 103 },
                        ],
                    };
                },
            };
        }
        return origFetchTail(url);
    };
    const tailWidgets = [
        { name: 'project_name', value: 'TailProj', type: 'text' },
        { name: 'mode', value: 'Auto (首段全新 / 后续自动接力)', type: 'combo' },
        { name: 'filter_rating', value: 'All (1-5 ⭐)', type: 'combo' },
        { name: 'clip_selection', value: 'clip_201', type: 'text' },
        { name: 'custom_clip_path', value: '', type: 'text' },
        { name: 'export_start_clip_id', value: '', type: 'text' },
        { name: 'branch_cut_frames', value: 0, type: 'number' },
        { name: 'scene_cut_after_id', value: '', type: 'text' },
        { name: 'view_mode', value: 'Tree (关系树)', type: 'combo' },
        { name: 'export_replacement', value: '', type: 'text' },
        { name: 'bridge_selection', value: '', type: 'text' },
    ];
    const tailNode = {
        type: 'MiniMaxClipBinTreePicker',
        comfyClass: 'MiniMaxClipBinTreePicker',
        widgets: tailWidgets,
        size: [840, 620],
        properties: {},
        addDOMWidget() {},
        setSize() {},
        setDirtyCanvas() {},
    };
    const beforeTailEls = elements.length;
    context.setupClipBinPickerWidget(tailNode);
    await drainTimers();
    const tailEls = elements.slice(beforeTailEls);
    const ghostBefore = tailNode._minimaxTreeScene.ghostNode;
    assert.ok(ghostBefore, 'ghost node exists for continuation');
    const portHit = tailNode._minimaxHitTestTree(ghostBefore.x + 224, ghostBefore.y + 86);
    assert.equal(portHit?.kind, 'ghost_tail_port', 'right edge of ghost card exposes draggable/clickable tail-context port');
    const tailCard = tailEls.find(e => e.className?.includes('minimax-tail-connect-card'));
    assert.ok(tailCard && tailCard.style.display !== 'none', 'sidebar tail-context selector is visible in continuation mode');
    const tailSelect = tailCard.children[1].children[0];
    tailSelect.value = 'clip_17';
    tailSelect.onchange();
    await drainTimers();
    const bridgeVal = JSON.parse(tailWidgets.find(w => w.name === 'bridge_selection').value);
    assert.deepEqual(bridgeVal, { mode: 'tail_connect', project: 'TailProj', left_clip_id: 'clip_201', rejoin_clip_id: 'clip_17' });
    assert.equal(tailNode._minimaxTreeScene.ghostSpec.kind, 'tail_connect', 'ghost card switches to tail_connect mode');
    assert.equal(tailNode._minimaxTreeScene.ghostRejoinEdge?.toId, 'clip_17', 'ghost rejoin edge connects to Shot 17');
    const ghostArmed = tailNode._minimaxTreeScene.ghostNode;
    const clearHit = tailNode._minimaxHitTestTree(ghostArmed.x + 224 - 18, ghostArmed.y + 18);
    assert.equal(clearHit?.kind, 'ghost_tail_clear', 'armed tail_connect ghost exposes top-right clear button');
    const tailClearBtn = tailCard.children[1].children[1];
    tailClearBtn.onclick({ stopPropagation() {} });
    await drainTimers();
    assert.equal(tailWidgets.find(w => w.name === 'bridge_selection').value, '', 'clearing tail context resets bridge_selection');
    assert.equal(tailNode._minimaxTreeScene.ghostSpec.kind, 'continue', 'clearing tail context restores normal continue ghost');

    // Fresh Initial mode also exposes right-edge tail-context port and arms left_clip_id: ""
    const tailInitBtn = tailEls.find(e => e.className?.includes('minimax-seg-btn') && e.dataset?.modeKey === 'initial');
    tailInitBtn.onclick({ stopPropagation() {} });
    await drainTimers();
    const initGhost = tailNode._minimaxTreeScene.ghostNode;
    assert.equal(initGhost?.spec?.kind, 'initial', 'initial mode shows standalone root ghost');
    const initPortHit = tailNode._minimaxHitTestTree(initGhost.x + 224, initGhost.y + 86);
    assert.equal(initPortHit?.kind, 'ghost_tail_port', 'initial root ghost also exposes right-edge tail-context port');
    tailSelect.value = 'clip_17';
    tailSelect.onchange();
    await drainTimers();
    const initBridgeVal = JSON.parse(tailWidgets.find(w => w.name === 'bridge_selection').value);
    assert.deepEqual(initBridgeVal, { mode: 'tail_connect', project: 'TailProj', left_clip_id: '', rejoin_clip_id: 'clip_17' });
    assert.equal(tailNode._minimaxTreeScene.ghostSpec.kind, 'tail_connect', 'initial ghost switches to tail-locked opening');
    assert.equal(tailNode._minimaxTreeScene.ghostRejoinEdge?.toId, 'clip_17', 'initial ghost draws rejoin edge to Shot 17');
    const placedShot17 = tailNode._minimaxTreeScene.placed.find(p => p.item.id === 'clip_17');
    assert.equal(tailNode._minimaxTreeScene.ghostRejoinEdge?.toY, placedShot17.y, 'initial ghost rejoin edge uses post-shift target Y (not ghost own row)');
    // Also verify connecting to the topmost root (clip_201, shifted from row 0 to row 1) points to clip_201, not ghost itself
    tailSelect.value = 'clip_201';
    tailSelect.onchange();
    await drainTimers();
    const placedShot201 = tailNode._minimaxTreeScene.placed.find(p => p.item.id === 'clip_201');
    assert.equal(tailNode._minimaxTreeScene.ghostRejoinEdge?.toY, placedShot201.y, 'initial ghost rejoin edge to row-0 root points to shifted row 1');
    assert.notEqual(tailNode._minimaxTreeScene.ghostRejoinEdge?.toY, tailNode._minimaxTreeScene.ghostNode.y, 'initial ghost rejoin edge must never point back to ghost own Y');

    tailNode.onRemoved();
    await drainTimers();
    context.api.fetchApi = origFetchTail;

    // Verify Two-Pass stage control visibility, pass filter, badges, ghost upgrade spec, and delete_pass2 modal call
    let deletedPass2Req = null;
    const tpClips = [
        { clip_id: 'clip_p1', shot_tag: 'Draft 1', parent_clip_id: '', rating: 4, has_pass2: false, pass1_resolution: [576, 320], resolution: [576, 320], frames: 124, duration_seconds: 5.16, fps: 24 },
        { clip_id: 'clip_p2', shot_tag: 'HD 2', parent_clip_id: 'clip_p1', rating: 5, has_pass2: true, pass1_resolution: [576, 320], pass2_resolution: [864, 480], resolution: [864, 480], frames: 124, duration_seconds: 5.16, fps: 24 },
    ];
    const origFetchTp = context.api.fetchApi;
    context.api.fetchApi = async (url, opts) => {
        if (url === '/minimax/clip_bin/delete_pass2') {
            deletedPass2Req = JSON.parse(opts.body);
            return { ok: true, json: async () => ({ success: true, clip: { ...tpClips[1], has_pass2: false } }) };
        }
        return { ok: true, json: async () => ({ clips: tpClips }) };
    };
    const origConfirmTp = context.confirm;
    context.confirm = () => true;
    const tpWidgets = [
        { name: 'project_name', value: 'TPProj' },
        { name: 'mode', value: 'Auto (首段全新 / 后续自动接力)' },
        { name: 'filter_rating', value: 'All (1-5 ⭐)' },
        { name: 'clip_selection', value: 'clip_p1' },
        { name: 'sampling_stage', value: 'two_pass' },
        { name: 'view_mode', value: 'Deck (卡片流)' },
    ];
    const tpGraph = { _nodes: [{ type: 'MiniMaxSecondPassPrepare', mode: 0 }] };
    const tpNode = {
        type: 'MiniMaxClipBinTreePicker',
        comfyClass: 'MiniMaxClipBinTreePicker',
        widgets: tpWidgets,
        graph: tpGraph,
        properties: { clip_bin_view: 'deck' },
        size: [1060, 640],
        addDOMWidget() {},
        setSize() {},
        setDirtyCanvas() {},
    };
    const beforeTpEls = elements.length;
    context.setupClipBinPickerWidget(tpNode);
    await drainTimers();
    const tpEls = elements.slice(beforeTpEls);
    const stageSection = tpEls.find(e => e.className?.includes('minimax-rail-stage-section'));
    assert.ok(stageSection && stageSection.style.display === 'flex', 'stage controls show when MiniMaxSecondPassPrepare is active');
    const passBadges = tpEls.filter(e => e.className?.includes('minimax-pass-badge'));
    assert.ok(passBadges.some(b => b.className.includes('is-pass2')) && passBadges.some(b => b.className.includes('is-pass1')), 'deck cards render P1 and P2 HD badges');
    const p1QuickBtn = passBadges.find(b => b.className.includes('is-upgrade-action'));
    assert.ok(p1QuickBtn && p1QuickBtn.tag === 'button', 'P1-only card badge is a clickable quick-upgrade button when two-pass is active');
    p1QuickBtn.onclick({ stopPropagation() {} });
    await drainTimers();
    assert.equal(tpWidgets.find(w => w.name === 'sampling_stage').value, 'pass2_only', 'clicking quick P2 badge arms pass2_only');
    assert.equal(tpWidgets.find(w => w.name === 'clip_selection').value, 'clip_p1', 'quick P2 badge targets clip_p1');
    const p1CancelBtn = elements.slice(beforeTpEls).filter(e => e.className?.includes('minimax-pass-badge') && e.className.includes('is-upgrade-action')).at(-1);
    p1CancelBtn.onclick({ stopPropagation() {} });
    await drainTimers();
    assert.equal(tpWidgets.find(w => w.name === 'sampling_stage').value, 'two_pass', 'clicking armed quick P2 badge again cancels back to two_pass');

    // Filter to P1 only
    const p1Chip = tpEls.find(e => e.dataset?.passFilter === 'pass1');
    assert.ok(p1Chip, 'pass filter chips exist');
    p1Chip.onclick({ stopPropagation() {} });
    await drainTimers();
    // Switch to pass2_only and verify in-place highlight (NO next-shot ghost card in Deck or Tree)
    const upgradeBtn = tpEls.find(e => e.dataset?.stageKey === 'pass2_only');
    assert.ok(upgradeBtn, 'pass2_only stage button exists');
    const beforeUpgradeEls = elements.length;
    upgradeBtn.onclick({ stopPropagation() {} });
    await drainTimers();
    assert.equal(tpWidgets.find(w => w.name === 'sampling_stage').value, 'pass2_only');
    const afterUpgradeEls = elements.slice(beforeUpgradeEls);
    const upgradeHint = tpEls.find(e => e.className?.includes('minimax-stage-upgrade-hint'));
    assert.ok(upgradeHint && upgradeHint.style.display === 'block' && upgradeHint.textContent.includes('Draft 1'), 'left rail shows in-place upgrade target hint');
    const deckGhostHidden = afterUpgradeEls.filter(e => e.className?.includes('ghost-next-card')).at(-1);
    assert.ok(deckGhostHidden && deckGhostHidden.style.display === 'none', 'deck hides next-shot ghost card in pass2_only');
    assert.ok(afterUpgradeEls.some(e => e.className?.includes('is-pass2-upgrade-target')), 'target deck card gets in-place upgrade highlight');
    assert.ok(afterUpgradeEls.some(e => e.className?.includes('minimax-pass-upgrade-ribbon')), 'target deck card renders upgrade ribbon');

    // Switch to Tree view and verify no ghostNode / no ghostEdge
    const treeViewBtn = tpEls.find(e => e.className?.includes('minimax-view-btn') && e.innerText === '关系树');
    assert.ok(treeViewBtn, 'tree view toggle exists');
    treeViewBtn.onclick({ stopPropagation() {} });
    await drainTimers();
    assert.equal(tpNode._minimaxTreeScene?.ghostSpec?.kind, 'pass2_upgrade', 'tree ghostSpec is pass2_upgrade');
    assert.equal(tpNode._minimaxTreeScene?.ghostNode, null, 'tree renders NO next-shot ghost node in pass2_only');
    assert.equal(tpNode._minimaxTreeScene?.ghostEdge, null, 'tree renders NO dashed next-shot edge in pass2_only');
    assert.equal(tpNode._minimaxTreeScene?.ghostSpec?.upgradeTargetClip?.clip_id, 'clip_p1', 'tree targets clip_p1 in place');
    const p1TreeEntry = tpNode._minimaxTreeScene?.placed?.find?.(p => p.item.id === 'clip_p1');
    assert.ok(p1TreeEntry, 'clip_p1 is placed in tree scene');
    assert.equal(tpNode._minimaxHitTestTree(p1TreeEntry.x + TREE_CARD_WIDTH - 24, p1TreeEntry.y + 16)?.kind, 'pass_upgrade', 'P1-only tree card corner badge hits pass_upgrade');

    // Hide stage controls when MiniMaxSecondPassPrepare is removed/muted
    tpGraph._nodes[0].mode = 2;
    tpNode._minimaxSyncTwoPassStage();
    assert.equal(stageSection.style.display, 'none', 'stage controls hide when no active MiniMaxSecondPassPrepare exists');

    tpNode.onRemoved();
    await drainTimers();
    context.api.fetchApi = origFetchTp;
    context.confirm = origConfirmTp;

    // Test 16: Stale missing clip_selection resets to latest and clears branch_cut_frames
    const origFetchStale = context.api.fetchApi;
    context.api.fetchApi = async (url) => {
        if (url.startsWith('/minimax/clip_bin/list')) {
            return {
                ok: true,
                json: async () => ({
                    project: 'StaleProj',
                    clips: [{ clip_id: 'clip_live_1', shot_tag: 'Shot 1', prompt: 'ok', parent_clip_id: '', created_at: '2026-12-27 11:00:00', frames: 73, duration_seconds: 3.04, fps: 24, rating: 4, has_video: false }],
                }),
            };
        }
        return origFetchStale(url);
    };
    const staleWidgets = [
        { name: 'project_name', value: 'StaleProj' },
        { name: 'mode', value: 'Auto (首段全新 / 后续自动接力)' },
        { name: 'filter_rating', value: 'All (1-5 ⭐)' },
        { name: 'clip_selection', value: 'clip_20260908_132221_438434_Shot1' },
        { name: 'branch_cut_frames', value: 39 },
        { name: 'view_mode', value: 'Tree (关系树)' },
    ];
    const staleNode = {
        type: 'MiniMaxClipBinTreePicker',
        comfyClass: 'MiniMaxClipBinTreePicker',
        widgets: staleWidgets,
        size: [980, 560],
        properties: {},
        addDOMWidget() {},
        setSize() {},
        setDirtyCanvas() {},
    };
    context.setupClipBinPickerWidget(staleNode);
    await drainTimers();
    assert.equal(staleWidgets.find(w => w.name === 'clip_selection').value, 'latest', 'stale missing clip_selection resets to latest');
    assert.equal(staleWidgets.find(w => w.name === 'branch_cut_frames').value, 0, 'stale branch_cut_frames resets to 0');
    staleNode.onRemoved();
    await drainTimers();
    context.api.fetchApi = origFetchStale;

    // Test 17: Pass-1 preview decode debounce + in-flight loading state across both buttons
    let p1DecodeCalls = 0;
    let resolveP1Decode = null;
    const p1Clip = {
        clip_id: 'clip_p1_debounce',
        shot_tag: 'Shot D',
        prompt: 'debounce test',
        parent_clip_id: '',
        created_at: '2026-12-27 12:00:00',
        frames: 73,
        duration_seconds: 3.04,
        fps: 24,
        rating: 5,
        has_video: true,
        video_url: '/view?filename=hd.mp4',
        has_pass2: true,
        has_pass1_latent: true,
        has_pass1_video: false,
        pass1_video_url: '',
        pass1_resolution: [512, 512],
        pass2_resolution: [768, 768],
    };
    const origFetchDebounce = context.api.fetchApi;
    context.api.fetchApi = async (url) => {
        if (url === '/minimax/clip_bin/render_pass1_preview') {
            p1DecodeCalls += 1;
            return new Promise((resolve) => { resolveP1Decode = resolve; });
        }
        if (url.startsWith('/minimax/clip_bin/list')) {
            return { ok: true, json: async () => ({ project: 'DebProj', clips: [p1Clip] }) };
        }
        return origFetchDebounce(url);
    };
    const debWidgets = [
        { name: 'project_name', value: 'DebProj' },
        { name: 'mode', value: 'Auto (首段全新 / 后续自动接力)' },
        { name: 'filter_rating', value: 'All (1-5 ⭐)' },
        { name: 'clip_selection', value: 'clip_p1_debounce' },
        { name: 'view_mode', value: 'Deck (卡片流)' },
    ];
    const debNode = {
        type: 'MiniMaxClipBinTreePicker',
        comfyClass: 'MiniMaxClipBinTreePicker',
        widgets: debWidgets,
        size: [1120, 1060],
        properties: { clip_bin_view: 'deck' },
        addDOMWidget() {},
        setSize() {},
        setDirtyCanvas() {},
    };
    const beforeDebEls = elements.length;
    context.setupClipBinPickerWidget(debNode);
    await drainTimers();
    const debEls = elements.slice(beforeDebEls);
    const debCard = debEls.find(e => e.className?.includes('minimax-clip-card') && !e.className.includes('auto-card') && !e.className.includes('initial-card'));
    assert.ok(debCard, 'debounce test clip card renders in deck');
    const beforeModalEls = elements.length;
    const playOverlayBtn = debEls.find(e => e.className?.includes('minimax-clip-play-overlay'))
        || debEls.find(e => e.className?.includes('minimax-clip-details-btn'))
        || debCard;
    playOverlayBtn.onclick?.({ stopPropagation() {} });
    await drainTimers();
    const modalElsDeb = elements.slice(beforeModalEls);
    const stageDecodeBtn = modalElsDeb.find(e => e.className?.includes('minimax-p1-decode-btn'));
    const passCardDeb = modalElsDeb.find(e => e.className === 'minimax-modal-pass-card');
    const findMicroBtn = () => elements.filter(e => e.className?.includes('minimax-pass-micro-btn')).at(-1);
    assert.ok(stageDecodeBtn && passCardDeb && findMicroBtn(), 'both Pass-1 decode buttons render in modal');
    const firstMicro = findMicroBtn();
    stageDecodeBtn.onclick();
    stageDecodeBtn.onclick();
    firstMicro.onclick();
    assert.equal(p1DecodeCalls, 1, 'rapid clicks across both decode buttons send only one request');
    assert.equal(stageDecodeBtn.disabled, true, 'stage decode button is immediately disabled while decoding');
    assert.ok(stageDecodeBtn.className.includes('is-loading'), 'stage decode button enters is-loading style');
    assert.equal(findMicroBtn().disabled, true, 'micro decode button immediately reflects disabled state');
    assert.ok(findMicroBtn().className.includes('is-loading'), 'micro decode button enters is-loading style');
    resolveP1Decode({
        ok: true,
        json: async () => ({
            success: true,
            pass1_video_url: '/view?filename=p1.mp4',
            pass1_video_bytes: 123456,
            clip: { ...p1Clip, has_pass1_video: true, pass1_video_url: '/view?filename=p1.mp4' },
        }),
    });
    await drainTimers();
    assert.equal(stageDecodeBtn.disabled, false, 'stage decode button clears disabled after decode finishes');
    assert.ok(!stageDecodeBtn.className.includes('is-loading'), 'stage decode button clears is-loading after finish');
    const resolvedMicro = findMicroBtn();
    assert.equal(resolvedMicro.disabled, false, 'micro button re-enables as View button after decode finishes');
    assert.ok(!resolvedMicro.className.includes('is-loading'), 'micro button clears is-loading after finish');
    const closeDeb = modalElsDeb.find(e => e.className === 'minimax-modal-close-btn');
    closeDeb?.onclick?.();
    debNode.onRemoved();
    await drainTimers();
    context.api.fetchApi = origFetchDebounce;

    // Test 18: Redesigned studio layout (Top Bar filters, Bottom Bar utils+HUD) & two_pass_mode modal banners
    const modeUiClips = [
        {
            clip_id: 'clip_m2_trunc', shot_tag: 'Shot M2', prompt: 'm2', parent_clip_id: '',
            created_at: '2026-12-27 12:30:00', frames: 73, duration_seconds: 3.04, fps: 24, rating: 5,
            has_video: true, video_url: '/view?filename=m2.mp4',
            has_pass2: true, has_pass1_latent: true, has_pass1_video: false, pass1_video_url: '',
            pass1_resolution: [512, 512], pass2_resolution: [768, 768], two_pass_mode: 'truncated_x0',
        },
        {
            clip_id: 'clip_m3_split', shot_tag: 'Shot M3', prompt: 'm3', parent_clip_id: 'clip_m2_trunc',
            created_at: '2026-12-27 12:35:00', frames: 73, duration_seconds: 3.04, fps: 24, rating: 4,
            has_video: true, video_url: '/view?filename=m3.mp4',
            has_pass2: false, has_pass1_latent: true, has_pass1_video: false, pass1_video_url: '',
            pass1_resolution: [512, 512], two_pass_mode: 'split_warmup',
        },
    ];
    const origFetchLayout = context.api.fetchApi;
    context.api.fetchApi = async (url) => {
        if (url.startsWith('/minimax/clip_bin/list')) {
            return { ok: true, json: async () => ({ project: 'LayoutProj', clips: modeUiClips }) };
        }
        return origFetchLayout(url);
    };
    const beforeLayoutEls = elements.length;
    const layoutNode = {
        type: 'MiniMaxClipBinTreePicker',
        comfyClass: 'MiniMaxClipBinTreePicker',
        widgets: [
            { name: 'project_name', value: 'LayoutProj' },
            { name: 'mode', value: 'Auto (首段全新 / 后续自动接力)' },
            { name: 'filter_rating', value: 'All (1-5 ⭐)' },
            { name: 'clip_selection', value: 'clip_m2_trunc' },
            { name: 'view_mode', value: 'Deck (卡片流)' },
        ],
        size: [1120, 860],
        properties: { clip_bin_view: 'deck' },
        addDOMWidget() {},
        setSize() {},
        setDirtyCanvas() {},
    };
    context.setupClipBinPickerWidget(layoutNode);
    await drainTimers();
    const layoutEls = elements.slice(beforeLayoutEls);
    const railEl = layoutEls.find(e => e.className === 'minimax-studio-rail');
    const mainEl = layoutEls.find(e => e.className === 'minimax-studio-main');
    const topBarEl = layoutEls.find(e => e.className === 'minimax-canvas-topbar');
    const bottomBarEl = layoutEls.find(e => e.className === 'minimax-canvas-bottombar');
    assert.ok(railEl && mainEl && topBarEl && bottomBarEl, 'redesigned shell mounts rail, main column, topbar, and bottombar');
    assert.ok(topBarEl.children.some(c => c.className === 'minimax-rail-view-grid'), 'view toggle lives in top bar');
    assert.ok(topBarEl.children.some(c => c.className?.includes('minimax-rail-search')), 'search input lives in top bar');
    assert.ok(topBarEl.children.some(c => c.className === 'minimax-rail-rating-grid'), 'rating filter lives in top bar');
    assert.ok(topBarEl.children.some(c => c.className === 'minimax-rail-pass-grid'), 'pass filter lives in top bar');
    assert.ok(!railEl.children.some(c => c.className === 'minimax-studio-util-row'), 'utility row removed from left rail');
    const bottomLeftEl = bottomBarEl.children.find(c => c.className === 'minimax-bottombar-left');
    const bottomRightEl = bottomBarEl.children.find(c => c.className === 'minimax-bottombar-right');
    assert.ok(bottomLeftEl.children.some(c => c.className === 'minimax-studio-util-row'), 'utility row lives in bottom-left bar');
    assert.ok(bottomRightEl.children.some(c => c.className === 'minimax-canvas-hud'), 'canvas HUD docked in bottom-right bar');
    assert.ok(layoutEls.some(e => e.className === 'minimax-pass-badge is-split'), 'deck renders Split badge for split_warmup clip');

    // Open modal for truncated_x0 clip and verify derived banner & subtext
    const playBtns = layoutEls.filter(e => e.className === 'minimax-clip-play-overlay');
    const beforeM2Html = htmlWrites.length;
    const beforeM2Els = elements.length;
    playBtns[0].onclick({ stopPropagation() {} });
    await drainTimers();
    const m2Html = htmlWrites.slice(beforeM2Html).join('\n');
    const m2Els = elements.slice(beforeM2Els);
    assert.ok(m2Html.includes('minimax-pass-mode-banner is-truncated_x0'), 'truncated_x0 modal renders mode banner');
    assert.ok(m2Html.includes('高清派生低清'), 'truncated_x0 modal clarifies HD-derived low-res Pass-1');
    assert.ok(m2Els.some(e => e.className === 'minimax-p1-empty-sub' && e.textContent.includes('截断 x0')), 'truncated_x0 empty state describes derived low-res');
    m2Els.find(e => e.className === 'minimax-modal-close-btn')?.onclick?.();

    // Open modal for split_warmup clip and verify continuous trajectory banner
    const beforeM3Html = htmlWrites.length;
    const beforeM3Els = elements.length;
    playBtns[1].onclick({ stopPropagation() {} });
    await drainTimers();
    const m3Html = htmlWrites.slice(beforeM3Html).join('\n');
    assert.ok(m3Html.includes('minimax-pass-mode-banner is-split_warmup'), 'split_warmup modal renders mode banner');
    assert.ok(m3Html.includes('连续轨迹'), 'split_warmup modal clarifies continuous trajectory');
    elements.slice(beforeM3Els).find(e => e.className === 'minimax-modal-close-btn')?.onclick?.();

    // Test 19: iOS-style diagonal overlapping Pass-1/2 card stack, bottom-right flip button, Wipe Compare badge, and Tree hit-tests
    assert.ok(layoutEls.some(e => e.className?.includes('is-pass2-stack') && e.className?.includes('is-truncated-stack')), 'truncated_x0 deck card gets stacked dashed classes');
    assert.ok(!layoutEls.some(e => e.className?.includes('is-pass2-stack') && e.children.some(c => c.className?.includes('minimax-pass-badge is-split'))), 'split_warmup card stays single-layer');
    const backCardEl = layoutEls.find(e => e.className?.includes('minimax-ios-back-card is-back-p1 is-derived'));
    const flipCornerBtn = layoutEls.find(e => e.className?.includes('minimax-ios-flip-btn'));
    assert.ok(backCardEl && backCardEl.title.includes('切看 1采'), 'Pass-2 deck card back-card tooltip uses action-oriented switch label');
    assert.ok(flipCornerBtn && flipCornerBtn.innerText === '⇄', 'Pass-2 deck card displays bottom-right flip button');
    assert.ok(!layoutEls.some(e => e.className?.includes('minimax-stack-back-tab')), 'old top-protruding stack tab is removed');

    // Click peeking back card -> flips Pass-1 card to front in place (shows overlay & blue Pass-2 HD back card)
    const beforeFlipEls = elements.length;
    backCardEl.onclick({ stopPropagation() {} });
    await drainTimers();
    const flippedEls = elements.slice(beforeFlipEls);
    assert.ok(flippedEls.some(e => e.className?.includes('is-flipped-p1')), 'clicking back card flips card to Pass-1 front');
    assert.ok(flippedEls.some(e => e.className?.includes('is-flip-animating')), 'clicking back card triggers iOS swap animation class');
    assert.ok(flippedEls.some(e => e.className?.includes('minimax-p1-card-overlay')), 'undecoded flipped Pass-1 card displays latent overlay');
    assert.ok(flippedEls.some(e => e.className?.includes('minimax-pass-badge is-pass1 is-clickable') && e.innerText === '1采'), 'flipped card top-right badge truthfully shows 1采');
    const flipBackCard = flippedEls.find(e => e.className?.includes('minimax-ios-back-card is-back-p2'));
    const flipBackCornerBtn = flippedEls.find(e => e.className?.includes('minimax-ios-flip-btn is-flipped-p1'));
    assert.ok(flipBackCard && flipBackCard.title.includes('切看 2采 HD'), 'flipped Pass-1 card back-card tooltip uses action-oriented switch label');
    assert.ok(flipBackCornerBtn, 'flipped Pass-1 card highlights bottom-right flip button');

    // Click bottom-right flip button -> flips back to Pass-2 HD, then verify top-right badge stays truthful
    const beforeFlip2Els = elements.length;
    flipBackCornerBtn.onclick({ stopPropagation() {} });
    await drainTimers();
    const flip2Els = elements.slice(beforeFlip2Els);
    const clickableBadge = flip2Els.find(e => e.className?.includes('minimax-pass-badge is-pass2 is-clickable'));
    assert.ok(clickableBadge && clickableBadge.innerText === '2采 HD', 'Pass-2 card renders clickable 2采 HD compare badge');

    // Even when queued in pass2_only (re-run) mode, an existing Pass-2 clip keeps its truthful 2采 HD top-right badge
    const beforeRerunEls = elements.length;
    const rerunNode = {
        type: 'MiniMaxClipBinTreePicker',
        comfyClass: 'MiniMaxClipBinTreePicker',
        graph: { _nodes: [{ id: 381, type: 'MiniMaxSecondPassPrepare', mode: 0, inputs: [], outputs: [] }], links: {} },
        widgets: [
            { name: 'project_name', value: 'LayoutProj' },
            { name: 'mode', value: 'Auto (首段全新 / 后续自动接力)' },
            { name: 'sampling_stage', value: 'pass2_only' },
            { name: 'filter_rating', value: 'All (1-5 ⭐)' },
            { name: 'clip_selection', value: 'clip_m2_trunc' },
            { name: 'view_mode', value: 'Deck (卡片流)' },
        ],
        size: [1120, 860],
        properties: { clip_bin_view: 'deck' },
        addDOMWidget() {},
        setSize() {},
        setDirtyCanvas() {},
    };
    context.setupClipBinPickerWidget(rerunNode);
    await drainTimers();
    const rerunEls = elements.slice(beforeRerunEls);
    assert.ok(rerunEls.some(e => e.className?.includes('minimax-pass-badge is-pass2 is-clickable') && e.innerText === '2采 HD'), 're-run Pass-2 target still shows truthful 2采 HD badge');
    assert.ok(rerunEls.some(e => e.className === 'minimax-pass-upgrade-ribbon' && e.innerText.includes('重跑二采')), 're-run Pass-2 target shows rerun ribbon instead of misleading upgrade badge');
    rerunNode.onRemoved();
    await drainTimers();
    const beforeWipeEls = elements.length;
    clickableBadge.onclick({ stopPropagation() {} });
    await drainTimers();
    const wipeModalEls = elements.slice(beforeWipeEls);
    const wipeStage = wipeModalEls.find(e => e.className?.includes('minimax-modal-compare-stage'));
    assert.ok(wipeStage && wipeStage.className.includes('is-wipe'), 'clicking 2-pass badge opens modal directly in wipe compare mode');
    wipeModalEls.find(e => e.className === 'minimax-modal-close-btn')?.onclick?.();

    // Verify Tree Canvas hitTestCanvas hits iOS top-left L-rim and bottom-right ⇄ button separately from compare badge
    const treeToggleBtn = layoutEls.find(e => e.className?.includes('minimax-view-btn') && e.innerText === '关系树');
    treeToggleBtn.onclick({ stopPropagation() {} });
    await drainTimers();
    const p2Entry = layoutNode._minimaxTreeScene.placed.find(p => p.item.id === 'clip_m2_trunc');
    const m3Entry = layoutNode._minimaxTreeScene.placed.find(p => p.item.id === 'clip_m3_split');
    assert.equal(layoutNode._minimaxHitTestTree(p2Entry.x - 5, p2Entry.y - 5)?.kind, 'pass_stack', 'Pass-2 tree card top-left corner rim hits pass_stack (flip)');
    assert.equal(layoutNode._minimaxHitTestTree(p2Entry.x - 5, p2Entry.y + 40)?.kind, 'pass_stack', 'Pass-2 tree card left peeking rim hits pass_stack (flip)');
    assert.equal(layoutNode._minimaxHitTestTree(p2Entry.x + TREE_CARD_WIDTH - 6, p2Entry.y + 172 - 6)?.kind, 'pass_stack', 'Pass-2 tree card bottom-right flip button hits pass_stack');
    assert.equal(layoutNode._minimaxHitTestTree(p2Entry.x + TREE_CARD_WIDTH - 24, p2Entry.y + 16)?.kind, 'pass_compare', 'Pass-2 tree card corner badge hits pass_compare (wipe modal)');
    assert.notEqual(layoutNode._minimaxHitTestTree(m3Entry.x - 5, m3Entry.y - 5)?.kind, 'pass_stack', 'single-layer split_warmup card has no top-left stack rim hit');
    assert.notEqual(layoutNode._minimaxHitTestTree(m3Entry.x + TREE_CARD_WIDTH - 6, m3Entry.y + 172 - 6)?.kind, 'pass_stack', 'single-layer split_warmup card has no bottom-right flip hit');
    assert.notEqual(layoutNode._minimaxHitTestTree(m3Entry.x + TREE_CARD_WIDTH - 24, m3Entry.y + 16)?.kind, 'pass_upgrade', 'split_warmup card does not expose pass_upgrade hit');

    layoutNode.onRemoved();
    await drainTimers();
    context.api.fetchApi = origFetchLayout;

    console.log('PASS: inline rename, metadata escaping, node subscription cleanup, export-only isolation, saver context sync, and zh/en locale switching');
})().catch(error => { console.error(error); process.exitCode = 1; });
