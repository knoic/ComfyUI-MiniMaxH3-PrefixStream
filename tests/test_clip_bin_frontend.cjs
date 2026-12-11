// Exercise actual gallery/modal rendering with hostile metadata, without ComfyUI.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const elements = [];
const htmlWrites = [];
class Element {
    constructor(tag) {
        this.tag = tag;
        this.children = [];
        this.style = {};
        this._dataset = {};
        this.classList = { add() {}, remove() {} };
        elements.push(this);
    }
    get dataset() { return this._dataset; }
    set innerHTML(value) { htmlWrites.push(value); this.children = []; }
    appendChild(child) { this.children.push(child); child.parentNode = this; }
    addEventListener() {}
    querySelector() { return new Element('placeholder'); }
    querySelectorAll() { return []; }
    remove() {}
    pause() {}
}

(async () => {
    const hostile = '<img src=x onerror="globalThis.pwned=true"> & \'quoted\'';
    const clip1 = { clip_id: 'shot1_id', shot_tag: 'Shot 1', prompt: hostile, parent_clip_id: '',
        created_at: '2026-09-08 12:00:00', frames: 124, duration_seconds: 5.16, fps: 24,
        rating: 4, has_video: true, video_url: '/view?filename=shot1.mp4' };
    const clip2 = { clip_id: hostile, shot_tag: hostile, prompt: hostile, parent_clip_id: 'shot1_id',
        created_at: hostile, frames: hostile, duration_seconds: hostile, fps: hostile,
        rating: 3, has_video: true, video_url: '/view?filename=video.mp4' };
    const timers = [];
    const listeners = new Map();
    let currentLocale = 'zh';
    const context = vm.createContext({
        document: { createElement: tag => new Element(tag), getElementById: () => null,
            head: new Element('head'), body: new Element('body') },
        window: { addEventListener() {}, removeEventListener() {} },
        app: {
            registerExtension() {},
            extensionManager: { setting: { get: (k) => (k === 'Comfy.Locale' ? currentLocale : null) } },
        },
        api: { fetchApi: async () => ({ ok: true, json: async () => ({ clips: [clip1, clip2] }) }),
            addEventListener: (key, fn) => listeners.set(key, fn),
            removeEventListener: key => listeners.delete(key) },
        setTimeout: fn => { timers.push(fn); return timers.length; }, clearTimeout() {},
        URL, console, encodeURIComponent,
    });
    const source = fs.readFileSync(path.join(__dirname, '../web/clip_bin_picker.js'), 'utf8')
        .replace(/^import .*;\r?\n/gm, '')
        .replaceAll('import.meta.url', '"https://localhost/extensions/clip_bin_picker.js"');
    vm.runInContext(source, context);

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
    const play = elements.find(e => e.className === 'minimax-clip-play-overlay');
    assert.ok(play, 'gallery renders the video card');
    play.onclick({ stopPropagation() {} });
    assert.ok(elements.find(e => e.className === 'minimax-modal-meta'), 'modal renders');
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
    assert.equal(listeners.size, 2);
    node.onRemoved();
    await drainTimers();
    assert.equal(listeners.size, 0, 'deleted nodes release API subscriptions');

    // Test 2: Tree View with MiniMaxClipBinTreePicker
    const beforeCount = elements.length;
    const treeNode = { id: 2, type: 'MiniMaxClipBinTreePicker', size: [680, 440], addDOMWidget() {}, setSize() {}, widgets: [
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
    const cardHit = treeNode._minimaxHitTestTree(firstCard.x + 50, firstCard.y + 40);
    assert.equal(cardHit?.kind, 'card', 'canvas hitTest detects card body');
    const starHit = treeNode._minimaxHitTestTree(firstCard.x + 15, firstCard.y + 135);
    assert.equal(starHit?.kind, 'star', 'canvas hitTest detects star rating');
    assert.equal(starHit?.star, 1, 'canvas hitTest identifies star index');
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

    console.log('PASS: gallery/modal/tree metadata escaping, node subscription cleanup, export-only isolation, saver context sync, and zh/en locale switching');
})().catch(error => { console.error(error); process.exitCode = 1; });
