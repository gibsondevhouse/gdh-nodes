// Pure UI logic for GDH_SDXLLoader. No ComfyUI imports, so this module runs in
// both the browser and plain Node (see tests/frontend/sdxl_loader_ui.test.mjs).
// Kept as `.js` rather than `.mjs` to avoid Windows MIME-type issues; ComfyUI's
// /extensions glob picks it up too, which is harmless because it has no
// top-level side effects and ES modules deduplicate by URL.
// The extension glue lives in ./sdxl_loader.js.

export const NODE_ID = "GDH_SDXLLoader";
export const MAX_LORAS = 5;
export const SLOT_FIELDS = ["enabled", "name", "strength_model", "strength_clip"];
const STRENGTH_FIELDS = ["strength_model", "strength_clip"];

const COUNT_WIDGET = "lora_count";
export const ADD_LABEL = "+ Add LoRA";
export const REMOVE_LABEL = "- Remove LoRA";
export const LOCK_LABEL = "Lock model/clip";
export const LOCK_PROPERTY = "gdh.sdxlLoader.lockStrengths";
export const READY_FLAG = "__gdhSdxlLoaderReady";

const SYNC_GUARD = "__gdhSdxlLoaderSyncing";
const WRAPPED_FLAG = "__gdhSdxlLoaderStrengthWrapped";

const slotWidgetName = (slot, field) => `lora_${slot}_${field}`;

export function findWidget(node, name) {
    return (node.widgets ?? []).find((widget) => widget.name === name);
}

function slotWidgets(node, slot) {
    const widgets = {};
    for (const field of SLOT_FIELDS) {
        widgets[field] = findWidget(node, slotWidgetName(slot, field));
    }
    return widgets;
}

function setWidgetVisible(widget, visible) {
    if (!widget) return;
    // Set both: deriveWidgetVisibility() reads widget.hidden ?? options.hidden,
    // and the two canvases consult them at different times.
    widget.hidden = !visible;
    widget.options ??= {};
    widget.options.hidden = !visible;
}

function readCount(node) {
    const widget = findWidget(node, COUNT_WIDGET);
    const value = Number(widget?.value);
    if (!Number.isFinite(value)) return 1;
    return Math.min(MAX_LORAS, Math.max(0, Math.round(value)));
}

function writeCount(node, value) {
    const widget = findWidget(node, COUNT_WIDGET);
    if (!widget) return;
    widget.value = Math.min(MAX_LORAS, Math.max(0, value));
}

function markDirty(node) {
    node.setDirtyCanvas?.(true, true);
    node.graph?.setDirtyCanvas?.(true, true);
}

function syncButtons(node, count) {
    const addButton = findWidget(node, ADD_LABEL);
    if (addButton) addButton.disabled = count >= MAX_LORAS;

    const removeButton = findWidget(node, REMOVE_LABEL);
    if (removeButton) removeButton.disabled = count <= 0;
}

function syncSlots(node) {
    // lora_count only carries the visible slot count, so it stays hidden even
    // though it is the value the buttons write to.
    setWidgetVisible(findWidget(node, COUNT_WIDGET), false);

    const count = readCount(node);
    for (let slot = 1; slot <= MAX_LORAS; slot += 1) {
        const visible = slot <= count;
        const widgets = slotWidgets(node, slot);
        for (const field of SLOT_FIELDS) {
            setWidgetVisible(widgets[field], visible);
        }
    }
    syncButtons(node, count);
}

function resizeNode(node, { keepHeight = false } = {}) {
    if (typeof node.computeSize !== "function" || typeof node.setSize !== "function") return;
    // Hidden widgets drop out of computeSize, so re-apply its minimum width
    // while keeping whatever width the user dragged the node to.
    const [minWidth, height] = node.computeSize();
    // On load, a height the user dragged the node to is theirs to keep.
    const tall = keepHeight ? Math.max(node.size?.[1] ?? 0, height) : height;
    node.setSize([Math.max(node.size?.[0] ?? 0, minWidth), tall]);
    markDirty(node);
}

// --- Change tracking -----------------------------------------------------
// This frontend's ChangeTracker listens to the canvas `before-change` /
// `after-change` events, not to graph.beforeChange(). ComfyUI's own row
// changes do both, so mirror that and fall back on older builds.

function emitChange(node, before) {
    const graph = node.graph;
    if (before) graph?.beforeChange?.();
    else graph?.afterChange?.();

    graph?.canvasAction?.((canvas) => {
        const emit = before ? canvas?.emitBeforeChange : canvas?.emitAfterChange;
        emit?.call(canvas);
    });
}

function withCanvasChange(node, action) {
    emitChange(node, true);
    try {
        return action();
    } finally {
        emitChange(node, false);
    }
}

// --- Strength lock -------------------------------------------------------
// Model strength is the master value when the lock is switched on: every
// visible slot gets CLIP = model (slots added while locked sync as they
// appear). While locked, editing either strength field mirrors the other.

// The property is the source of truth; the toggle only displays it.
export function readLock(node) {
    return Boolean(node.properties?.[LOCK_PROPERTY]);
}

// Pull the displayed toggle back in line with the property. Runs after
// configure(), which is also when pasted/cloned nodes restore properties.
function syncToggle(node) {
    const stored = readLock(node);
    const toggle = findWidget(node, LOCK_LABEL);
    if (toggle && toggle.value !== stored) toggle.value = stored;
    return stored;
}

function writeLock(node, enabled) {
    node.properties ??= {};
    node.properties[LOCK_PROPERTY] = Boolean(enabled);
    const toggle = findWidget(node, LOCK_LABEL);
    if (toggle) toggle.value = Boolean(enabled);
}

function syncVisibleStrengths(node) {
    let changed = false;
    for (let slot = 1; slot <= readCount(node); slot += 1) {
        const { strength_model: model, strength_clip: clip } = slotWidgets(node, slot);
        if (!model || !clip) continue;
        const value = Number(model.value);
        if (Number.isFinite(value) && clip.value !== value) {
            clip.value = value;
            changed = true;
        }
    }
    if (changed) markDirty(node);
    return changed;
}

function setLock(node, enabled) {
    withCanvasChange(node, () => {
        writeLock(node, enabled);
        if (enabled) syncVisibleStrengths(node);
        markDirty(node);
    });
}

function mirrorSlotStrength(node, slot, sourceField) {
    if (!readLock(node) || node[SYNC_GUARD]) return false;

    const targetField =
        sourceField === "strength_model" ? "strength_clip" : "strength_model";
    const widgets = slotWidgets(node, slot);
    const source = widgets[sourceField];
    const target = widgets[targetField];
    if (!source || !target) return false;

    const value = Number(source.value);
    if (!Number.isFinite(value) || target.value === value) return false;

    node[SYNC_GUARD] = true;
    try {
        target.value = value;
    } finally {
        node[SYNC_GUARD] = false;
    }
    markDirty(node);
    return true;
}

// Both renderers call the live widget's callback after a value change: the
// legacy canvas from the concrete widget's setValue(), and Nodes 2.0 from its
// Vue update handler (processedWidgetRenderModel.createWidgetUpdateHandler)
// after writing the live widget. Wrapping the callback therefore mirrors in
// both canvases without a second renderer-specific path. Verified against
// comfyui_frontend_package 1.59.15.
function wrapStrengthWidgets(node) {
    for (let slot = 1; slot <= MAX_LORAS; slot += 1) {
        const widgets = slotWidgets(node, slot);
        for (const field of STRENGTH_FIELDS) {
            const widget = widgets[field];
            if (!widget || widget[WRAPPED_FLAG]) continue;
            widget[WRAPPED_FLAG] = true;

            const original = widget.callback;
            widget.callback = function () {
                const result = original?.apply(this, arguments);
                mirrorSlotStrength(node, slot, field);
                return result;
            };
        }
    }
}

// --- Slot count ----------------------------------------------------------

export function applyCount(node, nextValue) {
    withCanvasChange(node, () => {
        writeCount(node, nextValue);
        if (readLock(node)) syncVisibleStrengths(node);
        syncSlots(node);
        resizeNode(node);
    });
}

// --- Reordering ----------------------------------------------------------
// Swaps all four widget values of two adjacent slots. Schema order is
// untouched: only values move, exactly as if the user retyped them.

export function swapSlots(node, slotA, slotB) {
    if (slotA === slotB) return false;

    const first = slotWidgets(node, slotA);
    const second = slotWidgets(node, slotB);
    if (SLOT_FIELDS.some((field) => !first[field] || !second[field])) return false;

    withCanvasChange(node, () => {
        for (const field of SLOT_FIELDS) {
            const value = first[field].value;
            first[field].value = second[field].value;
            second[field].value = value;
        }
        markDirty(node);
    });
    return true;
}

export function reorderMenuItems(node) {
    const count = readCount(node);
    const items = [];
    for (let slot = 1; slot < count; slot += 1) {
        const first = slot;
        const second = slot + 1;
        items.push({
            content: `Swap LoRA ${first} \u2194 ${second}`,
            callback: () => swapSlots(node, first, second),
        });
    }
    return items;
}

export function appendReorderItems(node, options) {
    if (!Array.isArray(options)) return options;
    const items = reorderMenuItems(node);
    if (items.length === 0) return options;
    if (options.length > 0 && options[options.length - 1] !== null) {
        options.push(null);
    }
    options.push(...items);
    return options;
}

// --- Wiring --------------------------------------------------------------

function finalizeUiWidget(widget) {
    if (!widget) return;
    // graphToPrompt() (unlike workflow serialization) only checks
    // options.serialize === false, so it has to be set in the widget options.
    widget.serialize = false;
    widget.options ??= {};
    widget.options.serialize = false;
}

function addUiWidget(node, type, name, value, callback) {
    if (typeof node.addWidget !== "function") return undefined;
    const widget = node.addWidget(type, name, value, callback, {
        serialize: false,
        socketless: true,
    });
    finalizeUiWidget(widget);
    return widget;
}

export function ensureUi(node) {
    node.widgets ??= [];

    if (!findWidget(node, LOCK_LABEL)) {
        addUiWidget(
            node,
            "toggle",
            LOCK_LABEL,
            Boolean(node.properties?.[LOCK_PROPERTY]),
            (value) => setLock(node, value),
        );
    }

    if (!findWidget(node, ADD_LABEL)) {
        addUiWidget(node, "button", ADD_LABEL, null, () => {
            const count = readCount(node);
            if (count < MAX_LORAS) applyCount(node, count + 1);
        });
    }

    if (!findWidget(node, REMOVE_LABEL)) {
        addUiWidget(node, "button", REMOVE_LABEL, null, () => {
            const count = readCount(node);
            if (count > 0) applyCount(node, count - 1);
        });
    }
}

export function refreshNode(node, options) {
    ensureUi(node);
    syncToggle(node);
    // Restored or replaced widgets can miss the first wrap; configure() and
    // later refreshes are the reliable second pass.
    wrapStrengthWidgets(node);
    syncSlots(node);
    resizeNode(node, options);
}

export function setupNode(node, retries = 2, options) {
    if (!node || node[READY_FLAG]) return;
    if (!findWidget(node, COUNT_WIDGET)) {
        if (retries > 0) {
            // Some frontend builds can deliver widgets a tick after creation;
            // wait before appending UI widgets so they always land at the end.
            setTimeout(() => setupNode(node, retries - 1, options), 0);
        }
        return;
    }
    refreshNode(node, options);
    node[READY_FLAG] = true;
}
