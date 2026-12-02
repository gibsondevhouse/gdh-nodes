// Pure UI logic for GDH_SDXLLoader. No ComfyUI imports, so this module runs in
// both the browser and plain Node (see tests/frontend/sdxl_loader_ui.test.mjs).
// The extension glue lives in ./sdxl_loader.js.

export const NODE_ID = "GDH_SDXLLoader";
export const MAX_LORAS = 5;
export const SLOT_FIELDS = ["enabled", "name", "strength_model", "strength_clip"];
export const STRENGTH_FIELDS = ["strength_model", "strength_clip"];

export const COUNT_WIDGET = "lora_count";
export const ADD_LABEL = "+ Add LoRA";
export const REMOVE_LABEL = "- Remove LoRA";
export const LOCK_LABEL = "Lock model/clip";
export const LOCK_PROPERTY = "gdh.sdxlLoader.lockStrengths";
export const READY_FLAG = "__gdhSdxlLoaderReady";

const SYNC_GUARD = "__gdhSdxlLoaderSyncing";
const WRAPPED_FLAG = "__gdhSdxlLoaderStrengthWrapped";

export const slotWidgetName = (slot, field) => `lora_${slot}_${field}`;

export function findWidget(node, name) {
    return (node.widgets ?? []).find((widget) => widget.name === name);
}

export function setWidgetVisible(widget, visible) {
    if (!widget) return;
    // Set both: deriveWidgetVisibility() reads widget.hidden ?? options.hidden,
    // and the two canvases consult them at different times.
    widget.hidden = !visible;
    widget.options ??= {};
    widget.options.hidden = !visible;
}

export function readCount(node) {
    const widget = findWidget(node, COUNT_WIDGET);
    const value = Number(widget?.value);
    if (!Number.isFinite(value)) return 1;
    return Math.min(MAX_LORAS, Math.max(0, Math.round(value)));
}

export function writeCount(node, value) {
    const widget = findWidget(node, COUNT_WIDGET);
    if (!widget) return;
    widget.value = Math.min(MAX_LORAS, Math.max(0, value));
}

export function markDirty(node) {
    node.setDirtyCanvas?.(true, true);
    node.graph?.setDirtyCanvas?.(true, true);
}

export function syncSlots(node) {
    // lora_count only carries the visible slot count, so it stays hidden even
    // though it is the value the buttons write to.
    setWidgetVisible(findWidget(node, COUNT_WIDGET), false);

    const count = readCount(node);
    for (let slot = 1; slot <= MAX_LORAS; slot += 1) {
        const visible = slot <= count;
        for (const field of SLOT_FIELDS) {
            setWidgetVisible(findWidget(node, slotWidgetName(slot, field)), visible);
        }
    }
}

export function resizeNode(node) {
    if (typeof node.computeSize !== "function" || typeof node.setSize !== "function") return;
    // Hidden widgets drop out of computeSize, so re-apply its minimum width
    // while keeping whatever width the user dragged the node to.
    const [minWidth, height] = node.computeSize();
    node.setSize([Math.max(node.size?.[0] ?? 0, minWidth), height]);
    markDirty(node);
}

// --- Strength lock -------------------------------------------------------
// Model strength is the master value when the lock is switched on: every slot
// (visible or hidden) gets CLIP = model. While locked, editing either slider
// mirrors the other for that slot.

export function readLock(node) {
    const toggle = findWidget(node, LOCK_LABEL);
    if (toggle) return Boolean(toggle.value);
    return Boolean(node.properties?.[LOCK_PROPERTY]);
}

export function writeLock(node, enabled) {
    node.properties ??= {};
    node.properties[LOCK_PROPERTY] = Boolean(enabled);
    const toggle = findWidget(node, LOCK_LABEL);
    if (toggle) toggle.value = Boolean(enabled);
}

export function syncAllStrengths(node) {
    let changed = false;
    for (let slot = 1; slot <= MAX_LORAS; slot += 1) {
        const model = findWidget(node, slotWidgetName(slot, "strength_model"));
        const clip = findWidget(node, slotWidgetName(slot, "strength_clip"));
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

export function setLock(node, enabled) {
    writeLock(node, enabled);
    if (enabled) syncAllStrengths(node);
    markDirty(node);
}

export function mirrorSlotStrength(node, slot, sourceField) {
    if (!readLock(node) || node[SYNC_GUARD]) return false;

    const targetField =
        sourceField === "strength_model" ? "strength_clip" : "strength_model";
    const source = findWidget(node, slotWidgetName(slot, sourceField));
    const target = findWidget(node, slotWidgetName(slot, targetField));
    if (!source || !target) return false;

    const value = Number(source.value);
    if (!Number.isFinite(value)) return false;

    node[SYNC_GUARD] = true;
    try {
        target.value = value;
    } finally {
        node[SYNC_GUARD] = false;
    }
    markDirty(node);
    return true;
}

export function wrapStrengthWidgets(node) {
    for (let slot = 1; slot <= MAX_LORAS; slot += 1) {
        for (const field of STRENGTH_FIELDS) {
            const widget = findWidget(node, slotWidgetName(slot, field));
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
    // Record the change so Ctrl+Z and the unsaved-changes marker see it.
    node.graph?.beforeChange?.();
    writeCount(node, nextValue);
    if (readLock(node)) syncAllStrengths(node);
    syncSlots(node);
    resizeNode(node);
    node.graph?.afterChange?.();
}

// --- Reordering ----------------------------------------------------------
// Swaps all four widget values of two adjacent slots. Schema order is
// untouched: only values move, exactly as if the user retyped them.

export function swapSlots(node, slotA, slotB) {
    if (slotA === slotB) return false;

    const pairs = SLOT_FIELDS.map((field) => [
        findWidget(node, slotWidgetName(slotA, field)),
        findWidget(node, slotWidgetName(slotB, field)),
    ]);
    if (pairs.some(([first, second]) => !first || !second)) return false;

    node.graph?.beforeChange?.();
    for (const [first, second] of pairs) {
        const value = first.value;
        first.value = second.value;
        second.value = value;
    }
    node.graph?.afterChange?.();
    markDirty(node);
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

// --- Wiring --------------------------------------------------------------

function finalizeUiWidget(widget) {
    if (!widget) return;
    // graphToPrompt() (unlike workflow serialization) only checks
    // options.serialize === false, so it has to be set in the widget options.
    widget.serialize = false;
    widget.options ??= {};
    widget.options.serialize = false;
}

export function ensureUi(node) {
    node.widgets ??= [];
    if (typeof node.addWidget !== "function") return;

    const uiOptions = { serialize: false, socketless: true };

    if (!findWidget(node, LOCK_LABEL)) {
        const toggle = node.addWidget(
            "toggle",
            LOCK_LABEL,
            Boolean(node.properties?.[LOCK_PROPERTY]),
            (value) => setLock(node, value),
            { ...uiOptions },
        );
        finalizeUiWidget(toggle);
    }

    if (!findWidget(node, ADD_LABEL)) {
        finalizeUiWidget(
            node.addWidget(
                "button",
                ADD_LABEL,
                null,
                () => {
                    const count = readCount(node);
                    if (count < MAX_LORAS) applyCount(node, count + 1);
                },
                { ...uiOptions },
            ),
        );
    }

    if (!findWidget(node, REMOVE_LABEL)) {
        finalizeUiWidget(
            node.addWidget(
                "button",
                REMOVE_LABEL,
                null,
                () => {
                    const count = readCount(node);
                    if (count > 0) applyCount(node, count - 1);
                },
                { ...uiOptions },
            ),
        );
    }
}

function applyStoredLock(node) {
    const stored = node.properties?.[LOCK_PROPERTY];
    if (stored === undefined) return;
    const toggle = findWidget(node, LOCK_LABEL);
    if (toggle && toggle.value !== Boolean(stored)) toggle.value = Boolean(stored);
}

export function refreshNode(node) {
    ensureUi(node);
    applyStoredLock(node);
    syncSlots(node);
    resizeNode(node);
}

export function setupNode(node, retries = 2) {
    if (!node || node[READY_FLAG]) return;
    ensureUi(node);
    if (!findWidget(node, COUNT_WIDGET)) {
        if (retries > 0) {
            // In Nodes 2.0 widgets can land a tick after node creation.
            setTimeout(() => setupNode(node, retries - 1), 0);
        }
        return;
    }
    wrapStrengthWidgets(node);
    syncSlots(node);
    resizeNode(node);
    node[READY_FLAG] = true;
}
