import { app } from "../../scripts/app.js";

const NODE_ID = "GDH_SDXLLoader";
const MAX_LORAS = 5;
const SLOT_FIELDS = ["enabled", "name", "strength_model", "strength_clip"];
const COUNT_WIDGET = "lora_count";
const ADD_LABEL = "+ Add LoRA";
const REMOVE_LABEL = "- Remove LoRA";
const READY_FLAG = "__gdhSdxlLoaderReady";

const slotWidgetName = (slot, field) => `lora_${slot}_${field}`;

function findWidget(node, name) {
    return (node.widgets ?? []).find((widget) => widget.name === name);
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

function syncSlots(node) {
    // lora_count only carries the visible slot count, so it stays hidden even
    // though it is the value buttons write to.
    setWidgetVisible(findWidget(node, COUNT_WIDGET), false);

    const count = readCount(node);
    for (let slot = 1; slot <= MAX_LORAS; slot += 1) {
        const visible = slot <= count;
        for (const field of SLOT_FIELDS) {
            setWidgetVisible(findWidget(node, slotWidgetName(slot, field)), visible);
        }
    }
}

function resizeNode(node) {
    if (typeof node.computeSize !== "function" || typeof node.setSize !== "function") return;
    // Hidden widgets drop out of computeSize, so re-apply its minimum width
    // while keeping whatever width the user dragged the node to.
    const [minWidth, height] = node.computeSize();
    node.setSize([Math.max(node.size?.[0] ?? 0, minWidth), height]);
    node.setDirtyCanvas?.(true, true);
    node.graph?.setDirtyCanvas?.(true, true);
}

function applyCount(node, nextValue) {
    // Record the change so Ctrl+Z and the unsaved-changes marker see it.
    node.graph?.beforeChange?.();
    writeCount(node, nextValue);
    syncSlots(node);
    resizeNode(node);
    node.graph?.afterChange?.();
}

function ensureButtons(node) {
    node.widgets ??= [];
    if (findWidget(node, ADD_LABEL) && findWidget(node, REMOVE_LABEL)) return;
    if (typeof node.addWidget !== "function") return;

    // graphToPrompt() (unlike workflow serialization) only checks
    // options.serialize === false, so it has to be set in the widget options.
    const buttonOptions = { serialize: false, socketless: true };

    const addButton = node.addWidget(
        "button",
        ADD_LABEL,
        null,
        () => {
            const count = readCount(node);
            if (count < MAX_LORAS) applyCount(node, count + 1);
        },
        { ...buttonOptions },
    );
    const removeButton = node.addWidget(
        "button",
        REMOVE_LABEL,
        null,
        () => {
            const count = readCount(node);
            if (count > 0) applyCount(node, count - 1);
        },
        { ...buttonOptions },
    );

    // Belt and braces for canvas code that reads the widget flag directly.
    for (const button of [addButton, removeButton]) {
        if (!button) continue;
        button.serialize = false;
        button.options ??= {};
        button.options.serialize = false;
    }
}

function syncAll(node) {
    if (!findWidget(node, COUNT_WIDGET)) return false;
    ensureButtons(node);
    syncSlots(node);
    resizeNode(node);
    return true;
}

function setupNode(node, retries = 2) {
    if (!node || node[READY_FLAG]) return;
    if (syncAll(node)) {
        node[READY_FLAG] = true;
        return;
    }
    if (retries > 0) {
        // In Nodes 2.0 widgets can land a tick after node creation.
        setTimeout(() => setupNode(node, retries - 1), 0);
    }
}

app.registerExtension({
    name: "GDH.SDXLLoaderUI",
    beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData?.name !== NODE_ID) return;

        // Prototype hooks run for every instance and avoid depending on an
        // async nodeCreated callback firing before configure().
        const onNodeCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const result = onNodeCreated?.apply(this, arguments);
            setupNode(this);
            return result;
        };

        // Preserve any existing handler; never mutate the configure argument.
        const onConfigure = nodeType.prototype.onConfigure;
        nodeType.prototype.onConfigure = function () {
            const result = onConfigure?.apply(this, arguments);
            if (this[READY_FLAG]) {
                syncSlots(this);
                resizeNode(this);
            } else {
                setupNode(this);
            }
            return result;
        };
    },
});
