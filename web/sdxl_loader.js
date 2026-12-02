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
    const [, height] = node.computeSize();
    node.setSize([node.size?.[0] ?? 0, height]);
    node.setDirtyCanvas?.(true, true);
    node.graph?.setDirtyCanvas?.(true, true);
}

function applyCount(node, nextValue) {
    writeCount(node, nextValue);
    syncSlots(node);
    resizeNode(node);
}

function ensureButtons(node) {
    node.widgets ??= [];
    if (findWidget(node, ADD_LABEL) && findWidget(node, REMOVE_LABEL)) return;
    if (typeof node.addWidget !== "function") return;

    const addButton = node.addWidget("button", ADD_LABEL, null, () => {
        const count = readCount(node);
        if (count < MAX_LORAS) applyCount(node, count + 1);
    });
    const removeButton = node.addWidget("button", REMOVE_LABEL, null, () => {
        const count = readCount(node);
        if (count > 0) applyCount(node, count - 1);
    });

    // UI-only widgets: keeping them out of widgets_values means workflows save
    // and reload the same values even if the button set ever changes.
    if (addButton) addButton.serialize = false;
    if (removeButton) removeButton.serialize = false;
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
        // In Nodes 2.0 widgets can land a tick after nodeCreated.
        setTimeout(() => setupNode(node, retries - 1), 0);
    }
}

app.registerExtension({
    name: "GDH.SDXLLoaderUI",
    async nodeCreated(node) {
        if (node?.comfyClass !== NODE_ID && node?.type !== NODE_ID) return;

        setupNode(node);

        // Preserve any existing handler; never mutate the configure argument.
        const onConfigure = node.onConfigure;
        node.onConfigure = function () {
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
