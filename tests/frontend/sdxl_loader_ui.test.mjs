// Behavioural tests for web/sdxl_loader_ui.js.
// Run directly: node tests/frontend/sdxl_loader_ui.test.mjs
// (tests/test_frontend_ui.py does this from the Python suite.)
// The fake widgets follow the frontend contract: write the value, then call
// the callback, which is what Nodes 2.0's update handler and legacy widgets do.

import assert from "node:assert/strict";
import { test } from "node:test";

import {
    ADD_LABEL,
    LOCK_LABEL,
    LOCK_PROPERTY,
    MAX_LORAS,
    READY_FLAG,
    REMOVE_LABEL,
    SLOT_FIELDS,
    appendReorderItems,
    applyCount,
    ensureUi,
    findWidget,
    readLock,
    refreshNode,
    reorderMenuItems,
    setupNode,
    swapSlots,
} from "../../web/sdxl_loader_ui.js";

const DEFAULTS = {
    enabled: true,
    name: "None",
    strength_model: 1.0,
    strength_clip: 1.0,
};

function makeWidget(name, value) {
    return {
        name,
        value,
        options: {},
        hidden: false,
        disabled: false,
        callback: undefined,
        serialize: true,
    };
}

function makeNode({ count = 1, empty = false } = {}) {
    const widgets = [];
    if (!empty) {
        widgets.push(makeWidget("lora_count", count));
        for (let slot = 1; slot <= MAX_LORAS; slot += 1) {
            for (const field of SLOT_FIELDS) {
                const widget = makeWidget(`lora_${slot}_${field}`, DEFAULTS[field]);
                widget.hidden = slot > count;
                widgets.push(widget);
            }
        }
    }

    const events = [];
    const node = {
        widgets,
        size: [320, 120],
        properties: {},
        events,
        dirtyCalls: 0,
        computeSize() {
            const rows = this.widgets.filter((widget) => !widget.hidden).length;
            return [320, 60 + rows * 20];
        },
        setSize(size) {
            this.size = size;
        },
        setDirtyCanvas() {
            this.dirtyCalls += 1;
        },
        addWidget(type, name, value, callback, options = {}) {
            const widget = makeWidget(name, value);
            widget.type = type;
            widget.callback = callback;
            widget.options = { ...options };
            this.widgets.push(widget);
            return widget;
        },
        graph: {
            events,
            beforeChange() {
                events.push("graph-before");
            },
            afterChange() {
                events.push("graph-after");
            },
            canvasAction(action) {
                action({
                    emitBeforeChange() {
                        events.push("canvas-before");
                    },
                    emitAfterChange() {
                        events.push("canvas-after");
                    },
                });
            },
            setDirtyCanvas() {},
        },
    };
    return node;
}

function setStrength(node, slot, model, clip) {
    findWidget(node, `lora_${slot}_strength_model`).value = model;
    findWidget(node, `lora_${slot}_strength_clip`).value = clip;
}

function fire(widget, value) {
    widget.value = value;
    widget.callback?.(value);
}

test("setup adds the lock toggle and both buttons once, all non-serialized", () => {
    const node = makeNode();
    setupNode(node);

    for (const label of [LOCK_LABEL, ADD_LABEL, REMOVE_LABEL]) {
        const matches = node.widgets.filter((widget) => widget.name === label);
        assert.equal(matches.length, 1, `${label} should exist once`);
        assert.equal(matches[0].serialize, false);
        assert.equal(matches[0].options.serialize, false);
    }

    ensureUi(node);
    ensureUi(node);
    assert.equal(node.widgets.filter((widget) => widget.name === ADD_LABEL).length, 1);
    assert.equal(node.widgets.filter((widget) => widget.name === LOCK_LABEL).length, 1);
});

test("syncSlots shows only active slots and keeps lora_count hidden", () => {
    const node = makeNode({ count: 2 });
    setupNode(node);

    assert.equal(findWidget(node, "lora_count").hidden, true);
    for (let slot = 1; slot <= MAX_LORAS; slot += 1) {
        const visible = slot <= 2;
        for (const field of SLOT_FIELDS) {
            assert.equal(
                findWidget(node, `lora_${slot}_${field}`).hidden,
                !visible,
                `slot ${slot} ${field}`,
            );
        }
    }
});

test("applyCount clamps, reveals slots, and emits canvas change events", () => {
    const node = makeNode({ count: 1 });
    setupNode(node);

    applyCount(node, 9);
    assert.equal(findWidget(node, "lora_count").value, MAX_LORAS);
    assert.equal(findWidget(node, "lora_5_name").hidden, false);
    assert.deepEqual(node.events, [
        "graph-before",
        "canvas-before",
        "graph-after",
        "canvas-after",
    ]);
});

test("enabling the lock copies model strength to clip for visible slots only", () => {
    const node = makeNode({ count: 2 });
    setupNode(node);
    for (let slot = 1; slot <= MAX_LORAS; slot += 1) {
        setStrength(node, slot, slot * 0.1, 1.0);
    }

    fire(findWidget(node, LOCK_LABEL), true);

    assert.equal(readLock(node), true);
    assert.equal(node.properties[LOCK_PROPERTY], true);
    assert.equal(findWidget(node, "lora_1_strength_clip").value, 0.1);
    assert.equal(findWidget(node, "lora_2_strength_clip").value, 0.2);
    // Hidden slots are not rewritten behind the user's back.
    assert.equal(findWidget(node, "lora_3_strength_clip").value, 1.0);
});

test("a slot added while locked is synced as it appears", () => {
    const node = makeNode({ count: 2 });
    setupNode(node);
    fire(findWidget(node, LOCK_LABEL), true);

    setStrength(node, 3, 0.3, 0.9);
    applyCount(node, 3);

    assert.equal(findWidget(node, "lora_3_strength_clip").value, 0.3);
});

test("locked strengths mirror each other in both directions", () => {
    const node = makeNode();
    setupNode(node);
    fire(findWidget(node, LOCK_LABEL), true);

    fire(findWidget(node, "lora_1_strength_model"), 0.35);
    assert.equal(findWidget(node, "lora_1_strength_clip").value, 0.35);

    fire(findWidget(node, "lora_1_strength_clip"), -0.5);
    assert.equal(findWidget(node, "lora_1_strength_model").value, -0.5);
});

test("unlocked strengths stay independent", () => {
    const node = makeNode();
    setupNode(node);

    fire(findWidget(node, "lora_1_strength_model"), 0.2);
    assert.equal(findWidget(node, "lora_1_strength_clip").value, 1.0);
});

test("turning the lock off stops mirroring", () => {
    const node = makeNode();
    setupNode(node);

    fire(findWidget(node, LOCK_LABEL), true);
    fire(findWidget(node, "lora_1_strength_model"), 0.3);
    assert.equal(findWidget(node, "lora_1_strength_clip").value, 0.3);

    fire(findWidget(node, LOCK_LABEL), false);
    fire(findWidget(node, "lora_1_strength_model"), 0.9);
    assert.equal(findWidget(node, "lora_1_strength_clip").value, 0.3);
});

test("refreshNode reconciles a stale toggle in both directions", () => {
    const node = makeNode({ count: 1 });
    setupNode(node);

    // The property is authoritative, even when the displayed toggle is stale.
    node.properties[LOCK_PROPERTY] = true;
    assert.equal(findWidget(node, LOCK_LABEL).value, false);
    assert.equal(readLock(node), true);
    refreshNode(node);
    assert.equal(findWidget(node, LOCK_LABEL).value, true);

    node.properties[LOCK_PROPERTY] = false;
    refreshNode(node);
    assert.equal(findWidget(node, LOCK_LABEL).value, false);
});

test("a strength widget replaced after setup is wrapped on refresh", () => {
    const node = makeNode();
    const late = findWidget(node, "lora_1_strength_model");
    const index = node.widgets.indexOf(late);
    node.widgets.splice(index, 1);
    setupNode(node);

    // Restored or replaced widgets can miss the first wrap; refresh covers them.
    node.widgets.splice(index, 0, late);
    refreshNode(node);
    fire(findWidget(node, LOCK_LABEL), true);

    fire(late, 0.25);
    assert.equal(findWidget(node, "lora_1_strength_clip").value, 0.25);
});

test("refreshing does not double-wrap an existing strength callback", () => {
    const node = makeNode();
    const model = findWidget(node, "lora_1_strength_model");
    let calls = 0;
    model.callback = () => {
        calls += 1;
    };
    setupNode(node);
    refreshNode(node);
    refreshNode(node);
    fire(findWidget(node, LOCK_LABEL), true);

    fire(model, 0.15);
    assert.equal(calls, 1);
    assert.equal(findWidget(node, "lora_1_strength_clip").value, 0.15);
});

test("wrapping preserves an existing strength callback exactly once", () => {
    const node = makeNode();
    const model = findWidget(node, "lora_1_strength_model");
    let calls = 0;
    model.callback = () => {
        calls += 1;
    };
    setupNode(node);
    fire(findWidget(node, LOCK_LABEL), true);

    fire(model, -0.4);
    assert.equal(calls, 1);
    assert.equal(findWidget(node, "lora_1_strength_clip").value, -0.4);
});

test("a stored lock is restored on reload without touching saved values", () => {
    const node = makeNode({ count: 2 });
    setStrength(node, 1, 0.6, 0.55);
    setupNode(node);
    assert.equal(readLock(node), false);

    // configure() restores properties after the node exists.
    node.properties[LOCK_PROPERTY] = true;
    refreshNode(node);

    assert.equal(readLock(node), true);
    assert.equal(findWidget(node, LOCK_LABEL).value, true);
    assert.equal(findWidget(node, "lora_1_strength_clip").value, 0.55);
});

test("swapSlots exchanges all four values and emits canvas change events", () => {
    const node = makeNode({ count: 3 });
    setupNode(node);

    findWidget(node, "lora_1_enabled").value = true;
    findWidget(node, "lora_1_name").value = "a.safetensors";
    setStrength(node, 1, 0.8, 0.7);
    findWidget(node, "lora_2_enabled").value = false;
    findWidget(node, "lora_2_name").value = "b.safetensors";
    setStrength(node, 2, 0.4, 0.3);

    assert.equal(swapSlots(node, 1, 2), true);

    assert.equal(findWidget(node, "lora_1_enabled").value, false);
    assert.equal(findWidget(node, "lora_1_name").value, "b.safetensors");
    assert.equal(findWidget(node, "lora_1_strength_model").value, 0.4);
    assert.equal(findWidget(node, "lora_1_strength_clip").value, 0.3);
    assert.equal(findWidget(node, "lora_2_enabled").value, true);
    assert.equal(findWidget(node, "lora_2_name").value, "a.safetensors");
    assert.equal(findWidget(node, "lora_2_strength_model").value, 0.8);

    assert.deepEqual(node.events, [
        "graph-before",
        "canvas-before",
        "graph-after",
        "canvas-after",
    ]);
});

test("swapSlots refuses nonsense input", () => {
    const node = makeNode();
    setupNode(node);

    assert.equal(swapSlots(node, 2, 2), false);
    assert.equal(swapSlots(node, 1, MAX_LORAS + 1), false);
    assert.deepEqual(node.events, []);
});

test("reorderMenuItems offers adjacent swaps for visible slots only", () => {
    const node = makeNode({ count: 3 });
    setupNode(node);
    findWidget(node, "lora_1_name").value = "a.safetensors";
    findWidget(node, "lora_2_name").value = "b.safetensors";

    const items = reorderMenuItems(node);
    assert.equal(items.length, 2);
    assert.equal(items[0].content, "Swap LoRA 1 ↔ 2");
    assert.equal(items[1].content, "Swap LoRA 2 ↔ 3");

    items[0].callback();
    assert.equal(findWidget(node, "lora_1_name").value, "b.safetensors");
    assert.equal(findWidget(node, "lora_2_name").value, "a.safetensors");
});

test("appendReorderItems adds a divider before swap entries and skips empty states", () => {
    const node = makeNode({ count: 2 });
    setupNode(node);

    const options = [{ content: "Existing" }];
    const result = appendReorderItems(node, options);
    assert.equal(result, options);
    assert.equal(options.length, 3);
    assert.equal(options[1], null);
    assert.equal(options[2].content, "Swap LoRA 1 ↔ 2");

    // No leading divider on an empty menu.
    const emptyMenu = [];
    appendReorderItems(node, emptyMenu);
    assert.equal(emptyMenu.length, 1);
    assert.equal(emptyMenu[0].content, "Swap LoRA 1 ↔ 2");

    // No trailing divider when there is nothing to swap.
    const singleNode = makeNode({ count: 1 });
    setupNode(singleNode);
    const singleMenu = [{ content: "Existing" }];
    appendReorderItems(singleNode, singleMenu);
    assert.equal(singleMenu.length, 1);

    assert.equal(appendReorderItems(node, undefined), undefined);
});

test("reorderMenuItems is empty with one visible slot", () => {
    const node = makeNode({ count: 1 });
    setupNode(node);
    assert.deepEqual(reorderMenuItems(node), []);
});

test("late-arriving widgets keep UI controls at the end after retry", async () => {
    const node = makeNode({ empty: true });
    setupNode(node);
    // Nothing appended before schema widgets arrive.
    assert.equal(node.widgets.length, 0);

    // Schema widgets arrive before the next tick.
    const populated = makeNode({ count: 1 });
    node.widgets.push(...populated.widgets);
    await new Promise((resolve) => setTimeout(resolve, 15));

    assert.equal(node[READY_FLAG], true);
    const tail = node.widgets.slice(-3).map((widget) => widget.name);
    assert.deepEqual(tail, [LOCK_LABEL, ADD_LABEL, REMOVE_LABEL]);
});

test("add/remove buttons update disabled state and ignore clicks at bounds", () => {
    const node = makeNode({ count: 0 });
    setupNode(node);
    const addBtn = findWidget(node, ADD_LABEL);
    const removeBtn = findWidget(node, REMOVE_LABEL);

    assert.equal(addBtn.disabled, false);
    assert.equal(removeBtn.disabled, true);

    removeBtn.callback();
    assert.equal(findWidget(node, "lora_count").value, 0);
    assert.deepEqual(node.events, []);

    applyCount(node, MAX_LORAS);
    assert.equal(addBtn.disabled, true);
    assert.equal(removeBtn.disabled, false);

    node.events.length = 0;
    addBtn.callback();
    assert.equal(findWidget(node, "lora_count").value, MAX_LORAS);
    assert.deepEqual(node.events, []);
});

test("resizeNode preserves widened width and expands narrow nodes to minWidth", () => {
    const node = makeNode({ count: 1 });
    node.size = [500, 120];
    setupNode(node);
    assert.equal(node.size[0], 500);

    const narrow = makeNode({ count: 1 });
    narrow.size = [100, 120];
    setupNode(narrow);
    assert.equal(narrow.size[0], 320);
});

test("refreshNode keeps a saved height on load but still fits a new node", () => {
    const node = makeNode({ count: 1 });
    setupNode(node);
    const fitted = node.size[1];
    node.size = [400, fitted + 300];
    refreshNode(node, { keepHeight: true });
    assert.equal(node.size[1], fitted + 300);
    refreshNode(node);
    assert.equal(node.size[1], fitted);
});

test("mirrorSlotStrength skips redundant writes when target already matches", () => {
    const node = makeNode({ count: 1 });
    setupNode(node);
    fire(findWidget(node, LOCK_LABEL), true);

    const model = findWidget(node, "lora_1_strength_model");
    const before = node.dirtyCalls;
    // Value is already 1.0 in both fields.
    fire(model, 1.0);
    assert.equal(node.dirtyCalls, before);

    fire(model, 0.75);
    assert.equal(node.dirtyCalls, before + 1);
    assert.equal(findWidget(node, "lora_1_strength_clip").value, 0.75);
});
