// Behavioural tests for web/sdxl_loader_ui.js.
// Run directly: node tests/frontend/sdxl_loader_ui.test.mjs
// (tests/test_frontend_ui.py does this from the Python suite.)
// The fake widgets follow the frontend contract: write the value, then call
// the callback, which is what Nodes 2.0's update handler and legacy widgets do.

import assert from "node:assert/strict";

import {
    ADD_LABEL,
    LOCK_LABEL,
    LOCK_PROPERTY,
    MAX_LORAS,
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
    return { name, value, options: {}, hidden: false, callback: undefined, serialize: true };
}

function makeNode({ count = 1 } = {}) {
    const widgets = [makeWidget("lora_count", count)];
    for (let slot = 1; slot <= MAX_LORAS; slot += 1) {
        for (const field of SLOT_FIELDS) {
            const widget = makeWidget(`lora_${slot}_${field}`, DEFAULTS[field]);
            widget.hidden = slot > count;
            widgets.push(widget);
        }
    }

    const events = [];
    return {
        widgets,
        size: [320, 120],
        properties: {},
        events,
        computeSize() {
            const rows = this.widgets.filter((widget) => !widget.hidden).length;
            return [320, 60 + rows * 20];
        },
        setSize(size) {
            this.size = size;
        },
        setDirtyCanvas() {},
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
}

function setStrength(node, slot, model, clip) {
    findWidget(node, `lora_${slot}_strength_model`).value = model;
    findWidget(node, `lora_${slot}_strength_clip`).value = clip;
}

function fire(widget, value) {
    widget.value = value;
    widget.callback?.(value);
}

const test = (name, fn) => tests.push([name, fn]);
const tests = [];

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

test("a strength widget that arrives after setup is wrapped on refresh", () => {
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

test("appendReorderItems appends to a menu array and ignores non-arrays", () => {
    const node = makeNode({ count: 2 });
    setupNode(node);

    const options = [{ content: "Existing" }];
    const result = appendReorderItems(node, options);
    assert.equal(result, options);
    assert.equal(options.length, 2);
    assert.equal(options[1].content, "Swap LoRA 1 ↔ 2");

    assert.equal(appendReorderItems(node, undefined), undefined);
});

test("reorderMenuItems is empty with one visible slot", () => {
    const node = makeNode({ count: 1 });
    setupNode(node);
    assert.deepEqual(reorderMenuItems(node), []);
});

let failed = 0;
for (const [name, fn] of tests) {
    try {
        await fn();
        console.log(`ok - ${name}`);
    } catch (error) {
        failed += 1;
        console.error(`not ok - ${name}`);
        console.error(error);
    }
}

if (failed > 0) {
    console.error(`${failed} of ${tests.length} UI tests failed`);
    process.exit(1);
}

console.log(`${tests.length} UI tests passed`);
