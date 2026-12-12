import { app } from "../../scripts/app.js";
import {
    NODE_ID,
    READY_FLAG,
    appendReorderItems,
    refreshNode,
    setupNode,
} from "./sdxl_loader_ui.js";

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
                refreshNode(this, { keepHeight: true });
            } else {
                setupNode(this, 2, { keepHeight: true });
            }
            return result;
        };

        // Adjacent-slot swaps live in the node context menu; no extra widgets.
        const getExtraMenuOptions = nodeType.prototype.getExtraMenuOptions;
        nodeType.prototype.getExtraMenuOptions = function (canvas, options) {
            const result = getExtraMenuOptions?.call(this, canvas, options);
            appendReorderItems(this, options);
            return result;
        };
    },
});
