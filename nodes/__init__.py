"""Node registry for GDH Nodes."""

from .example_nodes import GDHExampleInvert
from .detail_nodes import GDHRegionDetail
from .finish_nodes import GDHTiledFinish
from .image_nodes import GDHImageLoader
from .inpaint_nodes import GDHInpaintCrop, GDHInpaintStitch
from .loader_nodes import GDHSDXLLoader
from .mask_nodes import GDHMaskPrep
from .prompt_nodes import GDHSDXLPrompt
from .sampler_nodes import GDHSDXLKSampler
from .segmentation_nodes import GDHSubjectSegmenter, GDHSubjectSegmenterV2
from .upscale_nodes import GDHUpscaleLoader

ALL_NODES = [
    GDHExampleInvert,
    GDHSDXLLoader,
    GDHSDXLKSampler,
    GDHSDXLPrompt,
    GDHMaskPrep,
    GDHImageLoader,
    GDHSubjectSegmenter,
    GDHSubjectSegmenterV2,
    GDHInpaintCrop,
    GDHInpaintStitch,
    GDHTiledFinish,
    GDHUpscaleLoader,
    GDHRegionDetail,
]
