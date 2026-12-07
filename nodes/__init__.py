"""Node registry for GDH Nodes."""

from .example_nodes import GDHExampleInvert
from .image_nodes import GDHImageLoader
from .loader_nodes import GDHSDXLLoader
from .mask_nodes import GDHMaskPrep
from .prompt_nodes import GDHSDXLPrompt
from .sampler_nodes import GDHSDXLKSampler
from .segmentation_nodes import GDHSubjectSegmenter

ALL_NODES = [
    GDHExampleInvert,
    GDHSDXLLoader,
    GDHSDXLKSampler,
    GDHSDXLPrompt,
    GDHMaskPrep,
    GDHImageLoader,
    GDHSubjectSegmenter,
]
