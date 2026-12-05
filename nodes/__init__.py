"""Node registry for GDH Nodes."""

from .example_nodes import GDHExampleInvert
from .loader_nodes import GDHSDXLLoader
from .sampler_nodes import GDHSDXLKSampler

ALL_NODES = [
    GDHExampleInvert,
    GDHSDXLLoader,
    GDHSDXLKSampler,
]
