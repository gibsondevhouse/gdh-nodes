"""Node registry for GDH Nodes."""

from .example_nodes import GDHExampleInvert
from .loader_nodes import GDHSDXLLoader

ALL_NODES = [
    GDHExampleInvert,
    GDHSDXLLoader,
]
