"""OpenCAST Multi-Route Dynamic Prompt Router Pack & Library Registry."""
from opencast.router.library import LibraryVectorEntry, load_router_pack_toml, scan_vector_library
from opencast.router.pack import (
    ROUTER_TRAIN_PROMPTS,
    TrainedRouter,
    assemble_router_pack,
    route_hidden_state,
    train_multi_layer_router,
    train_router_probes,
)

__all__ = [
    "LibraryVectorEntry",
    "ROUTER_TRAIN_PROMPTS",
    "TrainedRouter",
    "assemble_router_pack",
    "load_router_pack_toml",
    "route_hidden_state",
    "scan_vector_library",
    "train_multi_layer_router",
    "train_router_probes",
]
