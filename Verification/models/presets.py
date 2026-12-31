from dataclasses import dataclass


@dataclass(frozen=True)
class GraphSettings:
    view: str
    mode: str = "semantic"
    neighbors: int = 0
    strength: float = 0.0
    context: float = 0.0
    links: int = 16
    link_scale: float = 0.7
    influence: float = 0.6


def graph_settings(dataset, preset):
    if preset not in ("graph_sbert", "graph_static", "graph", "graph_frozen"):
        return None
    sbert = {
        "Subarxiv2023": GraphSettings("base", link_scale=2.0, influence=2.0),
        "SubCora": GraphSettings("input", links=24, link_scale=1.0, influence=0.7),
        "SubCiteseer": GraphSettings("input", links=12, link_scale=0.35, influence=0.25),
        "SubWikics": GraphSettings("base", neighbors=20, strength=0.14, link_scale=0.245, influence=0.21),
        "SubHistory": GraphSettings("base", neighbors=6, strength=5.0, link_scale=1.4, influence=1.2),
        "SubChildren": GraphSettings("input", "degree", 4, 3.0, links=14, link_scale=0.8, influence=1.3),
    }
    if preset == "graph_sbert":
        return sbert[dataset]
    static = {
        "Subarxiv2023": GraphSettings("qwen", "soft", 12, 0.8, links=14, link_scale=0.8, influence=0.65),
        "SubCiteseer": GraphSettings("qwen", "gate", 10, 1.2, links=12, influence=0.65),
        "SubWikics": GraphSettings("qwen", "degree", 16, 0.25, links=14, link_scale=0.8, influence=0.65),
        "SubHistory": GraphSettings("qwen", neighbors=6, strength=0.8, link_scale=1.4, influence=1.2),
        "SubChildren": GraphSettings("qwen", "support", 8, 2.0, links=14, link_scale=0.8, influence=1.3),
    }
    if preset in ("graph", "graph_frozen"):
        static.update({
            "SubHistory": GraphSettings("adapter", neighbors=10, strength=1.0, context=0.4),
            "SubChildren": GraphSettings("adapter", "knn", 10, 3.0, links=12, influence=0.65),
        })
    return static.get(dataset, sbert[dataset])


def training_defaults(dataset, preset, enhanced):
    mpnet = dict(encoder="sentence-transformers/all-mpnet-base-v2", adapt_epochs=8)
    qwen = dict(encoder="Qwen/Qwen3-Embedding-4B", bf16=True, max_length=512)
    adapter = dict(qwen, max_length=384, adapter_rank=16, adapt_epochs=5, batch_size=24)
    semantic = dict(semantic_neighbors=8, edge_power=1.0, propagation="smooth")
    sbert = {
        "SubCora": dict(mpnet, neighbor_mix=0.7, class_weight=0.0, dropout=0.6, weight_decay=5e-4),
        "SubCiteseer": dict(mpnet, neighbor_mix=0.35, edge_power=2.0),
        "SubWikics": dict(mpnet, **semantic, neighbor_mix=0.7, logit_adjust=-0.3, adapt_epochs=0, batch_size=24),
        "SubHistory": dict(mpnet, neighbor_mix=0.55, edge_power=2.0),
        "SubChildren": dict(mpnet, neighbor_mix=0.35, edge_power=2.0),
        "Subarxiv2023": dict(mpnet, neighbor_mix=0.35, class_weight=0.5, retain_base=True, propagation="correct"),
    }
    selected = {
        "SubCora": sbert["SubCora"],
        "SubCiteseer": dict(qwen, neighbor_mix=0.05, class_weight=0.75),
        "SubWikics": dict(qwen, **semantic, neighbor_mix=0.7, dropout=0.6, weight_decay=5e-4),
        "SubHistory": dict(adapter, neighbor_mix=0.35, edge_power=2.0, synthetic_neighbors=3),
        "SubChildren": dict(adapter, neighbor_mix=0.35, synthetic_neighbors=8),
        "Subarxiv2023": dict(adapter, neighbor_mix=0.35, semantic_neighbors=8, edge_power=1.0),
    }
    profiles = {"graph": sbert, "graph_sbert": sbert, "graph_static": sbert, "graph_frozen": sbert,
                "sbert": sbert, "selected": selected, "frozen": sbert}
    if preset not in profiles or dataset not in sbert:
        raise ValueError(f"No {preset} settings for {dataset}")
    options = dict(models=["GCN"], gnn_gpu=-1, runs=50, hidden_size=96, epochs=160, patience=32,
                   n_layers=1, center=True, center_edges=True, class_weight=0.45, dropout=0.45,
                   weight_decay=1e-4)
    options.update(profiles[preset][dataset])
    options["log_file"] = preset + ("_enhanced" if enhanced else "_original")
    if preset in ("frozen", "graph_frozen"):
        options.update(adapt_epochs=0, retain_base=False, batch_size=24)
    if not enhanced:
        options.pop("synthetic_neighbors", None)
    return options
