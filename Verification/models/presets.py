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
    profiles = {"sbert": sbert, "selected": selected, "frozen": sbert}
    if preset not in profiles or dataset not in sbert:
        raise ValueError(f"No {preset} settings for {dataset}")
    options = dict(models=["GCN"], gnn_gpu=-1, runs=50, hidden_size=96, epochs=160, patience=32,
                   n_layers=1, center=True, center_edges=True, class_weight=0.45, dropout=0.45,
                   weight_decay=1e-4)
    options.update(profiles[preset][dataset])
    options["log_file"] = preset + ("_enhanced" if enhanced else "_original")
    if preset == "frozen":
        options.update(adapt_epochs=0, retain_base=False, batch_size=24)
    if not enhanced:
        options.pop("synthetic_neighbors", None)
    return options
