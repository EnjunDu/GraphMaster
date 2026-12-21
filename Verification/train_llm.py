import statistics
from itertools import product
from pathlib import Path
import os
import torch
import logging
import argparse
import json
import scipy.sparse as sp

from models.GCN_llm import GCN, connect_synthetic_nodes, semantic_graph
from models.text_adaptation import adapt_encoder
from models.presets import training_defaults, graph_settings
from models.augmentation import augment_graph
from models.GAT_llm import GAT
from models.JKNet_llm import JKNet
from models.GSAGE_llm import GraphSAGE

# ====== Using Sentence-BERT ====== #
from sentence_transformers import SentenceTransformer

def setup_logging(log_filename):
    logging.basicConfig(
        filename=log_filename,
        filemode='w',
        force=True,
        level=logging.INFO
    )
    logging.getLogger().addHandler(logging.StreamHandler())

def get_text_embedding(text, model, device='cpu', batch_size=32):
    embedding = model.encode(text, batch_size=batch_size, device=str(device), convert_to_tensor=True,
                             normalize_embeddings=True, show_progress_bar=False)
    return embedding.cpu()

def select_gcn_config(adj, features, labels, splits, args):
    labels = labels.clone()
    labels[splits["test"]] = -1
    centered = torch.nn.functional.normalize(features - features[splits["train"]].mean(0))

    def score(config):
        loop, weight, center, layers, decay, k, power = config
        graph = semantic_graph(adj, features, k, power)
        scores = []
        for seed in range(args.seed, args.seed + 3):
            model = GCN(graph, graph, centered if center else features, labels, splits,
                        cuda=args.gnn_gpu, hidden_size=args.hidden_size, epochs=args.epochs,
                        lr=args.lr, seed=seed, n_layers=layers, dropout=args.dropout,
                        weight_decay=decay, patience=args.patience, dropedge=args.dropedge,
                        class_weight=weight, self_loop_weight=loop, print_progress=False)
            acc, _, _, f1 = model.fit(validation_only=True)
            scores.append(acc + f1)
        return statistics.mean(scores)

    configs = [(loop, weight, center, 1, 5e-4, 0, 0)
               for loop, weight, center in product((1, 3, 10), (0, 0.5), (True, False))]
    configs.extend([(1, 0, False, 2, 5e-4, 0, 0), (3, 0.5, True, 1, 5e-5, 0, 0),
                    (10, 0.5, True, 1, 5e-5, 0, 0)])
    best_score, best = max(((score(c), c) for c in configs), key=lambda pair: pair[0])
    candidates = [best[:5] + (k, p) for k, p in ((0, 1), (0, 2), (3, 0), (8, 0),
                                                (3, 1), (8, 1), (15, 2))]
    candidates.extend((loop, best[1], True, 1, best[4], k, 1) for loop, k in ((1, 4), (2, 8), (5, 12)))
    value, semantic = max(((score(c), c) for c in candidates), key=lambda pair: pair[0])
    return semantic if value > best_score + 0.01 else best


def train_gnn_model(model_name, adj_orig, features, labels, tvt_nids, args):
    """
    Train a specific GNN model and return its performance metrics
    """
    logging.info(f"Training {model_name} model...")
    
    if model_name == 'GCN':
        model = GCN(
            neighbor_mix=args.neighbor_mix,
            propagation=args.propagation,
            logit_adjust=args.logit_adjust,
            sample_weight=getattr(args, "sample_weight", None),
            patience=args.patience,
            self_loop_weight=args.self_loop_weight,
            class_weight=args.class_weight,
            adj=adj_orig,
            adj_eval=adj_orig,
            features=features,
            labels=labels,
            tvt_nids=tvt_nids,
            cuda=args.gnn_gpu,
            hidden_size=args.hidden_size,
            n_layers=args.n_layers,
            epochs=args.epochs,
            seed=args.seed,
            lr=args.lr,
            weight_decay=args.weight_decay,
            dropout=args.dropout,
            print_progress=args.verbose,
            dropedge=args.dropedge
        )
    elif model_name == 'GAT':
        model = GAT(
            patience=args.patience or 0,
            class_weight=args.class_weight,
            adj=adj_orig,
            adj_eval=adj_orig,
            features=features,
            labels=labels,
            tvt_nids=tvt_nids,
            cuda=args.gnn_gpu,
            hidden_size=args.hidden_size,
            n_layers=args.n_layers,
            epochs=args.epochs,
            seed=args.seed,
            lr=args.lr,
            weight_decay=args.weight_decay,
            dropout=args.dropout,
            print_progress=args.verbose,
            dropedge=args.dropedge,
            attn_drop=args.dropout,
            negative_slope=0.2
        )
    elif model_name == 'JKNet':
        model = JKNet(
            patience=args.patience or 0,
            class_weight=args.class_weight,
            adj=adj_orig,
            adj_eval=adj_orig,
            features=features,
            labels=labels,
            tvt_nids=tvt_nids,
            cuda=args.gnn_gpu,
            hidden_size=args.hidden_size,
            n_layers=args.n_layers,
            epochs=args.epochs,
            seed=args.seed,
            lr=args.lr,
            weight_decay=args.weight_decay,
            dropout=args.dropout,
            print_progress=args.verbose,
            dropedge=args.dropedge
        )
    elif model_name == 'GraphSAGE':
        model = GraphSAGE(
            patience=args.patience or 0,
            class_weight=args.class_weight,
            adj=adj_orig,
            adj_eval=adj_orig,
            features=features,
            labels=labels,
            tvt_nids=tvt_nids,
            cuda=args.gnn_gpu,
            hidden_size=args.hidden_size,
            n_layers=args.n_layers,
            epochs=args.epochs,
            seed=args.seed,
            lr=args.lr,
            weight_decay=args.weight_decay,
            dropout=args.dropout,
            print_progress=args.verbose,
            dropedge=args.dropedge
        )
    else:
        raise ValueError(f"Unsupported model type: {model_name}")
    
    # Train the model and get results
    best_test_acc, best_test_prec, best_test_rec, best_test_f1, best_epoch = model.fit()
    
    logging.info(f"[{model_name}] best_test_acc: {best_test_acc:.4f}, best_test_prec: {best_test_prec:.4f}, "
                f"best_test_rec: {best_test_rec:.4f}, best_test_f1: {best_test_f1:.4f}, best_epoch: {best_epoch}")
    
    return {
        'model': model_name,
        'acc': best_test_acc,
        'prec': best_test_prec,
        'rec': best_test_rec,
        'f1': best_test_f1,
        'epoch': best_epoch
    }

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Train multiple GNN models on a dataset')
    parser.add_argument('--dataset', type=str, default='SubCora', help="Dataset name, for example: cora, citeseer, pubmed")
    parser.add_argument('--gpu', type=int, default=0, help="GPU number, -1 means using CPU")
    parser.add_argument('--v',action='store_true', help="Vertification the enhancement data")
    parser.add_argument('--hidden_size', type=int, default=128, help="Hidden layer size")
    parser.add_argument('--n_layers', type=int, default=2, help="Number of layers of GNN")
    parser.add_argument('--epochs', type=int, default=1000, help="Number of training rounds")
    parser.add_argument('--seed', type=int, default=42, help="random seed")
    parser.add_argument('--lr', type=float, default=1e-2, help="learning rate")
    parser.add_argument('--weight_decay', type=float, default=5e-4, help="Weight decay coefficient")
    parser.add_argument('--dropout', type=float, default=0.35, help="dropout ratio")
    parser.add_argument('--dropedge', type=float, default=0.0, help="Edge discard ratio (supported only by some models)")
    parser.add_argument('--log_file', type=str, default='all_models', help="Log file name")
    parser.add_argument('--encoder')
    parser.add_argument('--graph_encoder', default='Qwen/Qwen3-Embedding-4B')
    parser.add_argument('--data_dir', type=Path)
    parser.add_argument('--gnn_gpu', type=int)
    parser.add_argument('--preset', choices=('sbert', 'selected', 'frozen', 'graph', 'graph_sbert',
                                             'graph_static', 'graph_frozen'))
    parser.add_argument('--max_length', type=int)
    parser.add_argument('--bf16', action='store_true')
    parser.add_argument('--runs', type=int, default=1)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--models', nargs='+', choices=['GCN', 'GAT', 'JKNet', 'GraphSAGE'])
    parser.add_argument('--patience', type=int)
    parser.add_argument('--class_weight', type=float, default=0.0)
    parser.add_argument('--self_loop_weight', type=float, default=1.0)
    parser.add_argument('--semantic_neighbors', type=int, default=0)
    parser.add_argument('--edge_power', type=float, default=0.0)
    parser.add_argument('--center', action='store_true')
    parser.add_argument('--tune_gcn', action='store_true')
    parser.add_argument('--adapt_epochs', type=int, default=0)
    parser.add_argument('--adapt_lr', type=float)
    parser.add_argument('--adapter_rank', type=int, default=0)
    parser.add_argument('--retain_base', action='store_true')
    parser.add_argument('--neighbor_mix', type=float)
    parser.add_argument('--propagation', choices=('none', 'smooth', 'labels', 'correct', 'correct_strong'), default='none')
    parser.add_argument('--logit_adjust', type=float, default=0.0)
    parser.add_argument('--center_edges', action='store_true')
    parser.add_argument('--synthetic_neighbors', type=int, default=0)
    parser.add_argument('--verbose', action='store_true')
    preliminary, _ = parser.parse_known_args()
    if preliminary.preset:
        try:
            defaults = training_defaults(preliminary.dataset, preliminary.preset, preliminary.v)
        except ValueError as exc:
            parser.error(str(exc))
        parser.set_defaults(**defaults)
    args = parser.parse_args()
    policy = graph_settings(args.dataset, args.preset) if args.v else None
    if policy and (args.models != ["GCN"] or args.tune_gcn or args.synthetic_neighbors):
        parser.error("Graph augmentation uses the preset GCN and its own link settings")
    if args.gnn_gpu is None:
        args.gnn_gpu = args.gpu
    if min(args.runs, args.epochs, args.n_layers, args.batch_size) <= 0 or (args.patience or 0) < 0:
        parser.error("Expected positive runs, epochs, batch size and layers, and nonnegative patience")
    if args.adapt_epochs < 0 or args.adapter_rank < 0:
        parser.error("Adaptation epochs and rank must be nonnegative")
    if (args.retain_base or args.adapter_rank) and not args.adapt_epochs:
        parser.error("Adaptation requires --adapt_epochs")
    if args.adapt_epochs and args.bf16 and not args.adapter_rank:
        parser.error("Keep full fine-tuning parameters in FP32, or supply --adapter_rank with --bf16")
    if args.synthetic_neighbors < 0 or (args.synthetic_neighbors and not args.v):
        parser.error("Synthetic edges require --v and a nonnegative count")
    if args.neighbor_mix is not None and not 0 < args.neighbor_mix < 1:
        parser.error("Expected 0 < neighbor_mix < 1")
    if args.tune_gcn and (args.neighbor_mix is not None or args.propagation != "none" or args.logit_adjust
                          or args.synthetic_neighbors or args.center_edges):
        parser.error("Use either the self-loop search or explicit propagation settings")
    if args.semantic_neighbors < 0 or args.edge_power < 0:
        parser.error("Graph weights and neighbor count must be nonnegative")
    if args.self_loop_weight <= 0 or not 0 <= args.dropedge < 1:
        parser.error("Invalid self loop weight or dropedge")

    # ============ 0. Set up log files ============ #
    os.makedirs('./log', exist_ok=True)
    setup_logging(f'./log/{args.log_file}_{args.dataset}.log')

    # ============ 0.1 Set up the device ============ #
    if args.gpu == -1 or not torch.cuda.is_available():
        device = torch.device('cpu')
    else:
        device = torch.device(f'cuda:{args.gpu}')  # Keep the same as the original code and use a fixed GPU 3

    # ============ 1. Loading node data (JSON) and generating features (Sentence-BERT) ============ #
    root = Path(__file__).resolve().parents[1]
    suffix = "_enhanced" if args.v else ""
    data_dir = args.data_dir or root / "data"
    json_path = data_dir / f"{args.dataset}{suffix}.json"
    if not os.path.exists(json_path):
        raise FileNotFoundError(f"JSON file not found: {json_path}")

    with open(json_path, 'r', encoding='utf-8') as f:
        node_data = json.load(f)

    # Specify the Sentence-BERT model storage path
    model_path = root / "model" / "sentence-bert"
    fallback_model_name = "sentence-transformers/all-mpnet-base-v2"  # Fallback model if local loading fails

    # Try to load the local Sentence-BERT model, otherwise download and save it online
    source = args.encoder or (str(model_path) if model_path.is_dir() else fallback_model_name)
    encoder_options = {}
    if args.bf16:
        encoder_options["model_kwargs"] = {"torch_dtype": torch.bfloat16}
    if "qwen" in source.lower():
        encoder_options["tokenizer_kwargs"] = {"padding_side": "left"}
    llm_model = SentenceTransformer(source, device=str(device), **encoder_options)
    if args.max_length is not None:
        if args.max_length <= 0:
            parser.error("Expected a positive encoder length")
        llm_model.max_seq_length = args.max_length
    if source == fallback_model_name and not args.encoder and not args.bf16 and not args.max_length and not model_path.exists():
        # Save the downloaded model to local model_path
        llm_model.save(str(model_path))

    # Sort by node_id to ensure that subsequent processing (features, adjacency, etc.) corresponds to the node order.
    def order_key(node):
        key = str(node["node_id"])
        return (0, int(key)) if key.isdecimal() else (1, key)

    node_data_sorted = sorted(node_data, key=order_key)
    original_count = len(node_data_sorted)
    if args.v and (args.synthetic_neighbors or args.preset):
        original_path = data_dir / f"{args.dataset}.json"
        if not original_path.exists():
            original_path = root / "data" / original_path.name
        with original_path.open(encoding="utf-8") as f:
            originals = sorted(json.load(f), key=order_key)
        ids = {str(node["node_id"]) for node in originals}
        original_count = len(originals)
        existing = [x for x in node_data_sorted if str(x["node_id"]) in ids]
        new = [x for x in node_data_sorted if str(x["node_id"]) not in ids]
        if len(existing) != original_count or any(x["mask"] != "Train" for x in new):
            raise ValueError("Enhanced data must preserve the originals and add training nodes only")
        if any(x[k] != y[k] for x, y in zip(existing, originals) for k in ("node_id", "mask", "text", "label")):
            raise ValueError("Original data or split changed")
        if policy:
            for old, current in zip(originals, existing):
                neighbors = {str(i) for i in current["neighbors"] if str(i) in ids}
                if neighbors != {str(i) for i in old["neighbors"]}:
                    raise ValueError("Enhanced data must preserve original edges")
            if not new:
                raise ValueError("Graph augmentation requires new training nodes")
        node_data_sorted = existing + new
    num_nodes = len(node_data_sorted)

    # ============ 1.1 Generate node text vector features ============ #
    texts = [x["text"] for x in node_data_sorted]
    fit_count = original_count if policy else num_nodes

    def encode_nodes(encoder, batch):
        vectors = get_text_embedding(texts[:fit_count], encoder, device, batch)
        if fit_count < num_nodes:
            extra = get_text_embedding(texts[fit_count:], encoder, device, batch)
            vectors = torch.cat((vectors, extra))
        return vectors.float()

    base = encode_nodes(llm_model, args.batch_size) if args.retain_base else None
    edge_base = base
    if policy and policy.view == "base" and edge_base is None and args.adapt_epochs:
        edge_base = encode_nodes(llm_model, 24)
    if args.adapt_epochs or (policy and policy.view == "adapter"):
        fit_nodes = node_data_sorted[:fit_count]
        visible = sorted({x["label"] for x in fit_nodes if x["mask"] == "Train"})
        indices = {label: i for i, label in enumerate(visible)}
        visible_labels = [indices.get(x["label"], -1) if x["mask"] != "Test" else -1
                          for x in fit_nodes]
        adaptation_splits = {
            key: [i for i, node in enumerate(fit_nodes) if node["mask"] == mask]
            for key, mask in (("train", "Train"), ("val", "Validation"))
        }
    if args.adapt_epochs:
        epoch = adapt_encoder(llm_model, texts[:fit_count], visible_labels, adaptation_splits,
                              args.adapt_epochs, args.batch_size, args.seed, device,
                              args.adapt_lr, adapter_rank=args.adapter_rank)
        logging.info("Selected encoder epoch %d", epoch)
    features_list = encode_nodes(llm_model, args.batch_size)
    del llm_model
    # Concatenate into a tensor of [N, embed_dim]
    features = features_list.float()
    auxiliary = None
    if policy and policy.view in ("qwen", "adapter"):
        graph_model = SentenceTransformer(args.graph_encoder, device=str(device),
                                          model_kwargs={"torch_dtype": torch.bfloat16},
                                          tokenizer_kwargs={"padding_side": "left"})
        if policy.view == "adapter":
            graph_model.max_seq_length = 384
            epoch = adapt_encoder(graph_model, texts[:fit_count], visible_labels, adaptation_splits,
                                  5, 24, args.seed, device, adapter_rank=16)
            logging.info("Selected graph encoder epoch %d", epoch)
            auxiliary = encode_nodes(graph_model, 24)
        else:
            graph_model.max_seq_length = 512
            auxiliary = get_text_embedding(texts, graph_model, device, 32).float()
        del graph_model

    # ============ 2. Generate tvt_nids, adj_orig, labels from JSON ============ #
    train_nids = []
    val_nids = []
    test_nids = []
    labels_list = [0] * num_nodes

    positions = {str(x["node_id"]): i for i, x in enumerate(node_data_sorted)}
    if len(positions) != num_nodes:
        raise ValueError("Duplicate node IDs")
    rows, cols = [], []

    for i, item in enumerate(node_data_sorted):
        node_id = item["node_id"]
        mask = item["mask"]
        label = item["label"]
        neighbors = item["neighbors"]

        # Assign train/val/test according to mask
        if mask == "Train":
            train_nids.append(i)
        elif mask == "Validation":
            val_nids.append(i)
        elif mask == "Test":
            test_nids.append(i)
        else:
            raise ValueError(f"Node {node_id} has an unknown mask type: {mask}")

        labels_list[i] = label
        for nbr in neighbors:
            if str(nbr) not in positions:
                raise ValueError(f"Unknown neighbor {nbr} for node {node_id}")
            rows.append(i)
            cols.append(positions[str(nbr)])

    adjacency = sp.csr_matrix(([1.0] * len(rows), (rows, cols)), shape=(num_nodes, num_nodes), dtype="float32")
    adjacency.setdiag(0)
    adjacency.eliminate_zeros()
    adj_orig = adjacency.maximum(adjacency.T)
    adj_orig.data.fill(1)
    if not train_nids or not val_nids or not test_nids:
        raise ValueError("All three splits must be nonempty")


    # ============ 2.1 Automatically remap labels to ensure label ranges start at 0 ============
    original_train = [i for i in train_nids if i < fit_count]
    unique_original_labels = sorted({labels_list[i] for i in original_train})
    if not set(labels_list).issubset(unique_original_labels):
        raise ValueError("Every class must be represented in the training split")
    logging.info(f"Unique labels (original): {unique_original_labels}")

    # Create a mapping old_label -> new label index
    label_to_idx = {old_label: idx for idx, old_label in enumerate(unique_original_labels)}
    # Convert all labels in labels_list to new indices
    for i in range(len(labels_list)):
        old_label = labels_list[i]
        labels_list[i] = label_to_idx[old_label]

    # Check the minimum and maximum values ​​of the mapped labels
    min_label = min(labels_list)
    max_label = max(labels_list)
    logging.info(f"Remapped label range: min={min_label}, max={max_label}")
    # If 0 <= label < n_class is still not satisfied, an error is reported
    if min_label < 0 or max_label >= len(unique_original_labels):
        raise ValueError(
            "Some labels are out of valid range after re-mapping: "
            f"[{min_label}, {max_label}] vs [0, {len(unique_original_labels)-1}]"
        )

    labels = torch.tensor(labels_list, dtype=torch.long)
    tvt_nids = {
        'train': train_nids,
        'val': val_nids,
        'test': test_nids
    }

    # ============ 3. Train all four GNN models ============ #
    all_models = args.models or ['GCN', 'GAT', 'JKNet', 'GraphSAGE']
    results = []

    first_seed = args.seed
    for model_name in all_models:
        trials = []
        run_args = argparse.Namespace(**vars(args))
        if model_name == "GCN" and run_args.patience is None:
            run_args.patience = 60
        graph = adj_orig
        inputs = features
        if base is not None:
            inputs = torch.nn.functional.normalize(torch.cat([base, features], dim=1))
        if model_name == "GCN" and args.tune_gcn:
            config = select_gcn_config(adj_orig, inputs, labels, tvt_nids, run_args)
            (run_args.self_loop_weight, run_args.class_weight, run_args.center, run_args.n_layers,
             run_args.weight_decay, run_args.semantic_neighbors, run_args.edge_power) = config
            logging.info("Selected GCN settings %s", run_args)
        edge_features = inputs
        if run_args.center:
            parts = [base, features] if base is not None and not args.tune_gcn else [inputs]
            parts = [torch.nn.functional.normalize(x - x[original_train].mean(0)) for x in parts]
            inputs = torch.nn.functional.normalize(torch.cat(parts, dim=1))
        if model_name == "GCN":
            if args.center_edges:
                edge_features = inputs
            if policy:
                views = {"input": inputs, "base": edge_base if edge_base is not None else features,
                         "qwen": auxiliary, "adapter": auxiliary}
                original = semantic_graph(adj_orig[:fit_count, :fit_count], edge_features[:fit_count],
                                          run_args.semantic_neighbors, run_args.edge_power)
                graph, run_args.sample_weight = augment_graph(
                    original, adj_orig, views, labels, tvt_nids, policy)
                logging.info("Enhanced graph has %d nodes and %d edges", graph.shape[0], graph.nnz // 2)
            else:
                graph = connect_synthetic_nodes(adj_orig, edge_features, original_count, args.synthetic_neighbors)
                graph = semantic_graph(graph, edge_features, run_args.semantic_neighbors, run_args.edge_power)
        for run_args.seed in range(first_seed, first_seed + args.runs):
            logging.info("seed=%d", run_args.seed)
            trials.append(train_gnn_model(model_name, graph, inputs, labels, tvt_nids, run_args))
        if policy:
            del run_args.sample_weight
        means = {'model': model_name}
        for metric in ('acc', 'prec', 'rec', 'f1'):
            values = [float(t[metric]) for t in trials]
            means[metric] = statistics.mean(values)
            logging.info("%s %s = %.6f ± %.6f (%d runs)", model_name, metric, means[metric],
                         statistics.pstdev(values), len(values))
        results.append(means)

    # ============ 4. Find the maximum value of each indicator ============ #
    best_acc = max(results, key=lambda x: x['acc'])
    best_prec = max(results, key=lambda x: x['prec'])
    best_rec = max(results, key=lambda x: x['rec'])
    best_f1 = max(results, key=lambda x: x['f1'])

    # ============ 5. output final result ============ #
    logging.info("=" * 50)
    logging.info(f"args: {args}")
    logging.info("Best metrics across all models:")
    logging.info(f"Best Accuracy: {best_acc['acc']:.4f} (from {best_acc['model']})")
    logging.info(f"Best Precision: {best_prec['prec']:.4f} (from {best_prec['model']})")
    logging.info(f"Best Recall: {best_rec['rec']:.4f} (from {best_rec['model']})")
    logging.info(f"Best F1 Score: {best_f1['f1']:.4f} (from {best_f1['model']})")
    logging.info("=" * 50)
    
    # Output a summary table of results for all models
    logging.info("All models results summary:")
    header = "| {:^10} | {:^10} | {:^10} | {:^10} | {:^10} |".format("Model", "Accuracy", "Precision", "Recall", "F1 Score")
    separator = "-" * len(header)
    logging.info(separator)
    logging.info(header)
    logging.info(separator)
    print(f"results for {args.dataset}:")
    for result in results:
        logging.info("| {:^10} | {:.4f}     | {:.4f}     | {:.4f}     | {:.4f}     |".format(
            result['model'], result['acc'], result['prec'], result['rec'], result['f1']))
        
    logging.info(separator)