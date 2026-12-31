import gc
import math
import time
import numpy as np
import scipy.sparse as sp

import torch
import torch.nn as nn
import torch.nn.functional as F

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score


# =======================
# 1. The overall class of the model (not using DGL)
# =======================
def connect_synthetic_nodes(adj, features, original_count, neighbors):
    if not neighbors or original_count == len(features):
        return adj
    if not 0 < original_count < len(features) or neighbors < 0:
        raise ValueError("Invalid synthetic node range or neighbor count")
    adj = adj.tocsr()
    graph = adj[:original_count, :original_count].copy()
    graph.setdiag(0)
    graph.eliminate_zeros()
    degree = np.asarray(graph.sum(1)).ravel()
    proposals = adj[original_count:, :original_count]
    common = (proposals @ graph).toarray() / np.maximum(1, np.asarray(proposals.sum(1)))
    x = F.normalize(features.float(), dim=1)
    similarity = (x[original_count:] @ x[:original_count].T).detach().cpu().numpy()
    scores = 0.6 * similarity + 0.3 * common + 0.1 * degree / max(float(degree.max()), 1.0)
    scores[similarity <= 0] = -np.inf
    scores[proposals.nonzero()] = -np.inf
    k = min(neighbors, original_count)
    top = np.argpartition(-scores, k - 1, axis=1)[:, :k]
    rows = np.repeat(np.arange(len(x) - original_count), k)
    cols = top.ravel()
    values = scores[rows, cols]
    keep = np.isfinite(values)
    links = sp.csr_matrix((1 / (1 + np.exp(-values[keep])),
                           (rows[keep] + original_count, cols[keep])), shape=adj.shape)
    return adj.maximum(links.maximum(links.T))


def semantic_graph(adj, features, neighbors=0, edge_power=0.0):
    if not neighbors and not edge_power:
        return adj
    x = F.normalize(features.float(), dim=1)
    graph = sp.coo_matrix(adj, dtype=np.float32, copy=True)
    if edge_power:
        for i in range(0, graph.nnz, 8192):
            part = slice(i, i + 8192)
            sim = (x[graph.row[part]] * x[graph.col[part]]).sum(1)
            graph.data[part] *= sim.clamp(0, 1).pow(edge_power).cpu().numpy()
        graph.eliminate_zeros()
    graph = graph.tocsr()
    k = min(neighbors, x.size(0) - 1)
    if not k:
        return graph
    edges = []
    for i in range(0, len(x), 512):
        scores = x[i:i + 512] @ x.T
        scores[:, i:i + len(scores)].fill_diagonal_(-torch.inf)
        values, indices = scores.topk(k, dim=1)
        edges.append((values.clamp_min(0).square(), indices))
    weights, indices = (torch.cat(items).flatten().cpu().numpy() for items in zip(*edges))
    rows = np.arange(len(x)).repeat(k)
    links = sp.csr_matrix((weights, (rows, indices)), shape=graph.shape)
    links.eliminate_zeros()
    return graph.maximum(links.maximum(links.T))


class GCN(object):
    def __init__(self,
                 adj,
                 adj_eval,
                 features,
                 labels,
                 tvt_nids,
                 cuda=-1,
                 hidden_size=128,
                 n_layers=1,
                 epochs=200,
                 seed=-1,
                 lr=1e-2,
                 weight_decay=5e-4,
                 dropout=0.5,
                 print_progress=True,
                 dropedge=0,
                 patience=0,
                 self_loop_weight=1.0,
                 class_weight=0.0,
                 neighbor_mix=None,
                 propagation="none",
                 logit_adjust=0.0,
                 sample_weight=None):
        """
        The parameters are basically the same as before, except that the dependency on DGLGraph is removed, and the logic of L1 normalization for 1433/3703 dimensional features is removed.
        """
        if neighbor_mix is not None and not 0 < neighbor_mix < 1:
            raise ValueError("neighbor_mix must be between zero and one")
        self.neighbor_mix = neighbor_mix
        self.propagation = propagation
        self.logit_adjust = logit_adjust
        self.patience = patience
        self.self_loop_weight = self_loop_weight
        self.class_weight = class_weight
        self.sample_weight = sample_weight
        self.t = time.time()               # Recording start time
        self.lr = lr                       # learning rate
        self.weight_decay = weight_decay   # L2 regularization coefficient
        self.epochs = epochs               # Number of training rounds
        self.print_progress = print_progress
        self.dropedge = dropedge           # edge drop rate

        # Configure compute devices (CPU/GPU)
        if not torch.cuda.is_available():
            cuda = -1
        self.device = torch.device(f'cuda:{cuda}' if cuda >= 0 else 'cpu')

        # Set random seed
        if seed >= 0:
            np.random.seed(seed)
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)

        # Data loading and preprocessing
        self.load_data(adj, adj_eval, features, labels, tvt_nids)

        # Initialize model
        self.model = GCN_model(
            in_feats=self.features.size(1),
            n_hidden=hidden_size,
            n_classes=self.n_class,
            n_layers=n_layers,
            activation=F.relu,
            dropout=dropout
        )
        self.model.to(self.device)

    def load_data(self, adj, adj_eval, features, labels, tvt_nids):
        """
        Without DGL, manually process the adjacency matrix and save it as a sparse PyTorch matrix (for training and evaluation)
        """

        # 1. Processing features (already vectors obtained from LLM, no more normalization)
        if isinstance(features, torch.FloatTensor) or isinstance(features, torch.cuda.FloatTensor):
            self.features = features
        else:
            self.features = torch.FloatTensor(features)

        # 2. Handle tags
        if len(labels.shape) == 2:
            labels = torch.FloatTensor(labels)  # multiple tags
        else:
            labels = torch.LongTensor(labels)   # single label
        self.labels = labels

        # 3. Determine the number of categories
        if len(self.labels.size()) == 1:
            self.n_class = int(self.labels[tvt_nids["train"]].max()) + 1  # Single label: number of categories
        else:
            self.n_class = labels.size(1)                  # Multi-label: vector length

        # 4. Split into training/validation/test sets
        self.train_nid = tvt_nids['train']
        self.val_nid = tvt_nids['val']
        self.test_nid = tvt_nids['test']

        # 5. Constructing a sparse matrix for training
        assert sp.issparse(adj)
        adj = sp.coo_matrix(adj, dtype=np.float32, copy=True)
        # Add self loop
        self._set_diagonal(adj)
        # Convert to PyTorch sparse matrix and do symmetric normalization
        self.adj_orig = adj  # Save the original copy first for dropEdge
        self.A = self._build_sparse_graph(adj)

        # 6. Constructing sparse matrix for validation/testing
        assert sp.issparse(adj_eval)
        adj_eval = sp.coo_matrix(adj_eval, dtype=np.float32, copy=True)
        # Add self loop
        self._set_diagonal(adj_eval)
        self.adj_eval_orig = adj_eval
        self.A_eval = self._build_sparse_graph(adj_eval)


    def _set_diagonal(self, adj):
        if self.neighbor_mix is None:
            adj.setdiag(self.self_loop_weight)
        else:
            adj.setdiag(0)
            degree = np.asarray(adj.sum(axis=1)).ravel()
            ratio = (1.0 - self.neighbor_mix) / self.neighbor_mix
            adj.setdiag(np.where(degree > 0, degree * ratio, 1.0))

    def _refine(self, logits):
        if self.propagation == "none" and not self.logit_adjust:
            return logits
        train = self.train_nid
        targets = self.labels[train].cpu().numpy()
        counts = np.bincount(targets, minlength=self.n_class).astype(np.float32)
        z = logits.cpu().numpy() - self.logit_adjust * np.log(counts.clip(1))
        if self.propagation == "none":
            return torch.from_numpy(z).to(logits.device)
        graph = self.adj_eval_orig.tocsr(copy=True)
        graph.setdiag(0)
        graph.eliminate_zeros()
        degree = np.asarray(graph.sum(1)).ravel()
        graph.setdiag(np.where(degree > 0, degree * 0.25, 1))
        walk = sp.diags(1 / np.maximum(np.asarray(graph.sum(1)).ravel(), 1e-5)) @ graph

        def diffuse(x, alpha):
            values = x
            for _ in range(10):
                values = (1 - alpha) * x + alpha * (walk @ values)
            return values

        probs = np.exp(z - z.max(1, keepdims=True))
        probs /= probs.sum(1, keepdims=True)
        known = np.eye(self.n_class, dtype=np.float32)[targets]
        if self.propagation == "labels":
            prior = np.zeros_like(probs)
            prior[train] = known
            result = probs + 1.5 * diffuse(prior, 0.8)
        elif self.propagation == "smooth":
            probs[train] = known
            result = diffuse(probs, 0.65)
        elif self.propagation in ("correct", "correct_strong"):
            residual = np.zeros_like(probs)
            residual[train] = known - probs[train]
            corrected = probs + 3 * diffuse(residual, 0.8)
            corrected[train] = known
            result = diffuse(corrected, 0.5 if self.propagation == "correct" else 0.85)
        else:
            raise ValueError(f"Unsupported propagation mode: {self.propagation}")
        return torch.from_numpy(result).to(logits.device)

    def _build_sparse_graph(self, adj_sp):
        """
        Convert scipy.sparse.coo_matrix -> PyTorch sparse tensor and complete symmetric normalization
        A_hat = D^{-1/2} * A * D^{-1/2}
        """
        if not sp.isspmatrix_coo(adj_sp):
            adj_sp = sp.coo_matrix(adj_sp)

        # calculate degree
        row_sum = np.array(adj_sp.sum(1))  # (N,1)
        d_inv_sqrt = np.power(row_sum, -0.5).flatten()  # (N,)
        d_inv_sqrt[np.isinf(d_inv_sqrt)] = 0.0

        row, col = adj_sp.row, adj_sp.col
        data = adj_sp.data

        data = data * d_inv_sqrt[row] * d_inv_sqrt[col]

        indices = np.vstack((row, col))
        i = torch.LongTensor(indices)
        v = torch.FloatTensor(data)
        shape = adj_sp.shape

        A_sp = torch.sparse_coo_tensor(i, v, torch.Size(shape)).coalesce()
        return A_sp

    def dropEdge(self):
        """
        Randomly discard some edges of self.adj_orig, then recalculate and update self.A
        """
        # Only drop the edge of the upper triangle, then sym + I
        upper = sp.triu(self.adj_orig, k=1)
        n_edge = upper.nnz
        # Number of edges retained
        n_edge_left = int((1 - self.dropedge) * n_edge)
        # Randomly choose which edges to keep
        idx_left = np.random.choice(n_edge, n_edge_left, replace=False)

        data = upper.data[idx_left]
        row = upper.row[idx_left]
        col = upper.col[idx_left]

        # Reconstruct the new adjacency matrix (COO)
        adj_new = sp.coo_matrix((data, (row, col)), shape=self.adj_orig.shape)
        # symmetry
        adj_new = adj_new + adj_new.T
        # Add self loop
        self._set_diagonal(adj_new)

        # Update self.A
        self.A = self._build_sparse_graph(adj_new)

    def fit(self, validation_only=False):
        optimizer = torch.optim.Adam(self.model.parameters(),
                                     lr=self.lr,
                                     weight_decay=self.weight_decay)

        features = self.features.to(self.device)
        labels = self.labels.to(self.device)
        A = self.A.to(self.device)
        A_eval = self.A_eval.to(self.device)

        if len(self.labels.size()) == 2:
            if self.sample_weight is not None:
                raise ValueError("Node importance is only supported for single-label classification")
            nc_criterion = nn.BCEWithLogitsLoss()  # multiple tags
        else:
            if self.sample_weight is None:
                counts = labels[self.train_nid].bincount(minlength=self.n_class).float()
            else:
                if self.sample_weight.shape != (len(labels),):
                    raise ValueError("Expected one importance weight per node")
                importance = self.sample_weight.to(self.device, dtype=torch.float32)[self.train_nid]
                if not torch.isfinite(importance).all() or (importance < 0).any() or importance.sum() == 0:
                    raise ValueError("Training weights must be finite, nonnegative and have positive sum")
                counts = labels[self.train_nid].bincount(weights=importance, minlength=self.n_class)
            weights = counts.clamp_min(1).pow(-self.class_weight)
            if self.sample_weight is not None:
                scale = importance * weights[labels[self.train_nid]]
            nc_criterion = nn.CrossEntropyLoss(weight=weights)    # single label

        best_vali_acc = -1.0
        best_logits = None
        train_idx = torch.as_tensor(self.train_nid, device=self.device)
        val_idx = torch.as_tensor(self.val_nid, device=self.device)
        val_labels = labels[val_idx]
        if self.dropedge == 0:
            features = torch.sparse.mm(A, features)
            eval_features = torch.sparse.mm(A_eval, self.features.to(self.device))
        else:
            eval_features = features

        for epoch in range(self.epochs):
            # If dropedge is used, a new A is constructed
            if self.dropedge > 0:
                self.dropEdge()
                A = self.A.to(self.device)

            self.model.train()
            logits = self.model(features, A, precomputed=self.dropedge == 0)
            if self.sample_weight is None:
                loss = nc_criterion(logits[train_idx], labels[train_idx])
            else:
                target = labels[train_idx]
                per_node = F.cross_entropy(logits[train_idx], target, reduction="none")
                loss = (per_node * scale).sum() / scale.sum()

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            # verify
            self.model.eval()
            with torch.no_grad():
                logits_eval = self.model(eval_features, A_eval, precomputed=self.dropedge == 0)
                predicted = logits_eval[val_idx].argmax(dim=1)
                ids = val_labels * self.n_class + predicted
                matrix = torch.zeros(self.n_class ** 2, device=self.device)
                matrix.scatter_add_(0, ids, torch.ones_like(ids, dtype=matrix.dtype))
                matrix = matrix.view(self.n_class, self.n_class)
                total = matrix.sum(0) + matrix.sum(1)
                f1 = 2 * matrix.diag() / total.clamp_min(1)
                vali_f1 = (f1.sum() / (total > 0).sum()).item()
                if self.print_progress:
                    vali_accuracy, vali_precision, vali_recall, _ = self.eval_node_cls(
                        logits_eval[val_idx], val_labels)
            # Corresponding to the original logic, use vali_f1 as vali_acc
            vali_acc = vali_f1

            if self.print_progress:
                print(f"Epoch [{epoch+1:2d}/{self.epochs}]: loss={loss.item():.4f}, "
                      f"vali_acc={vali_accuracy:.4f}, vali_precision={vali_precision:.4f}, "
                      f"vali_recall={vali_recall:.4f}, vali_f1={vali_f1:.4f}")

            # If the validation set performs better, update
            if vali_acc > best_vali_acc:
                best_vali_acc = vali_acc
                best_logits = logits_eval

                # Record the test set at the same time
                best_epoch = epoch
            elif self.patience and epoch - best_epoch >= self.patience:
                break

        best_logits = self._refine(best_logits)
        self.best_val_f1 = best_vali_acc
        if validation_only:
            validation = self.eval_node_cls(best_logits[val_idx], val_labels)
            self.best_val_f1 = validation[3]
            return validation
        best_test_acc, best_test_prec, best_test_rec, best_test_f1 = self.eval_node_cls(
            best_logits[self.test_nid], labels[self.test_nid])

        if self.print_progress:
            print(f"Final test result = "
                  f"test_acc={best_test_acc:.4f}, test_prec={best_test_prec:.4f}, "
                  f"test_rec={best_test_rec:.4f}, test_f1={best_test_f1:.4f}")

        # clean up
        del self.model, features, labels, A, A_eval
        torch.cuda.empty_cache()
        gc.collect()

        t_cost = time.time() - self.t
        if self.print_progress:
            print("Total time: {:.2f}s".format(t_cost))

        return best_test_acc, best_test_prec, best_test_rec, best_test_f1, best_epoch

    def eval_node_cls(self, logits, labels):
        logits = logits.cpu()
        labels = labels.cpu()

        # Single label classification
        preds = torch.argmax(logits, dim=1)  # Get the predicted label index for each node
        
        # Use 'macro' averaging to calculate precision, recall, and F1 score
        acc = accuracy_score(labels, preds)  # accuracy_score for single-label tasks
        prec = precision_score(labels, preds, average='macro', zero_division=0)
        rec = recall_score(labels, preds, average='macro', zero_division=0)
        f1 = f1_score(labels, preds, average='macro', zero_division=0)

        return acc, prec, rec, f1
    # =======================
    # 2. GCN layers used in the model  
    # =======================
class GCNLayer(nn.Module):
    def __init__(self, in_feats, out_feats, activation=None, dropout=0.0, bias=True):
        super().__init__()
        self.in_feats = in_feats
        self.out_feats = out_feats

        # parameter
        self.weight = nn.Parameter(torch.Tensor(in_feats, out_feats))
        if bias:
            self.bias = nn.Parameter(torch.Tensor(out_feats))
        else:
            self.bias = None

        # activation function
        self.activation = activation
        # dropout
        if dropout > 0.0:
            self.dropout = nn.Dropout(p=dropout)
        else:
            self.dropout = None

        self.reset_parameters()

    def reset_parameters(self):
        # Simple uniform initialization
        stdv = 1.0 / math.sqrt(self.out_feats)
        self.weight.data.uniform_(-stdv, stdv)
        if self.bias is not None:
            self.bias.data.uniform_(-stdv, stdv)

    def forward(self, X, A):
        """
        X: [N, in_feats]
        A: 稀疏矩阵 (N,N) ，已经是归一化过的 A_hat
        """
        if self.dropout:
            X = self.dropout(X)

        # (N, in_feats) x (in_feats, out_feats) -> (N, out_feats)
        XW = X @ self.weight

        # Sparse multiplication: (N, N) * (N, out_feats) -> (N, out_feats)
        out = XW if A is None else torch.sparse.mm(A, XW)

        if self.bias is not None:
            out = out + self.bias

        if self.activation:
            out = self.activation(out)
        return out


# =======================
# 3. GCN model stacking
# =======================
class GCN_model(nn.Module):
    def __init__(self, in_feats, n_hidden, n_classes, n_layers, activation, dropout):
        super().__init__()

        self.layers = nn.ModuleList()
        # Layer 1 (input layer) does not perform dropout
        self.layers.append(GCNLayer(in_feats, n_hidden, activation=activation, dropout=0.0))

        # middle hidden layer
        for _ in range(n_layers - 1):
            self.layers.append(GCNLayer(n_hidden, n_hidden, activation=activation, dropout=dropout))

        # Output layer: The activation function can be omitted
        self.layers.append(GCNLayer(n_hidden, n_classes, activation=None, dropout=dropout))

    def forward(self, X, A, precomputed=False):
        for i, layer in enumerate(self.layers):
            X = layer(X, None if precomputed and i == 0 else A)
        return X
