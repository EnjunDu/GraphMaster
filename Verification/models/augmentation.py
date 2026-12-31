import numpy as np
import scipy.sparse as sp
import torch
from torch.nn.functional import normalize


def mean_neighbors(adj, x):
    graph = adj.tocoo()
    values = torch.as_tensor(graph.data, dtype=x.dtype)
    index = torch.from_numpy(np.stack([graph.row, graph.col])).long()
    mat = torch.sparse_coo_tensor(index, values, graph.shape)
    return normalize(torch.sparse.mm(mat, x), dim=1)


def affinity_graph(x, k):
    n = len(x)
    k = min(k, n - 1)
    if k < 1:
        return sp.csr_matrix((n, n), dtype=np.float32)
    links = []
    for start in range(0, n, 512):
        scores = x[start:start + 512] @ x.T
        scores[:, start:start + len(scores)].fill_diagonal_(-torch.inf)
        values, ids = scores.topk(k)
        weights = ((values - values[:, :1]) * 8).exp() * values.clamp(0, 1)
        links.append((weights, ids))
    w, j = [torch.cat(blocks).flatten().numpy() for blocks in zip(*links)]
    rows = np.arange(n).repeat(k)
    graph = sp.csr_matrix((w, (rows, j)), shape=(n, n))
    graph.eliminate_zeros()
    return graph.maximum(graph.T).tocsr()


def blend_edges(base, extra, strength):
    degree = np.asarray(base.sum(1)).ravel()
    mass = np.asarray(extra.sum(1)).ravel()
    factor = np.where(degree > 0, degree, 1) / np.maximum(mass, 1e-6)
    weighted = sp.diags(np.sqrt(factor))
    return (base + strength * (weighted @ extra @ weighted)).tocsr()


def attach_nodes(base, proposals, x, labels, train_ids, k, strength, influence):
    n = base.shape[0]
    y = labels.numpy()
    train = np.asarray(train_ids)
    query = y[n:]
    counts = np.bincount(y[train], minlength=int(y[train].max()) + 1)
    repeats = np.bincount(query, minlength=len(counts))
    similarity = (x[n:] @ x[:n].T).numpy()
    observed = y[train][None, :] == query[:, None]
    cosines = similarity[:, train]
    supporting = np.where(observed, cosines, -1).max(1)
    competing = np.where(~observed, cosines, -1).max(1)
    confidence = 1 / (1 + np.exp(-12 * (supporting - competing + 0.02)))
    share = counts[query] / (counts[query] + repeats[query])
    trust = (0.1 + 0.9 * confidence) * np.sqrt(share)
    weights = torch.ones(len(y), dtype=torch.float32)
    weights[n:] = torch.as_tensor(influence * trust)
    degree = np.asarray(base.sum(1)).ravel()
    degree = np.clip(degree, 0.2, max(1, np.percentile(degree, 85)))
    votes = (proposals @ base).toarray()
    votes /= np.maximum(np.max(votes, axis=1, keepdims=True), 1e-8)
    scores = 0.6 * similarity + 0.3 * votes + 0.1 * degree / degree.max()
    scores += 0.1 * proposals.toarray()
    scores[similarity <= 0] = -np.inf
    scores[:, train] = np.where(observed, scores[:, train], -np.inf)
    k = min(k, n)
    indices = np.argpartition(-scores, k - 1, axis=1)[:, :k]
    row = np.arange(len(query)).repeat(k)
    col = indices.ravel()
    keep = np.isfinite(scores[row, col])
    row, col = row[keep], col[keep]
    values = strength * trust[row] * np.sqrt(degree[col]) / (1 + np.exp(-scores[row, col]))
    added = sp.csr_matrix((values.astype(np.float32), (row, col)), shape=(len(query), n))
    graph = sp.bmat([[base, added.T], [added, None]], format="csr")
    return graph, weights


def label_scores(z, train, labels):
    features = z[train].double()
    targets = torch.nn.functional.one_hot(labels[train]).double()
    kernel = features @ features.T
    kernel.diagonal().add_(0.6)
    inverse = torch.cholesky_inverse(torch.linalg.cholesky(kernel))
    coef = inverse @ targets
    scores = z @ (features.T @ coef).float()
    leave_one_out = targets - coef / inverse.diagonal()[:, None]
    scores[train] = leave_one_out.float()
    return scores


def smooth_edges(graph, scores, power):
    agreement = normalize(scores.sqrt())
    result = graph.tocoo(copy=True)
    sim = (agreement[result.row] * agreement[result.col]).sum(1).numpy()
    result.data *= 0.05 + 0.95 * sim ** power
    return result.tocsr()


def support_edges(z, scores, labels, train, k):
    ids = torch.as_tensor(train)
    k = min(k, len(train) - 1)
    if k <= 0:
        return sp.csr_matrix((len(z), len(z)), dtype=np.float32)
    similarities = z @ z[ids].T
    similarities[ids, torch.arange(len(train))] = -torch.inf
    similarities.add_(0.6 * scores[:, labels[ids]])
    values, indices = similarities.topk(k)
    rows = np.arange(len(z)).repeat(k)
    cols = ids[indices.flatten()].numpy()
    weights = ((values - values[:, :1]) * 8).exp() * values.clamp(0, 1)
    links = sp.csr_matrix((weights.flatten().numpy(), (rows, cols)), shape=(len(z), len(z)))
    links.eliminate_zeros()
    return links.maximum(links.T).tocsr()


def augment_graph(original, adjacency, views, labels, splits, settings):
    n = original.shape[0]
    proposals = adjacency[n:, :n]
    train = [i for i in splits["train"] if i < n]
    if not train or proposals.shape != (len(labels) - n, n) or len(labels) <= n:
        raise ValueError("Expected original nodes followed by synthetic training nodes")
    if not set(range(n, len(labels))).issubset(splits["train"]):
        raise ValueError("Synthetic nodes must be in the training split")
    if not set(labels[n:].tolist()).issubset(labels[train].tolist()):
        raise ValueError("Synthetic classes must occur in the original training set")
    values = views[settings.view]
    if settings.view != "input":
        values = normalize(values - values[train].mean(0))
    z = normalize(values)
    mode = settings.mode
    graph = original
    if mode in ("gate", "knn", "soft", "support"):
        scores = (label_scores(z, train, labels) * 10).softmax(1)
    if mode in ("soft", "support"):
        graph = smooth_edges(graph, scores, 4)
    if settings.strength and mode not in ("gate", "knn"):
        descriptors = z[:n]
        if settings.context:
            h = settings.context
            descriptors = normalize((1 - h) * descriptors + h * mean_neighbors(adjacency[:n, :n], descriptors))
        if mode == "soft":
            descriptors = normalize(torch.cat((descriptors, 0.5 * normalize(scores.sqrt())[:n]), 1))
        if mode == "support":
            extra = support_edges(descriptors, scores[:n], labels, train, settings.neighbors)
        else:
            extra = affinity_graph(descriptors, settings.neighbors)
        if mode == "degree":
            degree = np.asarray((extra > 0).sum(1)).ravel()
            scales = sp.diags(np.minimum(1., settings.neighbors / np.maximum(degree, 1)).astype(np.float32))
            extra = scales @ extra @ scales
        graph = blend_edges(graph, extra, settings.strength)
    graph, weights = attach_nodes(graph, proposals, z, labels, train, settings.links,
                                  settings.link_scale, settings.influence)
    if mode in ("gate", "knn"):
        known = scores.clone()
        known[splits["train"]] = torch.nn.functional.one_hot(labels[splits["train"]], scores.size(1)).float()
        extra = affinity_graph(normalize(torch.cat([z, normalize(known)], dim=1)), settings.neighbors)
        if mode == "gate":
            graph = smooth_edges(graph, scores, 3)
        graph = blend_edges(graph, extra, settings.strength)
    return graph, weights
