import logging
import math

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch import nn


class LowRankLinear(nn.Module):
    def __init__(self, base, rank):
        super().__init__()
        self.base = base
        self.down = nn.Linear(base.in_features, rank, bias=False, device=base.weight.device)
        self.up = nn.Linear(rank, base.out_features, bias=False, device=base.weight.device)
        self.dropout = nn.Dropout(0.05)
        nn.init.zeros_(self.up.weight)

    def forward(self, x):
        delta = self.up(self.down(self.dropout(x).to(self.down.weight.dtype)))
        return self.base(x) + 2 * delta.to(x.dtype)


def attach_adapters(encoder, rank):
    layers = getattr(encoder[0].auto_model, "layers", None)
    if not layers or any(not hasattr(layer, "self_attn") for layer in layers):
        raise ValueError("Low rank adaptation requires a decoder with query and value projections")
    encoder.requires_grad_(False)
    for layer in layers[-10:]:
        for name in ("q_proj", "v_proj"):
            linear = getattr(layer.self_attn, name)
            setattr(layer.self_attn, name, LowRankLinear(linear, rank))


def adapt_encoder(encoder, texts, labels, splits, epochs, batch_size, seed, device,
                  learning_rate=None, class_weight=0.35, adapter_rank=0):
    if learning_rate is None:
        learning_rate = 1e-4 if adapter_rank else 2e-5
    if epochs < 1 or batch_size < 1 or learning_rate <= 0 or adapter_rank < 0:
        raise ValueError("Positive epochs, batch size and learning rate are required")
    device = torch.device(device)
    train = np.asarray(splits["train"])
    valid = np.asarray(splits["val"])
    if not len(train) or not len(valid) or np.intersect1d(train, valid).size:
        raise ValueError("Training and validation splits must be nonempty and disjoint")
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    y = torch.as_tensor(labels, dtype=torch.long)
    train_labels = y[train]
    n_classes = int(train_labels.max()) + 1
    counts = train_labels.bincount(minlength=n_classes).float().clamp_min(1)
    weights = (counts.max() / counts).pow(class_weight).clamp_max(8).to(device)
    if adapter_rank:
        encoder.tokenizer.padding_side = "right"
        attach_adapters(encoder, adapter_rank)
    dim = encoder.get_sentence_embedding_dimension()
    head = nn.Sequential(nn.LayerNorm(dim), nn.Dropout(0.15), nn.Linear(dim, n_classes)).to(device)
    encoder.to(device)
    trainable = {k: v for k, v in encoder.named_parameters() if v.requires_grad}
    optimizer = torch.optim.AdamW([
        {"params": list(trainable.values()), "lr": learning_rate},
        {"params": head.parameters(), "lr": 5e-4},
    ], weight_decay=0.01)
    steps = epochs * math.ceil(len(train) / batch_size)
    warmup = max(1, int(steps * 0.1))
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda i: min((i + 1) / warmup, (steps - i) / max(1, steps - warmup)))
    criterion = nn.CrossEntropyLoss(weight=weights)
    mixed = device.type == "cuda" and torch.cuda.is_bf16_supported()

    def forward(ids):
        inputs = encoder.tokenize([texts[i] for i in ids])
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=mixed):
            vectors = encoder(inputs)["sentence_embedding"]
            return head(vectors.float()).float()

    best_score, best_state = -1.0, None
    lengths = np.array([len(t) for t in texts])
    for epoch in range(epochs):
        encoder.train()
        head.train()
        order = train[np.argsort(lengths[train] * rng.uniform(0.7, 1.3, len(train)))]
        batches = [order[i:i + batch_size] for i in range(0, len(order), batch_size)]
        rng.shuffle(batches)
        for ids in batches:
            optimizer.zero_grad(set_to_none=True)
            logits = forward(ids)
            loss = criterion(logits, y[ids].to(device))
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite loss at epoch {epoch + 1}")
            loss.backward()
            nn.utils.clip_grad_norm_(trainable.values(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            schedule.step()
        encoder.eval()
        head.eval()
        with torch.inference_mode():
            pred = torch.cat([forward(valid[i:i + batch_size]).argmax(1)
                              for i in range(0, len(valid), batch_size)]).cpu()
        acc = (pred == y[valid]).float().mean().item()
        f1 = f1_score(y[valid].numpy(), pred.numpy(), average="macro", zero_division=0)
        logging.info("Encoder epoch %d validation accuracy %.5f macro F1 %.5f", epoch + 1, acc, f1)
        if acc + f1 > best_score:
            best_score = acc + f1
            best_state = {k: v.detach().cpu().clone() for k, v in trainable.items()}
            best_epoch = epoch + 1
    with torch.no_grad():
        for name, value in trainable.items():
            value.copy_(best_state[name])
    encoder.zero_grad(set_to_none=True)
    encoder.eval()
    return best_epoch
