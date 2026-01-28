import random
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.nn import GATConv

# Optional visualization
try:
    import networkx as nx
    import matplotlib.pyplot as plt
    HAS_VIZ = True
except Exception:
    HAS_VIZ = False


def set_seed(seed=42):
    random.seed(seed)
    torch.manual_seed(seed)


def make_synthetic_blockchain_graph(num_wallets=600, num_txs=6000, suspicious_ratio=0.05, seed=42) -> Data:
    """
    Nodes = wallets
    Directed edges = transactions (sender -> receiver)
    Node features = simple aggregated wallet behavior
    Labels = "suspicious" by a rule (rare class)
    """
    set_seed(seed)
    N, E = num_wallets, num_txs

    src_list, dst_list, amounts, times = [], [], [], []
    for _ in range(E):
        s = random.randrange(N)
        d = random.randrange(N)
        while d == s:
            d = random.randrange(N)
        amt = max(0.01, random.lognormvariate(0.0, 1.0))
        t = random.random()
        src_list.append(s); dst_list.append(d)
        amounts.append(amt); times.append(t)

    edge_index = torch.tensor([src_list, dst_list], dtype=torch.long)
    edge_attr = torch.tensor(list(zip(amounts, times)), dtype=torch.float32)  # [E,2]

    out_count = torch.zeros(N)
    in_count = torch.zeros(N)
    out_sum = torch.zeros(N)
    in_sum = torch.zeros(N)

    out_nei = [set() for _ in range(N)]
    in_nei = [set() for _ in range(N)]

    out_tmin = torch.full((N,), float("inf"))
    out_tmax = torch.full((N,), float("-inf"))
    in_tmin = torch.full((N,), float("inf"))
    in_tmax = torch.full((N,), float("-inf"))

    for s, d, amt, t in zip(src_list, dst_list, amounts, times):
        out_count[s] += 1
        in_count[d] += 1
        out_sum[s] += amt
        in_sum[d] += amt
        out_nei[s].add(d)
        in_nei[d].add(s)
        out_tmin[s] = min(out_tmin[s].item(), t)
        out_tmax[s] = max(out_tmax[s].item(), t)
        in_tmin[d] = min(in_tmin[d].item(), t)
        in_tmax[d] = max(in_tmax[d].item(), t)

    unique_out = torch.tensor([len(s) for s in out_nei], dtype=torch.float32)
    unique_in = torch.tensor([len(s) for s in in_nei], dtype=torch.float32)

    avg_out = out_sum / (out_count + 1e-6)
    avg_in = in_sum / (in_count + 1e-6)

    out_span = torch.clamp(out_tmax - out_tmin, min=0.0)
    in_span = torch.clamp(in_tmax - in_tmin, min=0.0)

    # Node feature matrix [N,10]
    x = torch.stack([
        out_count, in_count,
        out_sum, in_sum,
        unique_out, unique_in,
        avg_out, avg_in,
        out_span, in_span
    ], dim=1)

    # Standardize features
    x = (x - x.mean(dim=0)) / (x.std(dim=0) + 1e-6)

    # Labels: top-K by suspicious score (rare positives)
    score = (out_count * 1.0) + (unique_out * 2.0) + (out_sum * 0.05)
    K = max(1, int(suspicious_ratio * N))
    topk = torch.topk(score, k=K).indices
    y = torch.zeros(N, dtype=torch.long)
    y[topk] = 1

    # Train/val/test masks
    idx = torch.randperm(N)
    n_train = int(0.7 * N)
    n_val = int(0.15 * N)
    train_idx = idx[:n_train]
    val_idx = idx[n_train:n_train + n_val]
    test_idx = idx[n_train + n_val:]

    train_mask = torch.zeros(N, dtype=torch.bool); train_mask[train_idx] = True
    val_mask = torch.zeros(N, dtype=torch.bool); val_mask[val_idx] = True
    test_mask = torch.zeros(N, dtype=torch.bool); test_mask[test_idx] = True

    return Data(x=x, edge_index=edge_index, edge_attr=edge_attr, y=y,
                train_mask=train_mask, val_mask=val_mask, test_mask=test_mask)


class GATFraud(nn.Module):
    def __init__(self, in_dim, hidden=32, heads=4, dropout=0.2):
        super().__init__()
        self.dropout = dropout
        self.gat1 = GATConv(in_dim, hidden, heads=heads, dropout=dropout)
        self.gat2 = GATConv(hidden * heads, 1, heads=1, concat=False, dropout=dropout)

    def forward(self, x, edge_index):
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.gat1(x, edge_index)
        x = F.elu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        logits = self.gat2(x, edge_index).squeeze(-1)  # [N]
        return logits


@torch.no_grad()
def metrics(logits, y, mask):
    probs = torch.sigmoid(logits[mask])
    pred = (probs >= 0.5).long()
    true = y[mask].long()

    acc = (pred == true).float().mean().item()
    tp = ((pred == 1) & (true == 1)).sum().item()
    fp = ((pred == 1) & (true == 0)).sum().item()
    fn = ((pred == 0) & (true == 1)).sum().item()

    precision = tp / (tp + fp + 1e-9)
    recall = tp / (tp + fn + 1e-9)
    f1 = (2 * precision * recall) / (precision + recall + 1e-9)
    return acc, precision, recall, f1


def train(data, epochs=60, lr=0.005, weight_decay=5e-4):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = data.to(device)
    model = GATFraud(in_dim=data.x.size(1)).to(device)

    # Weighted loss for imbalance
    y_train = data.y[data.train_mask].float()
    pos = y_train.sum().item()
    neg = (y_train.numel() - pos)
    pos_weight = torch.tensor([neg / (pos + 1e-9)], device=device)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    best_f1, best_state = -1.0, None

    for epoch in range(1, epochs + 1):
        model.train()
        opt.zero_grad()
        logits = model(data.x, data.edge_index)
        loss = loss_fn(logits[data.train_mask], data.y[data.train_mask].float())
        loss.backward()
        opt.step()

        model.eval()
        with torch.no_grad():
            val_logits = model(data.x, data.edge_index)
            _, _, _, val_f1 = metrics(val_logits, data.y, data.val_mask)
            if val_f1 > best_f1:
                best_f1 = val_f1
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if epoch % 10 == 0 or epoch == 1:
            tr = metrics(logits, data.y, data.train_mask)
            va = metrics(val_logits, data.y, data.val_mask)
            print(f"Epoch {epoch:03d} | loss={loss.item():.4f} | "
                  f"train f1={tr[3]:.3f} (p={tr[1]:.3f}, r={tr[2]:.3f}) | "
                  f"val f1={va[3]:.3f} (p={va[1]:.3f}, r={va[2]:.3f})")

    if best_state:
        model.load_state_dict(best_state)

    model.eval()
    with torch.no_grad():
        test_logits = model(data.x, data.edge_index)
        te = metrics(test_logits, data.y, data.test_mask)
        print(f"\nTEST | acc={te[0]:.3f} precision={te[1]:.3f} recall={te[2]:.3f} f1={te[3]:.3f}")

    return model, data


@torch.no_grad()
def explain_with_attention(model, data, node_id, top_k=3):
    model.eval()
    out1, (ei, alpha) = model.gat1(data.x, data.edge_index, return_attention_weights=True)

    if alpha.dim() == 2:
        alpha = alpha.mean(dim=1)

    src = ei[0].detach().cpu()
    dst = ei[1].detach().cpu()
    alpha = alpha.detach().cpu()

    mask_in = (dst == node_id)
    if mask_in.sum().item() == 0:
        return []

    incoming_src = src[mask_in]
    incoming_alpha = alpha[mask_in]
    k = min(top_k, incoming_alpha.numel())
    vals, idx = torch.topk(incoming_alpha, k=k)
    return list(zip(incoming_src[idx].tolist(), vals.tolist()))


def main():
    data = make_synthetic_blockchain_graph()
    model, data = train(data)

    device = next(model.parameters()).device
    data = data.to(device)

    with torch.no_grad():
        logits = model(data.x, data.edge_index)
        risk = torch.sigmoid(logits).detach().cpu()

    top10 = torch.topk(risk, k=10).indices.tolist()
    print("\nTop 10 wallets by risk score:")
    y_cpu = data.y.detach().cpu()
    for i, n in enumerate(top10, 1):
        print(f"{i:02d}) wallet={n:4d} risk={risk[n]:.3f} true_label={int(y_cpu[n])}")

    target = top10[0]
    explanation = explain_with_attention(model, data, node_id=target, top_k=3)
    print(f"\nExplanation for wallet {target} (top incoming neighbors by attention):")
    if explanation:
        for neigh, w in explanation:
            print(f"- Neighbor wallet {neigh} | attention ~ {w:.4f}")
    else:
        print("No incoming neighbors found.")

    print("\nHuman-readable explanation template:")
    neighs = ", ".join(str(n) for n, _ in explanation) if explanation else "N/A"
    print(f"Wallet {target} was flagged with risk={risk[target]:.3f} because its behavior + graph neighborhood were suspicious. "
          f"Most influential incoming neighbors: {neighs}.")


if __name__ == "__main__":
    main()
