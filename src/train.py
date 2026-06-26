import os
import csv
import time
import argparse

import numpy as np
import torch
import torch.nn as nn
import torch_geometric.transforms as T
from sklearn.metrics import roc_auc_score

from extractor import DBExtractor
from models.graphsage import GraphSAGE
from models.transe import TransE
from models.hashgnn import HashGNN

NEO4J_URI = "neo4j://10.0.0.5:7687"
NEO4J_PASSWORD = os.getenv("DB_PASSWORD")

EPOCHS = 200
LR = 0.001
HIDDEN = 64
OUT = 32
DEVICE = torch.device('cpu')


def set_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)


def make_negative_samples(edge_index, num_c, num_d, n):
    return (
        torch.randint(0, num_c, (n,)),
        torch.randint(0, num_d, (n,)),
    )


def train_graphsage(train_data, test_data):
    print("\nGraphSAGE")
    num_c = train_data['Chemical'].num_nodes
    num_d = train_data['Disease'].num_nodes
    ei = train_data['Chemical', 'relates_to', 'Disease'].edge_index
    n = ei.size(1)

    model = GraphSAGE(num_c, num_d, HIDDEN, OUT).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    criterion = nn.BCELoss()
    pos_labels = torch.ones(n)
    neg_labels = torch.zeros(n)

    start = time.time()
    for _ in range(EPOCHS):
        model.train()
        opt.zero_grad()
        z = model.encode(ei, num_c)
        pos_pred = model.decode(z, ei, num_c)
        src_neg, dst_neg = make_negative_samples(ei, num_c, num_d, n)
        neg_pred = model.decode(z, torch.stack([src_neg, dst_neg]), num_c)
        loss = criterion(pos_pred, pos_labels) + criterion(neg_pred, neg_labels)
        loss.backward()
        opt.step()
    elapsed = time.time() - start

    test_ei = test_data['Chemical', 'relates_to', 'Disease'].edge_label_index
    test_labels = test_data['Chemical', 'relates_to', 'Disease'].edge_label.numpy()
    model.eval()
    with torch.no_grad():
        z = model.encode(ei, num_c)
        preds = model.decode(z, test_ei, num_c).numpy()

    auc = roc_auc_score(test_labels, preds)
    print(f"  AUC-ROC: {auc:.4f} | Time: {elapsed:.1f}s")
    return auc, elapsed


def train_transe(train_data, test_data):
    print("\nTransE")
    num_c = train_data['Chemical'].num_nodes
    num_d = train_data['Disease'].num_nodes
    ei = train_data['Chemical', 'relates_to', 'Disease'].edge_index
    n = ei.size(1)

    model = TransE(num_c, num_d, 1, embedding_dim=HIDDEN).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    rel = torch.zeros(n, dtype=torch.long)

    start = time.time()
    for _ in range(EPOCHS):
        model.train()
        opt.zero_grad()
        src_neg, dst_neg = make_negative_samples(ei, num_c, num_d, n)
        loss = model(ei[0], rel, ei[1], src_neg, dst_neg)
        loss.backward()
        opt.step()
    elapsed = time.time() - start

    test_ei = test_data['Chemical', 'relates_to', 'Disease'].edge_label_index
    test_labels = test_data['Chemical', 'relates_to', 'Disease'].edge_label.numpy()
    test_rel = torch.zeros(test_ei.size(1), dtype=torch.long)
    model.eval()
    with torch.no_grad():
        preds = model.predict(test_ei[0], test_rel, test_ei[1]).numpy()

    auc = roc_auc_score(test_labels, preds)
    print(f"  AUC-ROC: {auc:.4f} | Time: {elapsed:.1f}s")
    return auc, elapsed


def train_hashgnn(train_data, test_data):
    print("\nHashGNN")
    num_c = train_data['Chemical'].num_nodes
    num_d = train_data['Disease'].num_nodes
    ei = train_data['Chemical', 'relates_to', 'Disease'].edge_index
    n = ei.size(1)

    model = HashGNN(num_c, num_d, HIDDEN, OUT).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    criterion = nn.BCELoss()
    pos_labels = torch.ones(n)
    neg_labels = torch.zeros(n)

    start = time.time()
    for _ in range(EPOCHS):
        model.train()
        opt.zero_grad()
        z_c, z_d = model.encode(ei, num_c)
        pos_pred = model.decode(z_c, z_d, ei)
        src_neg, dst_neg = make_negative_samples(ei, num_c, num_d, n)
        neg_pred = model.decode(z_c, z_d, torch.stack([src_neg, dst_neg]))
        loss = criterion(pos_pred, pos_labels) + criterion(neg_pred, neg_labels)
        loss.backward()
        opt.step()
    elapsed = time.time() - start

    test_ei = test_data['Chemical', 'relates_to', 'Disease'].edge_label_index
    test_labels = test_data['Chemical', 'relates_to', 'Disease'].edge_label.numpy()
    model.eval()
    with torch.no_grad():
        z_c, z_d = model.encode(ei, num_c)
        preds = model.decode(z_c, z_d, test_ei).numpy()

    auc = roc_auc_score(test_labels, preds)
    print(f"  AUC-ROC: {auc:.4f} | Time: {elapsed:.1f}s")
    return auc, elapsed


def save_results(results):
    os.makedirs("results", exist_ok=True)
    path = "results/model_results_final.csv"
    with open(path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=["run", "model", "auc_roc", "train_time_s"])
        writer.writeheader()
        writer.writerows(results)
    print(f"\nRisultati salvati in {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=int, default=1)
    args = parser.parse_args()

    extractor = DBExtractor(NEO4J_URI, "neo4j", NEO4J_PASSWORD)
    try:
        data, _ = extractor.extract_chemical_disease()
    finally:
        extractor.close()

    transform = T.RandomLinkSplit(
        num_val=0.0,
        num_test=0.1,
        is_undirected=False,
        edge_types=[('Chemical', 'relates_to', 'Disease')],
        add_negative_train_samples=False,
    )
    train_data, _, test_data = transform(data)

    results = []
    for i in range(args.runs):
        print(f"\nRun {i + 1}/{args.runs}")
        set_seed(42 + i)

        auc, t = train_graphsage(train_data, test_data)
        results.append({"run": i+1, "model": "GraphSAGE", "auc_roc": round(auc, 4), "train_time_s": round(t, 1)})

        auc, t = train_transe(train_data, test_data)
        results.append({"run": i+1, "model": "TransE", "auc_roc": round(auc, 4), "train_time_s": round(t, 1)})

        auc, t = train_hashgnn(train_data, test_data)
        results.append({"run": i+1, "model": "HashGNN", "auc_roc": round(auc, 4), "train_time_s": round(t, 1)})

    save_results(results)