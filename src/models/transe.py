import torch
import torch.nn as nn
import torch.nn.functional as F


class TransE(nn.Module):
    """
    TransE modella le relazioni come traslazioni nello spazio degli embedding:
    dato un link (h, r, t), ottimizza h + r ≈ t.
    """

    def __init__(self, num_chemical, num_disease, num_relations, embedding_dim=64, margin=1.0):
        super().__init__()
        self.margin = margin
        self.chem_emb = nn.Embedding(num_chemical, embedding_dim)
        self.dis_emb = nn.Embedding(num_disease, embedding_dim)
        self.rel_emb = nn.Embedding(num_relations, embedding_dim)

        # inizializzazione uniforme consigliata per TransE
        for emb in [self.chem_emb, self.dis_emb, self.rel_emb]:
            nn.init.uniform_(emb.weight, -1.0, 1.0)

    def _score(self, src, rel, dst):
        h = F.normalize(self.chem_emb(src), dim=-1)
        r = F.normalize(self.rel_emb(rel), dim=-1)
        t = F.normalize(self.dis_emb(dst), dim=-1)
        return torch.norm(h + r - t, p=2, dim=-1)

    def forward(self, src, rel, dst, src_neg, dst_neg):
        pos_score = self._score(src, rel, dst)
        neg_score = self._score(src_neg, rel, dst_neg)
        return F.relu(self.margin + pos_score - neg_score).mean()

    def predict(self, src, rel, dst):
        return torch.sigmoid(-self._score(src, rel, dst))