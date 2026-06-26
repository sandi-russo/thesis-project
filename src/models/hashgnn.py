import torch
import torch.nn as nn
import torch.nn.functional as F


class HashGNN(nn.Module):
    """
    Versione semplificata di HashGNN per grafi eterogenei.
    Mantiene spazi di embedding separati per Chemical e Disease,
    usando proiezioni casuali fisse (LSH) per arricchire le rappresentazioni.
    """

    def __init__(self, num_chemical, num_disease, hidden_channels=64, out_channels=32, num_hashes=4):
        super().__init__()
        self.num_hashes = num_hashes

        self.chem_emb = nn.Embedding(num_chemical, hidden_channels)
        self.dis_emb = nn.Embedding(num_disease, hidden_channels)

        self.chem_proj = nn.Linear(hidden_channels * num_hashes, hidden_channels)
        self.dis_proj = nn.Linear(hidden_channels * num_hashes, hidden_channels)
        self.chem_out = nn.Linear(hidden_channels, out_channels)
        self.dis_out = nn.Linear(hidden_channels, out_channels)

        self.decoder = nn.Sequential(
            nn.Linear(out_channels * 2, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Sigmoid(),
        )

        # matrici di hashing fisse: non vengono aggiornate durante il training
        self.register_buffer('hash_weights',
                             torch.randn(num_hashes, hidden_channels, hidden_channels))

    def hash_features(self, x):
        # applica num_hashes proiezioni casuali e le concatena
        # torch.sign binarizza simulando locality-sensitive hashing
        return torch.cat([torch.sign(x @ self.hash_weights[i].T)
                          for i in range(self.num_hashes)], dim=-1)

    def encode(self, edge_index, num_chemical):
        x_c = self.hash_features(self.chem_emb.weight)
        x_d = self.hash_features(self.dis_emb.weight)
        z_c = self.chem_out(F.relu(self.chem_proj(x_c)))
        z_d = self.dis_out(F.relu(self.dis_proj(x_d)))
        return z_c, z_d

    def decode(self, z_c, z_d, edge_index):
        src = z_c[edge_index[0]]
        dst = z_d[edge_index[1]]
        return self.decoder(torch.cat([src, dst], dim=-1)).squeeze()