import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv


class GraphSAGE(nn.Module):
    def __init__(self, num_chemical, num_disease, hidden_channels=64, out_channels=32):
        super().__init__()
        self.chem_emb = nn.Embedding(num_chemical, hidden_channels)
        self.dis_emb = nn.Embedding(num_disease, hidden_channels)
        self.conv1 = SAGEConv(hidden_channels, hidden_channels)
        self.conv2 = SAGEConv(hidden_channels, out_channels)
        self.decoder = nn.Sequential(
            nn.Linear(out_channels * 2, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Sigmoid(),
        )

    def encode(self, edge_index, num_chemical):
        # fonde i due spazi di embedding in un unico grafo omogeneo
        x = torch.cat([self.chem_emb.weight, self.dis_emb.weight], dim=0)

        # gli indici Disease vengono shiftati per non collidere con quelli Chemical
        offset = torch.zeros_like(edge_index)
        offset[1] = num_chemical
        edge_index_global = edge_index + offset

        x = F.relu(self.conv1(x, edge_index_global))
        x = self.conv2(x, edge_index_global)
        return x

    def decode(self, z, edge_index, num_chemical):
        src = z[edge_index[0]]
        dst = z[edge_index[1] + num_chemical]
        return self.decoder(torch.cat([src, dst], dim=-1)).squeeze()