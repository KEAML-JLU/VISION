import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import MultiheadAttention
import numpy as np

class LabelInjectedTransformer(nn.Module):
    def __init__(self, feature_dim, hidden_dim, n_way, k_shot, m_qry, dropout, nhead, nlayers, num_ensembles=3,
                 **kwargs):
        super().__init__()
        self.n_way = n_way
        self.k_shot = k_shot
        self.hidden_dim = hidden_dim
        self.nhead = nhead
        self.num_ensembles = num_ensembles

        self.feature_encoder = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim)
        )

        self.label_encoder = nn.Embedding(n_way + 1, hidden_dim)
        self.mask_token_idx = n_way
        nn.init.orthogonal_(self.label_encoder.weight)

        self.dropout = nn.Dropout(dropout)
        self.layer_norm_input = nn.LayerNorm(hidden_dim)

        self.layers = nn.ModuleList([
            DecoupledDualViewBlock(hidden_dim, nhead, dropout) for _ in range(nlayers)
        ])

        self.readout_heads = nn.ModuleList([
            nn.Sequential(
                nn.LayerNorm(hidden_dim),
                nn.Linear(hidden_dim, hidden_dim),
                nn.Tanh()
            ) for _ in range(num_ensembles)
        ])

        self.logit_scales = nn.Parameter(torch.ones(num_ensembles) * 4.6052)

    def forward(self, features, padded_adj, support_nodes, query_nodes, drop_label_prob=0.0, input_noise_std=0.0):
        device = features.device
        num_nodes = features.size(0)

        if self.training and input_noise_std > 0:
            noise = torch.randn_like(features) * input_noise_std
            features = features + noise

        h_feat = self.feature_encoder(features)

        label_indices = torch.full((num_nodes,), self.mask_token_idx, dtype=torch.long, device=device)
        support_labels = torch.arange(self.n_way, device=device).repeat_interleave(self.k_shot)

        if self.training and drop_label_prob > 0:
            mask = torch.rand_like(support_labels.float()) > drop_label_prob
            final_support_labels = torch.where(mask, support_labels, torch.tensor(self.mask_token_idx, device=device))
            label_indices[support_nodes] = final_support_labels
        else:
            label_indices[support_nodes] = support_labels

        h_label = self.label_encoder(label_indices)

        h_combined = h_feat + h_label
        h_combined = self.layer_norm_input(h_combined)
        h_combined = self.dropout(h_combined)

        curr_h = h_combined
        for layer in self.layers:
            curr_h = layer(curr_h, padded_adj, support_nodes)

        final_logits_list = []
        contrastive_feats_list = []

        for i in range(self.num_ensembles):
            head_h = self.readout_heads[i](curr_h)

            q_feats = head_h[query_nodes]
            s_feats = head_h[support_nodes]

            q_feats = F.normalize(q_feats, p=2, dim=1)
            s_feats = F.normalize(s_feats, p=2, dim=1)

            contrastive_feats_list.append((q_feats, s_feats))

            scale = self.logit_scales[i].clamp(max=4.6052).exp()
            scores = torch.matmul(q_feats, s_feats.t()) * scale

            head_logits = []
            for c in range(self.n_way):
                start = c * self.k_shot
                end = start + self.k_shot
                class_scores = scores[:, start:end]
                head_logits.append(torch.logsumexp(class_scores, dim=1))

            final_logits_list.append(torch.stack(head_logits, dim=1))

        all_logits = torch.stack(final_logits_list, dim=0)
        avg_logits = torch.mean(all_logits, dim=0)

        return avg_logits, contrastive_feats_list

class DecoupledDualViewBlock(nn.Module):
    def __init__(self, hidden_dim, nhead, dropout):
        super().__init__()
        self.local_attn = MultiheadAttention(hidden_dim, nhead, dropout=dropout, batch_first=True)
        self.global_attn = MultiheadAttention(hidden_dim, nhead, dropout=dropout, batch_first=True)

        self.gate_net = nn.Linear(hidden_dim * 2, 1)
        nn.init.constant_(self.gate_net.bias, -2.0)

        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim)
        )

        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, h, padded_adj, support_indices):
        num_nodes = h.size(0)
        h_expanded = h.unsqueeze(1)

        flat_adj = padded_adj.view(-1)
        valid_mask = flat_adj != -1
        safe_adj = flat_adj.clone()
        safe_adj[~valid_mask] = 0

        neighbor_feats = h[safe_adj].view(num_nodes, -1, h.size(-1))
        local_kv = torch.cat([h_expanded, neighbor_feats], dim=1)

        padding_mask = ~valid_mask.view(num_nodes, -1)
        center_mask = torch.zeros((num_nodes, 1), dtype=torch.bool, device=h.device)
        key_padding_mask = torch.cat([center_mask, padding_mask], dim=1)

        attn_local, _ = self.local_attn(
            query=h_expanded, key=local_kv, value=local_kv, key_padding_mask=key_padding_mask
        )
        attn_local = attn_local.squeeze(1)

        support_feats = h[support_indices].unsqueeze(0).expand(num_nodes, -1, -1)
        attn_global, _ = self.global_attn(
            query=h_expanded, key=support_feats, value=support_feats
        )
        attn_global = attn_global.squeeze(1)

        gate_input = torch.cat([attn_local, attn_global], dim=-1)
        alpha = torch.sigmoid(self.gate_net(gate_input))

        combined = (1 - alpha) * attn_local + alpha * attn_global

        h = self.norm1(h + self.dropout(combined))
        h = self.norm2(h + self.dropout(self.ffn(h)))
        return h