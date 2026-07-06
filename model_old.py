import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from torch.nn import TransformerEncoder, TransformerEncoderLayer
from torch.nn.utils.rnn import pad_sequence

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe)

    def forward(self, x):
        return x + self.pe[:x.size(1)]

class EdgeAttributeEncoder(nn.Module):
    """
    Encodes SF (static features) and TF_flow (packet-level sequence) into edge embedding.
    TF_w is treated as per-edge static vector (simplified from paper's window-level sequence).
    """
    def __init__(self, sf_dim=32, tf_flow_dim=4, tf_w_dim=3,
                 hidden_dim=64, output_dim=64, nhead=4, num_layers=2):
        super().__init__()
        self.sf_mlp = nn.Sequential(
            nn.Linear(sf_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        self.tf_flow_proj = nn.Linear(tf_flow_dim, hidden_dim)
        self.tf_w_mlp = nn.Sequential(
            nn.Linear(tf_w_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        self.pos_encoder = PositionalEncoding(hidden_dim)
        encoder_layer = TransformerEncoderLayer(d_model=hidden_dim, nhead=nhead, batch_first=True)
        self.transformer = TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.fusion = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim)
        )

    def forward(self, sf, tf_flow, tf_w, pad_mask=None):
        """
        sf: (E, sf_dim)
        tf_flow: (E, T, tf_flow_dim) padded packet sequences
        tf_w: (E, tf_w_dim) per-edge static features
        pad_mask: (E, T) boolean mask (True for padded positions)
        """
        if sf.size(0) == 0:
            return sf.new_zeros((0, self.fusion[-1].out_features))
        sf_enc = self.sf_mlp(sf)                           # (E, hidden_dim)
        tf_flow_emb = self.tf_flow_proj(tf_flow)           # (E, T, hidden_dim)
        tf_flow_emb = self.pos_encoder(tf_flow_emb)
        if pad_mask is not None:
            # Transformer requires src_key_padding_mask where True = ignore
            tf_flow_enc = self.transformer(tf_flow_emb, src_key_padding_mask=pad_mask).mean(dim=1)
        else:
            tf_flow_enc = self.transformer(tf_flow_emb).mean(dim=1)  # (E, hidden_dim)
        tf_w_enc = self.tf_w_mlp(tf_w)                     # (E, hidden_dim)
        combined = torch.cat([sf_enc, tf_flow_enc, tf_w_enc], dim=1)
        return self.fusion(combined)                       # (E, output_dim)

class RelationalAttentionConv(nn.Module):
    """
    Implements Eq.1 and Eq.2 from paper.
    """
    def __init__(self, in_channels, out_channels, num_relations, edge_feat_dim, dropout=0.2):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.num_relations = num_relations
        self.edge_feat_dim = edge_feat_dim

        # Relation-specific weight matrices W_r^{(l)}
        self.W_r = nn.Parameter(torch.Tensor(num_relations, in_channels, out_channels))
        # Self-loop transformation
        self.W_self = nn.Linear(in_channels, out_channels, bias=False)
        # Attention: for each relation, a linear layer mapping concat[W_r h_u, e_uv] to scalar
        self.attn_linear = nn.ModuleList([
            nn.Linear(out_channels + edge_feat_dim, 1) for _ in range(num_relations)
        ])
        self.dropout = dropout
        self.last_attention = None
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.W_r)
        for lin in self.attn_linear:
            nn.init.xavier_uniform_(lin.weight)
            nn.init.zeros_(lin.bias)

    def forward(self, x, edge_index, edge_type, edge_emb):
        """
        x: (N, in_channels)
        edge_index: (2, E)
        edge_type: (E,) relation ids
        edge_emb: (E, edge_feat_dim)
        """
        N, _ = x.size()
        out = self.W_self(x)   # (N, out_channels)
        attention = edge_emb.new_zeros(edge_index.size(1))

        for r in range(self.num_relations):
            mask = (edge_type == r)
            if not mask.any():
                continue
            edge_pos = mask.nonzero(as_tuple=True)[0]
            src, dst = edge_index[:, mask]          # (2, E_r)
            h_src = x[src]                          # (E_r, in_channels)
            Wh = torch.einsum('io,ei->eo', self.W_r[r], h_src)   # (E_r, out_channels)
            edge_emb_r = edge_emb[mask]             # (E_r, edge_feat_dim)
            concat = torch.cat([Wh, edge_emb_r], dim=1)          # (E_r, out+edge_feat)
            att = F.leaky_relu(self.attn_linear[r](concat).squeeze(-1))  # (E_r,)
            att = self._softmax_per_target(att, dst)
            attention[edge_pos] = att
            msg = att.unsqueeze(1) * Wh             # (E_r, out_channels)
            out.index_add_(0, dst, msg)

        self.last_attention = attention.detach()
        if self.training and self.dropout > 0:
            out = F.dropout(out, p=self.dropout, training=True)
        return out

    @staticmethod
    def _softmax_per_target(att, dst):
        """Softmax over incoming edges for each target node."""
        max_vals = torch.zeros(dst.max().item()+1, device=att.device)
        max_vals.scatter_reduce_(0, dst, att, reduce='amax', include_self=False)
        exp_att = torch.exp(att - max_vals[dst])
        sum_exp = torch.zeros(dst.max().item()+1, device=att.device)
        sum_exp.scatter_add_(0, dst, exp_att)
        norm = exp_att / (sum_exp[dst] + 1e-8)
        return norm

class MemoryNetwork(nn.Module):
    def __init__(self, embed_dim, num_prototypes=32, temperature=0.1):
        super().__init__()
        self.prototypes = nn.Parameter(torch.randn(num_prototypes, embed_dim))
        self.temperature = temperature

    def forward(self, z):
        if z.numel() == 0:
            return z, torch.zeros(0, self.prototypes.size(0), device=z.device)
        # Cosine similarity (paper uses cosine similarity)
        sim = F.cosine_similarity(z.unsqueeze(1), self.prototypes.unsqueeze(0), dim=2) / self.temperature
        w = F.softmax(sim, dim=1)
        z_hat = w @ self.prototypes
        return z_hat, w

class DHGMN(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        hidden_dim = config['hidden_dim']
        node_input_dim = config.get('node_input_dim', 96)   # aggregated per-IP flow statistics
        num_relations = config['num_relations']             # should be 5
        edge_feat_dim = config.get('edge_feat_dim', hidden_dim)

        # Node feature projection (if node_input_dim > 0)
        self.node_proj = nn.Linear(node_input_dim, hidden_dim) if node_input_dim > 0 else nn.Identity()

        # Edge attribute encoder
        self.edge_encoder = EdgeAttributeEncoder(
            sf_dim=config.get('sf_dim', 32),
            tf_flow_dim=config.get('tf_flow_dim', 4),
            tf_w_dim=config.get('tf_w_dim', 3),
            hidden_dim=hidden_dim,
            output_dim=edge_feat_dim,
            nhead=config.get('transformer_nhead', 4),
            num_layers=config.get('num_transformer_layers', 2)
        )

        # Two RGCN attention layers
        self.rgcn1 = RelationalAttentionConv(hidden_dim, hidden_dim, num_relations, edge_feat_dim, dropout=0.2)
        self.rgcn2 = RelationalAttentionConv(hidden_dim, hidden_dim, num_relations, edge_feat_dim, dropout=0.2)

        # Memory network
        self.memory = MemoryNetwork(
            embed_dim=hidden_dim,
            num_prototypes=config.get('num_prototypes', 32),
            temperature=config.get('temperature', 0.1)
        )
        self.lambda_sep = config.get('lambda_sep', 0.1)

    def _encode_edges(self, x, edge_index, seq_data):
        edge_count = edge_index.size(1)
        edge_feat_dim = self.rgcn1.edge_feat_dim
        if edge_count == 0:
            return x.new_zeros((0, edge_feat_dim))
        if seq_data is None or len(seq_data) != edge_count:
            raise ValueError(f"seq_data length mismatch: expected {edge_count}, got {0 if seq_data is None else len(seq_data)}")

        sf_list, tf_flow_list, tf_w_list = zip(*seq_data)
        sf = torch.stack([t.to(x.device, dtype=torch.float32) for t in sf_list], dim=0)
        tf_w = torch.stack([t.to(x.device, dtype=torch.float32) for t in tf_w_list], dim=0)

        flow_dim = self.edge_encoder.tf_flow_proj.in_features
        normalized_flows = []
        lengths = []
        for seq in tf_flow_list:
            seq = seq.to(x.device, dtype=torch.float32)
            if seq.numel() == 0:
                seq = x.new_zeros((1, flow_dim))
                lengths.append(0)
            else:
                lengths.append(seq.size(0))
            normalized_flows.append(seq)

        tf_flow_padded = pad_sequence(normalized_flows, batch_first=True)
        lengths_t = torch.tensor(lengths, device=x.device)
        mask = torch.arange(tf_flow_padded.size(1), device=x.device).unsqueeze(0) >= lengths_t.clamp_min(1).unsqueeze(1)
        return self.edge_encoder(sf, tf_flow_padded, tf_w, pad_mask=mask)

    def forward(self, x, edge_index, edge_type, seq_data):
        """
        x: (N, node_input_dim) node features
        edge_index: (2, E)
        edge_type: (E,) relation ids (0..num_relations-1)
        seq_data: list of (sf, tf_flow, tf_w) for each edge, where
            sf: (sf_dim,) tensor
            tf_flow: (T, tf_flow_dim) tensor (raw sequence)
            tf_w: (tf_w_dim,) tensor
        """
        # Project initial node features
        h = self.node_proj(x)

        edge_emb = self._encode_edges(x, edge_index, seq_data)

        # RGCN layers with edge attention
        h = self.rgcn1(h, edge_index, edge_type, edge_emb)
        h = F.relu(h)
        z_v = self.rgcn2(h, edge_index, edge_type, edge_emb)

        z_hat, w = self.memory(z_v)
        return z_v, z_hat, w

    def compute_loss(self, z_v, z_hat, w):
        """Reconstruction loss (squared L2) + separation loss."""
        recon_loss = ((z_v - z_hat) ** 2).sum(dim=1).mean()
        # Separation loss: encourage prototypes to be orthogonal
        proto_norm = F.normalize(self.memory.prototypes, dim=1)
        sim = proto_norm @ proto_norm.t()
        eye = torch.eye(sim.size(0), device=sim.device)
        sep_loss = ((sim - eye) ** 2).mean()
        loss = recon_loss + self.lambda_sep * sep_loss
        return loss, recon_loss, sep_loss

    def forward_with_edge_embeddings(self, x, edge_index, edge_type, seq_data):
        h = self.node_proj(x)
        edge_emb = self._encode_edges(x, edge_index, seq_data)
        edge_emb.retain_grad()
        h = self.rgcn1(h, edge_index, edge_type, edge_emb)
        h = F.relu(h)
        z_v = self.rgcn2(h, edge_index, edge_type, edge_emb)
        z_hat, w = self.memory(z_v)
        return z_v, z_hat, w, edge_emb
