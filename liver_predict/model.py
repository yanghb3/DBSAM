import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.utils import scatter, to_dense_batch
from torch_geometric.nn import GATConv

GAT_DROPOUT = 0.2
TRANSFORMER_DROPOUT = 0.05
CLASSIFIER_DROPOUT = 0.1
FUSION_DROPOUT = 0.05
CROSS_ATTENTION_DROPOUT = 0.05

# ================== 1. 位置编码 ==================
class PositionalEncoder(nn.Module):
    def __init__(self, coord_dim=2, pe_dim=64):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(coord_dim, pe_dim),
            nn.ReLU(),
            nn.Linear(pe_dim, pe_dim)
        )
    def forward(self, coords):
        return self.mlp(coords)  # [N, pe_dim]


# ================== 2. Transformer分支 ==================
class TransformerBranch(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_heads=8, num_layers=4, dropout=TRANSFORMER_DROPOUT):
        super().__init__()
        # 新增：将高维输入投影到 hidden_dim
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        self.transformer_layers = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=hidden_dim,
                nhead=num_heads,
                dropout=dropout,
                batch_first=True  # [batch, seq, dim]
            )
            for _ in range(num_layers)
        ])
        self.hidden_dim = hidden_dim

    def forward(self, x, batch):
        # x: [N, input_dim], batch: [N]
        x = self.input_proj(x)          # [N, hidden_dim]
        x_dense, mask = to_dense_batch(x, batch)
        key_padding_mask = ~mask        # True entries are ignored by self-attention
        for transformer in self.transformer_layers:
            x_dense = transformer(x_dense, src_key_padding_mask=key_padding_mask)
        return x_dense[mask]            # [N, hidden_dim]


# ================== 3. GAT分支 ==================
class GATBranch(nn.Module):
    def __init__(self, input_dim=2048, hidden_dim=64, num_heads=2):
        super().__init__()
        self.gat1 = GATConv(input_dim, hidden_dim, heads=num_heads, dropout=GAT_DROPOUT)
        self.bn1 = nn.BatchNorm1d(hidden_dim * num_heads)
        self.gat2 = GATConv(hidden_dim * num_heads, hidden_dim, heads=num_heads, dropout=GAT_DROPOUT)
        self.bn2 = nn.BatchNorm1d(hidden_dim * num_heads)
        self.num_heads = num_heads

    def forward(self, x, edge_index):
        x = self.bn1(self.gat1(x, edge_index))
        x = F.elu(x)
        x = F.dropout(x, p=GAT_DROPOUT, training=self.training)
        x = F.elu(self.bn2(self.gat2(x, edge_index)))
        x = F.dropout(x, p=GAT_DROPOUT, training=self.training)
        return x


# ================== 4. 池化层（保留原样）==================
class MultiHeadAttentionPooling(nn.Module):
    def __init__(self, in_channels, num_heads):
        super().__init__()
        self.num_heads = num_heads
        self.attn_proj = nn.ModuleList([
            nn.Linear(in_channels, 1) for _ in range(num_heads)
        ])

    def forward(self, x, batch, return_attention=False):
        pooled = []
        attn_all = []
        for attn_head in self.attn_proj:
            attn_logits = attn_head(x)
            attn_weights = self.scatter_softmax(attn_logits, batch, dim=0)
            graph_rep = scatter(x * attn_weights, batch, dim=0, reduce="sum")
            pooled.append(graph_rep)
            if return_attention:
                attn_all.append(attn_weights)
        pooled_out = torch.cat(pooled, dim=-1)
        if return_attention:
            attn_out = torch.cat(attn_all, dim=1)
            return pooled_out, attn_out
        return pooled_out

    @staticmethod
    def scatter_softmax(src, index, dim=0):
        src_max = scatter(src, index, dim=dim, reduce="max")[index]
        exp = torch.exp(src - src_max)
        exp_sum = scatter(exp, index, dim=dim, reduce="sum")[index]
        return exp / (exp_sum + 1e-8)


# ================== 5. 特征融合与分类头 ==================
class FusionClassifier(nn.Module):
    def __init__(self, gnn_dim, trans_dim, num_classes):
        super().__init__()
        self.classifier = nn.Sequential(
            nn.Linear(gnn_dim + trans_dim, 256),
            nn.ReLU(),
            nn.Dropout(CLASSIFIER_DROPOUT),
            nn.Linear(256, num_classes)
        )

    def forward(self, gnn_feat, trans_feat):
        x = torch.cat([gnn_feat, trans_feat], dim=-1)
        return self.classifier(x)


# ================== 6. 双倍放大图像融合模块 ==================
class GraphCrossAttention(nn.Module):
    def __init__(self, feature_dim, num_tokens=4, num_heads=4, dropout=CROSS_ATTENTION_DROPOUT):
        super().__init__()
        if feature_dim % num_tokens != 0:
            raise ValueError(
                f"feature_dim ({feature_dim}) must be divisible by num_tokens ({num_tokens})."
            )
        token_dim = feature_dim // num_tokens
        if token_dim % num_heads != 0:
            raise ValueError(
                f"Per-token dimension ({token_dim}) must be divisible by num_heads ({num_heads})."
            )

        self.feature_dim = feature_dim
        self.num_tokens = num_tokens
        self.token_dim = token_dim

        self.gnn_query_norm = nn.LayerNorm(token_dim)
        self.trans_query_norm = nn.LayerNorm(token_dim)
        self.gnn_key_value_norm = nn.LayerNorm(token_dim)
        self.trans_key_value_norm = nn.LayerNorm(token_dim)

        self.gnn_from_trans = nn.MultiheadAttention(
            embed_dim=token_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.trans_from_gnn = nn.MultiheadAttention(
            embed_dim=token_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )

        self.gnn_output_norm = nn.LayerNorm(token_dim)
        self.trans_output_norm = nn.LayerNorm(token_dim)
        self.gnn_ffn = nn.Sequential(
            nn.Linear(token_dim, token_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(token_dim * 2, token_dim),
        )
        self.trans_ffn = nn.Sequential(
            nn.Linear(token_dim, token_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(token_dim * 2, token_dim),
        )

    def _reshape_to_tokens(self, features):
        batch_size = features.size(0)
        return features.reshape(batch_size, self.num_tokens, self.token_dim)

    def _reshape_from_tokens(self, tokens):
        batch_size = tokens.size(0)
        return tokens.reshape(batch_size, self.feature_dim)

    def forward(self, gnn_feat, trans_feat, return_attention=False):
        gnn_tokens = self._reshape_to_tokens(gnn_feat)
        trans_tokens = self._reshape_to_tokens(trans_feat)

        gnn_update, _ = self.gnn_from_trans(
            query=self.gnn_query_norm(gnn_tokens),
            key=self.trans_key_value_norm(trans_tokens),
            value=self.trans_key_value_norm(trans_tokens),
        )
        trans_update, _ = self.trans_from_gnn(
            query=self.trans_query_norm(trans_tokens),
            key=self.gnn_key_value_norm(gnn_tokens),
            value=self.gnn_key_value_norm(gnn_tokens),
        )

        gnn_tokens = gnn_tokens + gnn_update
        trans_tokens = trans_tokens + trans_update

        gnn_tokens = gnn_tokens + self.gnn_ffn(self.gnn_output_norm(gnn_tokens))
        trans_tokens = trans_tokens + self.trans_ffn(self.trans_output_norm(trans_tokens))

        fused_gnn = self._reshape_from_tokens(gnn_tokens)
        fused_trans = self._reshape_from_tokens(trans_tokens)
        if return_attention:
            with torch.no_grad():
                gnn_attn_weights = torch.matmul(
                    self.gnn_query_norm(gnn_tokens),
                    self.trans_key_value_norm(trans_tokens).transpose(1, 2),
                )
                trans_attn_weights = torch.matmul(
                    self.trans_query_norm(trans_tokens),
                    self.gnn_key_value_norm(gnn_tokens).transpose(1, 2),
                )
                scale = float(self.token_dim) ** 0.5
                gnn_attn_weights = torch.softmax(gnn_attn_weights / scale, dim=-1)
                trans_attn_weights = torch.softmax(trans_attn_weights / scale, dim=-1)
            return fused_gnn, fused_trans, {
                "gnn_from_trans": gnn_attn_weights,
                "trans_from_gnn": trans_attn_weights,
            }
        return fused_gnn, fused_trans


class DualMagnificationFusion(nn.Module):
    def __init__(self, feature_dim=64, fusion_type='concat'):
        super().__init__()
        self.fusion_type = fusion_type
        self.feature_dim = feature_dim
        if fusion_type == 'attention':
            self.attention = nn.Sequential(
                nn.Linear(feature_dim * 2, feature_dim),
                nn.Tanh(),
                nn.Linear(feature_dim, 2),
                nn.Softmax(dim=-1)
            )
        elif fusion_type == 'gate':
            self.gate = nn.Sequential(
                nn.Linear(feature_dim * 2, feature_dim),
                nn.Sigmoid()
            )
        fusion_output_dim = feature_dim * 2 if fusion_type == 'concat' else feature_dim
        self.projection = nn.Sequential(
            nn.Linear(fusion_output_dim, feature_dim),
            nn.ReLU(),
            nn.Dropout(FUSION_DROPOUT)
        )

    def forward(self, mag1_feat, mag6_feat):
        if self.fusion_type == 'concat':
            fused = torch.cat([mag1_feat, mag6_feat], dim=-1)
        elif self.fusion_type == 'attention':
            concat_feat = torch.cat([mag1_feat, mag6_feat], dim=-1)
            weights = self.attention(concat_feat)
            fused = weights[:, 0:1] * mag1_feat + weights[:, 1:2] * mag6_feat
        elif self.fusion_type == 'gate':
            concat_feat = torch.cat([mag1_feat, mag6_feat], dim=-1)
            gate_weight = self.gate(concat_feat)
            fused = gate_weight * mag1_feat + (1 - gate_weight) * mag6_feat
        else:
            fused = mag1_feat + mag6_feat
        return self.projection(fused)


# ================== 7. 整体模型（双放大倍率）==================
class WSIDualMagnificationModel(nn.Module):
    def __init__(self, input_dim=2048, pe_dim=64, hidden_dim=64,
                 heads=2, num_classes=3, num_heads=2, fusion_type='concat',
                 use_aux_task=True, aux_num_classes=4, use_graph_cross_attention=True,
                 cross_attention_tokens=4, cross_attention_heads=4):
        super().__init__()
        self.total_input_dim = input_dim
        self.pe_dim = pe_dim
        self.hidden_dim = hidden_dim
        self.use_aux_task = use_aux_task
        self.aux_num_classes = aux_num_classes
        self.use_graph_cross_attention = use_graph_cross_attention

        self.pe_encoder = PositionalEncoder(coord_dim=2, pe_dim=pe_dim)

        # GNN 分支
        self.mag1_gnn_branch = GATBranch(
            input_dim=input_dim + pe_dim,
            hidden_dim=hidden_dim,
            num_heads=heads
        )
        self.mag6_gnn_branch = GATBranch(
            input_dim=input_dim + pe_dim,
            hidden_dim=hidden_dim,
            num_heads=heads
        )
        self.gnn_pool = MultiHeadAttentionPooling(hidden_dim * heads, num_heads=1)
        self.gnn_linear = nn.Linear(hidden_dim * heads, hidden_dim)

        # Transformer 分支（使用投影）
        self.mag1_transformer_branch = TransformerBranch(
            input_dim=input_dim + pe_dim,
            hidden_dim=hidden_dim,
            num_heads=num_heads,
            num_layers=2
        )
        self.mag6_transformer_branch = TransformerBranch(
            input_dim=input_dim + pe_dim,
            hidden_dim=hidden_dim,
            num_heads=num_heads,
            num_layers=2
        )
        self.trans_pool = MultiHeadAttentionPooling(hidden_dim, num_heads=1)
        # 注意：不再需要 self.transformer_linear

        self.dual_fusion = DualMagnificationFusion(
            feature_dim=hidden_dim,
            fusion_type=fusion_type
        )
        if self.use_graph_cross_attention:
            self.graph_cross_attention = GraphCrossAttention(
                feature_dim=hidden_dim,
                num_tokens=cross_attention_tokens,
                num_heads=cross_attention_heads,
            )
        else:
            self.graph_cross_attention = None

        self.classifier = FusionClassifier(
            gnn_dim=hidden_dim,
            trans_dim=hidden_dim,
            num_classes=num_classes
        )
        if self.use_aux_task:
            self.aux_task = FusionClassifier(
                gnn_dim=hidden_dim,
                trans_dim=hidden_dim,
                num_classes=aux_num_classes
            )
        else:
            self.aux_task = None

    def forward_single(self, data, branch_prefix, return_attention=False):
        pe = self.pe_encoder(data.pos)
        x = torch.cat([data.x, pe], dim=-1)

        # GNN
        if branch_prefix == 'mag1':
            gnn_feat = self.mag1_gnn_branch(x, data.edge_index)
        else:
            gnn_feat = self.mag6_gnn_branch(x, data.edge_index)
        if return_attention:
            gnn_global, gnn_attn = self.gnn_pool(gnn_feat, data.batch, return_attention=True)
        else:
            gnn_global = self.gnn_pool(gnn_feat, data.batch)
        gnn_global = self.gnn_linear(gnn_global)

        # Transformer（已内部降维）
        if branch_prefix == 'mag1':
            trans_feat = self.mag1_transformer_branch(x, data.batch)
        else:
            trans_feat = self.mag6_transformer_branch(x, data.batch)
        if return_attention:
            trans_global, trans_attn = self.trans_pool(trans_feat, data.batch, return_attention=True)
        else:
            trans_global = self.trans_pool(trans_feat, data.batch)
        # 不再需要额外 linear 投影

        if return_attention:
            return gnn_global, trans_global, gnn_attn, trans_attn
        return gnn_global, trans_global

    def forward(self, data_mag1, data_mag6=None, return_attention=False):
        try:
            if return_attention:
                mag1_gnn, mag1_trans, mag1_gnn_attn, mag1_trans_attn = self.forward_single(
                    data_mag1, 'mag1', return_attention=True
                )
            else:
                mag1_gnn, mag1_trans = self.forward_single(data_mag1, 'mag1')

            valid_mag6 = data_mag6 is not None and not torch.all(data_mag6.x == 0)
            if valid_mag6:
                if return_attention:
                    mag6_gnn, mag6_trans, mag6_gnn_attn, mag6_trans_attn = self.forward_single(
                        data_mag6, 'mag6', return_attention=True
                    )
                else:
                    mag6_gnn, mag6_trans = self.forward_single(data_mag6, 'mag6')
            else:
                mag6_gnn, mag6_trans = mag1_gnn, mag1_trans

            fused_gnn = self.dual_fusion(mag1_gnn, mag6_gnn)
            fused_trans = self.dual_fusion(mag1_trans, mag6_trans)
            if self.graph_cross_attention is not None:
                if return_attention:
                    fused_gnn, fused_trans, cross_attn_info = self.graph_cross_attention(
                        fused_gnn,
                        fused_trans,
                        return_attention=True,
                    )
                else:
                    fused_gnn, fused_trans = self.graph_cross_attention(fused_gnn, fused_trans)
                    cross_attn_info = None
            else:
                cross_attn_info = None

            logits = self.classifier(fused_gnn, fused_trans)
            if self.aux_task is not None:
                aux_logits = self.aux_task(fused_gnn, fused_trans)
            else:
                aux_logits = None

            if torch.isnan(logits).any() or torch.isinf(logits).any():
                logits = torch.nan_to_num(logits, nan=0.0, posinf=1e6, neginf=-1e6)
                if aux_logits is not None:
                    aux_logits = torch.nan_to_num(aux_logits, nan=0.0, posinf=1e6, neginf=-1e6)

            if return_attention:
                attn_info = {
                    "mag1": {
                        "gnn": mag1_gnn_attn,
                        "trans": mag1_trans_attn,
                    }
                }
                if valid_mag6:
                    attn_info["mag6"] = {
                        "gnn": mag6_gnn_attn,
                        "trans": mag6_trans_attn,
                    }
                if cross_attn_info is not None:
                    attn_info["cross"] = cross_attn_info
                return logits, aux_logits, fused_gnn, fused_trans, attn_info
            return logits, aux_logits, fused_gnn, fused_trans

        except Exception as e:
            print(f"Error in model forward pass: {str(e)}")
            batch_size = data_mag1.x.size(0) if hasattr(data_mag1, 'x') else 1
            device = data_mag1.x.device
            dummy_logits = torch.zeros(batch_size, self.classifier.classifier[-1].out_features, device=device)
            if self.aux_task is not None:
                dummy_aux = torch.zeros(batch_size, self.aux_task.classifier[-1].out_features, device=device)
            else:
                dummy_aux = None
            dummy_feat = torch.zeros(batch_size, self.hidden_dim, device=device)
            if return_attention:
                return dummy_logits, dummy_aux, dummy_feat, dummy_feat, None
            return dummy_logits, dummy_aux, dummy_feat, dummy_feat


# ================== 8. 单放大倍率模型 ==================
class WSIModel(nn.Module):
    def __init__(self, input_dim=2048, pe_dim=64, hidden_dim=64,
                 heads=2, num_classes=3, num_heads=2,
                 use_aux_task=True, aux_num_classes=4, use_graph_cross_attention=True,
                 cross_attention_tokens=4, cross_attention_heads=4):
        super().__init__()
        self.use_aux_task = use_aux_task
        self.aux_num_classes = aux_num_classes
        self.use_graph_cross_attention = use_graph_cross_attention
        self.pe_encoder = PositionalEncoder(coord_dim=2, pe_dim=pe_dim)

        self.gnn_branch = GATBranch(
            input_dim=input_dim + pe_dim,
            hidden_dim=hidden_dim,
            num_heads=heads
        )
        self.gnn_pool = MultiHeadAttentionPooling(hidden_dim * heads, num_heads=1)
        self.gnn_linear = nn.Linear(hidden_dim * heads, hidden_dim)

        self.transformer_branch = TransformerBranch(
            input_dim=input_dim + pe_dim,
            hidden_dim=hidden_dim,
            num_heads=num_heads,
            num_layers=2
        )
        self.trans_pool = MultiHeadAttentionPooling(hidden_dim, num_heads=1)
        if self.use_graph_cross_attention:
            self.graph_cross_attention = GraphCrossAttention(
                feature_dim=hidden_dim,
                num_tokens=cross_attention_tokens,
                num_heads=cross_attention_heads,
            )
        else:
            self.graph_cross_attention = None

        self.classifier = FusionClassifier(
            gnn_dim=hidden_dim,
            trans_dim=hidden_dim,
            num_classes=num_classes
        )
        if self.use_aux_task:
            self.aux_task = FusionClassifier(
                gnn_dim=hidden_dim,
                trans_dim=hidden_dim,
                num_classes=aux_num_classes
            )
        else:
            self.aux_task = None

    def forward(self, data, return_attention=False):
        pe = self.pe_encoder(data.pos)
        x = torch.cat([data.x, pe], dim=-1)

        gnn_feat = self.gnn_branch(x, data.edge_index)
        if return_attention:
            gnn_global, gnn_attn = self.gnn_pool(gnn_feat, data.batch, return_attention=True)
        else:
            gnn_global = self.gnn_pool(gnn_feat, data.batch)
        gnn_global = self.gnn_linear(gnn_global)

        trans_feat = self.transformer_branch(x, data.batch)
        if return_attention:
            trans_global, trans_attn = self.trans_pool(trans_feat, data.batch, return_attention=True)
        else:
            trans_global = self.trans_pool(trans_feat, data.batch)
        if self.graph_cross_attention is not None:
            if return_attention:
                gnn_global, trans_global, cross_attn_info = self.graph_cross_attention(
                    gnn_global,
                    trans_global,
                    return_attention=True,
                )
            else:
                gnn_global, trans_global = self.graph_cross_attention(gnn_global, trans_global)
                cross_attn_info = None
        else:
            cross_attn_info = None

        logits = self.classifier(gnn_global, trans_global)
        if self.aux_task is not None:
            aux_logits = self.aux_task(gnn_global, trans_global)
        else:
            aux_logits = None

        if return_attention:
            attn_info = {
                "gnn": gnn_attn,
                "trans": trans_attn,
            }
            if cross_attn_info is not None:
                attn_info["cross"] = cross_attn_info
            return logits, aux_logits, gnn_global, trans_global, attn_info

        return logits, aux_logits, gnn_global, trans_global
