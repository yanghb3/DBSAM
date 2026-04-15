import math

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from nystrom_attention import NystromAttention
except ImportError as exc:
    raise ImportError(
        "TransMIL requires the third-party package 'nystrom-attention'. "
        "Install it with: pip install nystrom-attention"
    ) from exc


class PPEG(nn.Module):
    """Conditional positional encoding used in the official TransMIL implementation."""

    def __init__(self, dim=512):
        super().__init__()
        self.proj_7 = nn.Conv2d(dim, dim, kernel_size=7, stride=1, padding=3, groups=dim)
        self.proj_5 = nn.Conv2d(dim, dim, kernel_size=5, stride=1, padding=2, groups=dim)
        self.proj_3 = nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1, groups=dim)

    def forward(self, x, h, w):
        cls_token = x[:, :1]
        feat_token = x[:, 1:]
        bsz, _, dim = feat_token.shape
        feat_token = feat_token.transpose(1, 2).reshape(bsz, dim, h, w)
        feat_token = feat_token + self.proj_7(feat_token) + self.proj_5(feat_token) + self.proj_3(feat_token)
        feat_token = feat_token.flatten(2).transpose(1, 2)
        return torch.cat((cls_token, feat_token), dim=1)


class TransLayer(nn.Module):
    """Official-style TransMIL layer using Nystrom attention."""

    def __init__(self, dim=512, num_heads=8, dropout=0.1, num_landmarks=256, pinv_iterations=6):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.attn = NystromAttention(
            dim=dim,
            dim_head=max(dim // num_heads, 1),
            heads=num_heads,
            num_landmarks=num_landmarks,
            pinv_iterations=pinv_iterations,
            residual=True,
            dropout=dropout,
        )

    def forward(self, x):
        return x + self.attn(self.norm(x))


class TransMIL(nn.Module):
    def __init__(
        self,
        input_dim=2048,
        hidden_dim=512,
        n_classes=2,
        num_heads=8,
        dropout=0.1,
        num_landmarks=256,
        pinv_iterations=6,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.n_classes = n_classes

        self._fc1 = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.cls_token = nn.Parameter(torch.randn(1, 1, hidden_dim))
        self.layer1 = TransLayer(
            dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout,
            num_landmarks=num_landmarks,
            pinv_iterations=pinv_iterations,
        )
        self.pos_layer = PPEG(dim=hidden_dim)
        self.layer2 = TransLayer(
            dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout,
            num_landmarks=num_landmarks,
            pinv_iterations=pinv_iterations,
        )
        self.norm = nn.LayerNorm(hidden_dim)
        self._fc2 = nn.Linear(hidden_dim, n_classes)

    def forward(self, h, return_features=False):
        if h.dim() == 2:
            h = h.unsqueeze(0)
        if h.dim() != 3:
            raise ValueError(f"Expected input shape [N, D] or [B, N, D], got {tuple(h.shape)}")

        h = h.float()
        h = self._fc1(h)
        bsz, num_tokens, _ = h.shape

        side = int(math.ceil(math.sqrt(num_tokens)))
        total_tokens = side * side
        if total_tokens > num_tokens:
            pad_tokens = total_tokens - num_tokens
            h = torch.cat([h, h[:, :pad_tokens]], dim=1)

        cls_tokens = self.cls_token.expand(bsz, -1, -1).to(h.device)
        h = torch.cat((cls_tokens, h), dim=1)

        h = self.layer1(h)
        h = self.pos_layer(h, side, side)
        h = self.layer2(h)
        h = self.norm(h)

        cls_feat = h[:, 0]
        logits = self._fc2(cls_feat)
        y_prob = F.softmax(logits, dim=1)
        y_hat = torch.topk(logits, 1, dim=1)[1]

        results_dict = {}
        if return_features:
            results_dict["features"] = cls_feat

        return logits, y_prob, y_hat, results_dict
