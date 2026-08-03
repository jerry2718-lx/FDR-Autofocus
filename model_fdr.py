# model.py - DualImageAF + 可选 FDR 支路 (双图频谱比值辅助特征)
# forward(img1, img2, rel, fdr_feat=None) -> [B] 标量
# use_fdr=False 且不传 fdr_feat 时, 完全等价于你原来的 baseline。

import torch
import torch.nn as nn
import timm


class DualImageAF(nn.Module):
    def __init__(self, backbone='resnet18', pretrained=True, use_rel=True,
                 use_diff=True, use_fdr=False, fdr_dim=32, img_size=224,
                 head_hidden=(512, 128), head_dropout=(0.3, 0.2)):
        super().__init__()
        self.backbone = timm.create_model(
            backbone, pretrained=pretrained, in_chans=1,
            num_classes=0, global_pool='avg'
        )
        with torch.no_grad():
            dummy = torch.zeros(1, 1, img_size, img_size)
            feat_dim = self.backbone(dummy).shape[1]
        print(f"[Model] backbone={backbone}, detected feat_dim={feat_dim}")

        self.use_rel = use_rel
        self.use_diff = use_diff
        self.use_fdr = use_fdr
        self.fdr_dim = fdr_dim

        in_dim = feat_dim * 2                          # [g1, g2]
        if use_diff:
            in_dim += feat_dim * 2                     # [|g1-g2|, g1*g2]
        if use_rel:
            in_dim += 1                                # [rel]
        if use_fdr:
            self.fdr_encoder = nn.Sequential(
                nn.Linear(fdr_dim, 64), nn.ReLU(inplace=True), nn.Dropout(0.2),
                nn.Linear(64, 32),      nn.ReLU(inplace=True),
            )
            in_dim += 32                               # FDR 编码后
        print(f"[Model] head_in={in_dim}, use_diff={use_diff}, "
              f"use_rel={use_rel}, use_fdr={use_fdr}")

        h1, h2 = head_hidden
        d1, d2 = head_dropout
        self.head = nn.Sequential(
            nn.Linear(in_dim, h1), nn.ReLU(inplace=True), nn.Dropout(d1),
            nn.Linear(h1, h2),     nn.ReLU(inplace=True), nn.Dropout(d2),
            nn.Linear(h2, 1),
        )

    def forward(self, img1, img2, rel=None, fdr_feat=None):
        g1 = self.backbone(img1)
        g2 = self.backbone(img2)
        parts = [g1, g2]
        if self.use_diff:
            parts.append(torch.abs(g1 - g2))
            parts.append(g1 * g2)
        if self.use_rel and rel is not None:
            parts.append(rel)
        if self.use_fdr and fdr_feat is not None:
            parts.append(self.fdr_encoder(fdr_feat))
        x = torch.cat(parts, dim=1)
        return self.head(x).squeeze(-1)
