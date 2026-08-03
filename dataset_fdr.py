# dataset_fdr.py - 保留原有全部增强, 新增 FDR 特征 + 可选样本权重(大离焦加权)
import os, json, random
import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image


# ============== FDR 特征 (双图 PSD 比值) ==============
def compute_radial_psd_np(img_gray, n_bins=64):
    img = img_gray.astype(np.float64)
    img = img - img.mean()
    h, w = img.shape
    img = img * np.outer(np.hanning(h), np.hanning(w))
    power = np.abs(np.fft.fftshift(np.fft.fft2(img))) ** 2
    cy, cx = h // 2, w // 2
    y, x = np.indices((h, w))
    r = np.sqrt((x - cx) ** 2 + (y - cy) ** 2) / min(cy, cx)
    psd = np.zeros(n_bins)
    edges = np.linspace(0, 1, n_bins + 1)
    for i in range(n_bins):
        m = (r >= edges[i]) & (r < edges[i + 1])
        if m.sum() > 0:
            psd[i] = power[m].mean()
    freqs = 0.5 * (edges[:-1] + edges[1:])
    return freqs, psd


def compute_fdr_feature(img1_gray, img2_gray, n_bins=64,
                        freq_hi=0.25, fdr_dim=32):
    """双图 PSD 比值(img2/img1) -> 低中频段 -> log1p -> 插值到 fdr_dim 维。"""
    f, psd1 = compute_radial_psd_np(img1_gray, n_bins)
    _, psd2 = compute_radial_psd_np(img2_gray, n_bins)
    ratio = psd2 / (psd1 + 1e-12)
    mask = f <= freq_hi
    feat = np.log1p(ratio[mask]).astype(np.float32)
    if len(feat) != fdr_dim:
        xp = np.linspace(0, 1, len(feat))
        xq = np.linspace(0, 1, fdr_dim)
        feat = np.interp(xq, xp, feat).astype(np.float32)
    return feat


class DualImageAFDataset(Dataset):
    def __init__(self, split_file, img_size=224, augment=False,
                 label_scale=100.0, label_noise=0.0,
                 use_fdr=False, fdr_dim=32, return_meta=False,
                 return_weight=False):
        with open(split_file, 'r', encoding='utf-8') as f:
            self.pairs = json.load(f)
        self.img_size = img_size
        self.augment = augment
        self.label_scale = label_scale
        self.label_noise = label_noise
        self.use_fdr = use_fdr
        self.fdr_dim = fdr_dim
        self.return_meta = return_meta            # 联合训练时返回栈信息
        self.return_weight = return_weight        # 训练时返回离焦量(用于加权)

    def __len__(self):
        return len(self.pairs)

    def _load_raw(self, path):
        return Image.open(path).convert('L')

    def _to_tensor(self, pil_img):
        arr = np.array(pil_img, dtype=np.float32) / 255.0
        return torch.from_numpy(arr).unsqueeze(0)

    def __getitem__(self, idx):
        p = self.pairs[idx]
        img1 = self._load_raw(p['img1'])
        img2 = self._load_raw(p['img2'])

        # ===== FDR: 必须在任何增强之前, 用原始512灰度图计算 =====
        if self.use_fdr:
            g1 = np.array(img1, dtype=np.float32)
            g2 = np.array(img2, dtype=np.float32)
            fdr_feat = torch.from_numpy(
                compute_fdr_feature(g1, g2, fdr_dim=self.fdr_dim))
        else:
            fdr_feat = torch.zeros(self.fdr_dim, dtype=torch.float32)

        # ===== 以下是原有的增强逻辑, 原封不动 =====
        W, H = img1.size
        crop = self.img_size

        if self.augment:
            if W > crop and H > crop:
                x = random.randint(0, W - crop)
                y = random.randint(0, H - crop)
            else:
                x, y = 0, 0
            img1 = img1.crop((x, y, x + crop, y + crop))
            img2 = img2.crop((x, y, x + crop, y + crop))

            if random.random() < 0.5:
                img1 = img1.transpose(Image.FLIP_LEFT_RIGHT)
                img2 = img2.transpose(Image.FLIP_LEFT_RIGHT)
            if random.random() < 0.5:
                img1 = img1.transpose(Image.FLIP_TOP_BOTTOM)
                img2 = img2.transpose(Image.FLIP_TOP_BOTTOM)
            k = random.randint(0, 3)
            if k > 0:
                img1 = img1.rotate(90 * k)
                img2 = img2.rotate(90 * k)
        else:
            if W > crop and H > crop:
                x = (W - crop) // 2
                y = (H - crop) // 2
                img1 = img1.crop((x, y, x + crop, y + crop))
                img2 = img2.crop((x, y, x + crop, y + crop))
            elif img1.size != (crop, crop):
                img1 = img1.resize((crop, crop), Image.BILINEAR)
                img2 = img2.resize((crop, crop), Image.BILINEAR)

        img1 = self._to_tensor(img1)
        img2 = self._to_tensor(img2)

        if self.augment:
            if random.random() < 0.7:
                b = random.uniform(0.7, 1.3)
                img1 = torch.clamp(img1 * b, 0, 1)
                img2 = torch.clamp(img2 * b, 0, 1)
            if random.random() < 0.5:
                gamma = random.uniform(0.7, 1.4)
                img1 = torch.clamp(img1 ** gamma, 0, 1)
                img2 = torch.clamp(img2 ** gamma, 0, 1)
            if random.random() < 0.5:
                std = random.uniform(0.005, 0.02)
                img1 = torch.clamp(img1 + torch.randn_like(img1) * std, 0, 1)
                img2 = torch.clamp(img2 + torch.randn_like(img2) * std, 0, 1)
            if random.random() < 0.3:
                img1 = self._erase(img1)
            if random.random() < 0.3:
                img2 = self._erase(img2)

        delta_s = torch.tensor([p['delta_s'] / 100.0], dtype=torch.float32)

        target = p['target_steps']
        # 原始(未加噪)离焦量, 用于样本加权 —— 必须用干净 target
        abs_defocus = abs(float(p['target_steps']))

        if self.augment and self.label_noise > 0:
            target = target + random.gauss(0, self.label_noise)
        label = torch.tensor(target / self.label_scale, dtype=torch.float32)

        # ===== 联合训练所需的元信息 =====
        if self.return_meta:
            stack_dir = os.path.dirname(p['img1'])
            fv_center = float(p['fv_center'])
            fv1 = float(p['fv1'])
            return (img1, img2, delta_s, fdr_feat, label,
                    stack_dir, fv_center, fv1)

        # ===== 训练加权: 额外返回离焦量(放最后, 不影响前5项顺序) =====
        if self.return_weight:
            weight_info = torch.tensor(abs_defocus, dtype=torch.float32)
            return img1, img2, delta_s, fdr_feat, label, weight_info

        return img1, img2, delta_s, fdr_feat, label

    @staticmethod
    def _erase(img, max_ratio=0.2):
        _, H, W = img.shape
        h = random.randint(int(H * 0.05), int(H * max_ratio))
        w = random.randint(int(W * 0.05), int(W * max_ratio))
        y = random.randint(0, H - h)
        x = random.randint(0, W - w)
        img = img.clone()
        img[:, y:y + h, x:x + w] = random.random()
        return img
