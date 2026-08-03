# eval_from_defocus.py
import os, json, glob
import numpy as np
import cv2
import torch
from PIL import Image

# ============ 配置 ============
VAL_JSON   = r''
CKPT       = r''
BACKBONE   = 'resnet18'
USE_FDR    = True
LABEL_SCALE = 100.0
FDR_DIM    = 32
DELTA_S    = 5
INIT_DEFOCUS = [5, 10, 20,30]       # 有效范围 0-30 fv
HILL_STEP  = 1
TENENGRAD_SIZE = 512
SUCCESS_THR = 3                      # 对焦成功阈值(fv)，|误差|<=2 视为成功
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

# ============ FDR 特征（复现 dataset_fdr.py） ============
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

def compute_fdr_feature(img1_gray, img2_gray, n_bins=64, freq_hi=0.25, fdr_dim=32):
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

# ============ 三种清晰度算子 ============
def tenengrad(img):
    gx = cv2.Sobel(img, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(img, cv2.CV_64F, 0, 1, ksize=3)
    return float(np.mean(gx*gx + gy*gy))

def brenner(img):
    img = img.astype(np.float64)
    d = img[:, 2:] - img[:, :-2]      # 水平方向间隔2的差分
    return float(np.mean(d*d))

def laplacian(img):
    lap = cv2.Laplacian(img.astype(np.float64), cv2.CV_64F, ksize=3)
    return float(np.var(lap))         # Laplacian 方差

OPERATORS = {'Tenengrad': tenengrad, 'Brenner': brenner, 'Laplacian': laplacian}

# ============ 工具 ============
def fv_path(run_dir, fv):
    return os.path.join(run_dir, f'step_{fv:04d}.jpg')

def load_gray_cv(path, size=None):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(path)
    if size:
        img = cv2.resize(img, (size, size))
    return img

def stack_range(run_dir):
    fvs = [int(os.path.basename(p)[5:9])
           for p in glob.glob(os.path.join(run_dir, 'step_*.jpg'))]
    return min(fvs), max(fvs)

# ============ 传统爬山法（可指定算子） ============
def hill_climb(run_dir, start_fv, fv_min, fv_max, sharp_fn, step=HILL_STEP):
    captured = {}
    def sharp(fv):
        fv = int(round(max(fv_min, min(fv_max, fv))))
        if fv not in captured:
            captured[fv] = sharp_fn(load_gray_cv(fv_path(run_dir, fv), TENENGRAD_SIZE))
        return fv, captured[fv]

    cur, s_cur = sharp(start_fv)
    lf, s_l = sharp(cur - step)
    rf, s_r = sharp(cur + step)
    if s_l <= s_cur and s_r <= s_cur:
        return cur, len(captured)
    direction = 1 if s_r >= s_l else -1
    cur, s_cur = (rf, s_r) if direction == 1 else (lf, s_l)
    while True:
        nf, s_n = sharp(cur + direction*step)
        if nf == cur:
            break
        if s_n > s_cur:
            cur, s_cur = nf, s_n
        else:
            break
    return cur, len(captured)

# ============ 双图FDR模型 ============
def load_model():
    from model_fdr import DualImageAF
    model = DualImageAF(backbone=BACKBONE, pretrained=False,
                        use_fdr=USE_FDR, fdr_dim=FDR_DIM)
    ckpt = torch.load(CKPT, map_location=DEVICE)
    state = ckpt.get('model', ckpt.get('state_dict', ckpt))
    model.load_state_dict(state)
    model.to(DEVICE).eval()
    return model

def prep_spatial(path):
    pil = Image.open(path).convert('L')
    W, H = pil.size
    crop = 224
    if W > crop and H > crop:
        x, y = (W-crop)//2, (H-crop)//2
        pil = pil.crop((x, y, x+crop, y+crop))
    elif pil.size != (crop, crop):
        pil = pil.resize((crop, crop), Image.BILINEAR)
    arr = np.array(pil, dtype=np.float32)/255.0
    return torch.from_numpy(arr)[None, None].to(DEVICE)

def load_gray_orig(path):
    return np.array(Image.open(path).convert('L'), dtype=np.float32)

@torch.no_grad()
def predict_focus_fv(model, run_dir, fv1, fv2):
    s1, s2 = prep_spatial(fv_path(run_dir, fv1)), prep_spatial(fv_path(run_dir, fv2))
    g1, g2 = load_gray_orig(fv_path(run_dir, fv1)), load_gray_orig(fv_path(run_dir, fv2))
    fdr = torch.from_numpy(compute_fdr_feature(g1, g2, fdr_dim=FDR_DIM))[None].to(DEVICE)
    rel = torch.tensor([[(fv2 - fv1)/100.0]], dtype=torch.float32).to(DEVICE)
    out = model(s1, s2, rel, fdr)
    return fv1 + float(out.squeeze().cpu()) * LABEL_SCALE

# ============ 主流程 ============
def main():
    val = json.load(open(VAL_JSON, encoding='utf-8'))
    runs = {}
    for x in val:
        rid = x['run_id']
        runs.setdefault(rid, {'dir': os.path.dirname(x['img1']),
                              'center': x['fv_center']})
    print(f'验证集 run 数: {len(runs)}')
    model = load_model()

    hc = {op: {d: {'shots':[], 'err':[]} for d in INIT_DEFOCUS} for op in OPERATORS}
    my = {d: {'err':[]} for d in INIT_DEFOCUS}

    for rid, info in sorted(runs.items()):
        run_dir, center = info['dir'], int(round(info['center']))
        fmin, fmax = stack_range(run_dir)
        for d in INIT_DEFOCUS:
            for sign in (+1, -1):
                start = center + sign*d
                if start < fmin or start > fmax:
                    continue
                # 三个算子各跑一次爬山
                for op, fn in OPERATORS.items():
                    loc, shots = hill_climb(run_dir, start, fmin, fmax, fn)
                    hc[op][d]['shots'].append(shots)
                    hc[op][d]['err'].append(abs(loc - center))
                # 本文方法
                fv1 = start
                fv2 = start - sign*DELTA_S
                if fv2 < fmin or fv2 > fmax:
                    fv2 = start + sign*DELTA_S
                fv2 = int(max(fmin, min(fmax, fv2)))
                pred_fv = predict_focus_fv(model, run_dir, fv1, fv2)
                my[d]['err'].append(abs(pred_fv - center))   # 修正：减去真实中心

    def succ(errs):
        return 100.0*np.mean([e <= SUCCESS_THR for e in errs]) if errs else 0.0

    # ===== 传统算子表 =====
    print('\n===== 传统爬山法（按算子/初始离焦）=====')
    print(f'{"算子":>10} {"初始离焦":>8} {"采图数":>8} {"MAE":>8} {"成功率%":>8}')
    for op in OPERATORS:
        for d in INIT_DEFOCUS:
            r = hc[op][d]
            print(f'{op:>10} {d:>8} {np.mean(r["shots"]):>8.1f} '
                  f'{np.mean(r["err"]):>8.2f} {succ(r["err"]):>8.1f}')
        alls = [s for d in INIT_DEFOCUS for s in hc[op][d]['shots']]
        alle = [e for d in INIT_DEFOCUS for e in hc[op][d]['err']]
        print(f'{op:>10} {"平均":>8} {np.mean(alls):>8.1f} '
              f'{np.mean(alle):>8.2f} {succ(alle):>8.1f}')
        print('-'*46)

    # ===== 本文方法表 =====
    print('\n===== 本文方法（固定2张）=====')
    print(f'{"初始离焦":>8} {"采图数":>8} {"MAE":>8} {"成功率%":>8}')
    for d in INIT_DEFOCUS:
        r = my[d]
        print(f'{d:>8} {2:>8} {np.mean(r["err"]):>8.2f} {succ(r["err"]):>8.1f}')
    allmye = [e for d in INIT_DEFOCUS for e in my[d]['err']]
    print(f'{"平均":>8} {2:>8} {np.mean(allmye):>8.2f} {succ(allmye):>8.1f}')

if __name__ == '__main__':
    main()
