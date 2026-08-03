# train.py - 支持 --use_fdr 开关 + 大离焦样本加权(--defocus_alpha)
#           + --single(单图基线消融) + --no_diff(移除交互特征消融)
import argparse, os, json, time
from pathlib import Path
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from dataset_fdr import DualImageAFDataset
from model_fdr import DualImageAF
from model_single import SingleImageAF
import random
import numpy as np

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def evaluate(model, loader, device, label_scale, use_fdr):
    model.eval()
    abs_err_fv, dir_err, n = 0.0, 0, 0
    with torch.no_grad():
        for img1, img2, rel, fdr_feat, label in loader:
            img1 = img1.to(device, non_blocking=True)
            img2 = img2.to(device, non_blocking=True)
            rel = rel.to(device, non_blocking=True)
            fdr_feat = fdr_feat.to(device, non_blocking=True)
            label = label.to(device, non_blocking=True)
            pred = model(img1, img2, rel, fdr_feat if use_fdr else None)
            pred_fv = pred * label_scale
            label_fv = label * label_scale
            abs_err_fv += (pred_fv - label_fv).abs().sum().item()
            mask = label_fv.abs() > 5
            if mask.sum() > 0:
                dir_err += ((pred_fv[mask].sign() != label_fv[mask].sign())
                            .sum().item())
            n += label.size(0)
    return abs_err_fv / max(1, n), dir_err / max(1, n) * 100


def main(args):
    set_seed(args.seed)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}, Backbone: {args.backbone}, "
          f"single={args.single}, use_fdr={args.use_fdr}, no_diff={args.no_diff}, "
          f"LR={args.lr}, WD={args.weight_decay}, defocus_alpha={args.defocus_alpha}")

    # 单图基线不使用 FDR(FDR 需要双图), 强制关闭以避免误用
    use_fdr = args.use_fdr and (not args.single)
    if args.single and args.use_fdr:
        print("[Warn] --single 与 --use_fdr 冲突, 单图基线已自动禁用 FDR。")

    # 训练集开启 return_weight, 用于大离焦加权
    train_set = DualImageAFDataset(
        args.train_json, img_size=args.img_size, augment=True,
        label_scale=args.label_scale, label_noise=args.label_noise,
        use_fdr=use_fdr, fdr_dim=args.fdr_dim,
        return_weight=True)
    val_set = DualImageAFDataset(
        args.val_json, img_size=args.img_size, augment=False,
        label_scale=args.label_scale,
        use_fdr=use_fdr, fdr_dim=args.fdr_dim)
    print(f"Train pairs: {len(train_set)}, Val pairs: {len(val_set)}")

    train_loader = DataLoader(
        train_set, batch_size=args.batch_size, shuffle=True,
        num_workers=args.workers, pin_memory=True, drop_last=True)
    val_loader = DataLoader(
        val_set, batch_size=args.batch_size, shuffle=False,
        num_workers=args.workers, pin_memory=True)

    # —— 模型选择: 单图基线 / 双图(可选关交互特征) ——
    if args.single:
        model = SingleImageAF(
            backbone=args.backbone, pretrained=True,
            img_size=args.img_size).to(device)
    else:
        model = DualImageAF(
            backbone=args.backbone, pretrained=True, use_rel=True,
            use_diff=not args.no_diff,
            use_fdr=use_fdr, fdr_dim=args.fdr_dim,
            img_size=args.img_size).to(device)

    optim = AdamW(model.parameters(), lr=args.lr,
                  weight_decay=args.weight_decay)
    sched = CosineAnnealingLR(optim, T_max=args.epochs, eta_min=1e-6)
    # reduction='none' 以便逐样本加权
    loss_fn = nn.SmoothL1Loss(reduction='none')

    log_dir = Path('logs') / args.exp_name
    ckpt_dir = Path('checkpoints') / args.exp_name
    log_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    best_mae = float('inf')
    patience_counter = 0
    history = []
    for ep in range(args.epochs):
        model.train()
        t0 = time.time()
        total_loss = 0.0
        tr_abs, tr_dir, tr_n = 0.0, 0, 0

        for img1, img2, rel, fdr_feat, label, defocus in train_loader:
            img1 = img1.to(device, non_blocking=True)
            img2 = img2.to(device, non_blocking=True)
            rel = rel.to(device, non_blocking=True)
            fdr_feat = fdr_feat.to(device, non_blocking=True)
            label = label.to(device, non_blocking=True)
            defocus = defocus.to(device, non_blocking=True)   # |target_steps| (fv)
            # 单图模型 forward 只用 img1, 其余参数被忽略;
            # 双图模型正常使用全部输入。
            pred = model(img1, img2, rel, fdr_feat if use_fdr else None)

            # —— 逐样本加权: w = 1 + alpha * |离焦|/100 ——
            per_sample = loss_fn(pred, label)                 # [B]
            weight = 1.0 + args.defocus_alpha * (defocus / 100.0)
            loss = (per_sample * weight).sum() / weight.sum() # 加权平均

            optim.zero_grad()
            loss.backward()
            optim.step()
            total_loss += loss.item()
            with torch.no_grad():
                pred_fv = pred * args.label_scale
                label_fv = label * args.label_scale
                tr_abs += (pred_fv - label_fv).abs().sum().item()
                mask = label_fv.abs() > 5
                if mask.sum() > 0:
                    tr_dir += ((pred_fv[mask].sign() != label_fv[mask].sign())
                               .sum().item())
                tr_n += label.size(0)
        sched.step()

        train_loss = total_loss / max(1, len(train_loader))
        train_mae = tr_abs / max(1, tr_n)
        train_dir_pct = tr_dir / max(1, tr_n) * 100
        val_mae, val_dir = evaluate(model, val_loader, device,
                                    args.label_scale, use_fdr)
        dt = time.time() - t0
        print(f"[{ep+1:03d}/{args.epochs}] loss={train_loss:.4f}  "
              f"train MAE={train_mae:.2f} dir={train_dir_pct:.1f}%  | "
              f"val MAE={val_mae:.2f} dir={val_dir:.1f}%  {dt:.1f}s")
        history.append({
            'ep': ep + 1, 'loss': train_loss,
            'train_mae_fv': train_mae, 'train_dir': train_dir_pct,
            'val_mae_fv': val_mae, 'val_dir': val_dir,
        })
        json.dump(history, open(log_dir / 'history.json', 'w'), indent=2)

        if val_mae < best_mae:
            best_mae = val_mae
            patience_counter = 0
            torch.save(model.state_dict(), ckpt_dir / 'best.pth')
        else:
            patience_counter += 1
            if patience_counter >= args.patience:
                print(f"Early stop at epoch {ep+1}, best val MAE {best_mae:.2f}")
                break

    print(f"\nBest val MAE: {best_mae:.2f} fv (~{best_mae/5:.2f} steps)  "
          f"[single={args.single}, use_fdr={use_fdr}, no_diff={args.no_diff}, "
          f"alpha={args.defocus_alpha}]")


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--train_json',
        default=r'')
    p.add_argument('--val_json',
        default=r'')
    p.add_argument('--backbone',   default='resnet18')
    p.add_argument('--exp_name',   default='abl_fdr')
    p.add_argument('--img_size',   type=int, default=224)
    p.add_argument('--batch_size', type=int, default=32)
    p.add_argument('--epochs',     type=int, default=60)
    p.add_argument('--lr',         type=float, default=3e-4)
    p.add_argument('--weight_decay', type=float, default=5e-4)
    p.add_argument('--workers',    type=int, default=4)
    p.add_argument('--label_scale', type=float, default=100.0)
    p.add_argument('--label_noise', type=float, default=2.0)
    p.add_argument('--patience',   type=int, default=10)
    p.add_argument('--use_fdr',    action='store_true')
    p.add_argument('--fdr_dim',    type=int, default=32)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--defocus_alpha', type=float, default=1.0,
                   help='大离焦样本加权强度, 0=不加权(等价原版)')
    p.add_argument('--single', action='store_true',
                   help='单图基线消融: 仅用一张图, 不含 g2/diff/rel/fdr')
    p.add_argument('--no_diff', action='store_true',
                   help='移除交互特征 |g1-g2| 与 g1*g2 (双图消融)')
    main(p.parse_args())
