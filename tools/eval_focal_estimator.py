import os
import json
import argparse
import numpy as np
import torch
from torch.utils.data import ConcatDataset, DataLoader
import matplotlib.pyplot as plt

# 项目内依赖
from model.focal_estimator import FocalEstimator

# 评测用的数据混合（复制自 train.py，避免导入其顶层训练逻辑）
cfg = {
    "use_kitti": False,
    "use_nyu": True,
    "use_sunrgbd": False,
    "use_blendedmvs": True,
    "use_kitti_raw": True,
    "use_megadepth": True,
    "use_eth3d": True,
    "split_seed": 42,
    "eth3d_path": "ETH3D_undistorted/ETH3D_undistorted",
    "megadepth_path": "megadepth1500",
    "kitti_raw_path": "/mnt/datasets/KITTI",
    "kitti_path": "/path/to/kitti",
    "nyu_path": "nyudepthv2",
    "sunrgbd_path": "/path/to/sunrgbd",
    "sunrgbd_intrinsics": "/path/to/intrinsics.json",
    "blendedmvs_path": "blendedMVS",
    "sample_ratio": 0.2,
    "val_ratio": 0.1,
}

def build_mixed_dataset(cfg, split='val'):
    datasets = []
    split_args = {"split": split, "val_ratio": cfg.get("val_ratio", 0.1), "seed": cfg.get("split_seed", 42)}
    if cfg.get("use_kitti"):
        from datasets.kitti_dataset import KITTIDataset
        datasets.append(KITTIDataset(cfg["kitti_path"], **split_args))
    if cfg.get("use_kitti_raw"):
        from datasets.kitti_dataset import KITTIDatasetRaw
        datasets.append(KITTIDatasetRaw(cfg["kitti_raw_path"], **split_args))
    if cfg.get("use_nyu"):
        from datasets.nyu_dataset import NYUDepthV2Dataset
        datasets.append(NYUDepthV2Dataset(cfg["nyu_path"], split=split))
    if cfg.get("use_sunrgbd"):
        from datasets.sunrgbd_dataset import SUNRGBDDataset
        datasets.append(SUNRGBDDataset(cfg["sunrgbd_path"], cfg["sunrgbd_intrinsics"], **split_args))
    if cfg.get("use_blendedmvs"):
        from datasets.blendedmvs_dataset import BlendedMVSDataset
        datasets.append(BlendedMVSDataset(cfg["blendedmvs_path"], **split_args))
    if cfg.get("use_megadepth"):
        from datasets.megadepth1500 import MegaDepth1500
        datasets.append(MegaDepth1500(cfg["megadepth_path"], "views.txt", **split_args))
    if cfg.get("use_eth3d"):
        from datasets.ETH3D import ETH3DUndistortedDataset
        datasets.append(ETH3DUndistortedDataset(cfg["eth3d_path"], **split_args))
    return ConcatDataset(datasets)

def rel_err(pred, gt):
    return np.abs(pred - gt) / np.clip(np.abs(gt), 1e-12, None)

def pearsonr(a, b):
    if a.std() < 1e-12 or b.std() < 1e-12:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])

def compute_metrics(y_true, y_pred):
    # y_*: [N,4] 顺序: fx, fy, cx, cy
    names = ['fx', 'fy', 'cx', 'cy']
    out = {}
    for i, n in enumerate(names):
        gt = y_true[:, i]
        pr = y_pred[:, i]
        mae = float(np.mean(np.abs(pr - gt)))
        rel = float(np.mean(rel_err(pr, gt)))
        pcc = pearsonr(gt, pr)
        out[n] = {'MAE': mae, 'REL': rel, 'Pearson': pcc}
    return out

def save_latex_table(metrics, out_path):
    names = ['fx', 'fy', 'cx', 'cy']
    with open(out_path, 'w', encoding='utf-8') as f:
        f.write('\\begin{table}[htbp]\\centering\n')
        f.write('\\begin{tabular}{lcccc}\\hline\n')
        f.write('Metric & $f_x$ & $f_y$ & $c_x$ & $c_y$ \\\\\\hline\n')
        f.write('MAE ($\\downarrow$)')
        for n in names:
            f.write(f' & {metrics[n]["MAE"]:.2f}')
        f.write(' \\\\\n')
        f.write('REL ($\\downarrow$)')
        for n in names:
            f.write(f' & {metrics[n]["REL"]:.4f}')
        f.write(' \\\\\n')
        f.write('Pearson ($\\uparrow$)')
        for n in names:
            f.write(f' & {metrics[n]["Pearson"]:.3f}')
        f.write(' \\\\\\hline\n\\end{tabular}\n')
        f.write('\\caption{验证集上的定量评测指标。}\\label{tab:focal_eval}\n')
        f.write('\\end{table}\n')

def main():
    parser = argparse.ArgumentParser(description='Evaluate FocalEstimator on validation set')
    parser.add_argument('--weights', type=str, default='checkpoints/best_model.pth', help='Path to model weights')
    parser.add_argument('--outdir', type=str, default='eval_outputs', help='Directory to save evaluation results')
    parser.add_argument('--batch', type=int, default=64, help='Batch size for evaluation')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    # 数据
    val_dataset = build_mixed_dataset(cfg, split='val')
    val_loader = DataLoader(val_dataset, batch_size=args.batch, shuffle=False, num_workers=0)

    # 模型
    device = torch.device(args.device)
    model = FocalEstimator().to(device).eval()
    state = torch.load(args.weights, map_location=device)
    # best_model.pth 保存的是 state_dict；若为完整字典，兼容处理
    if isinstance(state, dict) and all(k.startswith('backbone') or k.startswith('reg_head') for k in state.keys()):
        model.load_state_dict(state)
    elif isinstance(state, dict) and 'model_state_dict' in state:
        model.load_state_dict(state['model_state_dict'])
    else:
        raise RuntimeError('Unrecognized checkpoint format.')

    preds, gts, paths = [], [], []

    # 推理
    with torch.no_grad():
        for batch in val_loader:
            imgs = batch['img'].to(device)
            gt_f = batch['focal'].to(device)     # [B,2]
            gt_c = batch['cx_cy'].to(device)     # [B,2]
            gt_full = torch.cat([gt_f, gt_c], dim=1)  # [B,4]

            pr = model(imgs)  # [B,4]
            preds.append(pr.detach().cpu().numpy())
            gts.append(gt_full.detach().cpu().numpy())
            # 可选：若数据集提供路径
            if 'path' in batch:
                paths.extend(batch['path'])
            else:
                paths.extend([''] * gt_full.size(0))

    preds = np.concatenate(preds, axis=0)
    gts = np.concatenate(gts, axis=0)

    # 指标
    metrics = compute_metrics(gts, preds)
    with open(os.path.join(args.outdir, 'metrics.json'), 'w', encoding='utf-8') as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    save_latex_table(metrics, os.path.join(args.outdir, 'metrics_table.tex'))

    # 导出对比 CSV
    import csv
    csv_path = os.path.join(args.outdir, 'pred_vs_gt.csv')
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['path','fx_pred','fy_pred','cx_pred','cy_pred',
                    'fx_gt','fy_gt','cx_gt','cy_gt'])
        for i in range(len(preds)):
            w.writerow([paths[i],
                        preds[i,0], preds[i,1], preds[i,2], preds[i,3],
                        gts[i,0], gts[i,1], gts[i,2], gts[i,3]])

    # 可视化：散点与误差直方图
    names = ['fx','fy','cx','cy']
    # 散点
    plt.figure(figsize=(10, 8))
    for i, n in enumerate(names, 1):
        plt.subplot(2,2,i)
        gt = gts[:, i-1]; pr = preds[:, i-1]
        lo = min(gt.min(), pr.min()); hi = max(gt.max(), pr.max())
        plt.scatter(gt, pr, s=6, alpha=0.5)
        plt.plot([lo, hi], [lo, hi], 'r--', lw=1.5)
        plt.title(f'{n}: Pred vs GT')
        plt.xlabel('GT'); plt.ylabel('Pred'); plt.grid(True, ls='--', alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(args.outdir, 'scatter_pred_vs_gt.png'), dpi=200)

    # 误差直方图
    plt.figure(figsize=(10, 8))
    for i, n in enumerate(names, 1):
        plt.subplot(2,2,i)
        err = preds[:, i-1] - gts[:, i-1]
        plt.hist(err, bins=60, alpha=0.85)
        plt.title(f'{n}: Error Histogram (Pred-GT)')
        plt.xlabel('Error'); plt.ylabel('Count'); plt.grid(True, ls='--', alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(args.outdir, 'error_hist.png'), dpi=200)

    # 汇总板（论文配图可用）
    plt.figure(figsize=(15,5))
    # 面板1：MAE/REL/Pearson 条形图
    plt.subplot(1,3,1)
    mae = [metrics[n]['MAE'] for n in names]
    rel = [metrics[n]['REL'] for n in names]
    pcc = [metrics[n]['Pearson'] for n in names]
    x = np.arange(len(names))
    w = 0.25
    plt.bar(x - w, mae, width=w, label='MAE')
    plt.bar(x,     rel, width=w, label='REL')
    plt.bar(x + w, pcc, width=w, label='Pearson')
    plt.xticks(x, names); plt.grid(True, ls='--', alpha=0.3)
    plt.title('Metrics Summary'); plt.legend()

    # 面板2：fx/fy 散点
    plt.subplot(1,3,2)
    for i, n in enumerate(['fx','fy']):
        gt = gts[:, i]; pr = preds[:, i]
        plt.scatter(gt, pr, s=6, alpha=0.4, label=n)
    lo = min(gts[:,:2].min(), preds[:,:2].min()); hi = max(gts[:,:2].max(), preds[:,:2].max())
    plt.plot([lo, hi],[lo, hi],'r--'); plt.title('fx/fy Pred vs GT'); plt.xlabel('GT'); plt.ylabel('Pred'); plt.legend(); plt.grid(True, ls='--', alpha=0.3)

    # 面板3：cx/cy 散点
    plt.subplot(1,3,3)
    for i, n in enumerate(['cx','cy']):
        gt = gts[:, 2+i]; pr = preds[:, 2+i]
        plt.scatter(gt, pr, s=6, alpha=0.4, label=n)
    lo = min(gts[:,2:].min(), preds[:,2:].min()); hi = max(gts[:,2:].max(), preds[:,2:].max())
    plt.plot([lo, hi],[lo, hi],'r--'); plt.title('cx/cy Pred vs GT'); plt.xlabel('GT'); plt.ylabel('Pred'); plt.legend(); plt.grid(True, ls='--', alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(args.outdir, 'final_eval.png'), dpi=200)

    print('Saved to:', os.path.abspath(args.outdir))

if __name__ == '__main__':
    main()