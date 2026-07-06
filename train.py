import os
import sys
import json
import argparse
import pickle
import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torch_geometric.data import Data
from sklearn.metrics import roc_auc_score, f1_score
from model import DHGMN

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from src.utils.logger import get_logger, setup_logger

setup_logger(console=True)
logger = get_logger("DHGMN train")

def load_normalizer_state(base_dir, dataset_name):
    path = os.path.join(base_dir, 'metadata', f'{dataset_name}_normalizer.pkl')
    if not os.path.exists(path):
        logger.info(f"  [Warning] Normalizer not found: {path}")
        return None
    with open(path, 'rb') as f:
        return pickle.load(f)


def compute_and_save_scaler(base_dir, dataset_name):
    """Scan training set graphs to compute per-dim mean/std for node features x."""
    import glob
    graph_dir = os.path.join(base_dir, 'hetero_graphs', dataset_name)
    split_path = os.path.join(base_dir, 'splits', f'{dataset_name}_splits.json')

    with open(split_path, 'r') as f:
        splits_data = json.load(f)
    train_wids = set(splits_data['train_windows'])

    wid_to_path = {}
    for fname in os.listdir(graph_dir):
        if not fname.endswith('.pt'):
            continue
        wid = fname.replace('.pt', '')
        wid_to_path[wid] = os.path.join(graph_dir, fname)

    all_feats = []
    for wid in sorted(train_wids):
        path = wid_to_path.get(wid)
        if path is None or not os.path.exists(path):
            continue
        data = torch.load(path, weights_only=False)
        if not hasattr(data, 'x') or data.x.numel() == 0:
            continue
        all_feats.append(data.x.numpy())

    if not all_feats:
        logger.info("  [Scaler] No training data found, using identity scaler")
        return None

    all_feats = np.concatenate(all_feats, axis=0)
    mean = all_feats.mean(axis=0).astype(np.float32)
    std = all_feats.std(axis=0).astype(np.float32)
    std = np.where(std < 1e-8, 1.0, std)

    meta_dir = os.path.join(base_dir, 'metadata')
    os.makedirs(meta_dir, exist_ok=True)
    scaler_path = os.path.join(meta_dir, f'{dataset_name}_scaler.npz')
    np.savez(scaler_path, mean=mean, std=std)
    logger.info(f"  [Scaler] Saved to {scaler_path} "
                f"({len(all_feats)} nodes, {len(mean)} dims)")
    return mean, std


def load_scaler(base_dir, dataset_name, recompute=False):
    scaler_path = os.path.join(base_dir, 'metadata', f'{dataset_name}_scaler.npz')
    if recompute or not os.path.exists(scaler_path):
        if recompute:
            logger.info(f"  [Scaler] Recomputing (forced)...")
        else:
            logger.info(f"  [Scaler] Not found, computing...")
        return compute_and_save_scaler(base_dir, dataset_name)
    data = np.load(scaler_path)
    logger.info(f"  [Scaler] Loaded from {scaler_path}")
    return data['mean'], data['std']


class DHGMNDataset(Dataset):
    def __init__(self, base_dir, dataset_name, fold_id=0, split='train',
                 node_input_dim=96, split_ratios=(0.6, 0.2, 0.2), 
                 scaler=None):
        super().__init__()
        self.split = split
        self.node_input_dim = node_input_dim
        self.scaler = scaler

        split_path = os.path.join(base_dir, 'splits', f'{dataset_name}_splits.json')
        graph_dir = os.path.join(base_dir, 'hetero_graphs', dataset_name)
        all_files = [f for f in os.listdir(graph_dir) if f.endswith('.pt')]
        wid_to_path = {f.replace('.pt', ''): os.path.join(graph_dir, f) for f in all_files}

        if os.path.exists(split_path):
            with open(split_path, 'r') as f:
                splits_data = json.load(f)
            fold_info = splits_data
            window_ids = set(fold_info[f'{split}_windows'])
        else:
            all_ids = sorted(wid_to_path.keys())
            n = len(all_ids)
            train_end = max(1, int(n * split_ratios[0])) if n > 0 else 0
            val_end = train_end + int(n * split_ratios[1])
            val_end = min(val_end, n)
            if split == 'train':
                selected = all_ids[:train_end]
            elif split == 'val':
                selected = all_ids[train_end:val_end]
            else:
                selected = all_ids[val_end:]
            window_ids = set(selected)
            logger.info(f"  [Auto-split] {split}: {len(window_ids)} windows")

        widx_path = os.path.join(base_dir, 'window_index', f'{dataset_name}_windows.csv')
        if split == 'train' and os.path.exists(widx_path):
            import pandas as pd
            df_widx = pd.read_csv(widx_path)
            benign_ids = set(df_widx[df_widx['label'] == 0]['window_id'].astype(str).tolist())
            before = len(window_ids)
            window_ids = window_ids & benign_ids
            logger.info(f"  [Train Filter] {before} -> {len(window_ids)} benign windows")

        self.graph_paths = []
        missing = 0
        for wid in sorted(window_ids):
            path = wid_to_path.get(wid)
            if path and os.path.exists(path):
                self.graph_paths.append(path)
            else:
                missing += 1
        logger.info(f"  [{dataset_name}][Fold-{fold_id}][{split}] "
              f"{len(self.graph_paths)} loaded, {missing} missing")

    def __len__(self):
        return len(self.graph_paths)

    def _empty_placeholder(self):
        return Data(
            x=torch.zeros((1, self.node_input_dim), dtype=torch.float),
            edge_index=torch.zeros((2, 0), dtype=torch.long),
            edge_type=torch.zeros((0,), dtype=torch.long),
            seq_data=[],
            y=torch.tensor([0], dtype=torch.long),
            is_valid=torch.tensor([False], dtype=torch.bool)
        )

    def __getitem__(self, idx):
        path = self.graph_paths[idx]
        try:
            try:
                data = torch.load(path, weights_only=True)
            except Exception:
                data = torch.load(path, weights_only=False)
        except Exception as e:
            logger.warning(f"  ⚠️ Load failed {path}: {e}")
            return self._empty_placeholder()

        if not hasattr(data, 'edge_index') or data.edge_index.numel() == 0:
            logger.warning(f"  ⚠️ Invalid structure {path}")
            return self._empty_placeholder()

        if not hasattr(data, 'y'):
            data.y = torch.tensor([0], dtype=torch.long)
        if not hasattr(data, 'edge_type'):
            n = data.edge_index.shape[1]
            data.edge_type = torch.zeros((n,), dtype=torch.long)
        if not hasattr(data, 'seq_data'):
            data.seq_data = []
        
        if self.scaler is not None:
            mean, std = self.scaler
            data.x = (data.x - torch.tensor(mean, dtype=torch.float32)) / torch.tensor(std, dtype=torch.float32)

        data.is_valid = torch.tensor([True], dtype=torch.bool)
        return data


def collate_fn(batch):
    return batch


def get_dataloaders(base_dir, dataset_name, fold_id, batch_size, num_workers,
                    node_input_dim=96, scaler=None):
    loaders = {}
    for split in ['train', 'val', 'test']:
        ds = DHGMNDataset(
            base_dir, dataset_name, fold_id, split,
            node_input_dim=node_input_dim,
            scaler=scaler
        )
        loaders[split] = DataLoader(
            ds, batch_size=batch_size, shuffle=(split == 'train'),
            num_workers=num_workers, collate_fn=collate_fn, pin_memory=True
        )
    return loaders['train'], loaders['val'], loaders['test']


def as_data_list(batch):
    return batch.to_data_list() if hasattr(batch, 'to_data_list') else batch

@torch.no_grad()
def evaluate(model, loader, device, threshold=None, search_threshold=False):
    """
    单次遍历同时完成阈值搜索与 F1 计算（适配 seq_data）。
    search_threshold=True 时返回 (loss, auc, f1, threshold) 四元组；
    固定阈值模式返回 (loss, auc, f1) 三元组。
    """
    model.eval()
    total_loss = 0.0
    n_graphs = 0
    all_scores, all_labels = [], []

    for batch in loader:
        data_list = as_data_list(batch)
        for data in data_list:
            data = data.to(device)
            # 前向传播
            z_v, z_hat, w = model(
                x=data.x,
                edge_index=data.edge_index,
                edge_type=data.edge_type,
                seq_data=data.seq_data
            )
            # 计算损失（仅用于监控，不影响评估）
            loss, _, _ = model.compute_loss(z_v, z_hat, w)
            total_loss += loss.item()
            n_graphs += 1

            # 计算节点级重建误差（平方和）
            recon_err = ((z_v - z_hat) ** 2).sum(dim=1)  # (N,)
            # 取该图所有节点的平均重建误差作为图级别分数
            score = recon_err.mean().item()
            all_scores.append(score)
            all_labels.append(data.y.item())

    avg_loss = total_loss / max(n_graphs, 1)
    scores = np.array(all_scores)
    labels = np.array(all_labels)

    # 计算 AUC
    if len(labels) == 0 or len(set(labels)) <= 1:
        auc = 0.0
    else:
        auc = roc_auc_score(labels, scores)

    # 阈值搜索模式
    if search_threshold:
        if labels.sum() == 0:
            best_thresh = np.percentile(scores, 99) if len(scores) > 0 else 0.0
            best_f1 = 0.0
            logger.info(f"  [Threshold] No anomalies in val, P99={best_thresh:.6f}")
        else:
            best_f1, best_thresh, best_pct = 0.0, 0.0, 95
            for pct in range(85, 100, 5):
                t = np.percentile(scores[labels==0], pct)
                f1 = f1_score(labels, (scores > t).astype(int), zero_division=0)
                if f1 > best_f1 or (f1 == best_f1 and pct > best_pct):
                    best_f1, best_thresh, best_pct = f1, t, pct
            logger.info(f"  [Threshold] Best P{best_pct} -> F1={best_f1:.4f}")
        return avg_loss, auc, best_f1, best_thresh

    # 固定阈值模式
    if threshold is None:
        threshold = np.percentile(scores[labels==0], 95) if len(scores[labels==0]) > 0 else 0.0
    preds = (scores > threshold).astype(int)
    f1 = f1_score(labels, preds, zero_division=0)
    return avg_loss, auc, f1

def train_one_epoch(model, loader, optimizer, device):
    model.train()
    total_loss = 0.0
    n_graphs = 0
    for batch in loader:
        data_list = as_data_list(batch)
        if not data_list:
            continue
        optimizer.zero_grad()
        batch_loss = 0.0
        for data in data_list:
            data = data.to(device)
            z_v, z_hat, w = model(
                x=data.x,
                edge_index=data.edge_index,
                edge_type=data.edge_type,
                seq_data=data.seq_data
            )
            loss, _, _ = model.compute_loss(z_v, z_hat, w)
            batch_loss += loss
        batch_loss.backward()
        optimizer.step()
        total_loss += batch_loss.item()
        n_graphs += len(data_list)
    return total_loss / max(n_graphs, 1)


# CUDA_VISIBLE_DEVICES=6 python train.py --base_dir /app/data --dataset ustc_tfc2016 --epochs 50 --num_workers 0 --recompute_scaler
# CUDA_VISIBLE_DEVICES=1 python train.py --base_dir /app/data --dataset cic_ids_2017 --epochs 50 --num_workers 0 --recompute_scaler
def main():
    # 固定随机种子，确保结果可复现
    torch.manual_seed(42)
    np.random.seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--base_dir', type=str, default='./data/processed')
    parser.add_argument('--dataset', type=str, required=True)
    parser.add_argument('--fold', type=int, default=0)
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--lr', type=float, default=3e-3)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--recompute_scaler', action='store_true',
                    help='Force recompute normalization scaler')
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Device: {device}")

    config = {
        'node_input_dim': 96, 'sf_dim': 32,
        'tf_flow_dim': 4, 'tf_w_dim': 3, 'hidden_dim': 64,
        'edge_feat_dim': 64, 'num_relations': 5, 'num_prototypes': 32,
        'temperature': 0.1, 'lambda_sep': 0.1,
    }

    scaler = load_scaler(args.base_dir, args.dataset, recompute=args.recompute_scaler)
    train_loader, val_loader, test_loader = get_dataloaders(
        args.base_dir, args.dataset, args.fold, args.batch_size,
        args.num_workers, node_input_dim=config['node_input_dim'],
        scaler=scaler
    )
    normalizer_state = load_normalizer_state(args.base_dir, args.dataset)

    model = DHGMN(config).to(device)
    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    ckpt_dir = './checkpoints'
    os.makedirs(ckpt_dir, exist_ok=True)
    best_val_f1 = -1.0
    ckpt_path = os.path.join(ckpt_dir, f'{args.dataset}_fold{args.fold}_best.pt')

    for epoch in range(args.epochs):
        train_loss = train_one_epoch(model, train_loader, optimizer, device)

        # 单次 evaluate 调用同时获得 F1 和 threshold
        val_loss, val_auc, val_f1, optimal_thresh = evaluate(
            model, val_loader, device, search_threshold=True
        )

        logger.info(f"Epoch {epoch+1:03d}/{args.epochs} | Train: {train_loss:.4f} | "
              f"Val: {val_loss:.4f} | AUC: {val_auc:.4f} | F1: {val_f1:.4f}")

        # 每10个epoch保存一次checkpoint
        if (epoch + 1) % 10 == 0:
            ckpt_epoch_path = os.path.join(ckpt_dir, f'{args.dataset}_fold{args.fold}_epoch{epoch+1}.pt')
            torch.save({
                'model_state_dict': model.state_dict(),
                'config': config,
                'normalizer': normalizer_state,
                'threshold': optimal_thresh,
                'val_f1': val_f1, 'epoch': epoch + 1
            }, ckpt_epoch_path)
            logger.info(f"  💾 Epoch checkpoint saved: {ckpt_epoch_path}")
        
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            torch.save({
                'model_state_dict': model.state_dict(),
                'config': config,
                'normalizer': normalizer_state,
                'threshold': optimal_thresh,
                'val_f1': val_f1, 'epoch': epoch + 1
            }, ckpt_path)
            logger.info(f"  ✨ Saved (F1={val_f1:.4f}, Thresh={optimal_thresh:.6f})")

    logger.info("\n=== Final Test ===")
    if not os.path.exists(ckpt_path):
        torch.save({
            'model_state_dict': model.state_dict(),
            'config': config,
            'normalizer': normalizer_state,
            'threshold': optimal_thresh if 'optimal_thresh' in locals() else 0.0,
            'val_f1': best_val_f1, 'epoch': args.epochs
        }, ckpt_path)

    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt['model_state_dict'])
    test_thresh = ckpt['threshold']
    logger.info(f"Loaded: epoch={ckpt['epoch']}, val_f1={ckpt['val_f1']:.4f}, "
          f"thresh={test_thresh:.6f}")

    test_loss, test_auc, test_f1 = evaluate(
        model, test_loader, device, threshold=test_thresh
    )
    logger.info(f"Test Loss: {test_loss:.4f} | AUC: {test_auc:.4f} | F1: {test_f1:.4f}")


if __name__ == '__main__':
    main()


# epoch=10
# 2026-06-13 09:35:24 [INFO] DHGMN test: Loss: 0.0607 | AUC: 0.7548 | F1: 0.0656