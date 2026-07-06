"""
对中间 checkpoint 进行测试（使用已有的异构图数据）
"""
import os
import sys
import json
import torch
import numpy as np
from sklearn.metrics import roc_auc_score, f1_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import DHGMN
from train import DHGMNDataset, collate_fn, load_scaler, evaluate, as_data_list
from torch.utils.data import DataLoader
from src.utils.logger import setup_logger, get_logger

# CUDA_VISIBLE_DEVICES=1 python test_checkpoint.py
# CUDA_VISIBLE_DEVICES=6 python test_checkpoint.py
setup_logger(console=True)
logger = get_logger("DHGMN test")

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
logger.info(f"Device: {device}")

# 配置
BASE_DIR = '../data'
DATASET = 'cic_ids_2017' #'ustc_tfc2016' #
# CKPT_PATH = 'checkpoints/ustc_tfc2016_fold0_epoch10.pt' #'./checkpoints/cic_ids_2017_fold0_epoch20.pt' #
CKPT_PATH = 'checkpoints/cic_ids_2017_fold0_best.pt' #'checkpoints/ustc_tfc2016_fold0_best.pt'

config = {
    'node_input_dim': 96, 'sf_dim': 32,
    'tf_flow_dim': 4, 'tf_w_dim': 3, 'hidden_dim': 64,
    'edge_feat_dim': 64, 'num_relations': 5, 'num_prototypes': 32,
    'temperature': 0.1, 'lambda_sep': 0.1,
}

# 加载 scaler
scaler = load_scaler(BASE_DIR, DATASET)

# 加载模型
model = DHGMN(config).to(device)
ckpt = torch.load(CKPT_PATH, map_location=device)
model.load_state_dict(ckpt['model_state_dict'])
model.eval()
logger.info(f"Loaded checkpoint: epoch={ckpt.get('epoch', '?')}, val_f1={ckpt.get('val_f1', '?'):.4f}, threshold={ckpt.get('threshold', '?'):.4f}")

# 加载测试集
ds = DHGMNDataset(BASE_DIR, DATASET, 0, 'test', scaler=scaler)
test_loader = DataLoader(ds, batch_size=1, collate_fn=collate_fn, shuffle=False)
logger.info(f"Test samples: {len(ds)}")

# 测试（使用 checkpoint 里保存的 threshold，如果没有则自动搜索）
threshold = ckpt.get('threshold', None)
test_loss, test_auc, test_f1 = evaluate(model, test_loader, device, threshold=threshold)
logger.info(f"\n=== Test Results ===")
logger.info(f"Loss: {test_loss:.4f} | AUC: {test_auc:.4f} | F1: {test_f1:.4f}")

"""
2026-06-13 09:32:47 [INFO] DHGMN test: Device: cuda
2026-06-13 09:32:47 [INFO] DHGMN train:   [Scaler] Loaded from ../data/metadata/cic_ids_2017_scaler.npz
2026-06-13 09:32:47 [INFO] DHGMN test: Loaded checkpoint: epoch=10, val_f1=0.0000
2026-06-13 09:32:47 [INFO] DHGMN train:   [cic_ids_2017][Fold-0][test] 206 loaded, 0 missing
2026-06-13 09:32:47 [INFO] DHGMN test: Test samples: 206
2026-06-13 09:35:24 [INFO] DHGMN test: 
2026-06-13 09:35:24 [INFO] DHGMN test: Loss: 0.0607 | AUC: 0.7548 | F1: 0.0656

2026-06-15 02:12:36 [INFO] DHGMN test: Loaded checkpoint: epoch=20, val_f1=0.0000
2026-06-15 02:12:36 [INFO] DHGMN train:   [cic_ids_2017][Fold-0][test] 206 loaded, 0 missing
2026-06-15 02:12:36 [INFO] DHGMN test: Test samples: 206
2026-06-15 02:14:27 [INFO] DHGMN test: 
=== Test Results ===
2026-06-15 02:14:27 [INFO] DHGMN test: Loss: 0.0389 | AUC: 0.6342 | F1: 0.0656

2026-06-15 02:30:43 [INFO] DHGMN test: Loaded checkpoint: epoch=30, val_f1=0.0000
2026-06-15 02:30:43 [INFO] DHGMN train:   [cic_ids_2017][Fold-0][test] 206 loaded, 0 missing
2026-06-15 02:30:43 [INFO] DHGMN test: Test samples: 206
2026-06-15 02:32:34 [INFO] DHGMN test: 
=== Test Results ===
2026-06-15 02:32:34 [INFO] DHGMN test: Loss: 0.0224 | AUC: 0.7112 | F1: 0.0656

# 训练的loss在过了epcoh=30后，会反弹上升

2026-06-15 02:42:05 [INFO] DHGMN test: Loaded checkpoint: epoch=40, val_f1=0.0000
2026-06-15 02:42:05 [INFO] DHGMN train:   [cic_ids_2017][Fold-0][test] 206 loaded, 0 missing
2026-06-15 02:42:05 [INFO] DHGMN test: Test samples: 206
2026-06-15 02:43:53 [INFO] DHGMN test: 
=== Test Results ===
2026-06-15 02:43:53 [INFO] DHGMN test: Loss: 0.1104 | AUC: 0.3911 | F1: 0.0615

2026-06-15 02:51:41 [INFO] DHGMN test: Loaded checkpoint: epoch=50, val_f1=0.0000
2026-06-15 02:51:41 [INFO] DHGMN train:   [cic_ids_2017][Fold-0][test] 206 loaded, 0 missing
2026-06-15 02:51:41 [INFO] DHGMN test: Test samples: 206
2026-06-15 02:53:32 [INFO] DHGMN test: 
=== Test Results ===
2026-06-15 02:53:32 [INFO] DHGMN test: Loss: 0.3682 | AUC: 0.7004 | F1: 0.0656
"""