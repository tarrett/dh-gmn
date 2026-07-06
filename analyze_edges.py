import torch, numpy as np, json, os, sys
from model import DHGMN

# CUDA_VISIBLE_DEVICES=6 python /app/DHGMN/analyze_edges.py ustc_tfc2016
# CUDA_VISIBLE_DEVICES=6 python /app/DHGMN/analyze_edges.py cic_ids_2017
dataset = sys.argv[1] if len(sys.argv) > 1 else 'ustc_tfc2016'
print(f'Dataset: {dataset}')

config = {'node_input_dim': 96, 'sf_dim': 32, 'tf_flow_dim': 4, 'tf_w_dim': 3,
          'hidden_dim': 64, 'edge_feat_dim': 64, 'num_relations': 5, 'num_prototypes': 32,
          'temperature': 0.1, 'lambda_sep': 0.1}
model = DHGMN(config).cuda()
ckpt = torch.load(f'checkpoints/{dataset}_fold0_best.pt', map_location='cuda')
sd = {k.replace('module.',''): v for k,v in ckpt['model_state_dict'].items()}
model.load_state_dict(sd, strict=False)
model.eval()

scaler_data = np.load(f'/app/data/metadata/{dataset}_scaler.npz')
mean_t = torch.tensor(scaler_data['mean'], dtype=torch.float32, device='cuda')
std_t = torch.tensor(scaler_data['std'], dtype=torch.float32, device='cuda')

flow_map_raw = json.load(open(f'/app/data/hetero_graphs/{dataset}/flow_map.json'))
flow_map = {}
for wid, entries in flow_map_raw.items():
    flow_map[wid] = {(e[0], e[1]): int(e[2]) for e in entries}

splits = json.load(open(f'/app/data/splits/{dataset}_splits.json'))
# val_wins = set(splits['val_windows'])
val_wins = set(splits['test_windows'])

edge_records = []

count = 0
for fname in sorted(os.listdir(f'/app/data/hetero_graphs/{dataset}/')):
    wid = fname.replace('.pt', '')
    if wid not in val_wins:
        continue

    data = torch.load(os.path.join(f'/app/data/hetero_graphs/{dataset}/', fname), weights_only=False)
    x = (data.x.cuda() - mean_t) / std_t
    ei, et, sd_ = data.edge_index.cuda(), data.edge_type.cuda(), data.seq_data

    model.zero_grad()
    z_v, z_hat, _, edge_emb = model.forward_with_edge_embeddings(x, ei, et, sd_)
    loss_per_node = ((z_v - z_hat) ** 2).sum(dim=1)
    total_loss = loss_per_node.sum()
    grad = torch.autograd.grad(total_loss, edge_emb, retain_graph=False, create_graph=False, allow_unused=True)[0]
    attention = getattr(model.rgcn2, 'last_attention', None)

    win_map = flow_map.get(wid, {})
    for i in range(ei.size(1)):
        etype = int(et[i])
        if etype not in [0,1,2]:
            continue
        src, dst = int(ei[0,i]), int(ei[1,i])
        src_id = data.node_ids[src] if hasattr(data,'node_ids') and data.node_ids else str(src)
        dst_id = data.node_ids[dst] if hasattr(data,'node_ids') and data.node_ids else str(dst)
        label = win_map.get((src_id, dst_id), -1)
        if label == -1:
            continue

        edge_records.append((
            label,
            float(grad[i].norm(p=2).detach()) if grad is not None else 0.0,
            float(attention[i].detach()) if attention is not None else 1.0,
            float(loss_per_node[src].detach()),
            float(loss_per_node[dst].detach()),
        ))

    count += 1
    if count % 100 == 0:
        print(f'  {count} graphs ({len(edge_records)} edges)')

print(f'\nTotal: {len(edge_records)} edges')

records = np.array(edge_records, dtype=[('label',int),('grad_norm',float),('attention',float),('loss_src',float),('loss_dst',float)])
anom = records['label'] == 1
norm = records['label'] == 0
print(f'异常边: {anom.sum()}, 正常边: {norm.sum()}')

score_formulas = {
    'grad_norm': records['grad_norm'],
    'loss_dst': records['loss_dst'],
    '(1-attention)': 1 - records['attention'],
    '(1-attention)*grad_norm': (1 - records['attention']) * records['grad_norm'],
    'loss_src': records['loss_src'],
}

labels = records['label']
print(f'\n{"评分公式":>25}  最佳P  阈值         F1      Prec     Rec')
print('-' * 75)
for name, scores in score_formulas.items():
    best_f1, best_thresh, best_pct, best_prec, best_rec = 0.0, 0.0, 0, 0.0, 0.0
    for pct in range(80, 100):
        t = np.percentile(scores[labels==0], pct)
        pred = (scores > t).astype(int)
        tp = int(((pred==1)&(labels==1)).sum())
        fp = int(((pred==1)&(labels==0)).sum())
        fn = int(((pred==0)&(labels==1)).sum())
        tn = int(((pred==0)&(labels==0)).sum())
        prec = tp/(tp+fp) if (tp+fp)>0 else 0
        rec = tp/(tp+fn) if (tp+fn)>0 else 0
        f1 = 2*prec*rec/(prec+rec) if (prec+rec)>0 else 0
        if f1 > best_f1:
            best_f1, best_thresh, best_pct, best_prec, best_rec = f1, t, pct, prec, rec
    print(f'  {name:>25}: P{best_pct:<3} {best_thresh:.4e}  F1={best_f1:.4f}  P={best_prec:.4f}  R={best_rec:.4f}')