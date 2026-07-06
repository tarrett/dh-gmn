"""
test_edge.py — 直接输入异构图的边级异常检测

与 test.py 不同，这个脚本不解析 PCAP，而是接收已经构建好的
异构图 (.pt 文件，包含 x, edge_index, edge_type, seq_data, node_ids 等字段)，
进行前向推理，并输出边级别的异常检测结果。

边异常分数计算（anomaly_detection.py EdgeAttribution.attribute_edges）：
  对于每个异常节点 v，对每条入边 (u -> v):
    contribution(u, v) = max(0, loss_v - loss_u) * attention_weight * grad_norm
  其中：
    - loss_v = ||z_v - z_hat_v||^2  (节点 v 的重建误差)
    - attention_weight = 归一化的 RGCN 注意力权重
    - grad_norm = ||d(loss_v)/d(edge_embedding_uv)||_2  (边嵌入对 loss 的梯度范数)

标签说明：
  - flow 类型的边 (outbound=0, inbound=1, internal=2) 可以通过 flow_map.json
    精确匹配到 (src_ip, dst_ip) 对应的真实标签
  - dns(3) 和 use(4) 边在原始流数据中没有对应标签，标记为 -1（未知）
  - 精确匹配不到的 flow 边，回退到窗口级标签

用法:
    # 单图检测
    python test_edge.py --graph ./data/graphs/cic_ids_2017/00000.pt \
                        --checkpoint ./checkpoints/model.pt

    # 批量检测 + F1 评估
    python test_edge.py --graph_dir ./data/graphs/cic_ids_2017/ \
                        --checkpoint ./checkpoints/model.pt \
                        --flow_map ./data/hetero_graphs/cic_ids_2017/flow_map.json \
                        --window_index ./data/window_index/cic_ids_2017_windows.csv

    # 指定 val 百分位阈值（不搜索）
    python test_edge.py --graph_dir ... --splits ... --val_percentile 90
"""

import csv
import json
import os
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import argparse
import numpy as np
import torch

from anomaly_detection import EdgeAttribution, NodeAnomalyEvaluator
from model import DHGMN
from graph_builder import FeatureNormalizer

warnings.filterwarnings("ignore")

# 边类型
RELATION_NAMES = {0: "outbound", 1: "inbound", 2: "internal", 3: "dns", 4: "use"}
# 有流标签的边类型（IP ↔ IP 的流量才有标签）
FLOW_EDGE_TYPES = {0, 1, 2}


# ======================== 标签加载 ========================

def load_flow_map(flow_map_path: str) -> Dict[str, Dict[Tuple[str, str], int]]:
    """
    加载 flow_map.json，返回 {window_id: {(src_ip, dst_ip): label}} 格式。

    flow_map.json 由 build_flow_map.py 生成，保存在 data/hetero_graphs/{dataset}/flow_map.json
    格式为 {window_id: [[src_ip, dst_ip, label], ...]}
    """
    flow_map = {}
    if not flow_map_path or not os.path.exists(flow_map_path):
        return flow_map

    with open(flow_map_path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    for wid, flows in raw.items():
        lookup = {}
        for entry in flows:
            src_ip, dst_ip, label = entry[0], entry[1], int(entry[2])
            lookup[(src_ip, dst_ip)] = label
        flow_map[wid] = lookup

    n_flows = sum(len(v) for v in flow_map.values())
    print(f"[Flow Map] Loaded {len(flow_map)} windows, {n_flows} flows from {flow_map_path}")
    return flow_map


def load_window_labels(window_index_csv: str) -> Dict[str, int]:
    """
    从 window_index CSV 加载窗口级标签。

    CSV 格式: window_id, flow_count_total, flow_count_malicious, label, ...
    返回: {window_id_str: label (0/1)}
    """
    window_labels = {}
    if not window_index_csv or not os.path.exists(window_index_csv):
        return window_labels

    with open(window_index_csv, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            wid = row["window_id"].strip()
            label = int(row.get("label", 0))
            window_labels[wid] = label

    print(f"[Window Labels] Loaded {len(window_labels)} window labels from {window_index_csv}")
    return window_labels


def compute_edge_metrics(
    edge_scores: np.ndarray,
    edge_labels: np.ndarray,
    threshold: Optional[float] = None,
    threshold_percentile: float = 95.0,
) -> Dict:
    """
    计算边级检测的评估指标。

    只使用 label != -1（即有标签）的边进行计算，dns/use 等无标签边不参与评估。
    """
    edge_scores = np.asarray(edge_scores)
    edge_labels = np.asarray(edge_labels)

    known_mask = edge_labels != -1
    valid_scores = edge_scores[known_mask]
    valid_labels = edge_labels[known_mask]

    if len(valid_scores) == 0:
        return {
            "precision": 0.0, "recall": 0.0, "f1": 0.0, "accuracy": 0.0,
            "threshold": 0.0, "tp": 0, "fp": 0, "fn": 0, "tn": 0,
            "num_edges": len(edge_scores), "num_labeled": 0, "num_unlabeled": int((~known_mask).sum()),
            "num_positive": 0, "num_negative": 0,
            "auc": 0.0, "fpr_at_95tpr": -1.0,
        }

    if threshold is None:
        # threshold = float(np.percentile(valid_scores, threshold_percentile))
        threshold = float(np.percentile(valid_scores[valid_labels==0], threshold_percentile))

    preds = (valid_scores > threshold).astype(int)
    labels = valid_labels.astype(int)

    tp = int(np.sum((preds == 1) & (labels == 1)))
    fp = int(np.sum((preds == 1) & (labels == 0)))
    fn = int(np.sum((preds == 0) & (labels == 1)))
    tn = int(np.sum((preds == 0) & (labels == 0)))

    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    acc = (tp + tn) / len(labels) if len(labels) > 0 else 0.0

    # AUC
    try:
        from sklearn.metrics import roc_auc_score
        auc = roc_auc_score(labels, valid_scores)
    except Exception:
        auc = 0.0

    # FPR@95%TPR: ROC 曲线上 TPR=95% 时对应的 FPR
    fpr_at_95tpr = -1.0
    try:
        from sklearn.metrics import roc_curve
        fpr, tpr, _ = roc_curve(labels, valid_scores)
        mask = tpr >= 0.95
        if mask.any():
            idx = np.where(mask)[0][0]
            fpr_at_95tpr = round(float(fpr[idx]), 4)
    except Exception:
        pass

    return {
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "accuracy": round(acc, 4),
        "threshold": round(threshold, 6),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "num_edges": len(edge_scores),
        "num_labeled": len(valid_scores),
        "num_unlabeled": int((~known_mask).sum()),
        "num_positive": int(labels.sum()),
        "num_negative": int((1 - labels).sum()),
        "auc": round(auc, 4),
        "fpr_at_95tpr": fpr_at_95tpr,
    }


# ======================== 主检测器 ========================

class HeteroGraphEdgeDetector:
    """
    对已构建好的异构图进行边级异常检测。
    """

    def __init__(
        self,
        config: dict,
        checkpoint_path: Optional[str] = None,
        normalizer_path: Optional[str] = None,
        scaler_path: Optional[str] = None,     # <-- 新增
        device: str = "cpu",
        top_k_edges: int = 10,
        flow_map: Optional[Dict] = None,
    ):
        self.device = torch.device(device)
        self.top_k_edges = top_k_edges
        self.normalizer = None
        self.flow_map = flow_map or {}
        self.scaler = None

        # 1. 加载 checkpoint
        checkpoint = None
        normalizer_state = None
        if checkpoint_path and os.path.exists(checkpoint_path):
            checkpoint = torch.load(checkpoint_path, map_location=self.device)
            saved_config = checkpoint.get("config")
            if saved_config is not None:
                config.update(saved_config)
            normalizer_state = checkpoint.get("normalizer")
            print(f"[OK] Checkpoint loaded from {checkpoint_path}")
        else:
            print(f"[Warning] Checkpoint not found: {checkpoint_path}. Using randomly initialized model.")

        self.config = config
        self.model = DHGMN(config).to(self.device)
        self.evaluator = EdgeAttribution(self.model, device=self.device)

        # 2. 加载 scaler
        if scaler_path and os.path.exists(scaler_path):
            scaler_data = np.load(scaler_path)
            self.scaler = (scaler_data['mean'], scaler_data['std'])
            print(f"[OK] Scaler loaded from {scaler_path}")
        else:
            print("[Warning] No scaler, input data will NOT be normalized.")
        # 加载 normalizer
        if normalizer_state is not None:
            self.normalizer = FeatureNormalizer.from_state_dict(normalizer_state)
            print("[OK] Normalizer loaded from checkpoint state dict.")
        elif normalizer_path and os.path.exists(normalizer_path):
            self.normalizer = FeatureNormalizer.load(normalizer_path)
            print(f"[OK] Normalizer loaded from {normalizer_path}")

        # 3. 加载模型权重
        if checkpoint is not None:
            state_dict = checkpoint.get("model_state_dict", checkpoint)
            state_dict = {k.replace("module.", ""): v for k, v in state_dict.items()}
            try:
                self.model.load_state_dict(state_dict, strict=False)
                print("[OK] Model weights loaded.")
            except Exception as e:
                print(f"[Warning] Partial load: {e}")

        self.model.eval()

    def preprocess_graph(self, data) -> Tuple:
        """预处理图数据: 移动设备、对齐维度、标准化。"""
        data = data.to(self.device)

        x = data.x
        edge_index = data.edge_index
        edge_type = getattr(data, "edge_type", None)
        seq_data = getattr(data, "seq_data", None)
        node_ids = getattr(data, "node_ids", None)

        if edge_type is None:
            edge_type = torch.zeros(edge_index.size(1), dtype=torch.long, device=self.device)
            print("[Warning] edge_type not found, defaulting to all zeros (outbound).")

        if seq_data is None:
            seq_data = []
            print("[Warning] seq_data not found, using empty sequence data.")

        expected_dim = self.config.get("node_input_dim", 96)
        if x.size(1) != expected_dim:
            if x.size(1) < expected_dim:
                pad = torch.zeros(x.size(0), expected_dim - x.size(1), device=self.device)
                x = torch.cat([x, pad], dim=1)
            else:
                x = x[:, :expected_dim]

        # Z-score 标准化
        if self.scaler is not None:
            mean, std = self.scaler
            mean_t = torch.tensor(mean, dtype=torch.float32, device=self.device)
            std_t = torch.tensor(std, dtype=torch.float32, device=self.device)
            x = (x - mean_t) / std_t

        return x, edge_index, edge_type, seq_data, node_ids

    def _get_edge_label(self, src_id: str, dst_id: str, e_type: int,
                        graph_stem: str, window_label: Optional[int]) -> int:
        """
        获取边的真实标签。

        优先级:
          1. flow_map 精确匹配 (src_id, dst_id) → 标签
          2. 回退到窗口级标签（仅对 flow 边）
          3. 无标签 → -1
        """
        if e_type not in FLOW_EDGE_TYPES:
            return -1  # dns/use 边没有流标签

        # 精确匹配 flow_map
        if self.flow_map:
            win_flows = self.flow_map.get(graph_stem, {})
            label = win_flows.get((src_id, dst_id), -1)
            if label != -1:
                return label

        # 回退到窗口标签
        if window_label is not None:
            return window_label

        return -1

    def detect_edge_anomalies(
        self,
        graph_path: str,
        output_json: Optional[str] = None,
    ) -> Dict:
        """对单个异构图进行边级异常检测。"""

        data = torch.load(graph_path, map_location=self.device, weights_only=False)

        x, edge_index, edge_type, seq_data, node_ids = self.preprocess_graph(data)

        if x.numel() == 0 or edge_index.numel() == 0:
            return self._empty_result(graph_path)

        if node_ids is None:
            node_ids = [f"node_{i}" for i in range(x.size(0))]

        num_nodes = x.size(0)
        num_edges = edge_index.size(1)
        graph_stem = Path(graph_path).stem

        # 对所有边计算异常分数
        edge_scores = self.evaluator.score_all_edges(
            x, edge_index, edge_type, seq_data
        )

        # 整理结果
        edge_results = []
        for edge_idx in range(min(len(edge_scores), num_edges)):
            src = int(edge_index[0, edge_idx])
            dst = int(edge_index[1, edge_idx])
            e_type = int(edge_type[edge_idx].item()) if edge_type is not None else -1
            score = float(edge_scores[edge_idx])

            src_id = node_ids[src] if src < len(node_ids) else str(src)
            dst_id = node_ids[dst] if dst < len(node_ids) else str(dst)

            gt_label = -1
            if e_type in FLOW_EDGE_TYPES and self.flow_map:
                win_flows = self.flow_map.get(graph_stem, {})
                gt_label = win_flows.get((src_id, dst_id), -1)

            edge_results.append({
                "src_node": src_id,
                "dst_node": dst_id,
                "src_idx": src,
                "dst_idx": dst,
                "edge_idx": edge_idx,
                "edge_type": e_type,
                "edge_type_name": RELATION_NAMES.get(e_type, str(e_type)),
                "contribution_score": score,
                "ground_truth_label": gt_label,
            })

        result = {
            "graph_path": graph_path,
            "num_nodes": num_nodes,
            "num_edges": num_edges,
            "num_anomalous_nodes": 0,
            "node_results": [],
            "edge_results": edge_results,
            "edge_anomaly_threshold": 0.0,
            "num_anomalous_edges": 0,
        }

        if output_json:
            self._save_json(result, output_json, graph_path)

        return result

    def batch_detect(
        self,
        graph_dir: str,
        output_dir: Optional[str] = None,
        pattern: str = "*.pt",
    ) -> Dict:
        """
        批量处理目录下的所有异构图。
        注意：此方法仅收集边分数，不进行阈值判定。
        阈值搜索由 evaluate_edge_val / evaluate_edge_test 完成。
        """
        graph_paths = sorted(Path(graph_dir).glob(pattern))
        if not graph_paths:
            print(f"[Warning] No graphs found matching '{pattern}' in {graph_dir}")
            return {"results": [], "summary": {}}

        print(f"\nBatch processing {len(graph_paths)} graphs from {graph_dir}")

        all_results = []

        for i, graph_path in enumerate(graph_paths):
            if (i + 1) % max(1, len(graph_paths) // 10) == 0:
                print(f"  Progress: {i + 1}/{len(graph_paths)}")

            json_out = None
            if output_dir:
                os.makedirs(output_dir, exist_ok=True)
                json_out = os.path.join(output_dir, f"{graph_path.stem}_edge_results.json")

            result = self.detect_edge_anomalies(
                str(graph_path),
                output_json=json_out,
            )
            all_results.append(result)

        summary = {
            "total_graphs": len(all_results),
            "total_edges": sum(r["num_edges"] for r in all_results),
            "total_edges_scored": sum(len(r["edge_results"]) for r in all_results),
        }

        self._print_batch_summary(summary)
        return {"results": all_results, "summary": summary}

    def evaluate_edge_val(
        self,
        graph_dir: str,
        window_ids: Optional[Set[str]] = None,
        window_index_csv: Optional[str] = None,
        flow_map: Optional[Dict] = None,
        pattern: str = "*.pt",
        fixed_percentile: Optional[float] = None,
    ) -> Tuple[float, Dict]:
        """
        在验证集上计算边级异常分数，确定阈值。

        Args:
            fixed_percentile: 若指定（如 90），直接用该百分位作为阈值，不搜索。
                              否则搜索 P80-P99 找最佳 F1。
        """
        if flow_map is not None:
            self.flow_map = flow_map
        window_labels = load_window_labels(window_index_csv) if window_index_csv else {}
        # 用 window_ids 过滤
        all_paths = sorted(Path(graph_dir).glob(pattern))
        if window_ids:
            graph_paths = [p for p in all_paths if p.stem in window_ids]
        else:
            graph_paths = all_paths
        if not graph_paths:
            print("[Warning] No validation graphs found.")
            return 0.0, {}

        print(f"\n{'=' * 60}")
        print(f"Edge-level VALIDATION — {len(graph_paths)} graphs")
        print(f"{'=' * 60}")

        all_edge_scores = []
        all_edge_labels = []

        for i, graph_path in enumerate(graph_paths):
            if (i + 1) % max(1, len(graph_paths) // 20) == 0:
                print(f"  Val [{i + 1}/{len(graph_paths)}]")

            result = self.detect_edge_anomalies(str(graph_path))

            for edge in result.get("edge_results", []):
                all_edge_scores.append(edge["contribution_score"])
                all_edge_labels.append(edge.get("ground_truth_label", -1))

        scores_arr = np.array(all_edge_scores)
        labels_arr = np.array(all_edge_labels)

        if len(scores_arr) == 0:
            print("[Warning] No edge scores collected from validation set.")
            return 0.0, {}

        # === 确定阈值 ===

        best_f1, best_thresh, best_pct_or_conf, best_metrics = 0.0, 0.0, "none", None

        if fixed_percentile is not None:
            # 直接用指定百分位（不搜索）
            best_metrics = compute_edge_metrics(
                scores_arr, labels_arr, threshold_percentile=float(fixed_percentile))
            best_f1 = best_metrics["f1"]
            best_thresh = best_metrics["threshold"]
            best_pct_or_conf = f"P{fixed_percentile} (fixed)"
        else:
            # 搜索最佳百分位：P80-P99
            for pct in range(80, 100):
                m = compute_edge_metrics(scores_arr, labels_arr, threshold_percentile=float(pct))
                if m["f1"] > best_f1:
                    best_f1 = m["f1"]
                    best_thresh = m["threshold"]
                    best_pct_or_conf = f"P{pct}"
                    best_metrics = m

        # 2. GPD 极值阈值：参考 NodeAnomalyEvaluator.gpd_threshold
        #    用所有边分数拟合 GPD，取不同置信度 [0.90, 0.95, 0.98, 0.99, 0.995, 0.999]
        # from scipy.stats import genpareto

        # edge_scores_list = scores_arr.tolist()
        # if len(edge_scores_list) >= 10:
        #     for confidence in [0.90, 0.95, 0.98, 0.99, 0.995, 0.999]:
        #         try:
        #             scores_np = np.asarray(edge_scores_list, dtype=np.float32)
        #             base_th = np.quantile(scores_np, 0.9)
        #             exceed = scores_np[scores_np > base_th] - base_th
        #             if len(exceed) < 3:
        #                 continue
        #             shape, _, scale = genpareto.fit(exceed, floc=0)
        #             n = len(scores_np)
        #             n_u = len(exceed)
        #             tail_prob = (n / n_u) * (1 - confidence)
        #             if not (0 < tail_prob < 1):
        #                 continue
        #             gpd_th = base_th + genpareto.ppf(tail_prob, shape, loc=0, scale=scale)
        #             if not np.isfinite(gpd_th):
        #                 continue
        #             m = compute_edge_metrics(scores_arr, labels_arr, threshold=float(gpd_th))
        #             if m["f1"] > best_f1:
        #                 best_f1 = m["f1"]
        #                 best_thresh = m["threshold"]
        #                 best_pct_or_conf = f"GPD confidence={confidence}"
        #                 best_metrics = m
        #         except Exception:
        #             continue

        print(f"\n  [Val Threshold] {best_pct_or_conf} → thresh={best_thresh:.6f}, F1={best_f1:.4f}")
        if best_metrics:
            print(f"    TP={best_metrics['tp']}  FP={best_metrics['fp']}  FN={best_metrics['fn']}  TN={best_metrics['tn']}")
            print(f"    Prec={best_metrics['precision']:.4f}  Rec={best_metrics['recall']:.4f}")
            if best_metrics.get('auc', 0) > 0:
                print(f"    AUC={best_metrics['auc']:.4f}  FPR@95%TPR={best_metrics.get('fpr_at_95tpr', -1):.4f}")

        return best_thresh, best_metrics

    def evaluate_edge_test(
        self,
        graph_dir: str,
        threshold: float,
        window_ids: Optional[Set[str]] = None,
        window_index_csv: Optional[str] = None,
        flow_map: Optional[Dict] = None,
        pattern: str = "*.pt",
    ) -> Dict:
        """
        在测试集上用 val 找到的固定阈值做边级异常检测评估。

        Args:
            threshold: val 集搜到的最佳阈值

        Returns:
            metrics_dict, 包含两个评估结果：
              - fixed_threshold_metrics: 用 val 阈值
              - gpd_threshold_metrics: 用 GPD 极值阈值（仅参考）
        """
        if flow_map is not None:
            self.flow_map = flow_map

        window_labels = load_window_labels(window_index_csv) if window_index_csv else {}
        all_paths = sorted(Path(graph_dir).glob(pattern))
        if window_ids:
            graph_paths = [p for p in all_paths if p.stem in window_ids]
        else:
            graph_paths = all_paths
        if not graph_paths:
            print("[Warning] No test graphs found.")
            return {}

        print(f"\n{'=' * 60}")
        print(f"Edge-level TEST — {len(graph_paths)} graphs, threshold={threshold:.6f}")
        print(f"{'=' * 60}")

        all_edge_scores = []
        all_edge_labels = []

        for i, graph_path in enumerate(graph_paths):
            if (i + 1) % max(1, len(graph_paths) // 20) == 0:
                print(f"  Test [{i + 1}/{len(graph_paths)}]")

            result = self.detect_edge_anomalies(str(graph_path))

            for edge in result.get("edge_results", []):
                all_edge_scores.append(edge["contribution_score"])
                all_edge_labels.append(edge.get("ground_truth_label", -1))

        scores_arr = np.array(all_edge_scores)
        labels_arr = np.array(all_edge_labels)

        if len(scores_arr) == 0:
            print("[Warning] No edge scores collected.")
            return {}

        # 1. 用 val 的固定阈值
        fixed_metrics = compute_edge_metrics(scores_arr, labels_arr, threshold=threshold)

        # 2. 用 GPD 极值阈值（仅参考，不用作最终判定）
        gpd_metrics = None
        # from scipy.stats import genpareto
        # try:
        #     scores_np = scores_arr.astype(np.float32)
        #     base_th = np.quantile(scores_np, 0.9)
        #     exceed = scores_np[scores_np > base_th] - base_th
        #     if len(exceed) >= 3:
        #         shape, _, scale = genpareto.fit(exceed, floc=0)
        #         n = len(scores_np)
        #         n_u = len(exceed)
        #         # 取 confidence=0.99 作为极值阈值
        #         confidence = 0.99
        #         tail_prob = (n / n_u) * (1 - confidence)
        #         if 0 < tail_prob < 1:
        #             gpd_th = float(base_th + genpareto.ppf(tail_prob, shape, loc=0, scale=scale))
        #             if np.isfinite(gpd_th):
        #                 gpd_metrics = compute_edge_metrics(scores_arr, labels_arr, threshold=gpd_th)
        # except Exception:
        #     pass

        print(f"\n  [Test Results]")
        print(f"    Fixed threshold ({threshold:.6f}):")
        print(f"      Labeled edges: {fixed_metrics['num_labeled']}/{fixed_metrics['num_edges']}")
        print(f"      TP={fixed_metrics['tp']}  FP={fixed_metrics['fp']}  FN={fixed_metrics['fn']}  TN={fixed_metrics['tn']}")
        print(f"      Prec={fixed_metrics['precision']:.4f}  Rec={fixed_metrics['recall']:.4f}  F1={fixed_metrics['f1']:.4f}")
        if fixed_metrics.get('auc', 0) > 0:
            print(f"      AUC={fixed_metrics['auc']:.4f}  FPR@95%TPR={fixed_metrics.get('fpr_at_95tpr', -1):.4f}")

        if gpd_metrics:
            print(f"    GPD threshold (confidence=0.99, {gpd_metrics['threshold']:.6f}):")
            print(f"      TP={gpd_metrics['tp']}  FP={gpd_metrics['fp']}  FN={gpd_metrics['fn']}  TN={gpd_metrics['tn']}")
            print(f"      Prec={gpd_metrics['precision']:.4f}  Rec={gpd_metrics['recall']:.4f}  F1={gpd_metrics['f1']:.4f}")

        return {
            "fixed_threshold_metrics": fixed_metrics,
            "gpd_threshold_metrics": gpd_metrics,
        }

    def _empty_result(self, graph_path: str) -> Dict:
        return {
            "graph_path": graph_path,
            "num_nodes": 0, "num_edges": 0,
            "num_anomalous_nodes": 0, "node_results": [],
            "edge_results": [], "edge_anomaly_threshold": 0.0,
            "num_anomalous_edges": 0, "confidence": 0.0,
            "window_label": None,
        }

    def _print_report(self, result: Dict):
        print(f"\n{'=' * 60}")
        print(f"Graph: {os.path.basename(result['graph_path'])}")
        print(f"Nodes: {result['num_nodes']}  |  Edges: {result['num_edges']}")
        if result.get("window_label") is not None:
            print(f"Window Label: {'ANOMALY' if result['window_label'] == 1 else 'NORMAL'}")
        print(f"Anomalous Nodes: {result['num_anomalous_nodes']}/{result['num_nodes']}")
        print(f"Anomalous Edges: {result.get('num_anomalous_edges', 0)}/{len(result['edge_results'])}")
        print(f"{'=' * 60}")

        anomalous_nodes = [ns for ns in result["node_results"] if ns["is_anomaly"]]
        if anomalous_nodes:
            print(f"\nTop Anomalous Nodes:")
            print(f"{'Node ID':<30} {'Recon':>10} {'Entropy':>10} {'Combined':>10} {'Group':>6}")
            print("-" * 70)
            for ns in sorted(anomalous_nodes, key=lambda x: x["combined_score"], reverse=True)[:5]:
                print(
                    f"{ns['node_id']:<30} {ns['recon_score']:>10.4f} "
                    f"{ns['entropy_score']:>10.4f} {ns['combined_score']:>10.4f} "
                    f"{ns['prototype_group']:>6}"
                )

        edges = result["edge_results"]
        if edges:
            print(f"\nTop Suspicious Edges:")
            print(f"{'Source':<25} {'->':>3} {'Destination':<25} {'Score':>12} {'Type':>10} {'GT':>4} {'Ano?':>6}")
            print("-" * 95)
            for edge in edges[:10]:
                gt = edge.get("ground_truth_label", -1)
                gt_str = str(gt) if gt != -1 else "?"
                flag = "YES" if edge.get("is_anomalous_edge", False) else "no"
                print(
                    f"{edge['src_node']:<25} {'->':>3} {edge['dst_node']:<25} "
                    f"{edge['contribution_score']:>12.6f} "
                    f"{edge['edge_type_name']:>10} {gt_str:>4} {flag:>6}"
                )
            if len(edges) > 10:
                print(f"... and {len(edges) - 10} more edges.")
        print()

    def _print_batch_summary(self, summary: Dict):
        print(f"\n{'=' * 60}")
        print(f"BATCH SUMMARY")
        print(f"{'=' * 60}")
        print(f"Graphs processed     : {summary['total_graphs']}")
        print(f"Total edges          : {summary['total_edges']}")
        print(f"Edges scored         : {summary['total_edges_scored']}")

        for key in sorted(summary.keys()):
            if key.startswith("edges_type_"):
                etype = key.replace("edges_type_", "")
                print(f"  {etype:>12} edges: {summary[key]}")

        if "edge_metrics" in summary:
            m = summary["edge_metrics"]
            print(f"\nAll Edges Metrics (labeled: {m['num_labeled']}/{m['num_edges']}):")
            print(f"  Precision: {m['precision']:.4f}")
            print(f"  Recall   : {m['recall']:.4f}")
            print(f"  F1       : {m['f1']:.4f}")
            print(f"  Accuracy : {m['accuracy']:.4f}")
            print(f"  TP={m['tp']}  FP={m['fp']}  FN={m['fn']}  TN={m['tn']}")

        if "flow_edge_metrics" in summary:
            m = summary["flow_edge_metrics"]
            print(f"\nFlow Edges Only (type 0/1/2, labeled: {m['num_labeled']}/{m['num_edges']}):")
            print(f"  Precision: {m['precision']:.4f}")
            print(f"  Recall   : {m['recall']:.4f}")
            print(f"  F1       : {m['f1']:.4f}")

        if "best_f1_metrics" in summary:
            bm = summary["best_f1_metrics"]
            print(f"\nBest F1@threshold={bm['threshold']:.6f}:")
            print(f"  F1={bm['f1']:.4f}  Prec={bm['precision']:.4f}  Rec={bm['recall']:.4f}")

    def _save_json(self, result: Dict, output_json: str, graph_path: str):
        if os.path.isdir(output_json):
            os.makedirs(output_json, exist_ok=True)
            output_json = os.path.join(output_json, f"{Path(graph_path).stem}_edge_results.json")

        def serialize(obj):
            if isinstance(obj, (np.integer,)):
                return int(obj)
            if isinstance(obj, (np.floating,)):
                return float(obj)
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            if isinstance(obj, set):
                return list(obj)
            if isinstance(obj, torch.Tensor):
                return obj.tolist()
            return obj

        with open(output_json, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, ensure_ascii=False, default=serialize)
        print(f"  [Saved] -> {output_json}")


def get_default_config() -> dict:
    return {
        "node_input_dim": 96, "sf_dim": 32,
        "tf_flow_dim": 4, "tf_w_dim": 3,
        "hidden_dim": 64, "edge_feat_dim": 64,
        "num_relations": 5, "num_prototypes": 32,
        "temperature": 0.1, "lambda_sep": 0.1,
    }


# ======================== CLI ========================

def main():
    parser = argparse.ArgumentParser(
        description="DHGMN Edge-level Anomaly Detection on Heterogeneous Graphs"
    )
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument("--graph", type=str, help="Path to a single heterograph .pt file")
    input_group.add_argument("--graph_dir", type=str, help="Directory containing heterograph .pt files")

    parser.add_argument("--checkpoint", type=str, default=None, help="Model checkpoint (.pt)")
    parser.add_argument("--normalizer", type=str, default=None, help="FeatureNormalizer .pkl")
    parser.add_argument("--scaler", type=str, default=None,
                        help="Path to scaler.npz (mean/std for Z-score normalization)")

    parser.add_argument("--flow_map", type=str, default=None,
                        help="Path to flow_map.json (precise (src_ip,dst_ip)→label mapping)")
    parser.add_argument("--window_index", type=str, default=None,
                        help="Path to window_index CSV")

    # val/test 评估模式
    parser.add_argument("--splits", type=str, default=None,
                        help="Path to splits JSON (enables val→threshold→test evaluation)")
    parser.add_argument("--val_dir", type=str, default=None,
                        help="Override validation graph directory")
    parser.add_argument("--test_dir", type=str, default=None,
                        help="Override test graph directory")

    parser.add_argument("--output", type=str, default=None,
                        help="Output JSON (single) or directory (batch)")
    parser.add_argument("--device", type=str, default="cpu", help="Device: 'cpu' or 'cuda'")
    parser.add_argument("--val_percentile", type=float, default=None,
                        help="Specify val percentile threshold (e.g. 90). "
                             "If not set, searches P80-P99 for best F1.")

    args = parser.parse_args()

    print("=" * 60)
    print("DHGMN — Edge-level Anomaly Detection")
    print("=" * 60)
    print(f"Checkpoint : {args.checkpoint or '(random init)'}")
    print(f"Normalizer : {args.normalizer or '(none)'}")
    print(f"Device     : {args.device}")
    if args.splits:
        print(f"Splits     : {args.splits}")
    if args.flow_map:
        print(f"Flow Map   : {args.flow_map}")
    if args.window_index:
        print(f"Win Index  : {args.window_index}")
    if args.val_percentile is not None:
        print(f"Val Percentile: {args.val_percentile} (fixed, no search)")
    print("=" * 60)

    flow_map = load_flow_map(args.flow_map) if args.flow_map else {}

    config = get_default_config()
    detector = HeteroGraphEdgeDetector(
        config=config,
        checkpoint_path=args.checkpoint,
        normalizer_path=args.normalizer,
        scaler_path=args.scaler,
        device=args.device,
        flow_map=flow_map,
    )

    # ---- 模式 1：单图检测 ----
    if args.graph:
        result = detector.detect_edge_anomalies(
            args.graph,
            output_json=args.output,
        )
        # 打印边分数分布统计
        scores = [e["contribution_score"] for e in result.get("edge_results", [])]
        if scores:
            print(f"\nScore distribution: min={np.min(scores):.6f}, "
                  f"max={np.max(scores):.6f}, mean={np.mean(scores):.6f}")
            for pct in [50, 80, 90, 95, 99]:
                print(f"  P{pct}: {np.percentile(scores, pct):.6f}")
        return

    # ---- 模式 2：val→threshold→test 评估 ----
    if args.splits:
        if not os.path.exists(args.splits):
            print(f"[Error] Splits file not found: {args.splits}")
            return

        with open(args.splits, "r") as f:
            splits = json.load(f)

        base_graph_dir = args.graph_dir
        val_dir = args.val_dir or base_graph_dir
        test_dir = args.test_dir or base_graph_dir

        val_windows = set(splits.get("val_windows", []))
        test_windows = set(splits.get("test_windows", []))
        print(f"\n  Val windows: {len(val_windows)}")
        print(f"  Test windows: {len(test_windows)}")

        # STEP 1: val 确定阈值
        print(f"\n{'=' * 60}")
        print("STEP 1: Validation — Determine Edge Threshold")
        print(f"{'=' * 60}")

        best_thresh, val_metrics = detector.evaluate_edge_val(
            graph_dir=val_dir,
            window_ids=val_windows,
            window_index_csv=args.window_index,
            flow_map=flow_map,
            fixed_percentile=args.val_percentile,
        )

        # if best_thresh == 0.0:
        #     print("[Error] Failed to find valid threshold from validation set.")
        #     return

        # STEP 2: test 用固定阈值评估
        print(f"\n{'=' * 60}")
        print(f"STEP 2: Test — Evaluate with threshold={best_thresh:.6f}")
        print(f"{'=' * 60}")

        test_metrics = detector.evaluate_edge_test(
            graph_dir=test_dir,
            threshold=best_thresh,
            window_ids=test_windows,
            window_index_csv=args.window_index,
            flow_map=flow_map,
        )

        # 汇总
        summary = {
            "val_threshold": best_thresh,
            "val_metrics": val_metrics,
            "test_metrics": test_metrics,
        }

        print(f"\n{'=' * 60}")
        print("FINAL RESULT")
        print(f"{'=' * 60}")
        print(f"Threshold (from val): {best_thresh:.6f}")

        fixed_m = test_metrics.get("fixed_threshold_metrics", {})
        if fixed_m:
            print(f"\n  Test (fixed threshold):")
            print(f"    Labeled edges: {fixed_m.get('num_labeled', '?')}/{fixed_m.get('num_edges', '?')}")
            print(f"    F1  : {fixed_m['f1']:.4f}")
            print(f"    Prec: {fixed_m['precision']:.4f}")
            print(f"    Rec : {fixed_m['recall']:.4f}")
            print(f"    Acc : {fixed_m['accuracy']:.4f}")
            print(f"    AUC : {fixed_m.get('auc', 'N/A')}")
            print(f"    FPR@95%TPR: {fixed_m.get('fpr_at_95tpr', 'N/A')}")

        gpd_m = test_metrics.get("gpd_threshold_metrics")
        if gpd_m:
            print(f"\n  Test (GPD threshold, reference):")
            print(f"    Threshold: {gpd_m['threshold']:.6f}")
            print(f"    F1  : {gpd_m['f1']:.4f}")
            print(f"    Prec: {gpd_m['precision']:.4f}")
            print(f"    Rec : {gpd_m['recall']:.4f}")

        if args.output:
            output_path = args.output
            if os.path.isdir(output_path):
                output_path = os.path.join(output_path, "val_test_summary.json")
            with open(output_path, "w", encoding="utf-8") as f:
                json.dump(summary, f, indent=2)
            print(f"\n[Saved] -> {output_path}")
        return

    # ---- 模式 3：普通批量检测 ----
    if args.graph_dir:
        output_dir = args.output
        if output_dir and os.path.isfile(output_dir):
            output_dir = os.path.dirname(output_dir)

        detector.batch_detect(
            graph_dir=args.graph_dir,
            output_dir=output_dir,
        )


# CUDA_VISIBLE_DEVICES=6 python test_edge.py \
#   --graph_dir /app/data/hetero_graphs/ustc_tfc2016/ \
#   --checkpoint "checkpoints/ustc_tfc2016_fold0_best.pt" \
#   --splits /app/data/splits/ustc_tfc2016_splits.json \
#   --scaler /app/data/metadata/ustc_tfc2016_scaler.npz \
#   --flow_map /app/data/hetero_graphs/ustc_tfc2016/flow_map.json \
#   --window_index /app/data/window_index/ustc_tfc2016_windows.csv \
#   --device cuda \
#   --val_percentile 99.5 \
#   --output output/ustc_test
# ============================================================
# FINAL RESULT (99.5% on all val)
# ============================================================
# Threshold (from val): 0.487735

#   Test (fixed threshold):
#     Labeled edges: 41479/52353
#     F1  : 0.9522
#     Prec: 0.9087
#     Rec : 1.0000
#     Acc : 0.9901
#     AUC : 1.0
#     FPR@95%TPR: 0.0
# ============================================================
# FINAL RESULT (90% on all val)
# ============================================================
# Threshold (from val): 1.102876
#   Test (fixed threshold):
#     Labeled edges: 41479/52353
#     F1  : 0.9841
#     Prec: 0.9686
#     Rec : 1.0000
#     Acc : 0.9968
#     AUC : 1.0
#     FPR@95%TPR: 0.0

# CUDA_VISIBLE_DEVICES=6 python test_edge.py \
#   --graph_dir /app/data/hetero_graphs/cic_ids_2017/ \
#   --checkpoint "checkpoints/cic_ids_2017_fold0_best.pt" \
#   --scaler /app/data/metadata/cic_ids_2017_scaler.npz \
#   --splits /app/data/splits/cic_ids_2017_splits.json \
#   --flow_map /app/data/hetero_graphs/cic_ids_2017/flow_map.json \
#   --window_index /app/data/window_index/cic_ids_2017_windows.csv \
#   --device cuda \
#   --val_percentile 95 \
#   --output output/cic_ids_test
# ============================================================
# FINAL RESULT (95% on normal val)
# ============================================================
# Threshold (from val): 1.951730

#   Test (fixed threshold):
#     Labeled edges: 215627/447200
#     F1  : 0.7580
#     Prec: 0.6271
#     Rec : 0.9581
#     Acc : 0.9551
#     AUC : 0.9789
#     FPR@95%TPR: 0.0212
# ============================================================
# FINAL RESULT (90% on all val)
# ============================================================
# Threshold (from val): 2.089793
#   Test (fixed threshold):
#     Labeled edges: 215627/447200
#     F1  : 0.8360
#     Prec: 0.7416
#     Rec : 0.9581
#     Acc : 0.9724
#     AUC : 0.9789
#     FPR@95%TPR: 0.0212
if __name__ == "__main__":
    main()