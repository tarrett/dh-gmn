from typing import Dict, List, Set

import numpy as np
import torch
from scipy.stats import genpareto


class NodeAnomalyEvaluator:
    """Node-level anomaly scoring and dynamic thresholding."""

    @staticmethod
    def compute_scores(z_v, z_hat, w):
        recon_scores = ((z_v - z_hat) ** 2).sum(dim=1)
        w_safe = w.clamp_min(1e-12)
        entropy_scores = -(w_safe * w_safe.log()).sum(dim=1)
        return recon_scores, entropy_scores

    @staticmethod
    def get_prototype_group(w):
        return w.argmax(dim=1)

    @staticmethod
    def gpd_threshold(scores: List[float], confidence=0.995) -> float:
        scores = np.asarray(scores, dtype=np.float32)
        if len(scores) < 5:
            return float(np.quantile(scores, confidence)) if len(scores) > 0 else 0.0
        base_th = np.quantile(scores, 0.9)
        exceed = scores[scores > base_th] - base_th
        if len(exceed) < 3:
            return float(np.quantile(scores, confidence))
        try:
            shape, _, scale = genpareto.fit(exceed, floc=0)
            n = len(scores)
            n_u = len(exceed)
            tail_prob = (n / n_u) * (1 - confidence)
            if not (0 < tail_prob < 1):
                return float(np.quantile(scores, confidence))
            threshold = base_th + genpareto.ppf(tail_prob, shape, loc=0, scale=scale)
            return float(threshold) if np.isfinite(threshold) else float(np.quantile(scores, confidence))
        except Exception:
            return float(np.quantile(scores, confidence))


class EdgeAttribution:
    def __init__(self, model, device='cpu'):
        self.model = model.to(device)
        self.device = device
        self.evaluator = NodeAnomalyEvaluator()

    @torch.no_grad()
    def evaluate_nodes(self, x, edge_index, edge_type, seq_data):
        """Returns (z_v, z_hat, w, recon_scores, entropy_scores)."""
        self.model.eval()
        z_v, z_hat, w = self.model(x, edge_index, edge_type, seq_data)
        recon_scores, entropy_scores = self.evaluator.compute_scores(z_v, z_hat, w)
        return z_v, z_hat, w, recon_scores, entropy_scores

    def detect_anomalous_nodes(self, x, edge_index, edge_type, seq_data,
                               group_history: Dict[int, Dict[str, List[float]]],
                               confidence=0.995):
        """
        Returns:
            anomalous_nodes: Set[int]
            group_thresholds: dict group -> (recon_th, entropy_th)
            updated_history: dict
            node_scores: dict node_idx -> (recon, entropy, group, is_anomaly)
        """
        z_v, z_hat, w, recon_scores, entropy_scores = self.evaluate_nodes(
            x, edge_index, edge_type, seq_data
        )
        groups = self.evaluator.get_prototype_group(w).cpu().numpy()
        updated_history = {
            g: {"recon": list(h["recon"]), "entropy": list(h["entropy"])}
            for g, h in group_history.items()
        }
        anomalous = set()
        group_thresholds = {}
        node_scores = {}

        for group in np.unique(groups):
            mask = groups == group
            cur_recon = recon_scores[mask].cpu().numpy().tolist()
            cur_entropy = entropy_scores[mask].cpu().numpy().tolist()
            hist_recon = group_history.get(group, {}).get("recon", [])
            hist_entropy = group_history.get(group, {}).get("entropy", [])
            recon_base = hist_recon if hist_recon else cur_recon
            entropy_base = hist_entropy if hist_entropy else cur_entropy
            recon_th = self.evaluator.gpd_threshold(recon_base, confidence)
            entropy_th = self.evaluator.gpd_threshold(entropy_base, confidence)
            group_thresholds[group] = (recon_th, entropy_th)

            group_indices = np.where(mask)[0]
            for global_idx, recon, entropy in zip(group_indices, cur_recon, cur_entropy):
                is_anomaly = (recon > recon_th) or (entropy > entropy_th)
                if is_anomaly:
                    anomalous.add(int(global_idx))
                node_scores[int(global_idx)] = (recon, entropy, int(group), is_anomaly)

            if group not in updated_history:
                updated_history[group] = {"recon": [], "entropy": []}
            updated_history[group]["recon"].extend(cur_recon)
            updated_history[group]["entropy"].extend(cur_entropy)

        return anomalous, group_thresholds, updated_history, node_scores

    def attribute_edges(self, x, edge_index, edge_type, seq_data,
                        anomalous_nodes: Set[int], top_k=10):
        """
        Compute contribution for edges entering anomalous nodes.

        contribution(u, v) =
            max(0, loss_v - loss_u) * normalized_attention(u, v) *
            || d loss_v / d edge_embedding_uv ||_2

        The attention term comes from the second relational-attention layer,
        and the gradient is computed against the shared encoded edge embedding.
        """
        if edge_index.numel() == 0 or not anomalous_nodes:
            return []

        was_training = self.model.training
        self.model.eval()
        contributions = {}

        try:
            for target in anomalous_nodes:
                self.model.zero_grad(set_to_none=True)
                z_v, z_hat, _, edge_emb = self.model.forward_with_edge_embeddings(
                    x, edge_index, edge_type, seq_data
                )
                loss_per_node = ((z_v - z_hat) ** 2).sum(dim=1)
                target_loss = loss_per_node[target]

                grad = torch.autograd.grad(
                    target_loss,
                    edge_emb,
                    retain_graph=False,
                    create_graph=False,
                    allow_unused=True,
                )[0]
                if grad is None:
                    continue

                attention = getattr(self.model.rgcn2, 'last_attention', None)
                if attention is None:
                    raise RuntimeError("RelationalAttentionConv did not expose edge attention weights.")
                if attention.size(0) != edge_index.size(1):
                    raise RuntimeError("Stored edge attention does not match edge_index length.")

                incoming_edges = (edge_index[1] == target).nonzero(as_tuple=True)[0]
                if incoming_edges.numel() == 0:
                    continue

                incoming_attention = attention[incoming_edges].clamp_min(0.0)
                attention_sum = incoming_attention.sum().clamp_min(1e-8)
                target_loss_detached = target_loss.detach()

                for local_pos, edge_tensor in enumerate(incoming_edges):
                    edge_idx = int(edge_tensor.item())
                    source = int(edge_index[0, edge_idx].item())
                    att_weight = incoming_attention[local_pos] / attention_sum
                    grad_norm = grad[edge_idx].norm(p=2)
                    directional = torch.clamp(
                        target_loss_detached - loss_per_node[source].detach(),
                        min=0.0,
                    )
                    score = (directional * att_weight.detach() * grad_norm.detach()).item()
                    key = (source, int(target))
                    contributions[key] = contributions.get(key, 0.0) + score
        finally:
            self.model.train(was_training)

        return sorted(contributions.items(), key=lambda item: item[1], reverse=True)[:top_k]

    def score_all_edges(self, x, edge_index, edge_type, seq_data):
        """
        对所有边计算异常贡献分数（不先筛选异常节点）。

        每条边 (u->v) 的分数：
          contribution(u, v) = max(0, loss_v - loss_u) * attention_weight * grad_norm

        其中：
          - loss_v = ||z_v - z_hat||²  （节点 v 的重建误差）
          - attention_weight = 归一化的 RGCN 注意力权重
          - grad_norm = ||d(Σloss)/d(edge_embedding_uv)||₂

        Returns:
            edge_scores: np.ndarray, shape [E]，每条边的异常分数
        """
        if edge_index.numel() == 0:
            return np.array([])

        was_training = self.model.training
        self.model.eval()

        try:
            self.model.zero_grad(set_to_none=True)
            z_v, z_hat, _, edge_emb = self.model.forward_with_edge_embeddings(
                x, edge_index, edge_type, seq_data
            )
            loss_per_node = ((z_v - z_hat) ** 2).sum(dim=1)  # [N]

            # 对所有节点的 loss 求和，计算每条边嵌入的梯度
            total_loss = loss_per_node.sum()
            grad = torch.autograd.grad(
                total_loss,
                edge_emb,
                retain_graph=False,
                create_graph=False,
                allow_unused=True,
            )[0]
            if grad is None:
                return np.zeros(edge_index.size(1))

            attention = getattr(self.model.rgcn2, 'last_attention', None)
            if attention is None:
                return np.zeros(edge_index.size(1))

            num_edges = edge_index.size(1)
            edge_scores = np.zeros(num_edges)

            for edge_idx in range(num_edges):
                src = int(edge_index[0, edge_idx])
                dst = int(edge_index[1, edge_idx])

                directional = max(0.0, float(loss_per_node[dst].detach() - loss_per_node[src].detach()))
                att_weight = float(attention[edge_idx].clamp_min(0.0).detach())
                grad_norm = float(grad[edge_idx].norm(p=2).detach())

                edge_scores[edge_idx] = directional * att_weight * grad_norm

            return edge_scores

        finally:
            self.model.train(was_training)
