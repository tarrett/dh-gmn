import os
import tempfile
from pathlib import Path

import torch

from anomaly_detection import EdgeAttribution
from graph_builder import FeatureNormalizer, HeteroGraphBuilder
from model import DHGMN


class DHGMNTester:
    """PCAP -> dynamic heterogeneous graphs -> node scores and edge attribution."""

    def __init__(self, config, checkpoint_path=None, normalizer_path=None, device='cpu', top_k_edges=10):
        self.device = torch.device(device)
        self.top_k_edges = top_k_edges
        checkpoint = None
        normalizer_state = None

        if checkpoint_path and os.path.exists(checkpoint_path):
            checkpoint = torch.load(checkpoint_path, map_location=self.device)
            config = checkpoint.get('config', config)
            normalizer_state = checkpoint.get('normalizer')

        self.config = config
        self.model = DHGMN(config).to(self.device)
        self.evaluator = EdgeAttribution(self.model, device=self.device)
        self.normalizer = None

        if normalizer_state is not None:
            self.normalizer = FeatureNormalizer.from_state_dict(normalizer_state)
        elif normalizer_path:
            self.normalizer = FeatureNormalizer.load(normalizer_path)

        if checkpoint is not None:
            state_dict = checkpoint.get('model_state_dict', checkpoint)
            self.model.load_state_dict(state_dict)
            print(f"[OK] Model loaded from {checkpoint_path}")
        elif checkpoint_path:
            print(f"[Warning] Checkpoint not found: {checkpoint_path}. Using randomly initialized model.")
        self.model.eval()

    def test_pcap(self, pcap_path, confidence=0.995):
        if self.normalizer is None:
            raise ValueError("Inference requires a fitted normalizer from checkpoint or normalizer_path.")

        print(f"[1/4] Building dynamic heterogeneous graphs from {pcap_path}...")
        node_results = []
        edge_results = []
        group_history = {}
        max_history = 60

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            builder = HeteroGraphBuilder(normalizer=self.normalizer, fit_normalizer=False)
            builder.build_from_pcap(pcap_path)
            builder.save_graphs(str(tmp_dir), "pcap")

            graph_paths = sorted(
                (tmp_dir / "graphs" / "pcap").glob("*.pt"),
                key=lambda p: int(p.stem)
            )
            print(f"      Built {len(graph_paths)} time-window graphs")
            print("[2/4] Running node anomaly detection and edge attribution...")

            for graph_path in graph_paths:
                data = torch.load(graph_path, map_location=self.device, weights_only=False)
                if data.x.numel() == 0:
                    continue

                data = data.to(self.device)
                window_id = int(graph_path.stem)
                seq_data = getattr(data, 'seq_data', [])

                anomalous_nodes, group_thresholds, group_history, node_scores = (
                    self.evaluator.detect_anomalous_nodes(
                        data.x,
                        data.edge_index,
                        data.edge_type,
                        seq_data,
                        group_history,
                        confidence=confidence,
                    )
                )

                for group_id in group_history:
                    group_history[group_id]["recon"] = group_history[group_id]["recon"][-max_history:]
                    group_history[group_id]["entropy"] = group_history[group_id]["entropy"][-max_history:]

                node_ids = getattr(data, 'node_ids', [str(i) for i in range(data.num_nodes)])
                for idx in range(data.num_nodes):
                    recon, entropy, group_id, is_anomaly = node_scores[idx]
                    recon_th, entropy_th = group_thresholds[group_id]
                    node_results.append({
                        'window_id': window_id,
                        'node': node_ids[idx],
                        'recon_score': recon,
                        'entropy_score': entropy,
                        'combined_score': recon + entropy,
                        'recon_threshold': recon_th,
                        'entropy_threshold': entropy_th,
                        'prototype_group': group_id,
                        'is_anomaly': is_anomaly,
                    })

                if anomalous_nodes and seq_data:
                    attributed_edges = self.evaluator.attribute_edges(
                        data.x,
                        data.edge_index,
                        data.edge_type,
                        seq_data,
                        anomalous_nodes,
                        top_k=self.top_k_edges,
                    )
                    for (src, dst), score in attributed_edges:
                        edge_results.append({
                            'window_id': window_id,
                            'src_node': node_ids[src] if src < len(node_ids) else str(src),
                            'dst_node': node_ids[dst] if dst < len(node_ids) else str(dst),
                            'contribution_score': score,
                        })

        self._report_results(node_results, edge_results)
        return node_results, edge_results

    def _report_results(self, node_results, edge_results):
        print("\n[3/4] Reporting node anomalies...")
        anomaly_node_count = sum(1 for r in node_results if r['is_anomaly'])
        print(f"\n{'=' * 60}")
        print(f"Node Detection Result: {anomaly_node_count}/{len(node_results)} anomalous nodes")
        print(f"{'=' * 60}\nTop-10 Suspicious Nodes (by combined score):")
        print(f"{'Node':<30} {'Score':>10} {'R_Thr':>8} {'E_Thr':>8} {'Group':>6} {'Anomaly':>8}")
        print("-" * 76)
        for row in sorted(node_results, key=lambda x: x['combined_score'], reverse=True)[:10]:
            flag = "YES" if row['is_anomaly'] else "no"
            print(
                f"{row['node']:<30} {row['combined_score']:>10.4f} "
                f"{row['recon_threshold']:>8.4f} {row['entropy_threshold']:>8.4f} "
                f"{row['prototype_group']:>6} {flag:>8}"
            )

        print("\n[4/4] Reporting edge attributions...")
        if not edge_results:
            print("No edge attribution results.")
            return

        for edge in edge_results[:20]:
            print(
                f"Window {edge['window_id']}: {edge['src_node']} -> {edge['dst_node']} "
                f"score={edge['contribution_score']:.6f}"
            )
        if len(edge_results) > 20:
            print(f"... and {len(edge_results) - 20} more edges.")
