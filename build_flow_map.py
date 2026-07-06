"""
build_flow_map.py — 构建边到流标签的映射 (flow_map.json)

利用 raw_flows/*.csv 和 flow_features/*.csv 的行对应关系，
为每个窗口构建 {window_id: [(src_ip, dst_ip, label), ...]} 的映射。

这个映射用于 test_edge.py 的边级 F1 评估：
  异构图的一条边 (node_src, node_dst) 如果两端都是 IP 地址，
  就去 flow_map 中查找该 (src_ip, dst_ip) 对应的真实标签。

用法:
    python build_flow_map.py --dataset cic_ids_2017
    python build_flow_map.py --dataset ustc_tfc2016
    python build_flow_map.py --dataset cic_dohbrw_2020

输出:
    data/graphs/{dataset}_flow_map.json
    {
        "cic_ids_2017_00000": [
            ["8.254.250.126", "192.168.10.5", 0],
            ...
        ],
        ...
    }
"""

import csv
import sys
csv.field_size_limit(sys.maxsize)
import json
import os
import argparse
from collections import OrderedDict, defaultdict


def build_flow_map(dataset: str, data_dir: str = "data") -> str:
    """构建 flow_map.json，用 dict 收集所有窗口的流后一次性写入。"""
    flow_feat_path = os.path.join(data_dir, "flow_features", f"{dataset}_flow_features.csv")
    raw_flow_path = os.path.join(data_dir, "raw_flows", f"{dataset}_flows.csv")

    if not os.path.exists(flow_feat_path):
        raise FileNotFoundError(f"Flow features not found: {flow_feat_path}")
    if not os.path.exists(raw_flow_path):
        raise FileNotFoundError(f"Raw flows not found: {raw_flow_path}")

    print(f"[1/3] Reading flow features: {flow_feat_path}")
    print(f"[2/3] Reading raw flows: {raw_flow_path}")

    output_dir = os.path.join(data_dir, "hetero_graphs", dataset)
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, "flow_map.json")

    # 用 dict 收集所有窗口的流
    window_flows = defaultdict(list)
    total_rows = 0
    total_mal = 0

    with open(flow_feat_path, "r", encoding="utf-8") as ff, \
         open(raw_flow_path, "r", encoding="utf-8") as rf:

        feat_reader = csv.DictReader(ff)
        raw_reader = csv.DictReader(rf)

        for feat_row, raw_row in zip(feat_reader, raw_reader):
            total_rows += 1
            wid = feat_row["window_id"]
            label = int(raw_row.get("label", 0))
            src_ip = raw_row["src_ip"].strip()
            dst_ip = raw_row["dst_ip"].strip()

            window_flows[wid].append([src_ip, dst_ip, label])
            if label == 1:
                total_mal += 1

            if total_rows % 500000 == 0:
                print(f"  ... processed {total_rows} rows")

    # 一次性写入
    with open(output_path, "w", encoding="utf-8") as out:
        json.dump(window_flows, out, indent=None, ensure_ascii=False)

    file_size_mb = os.path.getsize(output_path) / (1024 * 1024)
    print(f"[3/3] Processed {total_rows} rows ({total_mal} malicious, {file_size_mb:.2f} MB JSON)")
    print(f"  Saved: {output_path}")
    print(f"  Windows: {len(window_flows)}, avg flows/window: {total_rows / len(window_flows):.0f}")

    return output_path


def main():
    parser = argparse.ArgumentParser(description="Build flow_map.json from raw_flows and flow_features")
    parser.add_argument("--dataset", type=str, required=True,
                        choices=["cic_ids_2017", "ustc_tfc2016", "cic_dohbrw_2020"],
                        help="Dataset name")
    parser.add_argument("--data_dir", type=str, default="data",
                        help="Data root directory (default: data)")
    args = parser.parse_args()

    print("=" * 60)
    print(f"Build Flow Map for {args.dataset}")
    print("=" * 60)

    build_flow_map(args.dataset, args.data_dir)

    print("Done!")


if __name__ == "__main__":
    main()
