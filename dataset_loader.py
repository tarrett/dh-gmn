import os
import torch
from torch.utils.data import Dataset

class DHGMNDataset(Dataset):
    """
    加载动态异构图数据（内嵌时序序列）。
    目录结构：
        base_dir/graphs/{dataset_name}/*.pt   # 每个文件包含完整的图 + seq_data
    """
    def __init__(
        self,
        base_dir,
        dataset_name,
        split='train',
        split_ratios=(0.6, 0.2, 0.2), fold_id=0
    ):
        super().__init__()
        self.base_dir = base_dir
        self.dataset_name = dataset_name
        self.split = split

        graph_dir = os.path.join(base_dir, 'hetero_graphs', dataset_name)
        all_files = sorted(
            [f for f in os.listdir(graph_dir) if f.endswith('.pt')],
            key=lambda x: int(x.replace('.pt', ''))
        )
        all_ids = [int(f.replace('.pt', '')) for f in all_files]

        # 按时间顺序简单划分
        n = len(all_ids)
        train_end = max(1, int(n * split_ratios[0])) if n > 0 else 0
        val_end = train_end + int(n * split_ratios[1])
        val_end = min(val_end, n)
        if split == 'train':
            window_ids = all_ids[:train_end]
        elif split == 'val':
            window_ids = all_ids[train_end:val_end]
        else:
            window_ids = all_ids[val_end:]

        self.graph_paths = [os.path.join(graph_dir, f"{wid}.pt") for wid in window_ids]
        print(f"[{dataset_name}][{split}] Loaded {len(self.graph_paths)} graphs")

    def __len__(self):
        return len(self.graph_paths)

    def __getitem__(self, idx):
        data = torch.load(self.graph_paths[idx], weights_only=False)
        if not hasattr(data, 'edge_type'):
            raise ValueError(f"Graph {self.graph_paths[idx]} missing 'edge_type'")
        if not hasattr(data, 'seq_data'):
            raise ValueError(f"Graph {self.graph_paths[idx]} missing 'seq_data'")
        if not hasattr(data, 'y'):
            data.y = torch.tensor(0, dtype=torch.long)
        return data

def collate_fn(data_list):
    return data_list
