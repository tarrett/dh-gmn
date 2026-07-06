import os
import pickle
import hashlib
import numpy as np
import torch
from torch_geometric.data import Data
from collections import defaultdict
from typing import Dict, List, Optional, Set, Tuple
from dataclasses import dataclass, field
from scapy.all import rdpcap, IP, TCP, UDP, DNS, Raw

# Try to import TLS parsing; fall back gracefully if unavailable
try:
    from scapy.layers.tls.all import TLS, TLSCertificate, TLS13Certificate
    TLS_AVAILABLE = True
except ImportError:
    TLS_AVAILABLE = False
    print("[Warning] scapy TLS layer not available. Certificate extraction will be skipped.")

TIME_WINDOW_SEC = 600               # 10 minutes
MAX_PACKETS_PER_FLOW = 200          # limit sequence length (T)
TF_FLOW_DIM = 4                     # [direction, size, inter_arrival, tcp_flags]
FLOW_FEATURE_DIM = 32               # per-flow feature dim used for node aggregation
SF_DIM = FLOW_FEATURE_DIM           # edge static feature dim; same 32-dim flow feature
NUM_NODE_TYPES = 4                  # internal_ip, external_ip, domain, certificate
NODE_FEATURE_DIM = FLOW_FEATURE_DIM * 3  # mean/max/std of 32-dim flow features
INTERNAL_NETS = ["10.", "172.16.", "172.17.", "172.18.", "172.19.", "172.20.",
                 "172.21.", "172.22.", "172.23.", "172.24.", "172.25.", "172.26.",
                 "172.27.", "172.28.", "172.29.", "172.30.", "172.31.", "192.168.", "127."]

def is_internal_ip(ip: str) -> bool:
    return any(ip.startswith(prefix) for prefix in INTERNAL_NETS)


def standardize_tensor(values: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    if values.numel() == 0:
        return values
    mean = values.mean(dim=0, keepdim=True)
    std = values.std(dim=0, unbiased=False, keepdim=True).clamp_min(eps)
    return (values - mean) / std


def log_standardize_tensor(values: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return standardize_tensor(torch.log1p(values.clamp_min(0.0)), eps=eps)


@dataclass
class FeatureNormalizer:
    node_mean: torch.Tensor = field(default_factory=lambda: torch.zeros(NODE_FEATURE_DIM))
    node_std: torch.Tensor = field(default_factory=lambda: torch.ones(NODE_FEATURE_DIM))
    sf_mean: torch.Tensor = field(default_factory=lambda: torch.zeros(SF_DIM))
    sf_std: torch.Tensor = field(default_factory=lambda: torch.ones(SF_DIM))
    tf_w_mean: torch.Tensor = field(default_factory=lambda: torch.zeros(3))
    tf_w_std: torch.Tensor = field(default_factory=lambda: torch.ones(3))
    tf_flow_mean: torch.Tensor = field(default_factory=lambda: torch.zeros(TF_FLOW_DIM - 1))
    tf_flow_std: torch.Tensor = field(default_factory=lambda: torch.ones(TF_FLOW_DIM - 1))

    @staticmethod
    def _stats(values: List[torch.Tensor], dim: int):
        if not values:
            return torch.zeros(dim, dtype=torch.float32), torch.ones(dim, dtype=torch.float32)
        mat = torch.cat(values, dim=0).to(torch.float32)
        mean = mat.mean(dim=0)
        std = mat.std(dim=0, unbiased=False).clamp_min(1e-6)
        return mean, std

    @classmethod
    def fit(cls, node_values, sf_values, tf_w_values, tf_flow_values):
        normalizer = cls()
        normalizer.node_mean, normalizer.node_std = cls._stats(node_values, NODE_FEATURE_DIM)
        normalizer.sf_mean, normalizer.sf_std = cls._stats(sf_values, SF_DIM)
        normalizer.tf_w_mean, normalizer.tf_w_std = cls._stats(tf_w_values, 3)
        normalizer.tf_flow_mean, normalizer.tf_flow_std = cls._stats(tf_flow_values, TF_FLOW_DIM - 1)
        return normalizer

    @staticmethod
    def _apply(values: torch.Tensor, mean: torch.Tensor, std: torch.Tensor):
        return (values - mean.to(values.device)) / std.to(values.device)

    def normalize_nodes(self, x: torch.Tensor, node_type: List[int]):
        if x.numel() == 0:
            return x
        ip_mask = torch.tensor([nt in (0, 1) for nt in node_type], dtype=torch.bool, device=x.device)
        if ip_mask.any():
            x = x.clone()
            x[ip_mask] = self._apply(x[ip_mask], self.node_mean, self.node_std)
        return x

    def normalize_seq_data(self, seq_data, edge_type_list):
        norm_seq = [(sf.clone(), tf_flow.clone(), tf_w.clone()) for sf, tf_flow, tf_w in seq_data]
        flow_edge_indices = [i for i, rel in enumerate(edge_type_list) if rel in (0, 1, 2)]
        for edge_idx in flow_edge_indices:
            sf, tf_flow, tf_w = norm_seq[edge_idx]
            sf = self._apply(sf, self.sf_mean, self.sf_std)
            tf_w = self._apply(tf_w, self.tf_w_mean, self.tf_w_std)
            if tf_flow.numel() > 0:
                tf_flow = tf_flow.clone()
                tf_flow[:, 1:] = self._apply(torch.log1p(tf_flow[:, 1:].clamp_min(0.0)),
                                             self.tf_flow_mean, self.tf_flow_std)
            norm_seq[edge_idx] = (sf, tf_flow, tf_w)
        return norm_seq

    def state_dict(self):
        return {
            "node_mean": self.node_mean,
            "node_std": self.node_std,
            "sf_mean": self.sf_mean,
            "sf_std": self.sf_std,
            "tf_w_mean": self.tf_w_mean,
            "tf_w_std": self.tf_w_std,
            "tf_flow_mean": self.tf_flow_mean,
            "tf_flow_std": self.tf_flow_std,
        }

    @classmethod
    def from_state_dict(cls, state):
        normalizer = cls()
        for key, value in state.items():
            setattr(normalizer, key, torch.as_tensor(value, dtype=torch.float32))
        return normalizer

    def save(self, path: str):
        with open(path, "wb") as f:
            pickle.dump(self.state_dict(), f)

    @classmethod
    def load(cls, path: str):
        with open(path, "rb") as f:
            return cls.from_state_dict(pickle.load(f))


def byte_entropy(payload: bytes) -> float:
    if not payload:
        return 0.0
    counts = np.bincount(np.frombuffer(payload, dtype=np.uint8), minlength=256).astype(np.float32)
    probs = counts[counts > 0] / len(payload)
    return float(-(probs * np.log2(probs)).sum())


def sequence_entropy(values: List[int]) -> float:
    if not values:
        return 0.0
    _, counts = np.unique(np.asarray(values, dtype=np.int64), return_counts=True)
    probs = counts.astype(np.float32) / len(values)
    return float(-(probs * np.log2(probs)).sum())


@dataclass(frozen=True)
class FiveTuple:
    src_ip: str
    dst_ip: str
    src_port: int
    dst_port: int
    proto: int

    def reverse(self):
        return FiveTuple(self.dst_ip, self.src_ip, self.dst_port, self.src_port, self.proto)

@dataclass
class PacketRecord:
    ts: float
    direction: int   # 0: src->dst, 1: dst->src
    size: int
    tcp_flags: int
    payload: bytes = b""

class Flow:
    def __init__(self, key: FiveTuple, start_ts: float):
        self.key = key
        self.start_ts = start_ts
        self.end_ts = start_ts
        self.packets: List[PacketRecord] = []
        self.fwd_pkts = 0
        self.fwd_bytes = 0
        self.bwd_pkts = 0
        self.bwd_bytes = 0

        # TLS certificate extraction state
        self.server_data = b""         # reassembled data from server side
        self.cert_fingerprint = None   # SHA-1 hex string or None
        self.tls_version_enc = 0
        self.tls_cipher_count = 0
        self.tls_sni_len = 0
        self.tls_cert_validity = 0.0
        self.tls_self_signed = 0

    def add_packet(self, pkt: PacketRecord):
        self.packets.append(pkt)
        self.end_ts = max(self.end_ts, pkt.ts)
        if pkt.direction == 0:
            self.fwd_pkts += 1
            self.fwd_bytes += pkt.size
        else:
            self.bwd_pkts += 1
            self.bwd_bytes += pkt.size

        # Trim oldest packets if exceeding limit, and update start_ts
        if len(self.packets) > MAX_PACKETS_PER_FLOW:
            self.packets.pop(0)
            self.start_ts = self.packets[0].ts

        # Attempt TLS certificate extraction if available and not yet done
        if TLS_AVAILABLE and self.cert_fingerprint is None and pkt.payload:
            self._update_tls_metadata(pkt.payload)
            # Only interested in packets from server side (port 443)
            if self._is_from_server(pkt):
                self.server_data += pkt.payload
                # Try to extract certificate from accumulated data
                fp = self._try_extract_cert(self.server_data)
                if fp:
                    self.cert_fingerprint = fp
                    # Free memory: we can stop collecting data
                    self.server_data = b""

    @staticmethod
    def _tls_version_to_enc(version) -> int:
        version_map = {
            0x0300: 1,  # SSL 3.0
            0x0301: 2,  # TLS 1.0
            0x0302: 3,  # TLS 1.1
            0x0303: 4,  # TLS 1.2
            0x0304: 5,  # TLS 1.3
        }
        try:
            return version_map.get(int(version), 0)
        except Exception:
            return 0

    def _update_tls_metadata(self, data: bytes):
        if not TLS_AVAILABLE or not data:
            return
        try:
            tls = TLS(data)
        except Exception:
            return

        seen = set()

        def visit(obj):
            if obj is None or id(obj) in seen:
                return
            seen.add(id(obj))

            version = getattr(obj, 'version', None)
            enc = self._tls_version_to_enc(version)
            if enc:
                self.tls_version_enc = max(self.tls_version_enc, enc)

            for attr in ('ciphers', 'cipher_suites'):
                ciphers = getattr(obj, attr, None)
                if isinstance(ciphers, (list, tuple)):
                    self.tls_cipher_count = max(self.tls_cipher_count, len(ciphers))

            for attr in ('servernames', 'servername', 'server_name'):
                value = getattr(obj, attr, None)
                if value is None:
                    continue
                if isinstance(value, (list, tuple)) and value:
                    value = value[0]
                if hasattr(value, 'servername'):
                    value = value.servername
                if isinstance(value, bytes):
                    self.tls_sni_len = max(self.tls_sni_len, len(value))
                elif isinstance(value, str):
                    self.tls_sni_len = max(self.tls_sni_len, len(value))

            if isinstance(obj, (list, tuple)):
                for item in obj:
                    visit(item)
            else:
                for attr in ('msg', 'ext', 'exts', 'payload'):
                    visit(getattr(obj, attr, None))

        visit(tls)

    def _is_from_server(self, pkt: PacketRecord) -> bool:
        """Determine if the packet originated from the server (port 443)."""
        # direction 0: forward (key.src -> key.dst)
        # direction 1: backward (key.dst -> key.src)
        if pkt.direction == 0:
            return self.key.src_port == 443
        else:
            return self.key.dst_port == 443

    @staticmethod
    def _try_extract_cert(data: bytes) -> Optional[str]:
        """Parse TLS records and extract SHA-1 fingerprint of the first certificate."""
        try:
            def cert_bytes(cert_obj) -> Optional[bytes]:
                raw = getattr(cert_obj, 'cert', cert_obj)
                if isinstance(raw, bytes):
                    return raw
                try:
                    return bytes(raw)
                except Exception:
                    return None

            def visit(obj) -> Optional[str]:
                if obj is None:
                    return None
                if isinstance(obj, (list, tuple)):
                    for item in obj:
                        fp = visit(item)
                        if fp:
                            return fp
                    return None
                if isinstance(obj, (TLSCertificate, TLS13Certificate)):
                    for cert in getattr(obj, 'certs', []) or []:
                        raw = cert_bytes(cert)
                        if raw:
                            return hashlib.sha1(raw).hexdigest()
                for attr in ('msg', 'payload'):
                    fp = visit(getattr(obj, attr, None))
                    if fp:
                        return fp
                return None

            return visit(TLS(data))
        except Exception:
            return None

    def compute_sf(self) -> np.ndarray:
        """32-dim static flow features used by the edge encoder."""
        return self.compute_flow_feature32()

    def compute_tf_flow(self) -> np.ndarray:
        """Return TF_flow: shape (T, TF_FLOW_DIM)."""
        if not self.packets:
            return np.zeros((0, TF_FLOW_DIM), dtype=np.float32)
        seq = []
        prev_ts = self.start_ts
        for p in self.packets:
            inter_arrival = p.ts - prev_ts if prev_ts != self.start_ts else 0.0
            vec = np.array([float(p.direction), float(p.size), inter_arrival, float(p.tcp_flags)], dtype=np.float32)
            seq.append(vec)
            prev_ts = p.ts
        return np.stack(seq, axis=0)

    def compute_tf_w(self) -> np.ndarray:
        """TF_w component: per-connection statistics as a fixed-size vector."""
        total_pkts = self.fwd_pkts + self.bwd_pkts
        total_bytes = self.fwd_bytes + self.bwd_bytes
        avg_size = total_bytes / max(1, total_pkts)
        duration = self.end_ts - self.start_ts
        return np.array([total_pkts, avg_size, duration], dtype=np.float32)

    def compute_flow_feature32(self) -> np.ndarray:
        """32-dim flow feature vector shared by edge SF and node-level aggregation."""
        duration_raw = max(0.0, self.end_ts - self.start_ts)
        duration_denom = duration_raw if duration_raw > 0 else 1.0
        total_pkts = self.fwd_pkts + self.bwd_pkts
        total_bytes = self.fwd_bytes + self.bwd_bytes
        up_packets = [p for p in self.packets if p.direction == 0]
        down_packets = [p for p in self.packets if p.direction == 1]

        def sizes(records):
            return np.array([p.size for p in records], dtype=np.float32)

        def mean0(values):
            return float(values.mean()) if values.size else 0.0

        def std0(values):
            return float(values.std()) if values.size else 0.0

        def min0(values):
            return float(values.min()) if values.size else 0.0

        def max0(values):
            return float(values.max()) if values.size else 0.0

        def iats(records):
            if len(records) < 2:
                return np.zeros(0, dtype=np.float32)
            return np.array(
                [max(0.0, records[i].ts - records[i - 1].ts) for i in range(1, len(records))],
                dtype=np.float32
            )

        up_sizes = sizes(up_packets)
        down_sizes = sizes(down_packets)
        up_iats = iats(up_packets)
        down_iats = iats(down_packets)
        tcp_flags = [int(p.tcp_flags) for p in self.packets if self.key.proto == 6]
        tcp_total = len(tcp_flags)
        payload_up = b"".join(p.payload for p in up_packets)
        payload_down = b"".join(p.payload for p in down_packets)
        is_quic = self.key.proto == 17 and (self.key.src_port == 443 or self.key.dst_port == 443)
        is_tls = self.tls_version_enc > 0 or self.cert_fingerprint is not None or (
            self.key.proto == 6 and (self.key.src_port == 443 or self.key.dst_port == 443)
        )
        tls_version_enc = 5 if is_quic else self.tls_version_enc
        pkt_rate = total_pkts / duration_denom if total_pkts > 1 else float(total_pkts)
        byte_rate = total_bytes / duration_denom if total_pkts > 1 else float(total_bytes)

        return np.array([
            mean0(up_sizes),
            std0(up_sizes),
            mean0(down_sizes),
            std0(down_sizes),
            min0(up_sizes),
            max0(up_sizes),
            min0(down_sizes),
            max0(down_sizes),
            self.fwd_bytes / (self.bwd_bytes + 1.0),
            self.fwd_pkts / (self.bwd_pkts + 1.0),
            total_pkts,
            total_bytes,
            np.log1p(duration_raw),
            pkt_rate,
            byte_rate,
            mean0(up_iats),
            std0(up_iats),
            mean0(down_iats),
            std0(down_iats),
            tls_version_enc,
            self.tls_cipher_count,
            self.tls_sni_len,
            np.log1p(max(0.0, self.tls_cert_validity)),
            self.tls_self_signed,
            (sum(1 for f in tcp_flags if f & 0x02) / tcp_total) if tcp_total else 0.0,
            (sum(1 for f in tcp_flags if f & 0x01) / tcp_total) if tcp_total else 0.0,
            (sum(1 for f in tcp_flags if f & 0x04) / tcp_total) if tcp_total else 0.0,
            (sum(1 for f in tcp_flags if f & 0x08) / tcp_total) if tcp_total else 0.0,
            byte_entropy(payload_up),
            byte_entropy(payload_down),
            sequence_entropy([p.size for p in self.packets]),
            1.0 if (is_tls or is_quic) else 0.0
        ], dtype=np.float32)

class HeteroGraphBuilder:
    def __init__(self, window_sec: int = TIME_WINDOW_SEC, epoch: Optional[float] = None,
                 normalizer: Optional[FeatureNormalizer] = None,
                 normalizer_path: Optional[str] = None,
                 fit_normalizer: bool = True):
        self.window_sec = window_sec
        self.user_epoch = epoch
        self.epoch = epoch
        self.windows_data: Dict[int, Dict] = {}
        self.fit_normalizer = fit_normalizer
        if normalizer_path:
            normalizer = FeatureNormalizer.load(normalizer_path)
        self.normalizer = normalizer

    def _get_window_id(self, ts: float) -> int:
        if self.epoch is None:
            self.epoch = ts if self.user_epoch is None else self.user_epoch
        return int((ts - self.epoch) // self.window_sec)

    def _ensure_window(self, win_id: int):
        if win_id not in self.windows_data:
            self.windows_data[win_id] = {
                'flows': {},
                'dns': defaultdict(set),
                'cert': defaultdict(set)
            }

    def process_packet(self, pkt):
        if not pkt.haslayer(IP):
            return

        ts = float(pkt.time)
        win_id = self._get_window_id(ts)
        self._ensure_window(win_id)
        win = self.windows_data[win_id]

        ip_layer = pkt[IP]
        src_ip, dst_ip = ip_layer.src, ip_layer.dst
        size = len(pkt)

        # Transport layer detection
        proto = ip_layer.proto
        src_port = dst_port = 0
        tcp_flags = 0
        payload = b""
        if pkt.haslayer(TCP):
            proto = 6
            src_port = pkt[TCP].sport
            dst_port = pkt[TCP].dport
            tcp_flags = int(pkt[TCP].flags)
            if pkt.haslayer(Raw):
                payload = bytes(pkt[TCP].payload)
        elif pkt.haslayer(UDP):
            proto = 17
            src_port = pkt[UDP].sport
            dst_port = pkt[UDP].dport
            if pkt.haslayer(Raw):
                payload = bytes(pkt[UDP].payload)

        # DNS handling (UDP and TCP port 53)
        is_dns = False
        if pkt.haslayer(DNS):
            if (proto == 17 and (src_port == 53 or dst_port == 53)) or \
               (proto == 6 and (src_port == 53 or dst_port == 53)):
                dns = pkt[DNS]
                client_ip = None
                if dns.qr == 0 and is_internal_ip(src_ip):  # query
                    client_ip = src_ip
                elif dns.qr == 1 and is_internal_ip(dst_ip):  # response
                    client_ip = dst_ip

                if client_ip and dns.qd is not None:
                    for i in range(int(dns.qdcount)):
                        qd = dns.qd[i]
                        domain = qd.qname.decode() if isinstance(qd.qname, bytes) else qd.qname
                        win['dns'][client_ip].add(str(domain).rstrip('.'))
                is_dns = True
        if is_dns:
            return

        # Flow update (only TCP/UDP non-zero ports)
        if proto not in (6, 17) or src_port == 0 or dst_port == 0:
            return

        key = FiveTuple(src_ip, dst_ip, src_port, dst_port, proto)
        flows = win['flows']
        direction = 0
        if key not in flows:
            rev_key = key.reverse()
            if rev_key in flows:
                flow = flows[rev_key]
                direction = 1
            else:
                flow = Flow(key, ts)
                flows[key] = flow
        else:
            flow = flows[key]

        pkt_rec = PacketRecord(ts, direction, size, tcp_flags, payload)
        flow.add_packet(pkt_rec)

    def build_from_pcap(self, pcap_path: str):
        packets = rdpcap(pcap_path)
        packets.sort(key=lambda pkt: pkt.time)
        for pkt in packets:
            self.process_packet(pkt)

    def _raw_node_features_for_window(self, flow_dict, dns_dict, cert_dict):
        internal_ips = set()
        external_ips = set()
        domains = set()
        certs = set()

        for flow in flow_dict.values():
            src, dst = flow.key.src_ip, flow.key.dst_ip
            if is_internal_ip(src): internal_ips.add(src)
            else: external_ips.add(src)
            if is_internal_ip(dst): internal_ips.add(dst)
            else: external_ips.add(dst)
            if flow.cert_fingerprint:
                if flow.key.src_port == 443 and not is_internal_ip(src):
                    cert_dict[src].add(flow.cert_fingerprint)
                elif flow.key.dst_port == 443 and not is_internal_ip(dst):
                    cert_dict[dst].add(flow.cert_fingerprint)

        for ip in dns_dict.keys():
            internal_ips.add(ip)
        for ext_ip in cert_dict.keys():
            external_ips.add(ext_ip)
        for doms in dns_dict.values():
            domains.update(doms)
        for cset in cert_dict.values():
            certs.update(cset)

        node_list = []
        node_type = []
        node_id_to_idx = {}
        for ip in sorted(internal_ips):
            node_id_to_idx[ip] = len(node_list)
            node_list.append(ip)
            node_type.append(0)
        for ip in sorted(external_ips):
            node_id_to_idx[ip] = len(node_list)
            node_list.append(ip)
            node_type.append(1)
        for dom in sorted(domains):
            node_id_to_idx[dom] = len(node_list)
            node_list.append(dom)
            node_type.append(2)
        for cert in sorted(certs):
            node_id_to_idx[cert] = len(node_list)
            node_list.append(cert)
            node_type.append(3)

        ip_flow_features = defaultdict(list)
        for flow in flow_dict.values():
            feat32 = flow.compute_flow_feature32()
            ip_flow_features[flow.key.src_ip].append(feat32)
            ip_flow_features[flow.key.dst_ip].append(feat32)

        x = torch.zeros((len(node_list), NODE_FEATURE_DIM), dtype=torch.float)
        for node_id, idx in node_id_to_idx.items():
            feats = ip_flow_features.get(node_id)
            if not feats:
                continue
            feat_mat = np.stack(feats, axis=0)
            node_feat = np.concatenate([
                feat_mat.mean(axis=0),
                feat_mat.max(axis=0),
                feat_mat.std(axis=0),
            ]).astype(np.float32)
            x[idx] = torch.from_numpy(node_feat)

        return x, node_type, node_list, node_id_to_idx

    def fit_feature_normalizer(self):
        node_values = []
        sf_values = []
        tf_w_values = []
        tf_flow_values = []

        for win_data in self.windows_data.values():
            flow_dict = win_data['flows']
            dns_dict = win_data['dns']
            cert_dict = defaultdict(set)
            x, node_type, _, _ = self._raw_node_features_for_window(flow_dict, dns_dict, cert_dict)
            if x.numel() > 0:
                ip_mask = torch.tensor([nt in (0, 1) for nt in node_type], dtype=torch.bool)
                if ip_mask.any():
                    node_values.append(x[ip_mask])

            for flow in flow_dict.values():
                src_in = is_internal_ip(flow.key.src_ip)
                dst_in = is_internal_ip(flow.key.dst_ip)
                if (src_in and not dst_in) or (not src_in and dst_in) or (src_in and dst_in):
                    sf_values.append(torch.tensor(flow.compute_sf(), dtype=torch.float32).unsqueeze(0))
                    tf_w_values.append(torch.tensor(flow.compute_tf_w(), dtype=torch.float32).unsqueeze(0))
                    tf_flow = torch.tensor(flow.compute_tf_flow(), dtype=torch.float32)
                    if tf_flow.numel() > 0:
                        tf_flow_values.append(torch.log1p(tf_flow[:, 1:].clamp_min(0.0)))

        self.normalizer = FeatureNormalizer.fit(node_values, sf_values, tf_w_values, tf_flow_values)
        return self.normalizer

    def save_graphs(self, output_dir: str, dataset_name: str):
        graph_dir = os.path.join(output_dir, 'graphs', dataset_name)
        os.makedirs(graph_dir, exist_ok=True)
        meta_dir = os.path.join(output_dir, "metadata")
        os.makedirs(meta_dir, exist_ok=True)

        if self.normalizer is None:
            if not self.fit_normalizer:
                raise ValueError("A fitted FeatureNormalizer is required when fit_normalizer=False.")
            self.fit_feature_normalizer()

        for win_id, win_data in sorted(self.windows_data.items()):
            print(f"Processing window {win_id} (epoch + {win_id * self.window_sec:.1f}s)")

            flow_dict = win_data['flows']
            dns_dict = win_data['dns']
            cert_dict = defaultdict(set)   # external_ip -> set(cert_fingerprint)
            x, node_type, node_list, node_id_to_idx = self._raw_node_features_for_window(
                flow_dict, dns_dict, cert_dict
            )
            x = self.normalizer.normalize_nodes(x, node_type)

            edge_index = []
            edge_type_list = []
            seq_data = []   # list of (sf_tensor, tf_flow_tensor, tf_w_tensor)
            relation_map = {"outbound": 0, "inbound": 1, "internal": 2, "dns": 3, "use": 4}

            for flow in flow_dict.values():
                src, dst = flow.key.src_ip, flow.key.dst_ip
                src_in = is_internal_ip(src)
                dst_in = is_internal_ip(dst)
                if src_in and not dst_in:
                    rel = "outbound"
                elif not src_in and dst_in:
                    rel = "inbound"
                elif src_in and dst_in:
                    rel = "internal"
                else:
                    continue
                if src not in node_id_to_idx or dst not in node_id_to_idx:
                    continue

                edge_index.append([node_id_to_idx[src], node_id_to_idx[dst]])
                sf = flow.compute_sf()
                edge_type_list.append(relation_map[rel])

                tf_flow = flow.compute_tf_flow()
                tf_w = flow.compute_tf_w()
                # Convert numpy arrays to torch tensors
                sf_t = torch.tensor(sf, dtype=torch.float32)
                tf_flow_t = torch.tensor(tf_flow, dtype=torch.float32)
                tf_w_t = torch.tensor(tf_w, dtype=torch.float32)
                seq_data.append((sf_t, tf_flow_t, tf_w_t))

            # DNS edges
            for ip, doms in dns_dict.items():
                if ip not in node_id_to_idx:
                    continue
                for dom in doms:
                    if dom not in node_id_to_idx:
                        continue
                    edge_index.append([node_id_to_idx[ip], node_id_to_idx[dom]])
                    edge_type_list.append(relation_map["dns"])

                    # Dummy sequence data for DNS edges (zero tensors)
                    sf_t = torch.zeros(SF_DIM, dtype=torch.float32)
                    tf_flow_t = torch.zeros((0, TF_FLOW_DIM), dtype=torch.float32)
                    tf_w_t = torch.zeros(3, dtype=torch.float32)
                    seq_data.append((sf_t, tf_flow_t, tf_w_t))

            # Certificate edges (use relation)
            for ext_ip, cset in cert_dict.items():
                if ext_ip not in node_id_to_idx:
                    continue
                for cert in cset:
                    if cert not in node_id_to_idx:
                        continue
                    edge_index.append([node_id_to_idx[ext_ip], node_id_to_idx[cert]])
                    edge_type_list.append(relation_map["use"])

                    # Dummy sequence data for certificate edges
                    sf_t = torch.zeros(SF_DIM, dtype=torch.float32)
                    tf_flow_t = torch.zeros((0, TF_FLOW_DIM), dtype=torch.float32)
                    tf_w_t = torch.zeros(3, dtype=torch.float32)
                    seq_data.append((sf_t, tf_flow_t, tf_w_t))

            seq_data = self.normalizer.normalize_seq_data(seq_data, edge_type_list)

            # Convert to tensors
            if edge_index:
                edge_index_t = torch.tensor(edge_index, dtype=torch.long).t().contiguous()
            else:
                edge_index_t = torch.empty((2, 0), dtype=torch.long)

            edge_type_t = torch.tensor(edge_type_list, dtype=torch.long)
            node_type_t = torch.tensor(node_type, dtype=torch.long)

            graph = Data(
                x=x,
                edge_index=edge_index_t,
                edge_type=edge_type_t,
                node_type=node_type_t,
                node_ids=node_list,
                seq_data=seq_data,   # directly store sequence data in graph
                y=torch.tensor(0, dtype=torch.long)  # placeholder label
            )

            graph_path = os.path.join(graph_dir, f"{win_id}.pt")
            torch.save(graph, graph_path)
            print(f"Saved {graph_path}")

        normalizer_path = os.path.join(meta_dir, f"{dataset_name}_normalizer.pkl")
        meta = {
            "num_windows": len(self.windows_data),
            "window_sec": self.window_sec,
            "epoch": self.epoch,
            "sf_dim": SF_DIM,
            "tf_flow_dim": TF_FLOW_DIM,
            "flow_feature_dim": FLOW_FEATURE_DIM,
            "node_feature_dim": NODE_FEATURE_DIM,
            "normalizer_path": normalizer_path,
            "normalization": {
                "mode": "fixed FeatureNormalizer fitted on graph-builder input corpus or loaded from checkpoint/metadata",
                "node_features": "z-score over internal/external IP nodes only; built from mean/max/std of 32-dim flow features",
                "edge_sf": "32-dim flow features; z-score over real flow edges only",
                "edge_tf_flow": "direction kept as binary; size/inter_arrival/tcp_flags use log1p then fixed z-score",
                "edge_tf_w": "z-score over real flow edges only",
                "dns_and_certificate_dummy_features": "kept as zeros"
            },
            "max_packets_per_flow": MAX_PACKETS_PER_FLOW,
            "num_node_types": NUM_NODE_TYPES,
            "relation_map": relation_map
        }
        self.normalizer.save(normalizer_path)
        with open(os.path.join(meta_dir, f"{dataset_name}_metadata.pkl"), "wb") as f:
            pickle.dump(meta, f)

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("pcap", help="Input PCAP file")
    parser.add_argument("--out", default="./data/processed", help="Output base directory")
    parser.add_argument("--dataset", default="Enterprise-A", help="Dataset name")
    parser.add_argument("--window", type=int, default=600, help="Time window (seconds)")
    parser.add_argument("--epoch", type=float, default=None, help="Absolute epoch for window alignment")
    parser.add_argument("--normalizer", default=None, help="Existing normalizer .pkl for inference-time graph building")
    parser.add_argument("--no-fit-normalizer", action="store_true", help="Require --normalizer instead of fitting from input PCAP")
    args = parser.parse_args()

    builder = HeteroGraphBuilder(
        window_sec=args.window,
        epoch=args.epoch,
        normalizer_path=args.normalizer,
        fit_normalizer=not args.no_fit_normalizer
    )
    builder.build_from_pcap(args.pcap)
    builder.save_graphs(args.out, args.dataset)
    print("Done.")
