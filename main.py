from test import DHGMNTester

CONFIG = {
    'sf_dim': 32,
    'tf_flow_dim': 4,
    'tf_w_dim': 3,
    'hidden_dim': 64,
    'edge_feat_dim': 64,
    'node_input_dim': 96,
    'num_relations': 5,
    'num_prototypes': 32,
    'temperature': 0.1,
    'lambda_sep': 0.1
}

if __name__ == '__main__':
    tester = DHGMNTester(
        config=CONFIG,
        checkpoint_path='./checkpoints/dhgmn_best.pt'
    )
    results = tester.test_pcap(
        pcap_path='./data/test_traffic.pcap',
        confidence=0.995
    )
