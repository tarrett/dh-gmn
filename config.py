class Config:
    BASE_DIR = './data/processed'
    PCAP_PATH = './raw_data/capture.pcap'

    WINDOW_SIZE = 600

    NODE_INPUT_DIM = 96
    SF_DIM = 32
    TF_FLOW_DIM = 4
    TF_W_DIM = 3
    HIDDEN_DIM = 64
    EDGE_FEAT_DIM = 64
    NUM_RELATIONS = 5
    NUM_PROTOTYPES = 32
    TEMPERATURE = 0.1
    LAMBDA_SEP = 0.1

    BATCH_SIZE = 32
    EPOCHS = 50
    LR = 3e-3
    NUM_WORKERS = 4
    CHECKPOINT_DIR = './checkpoints'

    @classmethod
    def model_config(cls):
        return {
            'node_input_dim': cls.NODE_INPUT_DIM,
            'sf_dim': cls.SF_DIM,
            'tf_flow_dim': cls.TF_FLOW_DIM,
            'tf_w_dim': cls.TF_W_DIM,
            'hidden_dim': cls.HIDDEN_DIM,
            'edge_feat_dim': cls.EDGE_FEAT_DIM,
            'num_relations': cls.NUM_RELATIONS,
            'num_prototypes': cls.NUM_PROTOTYPES,
            'temperature': cls.TEMPERATURE,
            'lambda_sep': cls.LAMBDA_SEP,
        }
