INPUT_PATH = r"D:\path\to\wsi"
OUTPUT_PATH = r"D:\path\to\output"

SLIDE_EXTENSIONS = (".mrxs", ".svs", ".SVS", ".ndpi")

TILE_SIZE = 512
PATCH_DOWNSAMPLE = 1
OVERLAP = 0

MASK_DOWNSAMPLE = 32
TISSUE_THRESHOLD = 0.5
MIN_TISSUE_SIZE = 5000
MIN_HOLE_SIZE = 2000

UNI2_HF_MODEL_NAME = "hf-hub:MahmoodLab/UNI2-h"
UNI2_LOCAL_WEIGHTS_PATH = ""
UNI2_IMAGE_SIZE = 224
UNI2_EMBED_DIM = 1536
UNI2_IMAGE_MEAN = (0.485, 0.456, 0.406)
UNI2_IMAGE_STD = (0.229, 0.224, 0.225)


class Config:
    def __init__(self):
        import torch

        self.DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.RUNS_ROOT = 'runs'
        self.RUN_NAME = ''
        self.RUN_ID = ''
        self.RUN_DIR = ''
        self.SAVE_DIR = 'checkpoints'
        self.DATA_ROOT = '/share/home/yanghb/liver/easy_model/data/order_splite'
        self.TRAIN_DIR = 'train'
        self.TRAIN6_DIR = 'train6'
        self.VAL_DIR = 'test'
        self.VAL6_DIR = 'test6'
        self.FEATURE_EXTRACTOR = 'retccl'
        self.UNI2_HF_MODEL_NAME = UNI2_HF_MODEL_NAME
        self.UNI2_LOCAL_WEIGHTS_PATH = UNI2_LOCAL_WEIGHTS_PATH
        self.UNI2_IMAGE_SIZE = UNI2_IMAGE_SIZE
        self.UNI2_EMBED_DIM = UNI2_EMBED_DIM
        self.UNI2_IMAGE_MEAN = UNI2_IMAGE_MEAN
        self.UNI2_IMAGE_STD = UNI2_IMAGE_STD
        self.BATCH_SIZE = 8
        self.MODEL_TYPE = 'dual'
        self.INPUT_DIM = self.UNI2_EMBED_DIM if self.FEATURE_EXTRACTOR == 'uni2' else 2048
        self.PE_DIM = 64
        self.HIDDEN_DIM = 64
        self.HEADS = 2
        self.NUM_CLASSES = 5
        self.NUM_HEADS = 2
        self.FUSION_TYPE = 'concat'
        self.USE_GRAPH_CROSS_ATTENTION = True
        self.CROSS_ATTENTION_TOKENS = 4
        self.CROSS_ATTENTION_HEADS = 4
        self.EPOCHS = 50
        self.RESUME = 'checkpoints/best_model.pth'
        self.TEMPERATURE_PATH = ''
        self.USE_AUX_TASK = True
        self.AUX_NUM_CLASSES = 4
        self.USE_AUX_LABEL = True
        self.CLASSNAME = ["NAFLD", "AIH", "OS", "PBC", "DILI"]
        self.CLASS_NAMES = list(self.CLASSNAME)
        self.EVAL_TSNE = True
        self.SAVE_ATTENTION = True
        self.ATTENTION_CSV_DIR = 'result_visualization'
