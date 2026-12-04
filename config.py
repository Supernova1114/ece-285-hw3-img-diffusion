RAW_DIR = "data/histopathology"
DATA_DIR = "data/histopathology_64"
OUT_DIR = "outputs"

IMAGE_SIZE = 64
NC = 3

# diffusion
TIMESTEPS = 1000
BETA_START = 0.0001
BETA_END = 0.02

# unet
BASE_CH = 64
CH_MULT = (1, 2, 2, 4)
NUM_RES_BLOCKS = 2
ATTN_RES = (16,)
DROPOUT = 0.1

# training
BATCH_SIZE = 64
EPOCHS = 300
LR = 0.0002
WARMUP_STEPS = 1000
GRAD_CLIP = 1.0
EMA_DECAY = 0.999
NUM_WORKERS = 4
SEED = 42

# sampling (DDIM steps; set to TIMESTEPS for full DDPM ancestral sampling)
SAMPLE_STEPS = 100
SAMPLE_EVERY = 10
CHECKPOINT_EVERY = 25
