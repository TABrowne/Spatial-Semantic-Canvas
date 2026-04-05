# sr/config.py — Central hyper-parameters and paths.
# Edit this file to change any training setting.

# Image resolution
HR_SIZE = 256          # Height/width of high-resolution images fed to the VAE
LR_SIZE = 64           # Bicubic-downsampled low-resolution size (×4 degradation)

# Training
BATCH_SIZE     = 4
LEARNING_RATE  = 1e-4
NUM_EPOCHS     = 10
MAX_GRAD_NORM  = 1.0
NUM_WORKERS    = 4

# Model checkpoints on HuggingFace Hub
VAE_ID          = "stabilityai/sd-vae-ft-mse"         # Frozen SD VAE
UNET_ID         = "runwayml/stable-diffusion-v1-5"    # UNet2DConditionModel base
TEXT_ENCODER_ID = "runwayml/stable-diffusion-v1-5"    # CLIP text encoder (frozen)
USE_TEXT_CONDITION = True

# Spatial Semantic Canvas (SSC) compiler
USE_SSC = True
SSC_CANVAS_CHANNELS = 64
SSC_HIDDEN_CHANNELS = 128
# Keep the raw observation conditions alongside the SSC so the restoration path
# never loses the fidelity-critical LR / geometry signals.
USE_RAW_CONDITIONS_ALONGSIDE_SSC = True
# Auxiliary supervision weight for the SSC's coarse HR reconstruction head.
SSC_AUX_LOSS_WEIGHT = 0.05

# Optional condition model IDs
DEPTH_MODEL_ID = "depth-anything/Depth-Anything-V2-Small-hf"
MASK_MODEL_ID  = "facebook/mask2former-swin-base-coco-panoptic"

# Condition channel counts
DINO_FEAT_CHANNELS = 768
MASK_NUM_CLASSES   = 133

# Paths (relative to workspace root)
TRAIN_IMAGE_DIR  = "datasets/train2017"
TRAIN_ANNOT_FILE = "datasets/annotations_trainval2017/captions_train2017.json"
TRAIN_DINO_DIR   = "datasets/train2017_dinov2"
TRAIN_DEPTH_DIR  = "datasets/train2017_depth"
TRAIN_MASK_DIR   = "datasets/train2017_masks"
VAL_IMAGE_DIR    = "datasets/val2017"
VAL_ANNOT_FILE   = "datasets/annotations_trainval2017/captions_val2017.json"
VAL_DINO_DIR     = "datasets/val2017_dinov2"
VAL_DEPTH_DIR    = "datasets/val2017_depth"
VAL_MASK_DIR     = "datasets/val2017_masks"
OUTPUT_DIR       = "checkpoints/sr"
GENERATED_DIR    = "generated_images"   # val images saved here, outside checkpoints/

# Dynamic condition registry.
# Modes:
#   - "derived": computed directly from the image in the dataset (e.g. LR input)
#   - "load"   : read precomputed files from disk
#   - "predict": infer with a Hugging Face model and cache to disk on first use
#   - "off"    : disable the condition entirely
CONDITION_SPECS = {
    "lr": {
        "mode": "derived",
        "in_channels": 3,
    },
    "dino": {
        "mode": "load",
        "in_channels": DINO_FEAT_CHANNELS,
        "train_dir": TRAIN_DINO_DIR,
        "val_dir": VAL_DINO_DIR,
        "resize_to_target": False,
    },
    "depth": {
        "mode": "load",
        "in_channels": 1,
        "train_dir": TRAIN_DEPTH_DIR,
        "val_dir": VAL_DEPTH_DIR,
        "model_id": DEPTH_MODEL_ID,
        "cache_ext": ".npz",
        "resize_to_target": True,
    },
    "mask": {
        "mode": "load",
        "in_channels": MASK_NUM_CLASSES,
        "train_dir": TRAIN_MASK_DIR,
        "val_dir": VAL_MASK_DIR,
        "model_id": MASK_MODEL_ID,
        "cache_ext": ".npz",
        "resize_to_target": True,
    },
}
CONDITION_TYPES = [
    name for name, spec in CONDITION_SPECS.items() if spec.get("mode", "off") != "off"
]
CONTROL_CONDITION_TYPES = (["ssc"] if USE_SSC else []) + (
    CONDITION_TYPES if USE_RAW_CONDITIONS_ALONGSIDE_SSC else []
)

# Validation
VAL_MAX_IMAGES  = 500
VAL_DDIM_STEPS  = 50
VAL_SAVE_IMAGES = 16
