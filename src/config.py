from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASET_NAME = "suneeldk/text-json"
BASE_MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"
BASE_MODEL_PATH = PROJECT_ROOT / "models" / "base_model"
FINE_TUNED_MODEL_PATH = PROJECT_ROOT / "models" / "fine_tuned" / "best_config_model"

JSON_TASK_INSTRUCTION = (
    "Convert the input into a JSON object that follows the provided schema. "
    "Return only valid JSON, with no extra explanation."
)

# Best configuration selected in the notebook.
LORA_RANK = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.10
LEARNING_RATE = 0.0002
WEIGHT_DECAY = 0.01
NUM_TRAIN_EPOCHS = 3
MAX_LENGTH = 512
TARGET_MODULES = [
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj",
]
