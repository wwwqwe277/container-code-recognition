"""Produce a PP-OCRv4 fine-tuning config for the container-code alphabet."""

from __future__ import annotations

import copy
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
PADDLEOCR = Path("D:/game/PaddleOCR")
SOURCE = PADDLEOCR / "configs/rec/PP-OCRv4/PP-OCRv4_mobile_rec.yml"
TARGET = ROOT / "_paddle_data/rec_container.yml"

cfg = yaml.safe_load(SOURCE.read_text(encoding="utf-8"))
cfg = copy.deepcopy(cfg)

cfg["Global"].update(
    {
        "pretrained_model": str(ROOT / "_ppocr_weights/ch_PP-OCRv4_rec_train/student"),
        "character_dict_path": str(ROOT / "_paddle_data/ppocr_keys.txt"),
        "save_model_dir": str(ROOT / "_paddle_out"),
        "save_epoch_step": 5,
        "eval_batch_step": [0, 300],
        "epoch_num": 24,
        "print_batch_step": 20,
        "use_visualdl": False,
        "max_text_length": 25,
    }
)

cfg["Train"]["dataset"].update(
    {
        "data_dir": None,
        "label_file_list": [str(ROOT / "_paddle_data/train.txt")],
        "ratio_list": [1.0],
        "ext_op_params": None,
    }
)
cfg["Train"]["loader"].update({"batch_size_per_card": 32, "num_workers": 0, "shuffle": True})
cfg["Eval"]["dataset"].update(
    {
        "data_dir": None,
        "label_file_list": [str(ROOT / "_paddle_data/val.txt")],
    }
)
cfg["Eval"]["loader"].update({"batch_size_per_card": 32, "num_workers": 0, "shuffle": False})
cfg["Optimizer"]["lr"].update({"learning_rate": 0.0005})

TARGET.parent.mkdir(parents=True, exist_ok=True)
TARGET.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
print(f"wrote {TARGET}")
print("epochs", cfg["Global"]["epoch_num"], "lr", cfg["Optimizer"]["lr"]["learning_rate"])
print("pretrained", cfg["Global"]["pretrained_model"])
