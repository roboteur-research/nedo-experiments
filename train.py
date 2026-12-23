"""Train nedo with gradients of the physical objective."""

import argparse
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")

from nedo.train import load_train_config, train


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("train.yaml"))
    parser.add_argument("--output", type=Path, default=Path("outputs/train"))
    parser.add_argument("--resume", type=Path, help="checkpoint.pt to continue from (also with another config: a "
                        "fine-tune, see train_ft.yaml; parameters the checkpoint lacks must start at zero)")
    parser.add_argument("--steps", type=int, help="Override total training steps")
    args = parser.parse_args()
    train(load_train_config(args.config), args.output, resume=args.resume, steps=args.steps)


if __name__ == "__main__":
    main()
