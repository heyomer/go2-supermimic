"""Train the e26 walking policy with SuperMimic. Every field of TrainCfg (go2_supermimic/velocity/train.py) is a flag.

  python scripts/train_velocity.py --run-name s01-e26
"""

import torch

from go2_supermimic.velocity.train import main

if __name__ == "__main__":
  torch.set_float32_matmul_precision("high")
  main()
