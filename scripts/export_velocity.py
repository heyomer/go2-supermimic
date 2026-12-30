"""Export another checkpoint of a walking run. Overwrites exported/policy.onnx and policy.pt in the folder of the run.

  python scripts/export_velocity.py logs/supermimic/<run>/model_8000.pt
"""

import sys
from pathlib import Path

import torch
from torch import nn

from go2_supermimic.supermimic.world_model import mlp
from go2_supermimic.velocity.export import export_policy, write_deploy_cfg

if __name__ == "__main__":
  if len(sys.argv) != 2:
    sys.exit(__doc__)
  path = Path(sys.argv[1])
  checkpoint = torch.load(path, map_location="cpu", weights_only=True)
  actor = mlp(53, tuple(checkpoint["actor_hidden"]), 12, act=nn.ELU)
  actor.load_state_dict(checkpoint["actor"])
  export_policy(actor, path.parent)
  write_deploy_cfg(path.parent)
  print(f"exported {path.name} to {path.parent / 'exported'}")
