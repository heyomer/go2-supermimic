# e26 walking task, trained with SuperMimic

The clock policy `e26` of [unitree_rl_lab](https://github.com/heyomer/unitree_rl_lab) (branch `gait-iits`) was trained with
PPO in Isaac Lab. This folder trains the same task with SuperMimic, to compare the two learning methods.

## Run it

```bash
# In its own Python environment, not in the one of Isaac Lab
python3 -m venv ~/supermimic-env && source ~/supermimic-env/bin/activate
pip install -e . pytest
python -m pytest tests/test_velocity.py

# Short check on the GPU, then the real run
python scripts/train_velocity.py --run-name check --iterations 400 --save-interval 200
python scripts/train_velocity.py --run-name s01-e26

# Export another checkpoint than the last one
python scripts/export_velocity.py logs/supermimic/<run>/model_8000.pt
```

Each run folder has `exported/policy.onnx`, `exported/policy.pt`, `params/deploy.yaml` and the TensorBoard file, as in
`unitree_rl_lab`. `deploy.yaml` is the same as that of e26 and the network has the same 53 inputs and 12 outputs. The C++
controller of the `gait-iits` branch and the MuJoCo test run it without changes: point `policy_dir` to the run folder.

If the GPU runs out of memory, use `--num-envs 2048 --buffer-len 300 --imag-batch 4096`.

## Status

Tested on a CPU with up to 128 robots only, never on a GPU and never to the end. There the world model learned the foot
contacts (95 % correct) and the policy improved a little within 250 iterations, but it did not walk yet. If the reward
gets worse while `Imagination/reward_per_s` rises, try `--critic-gradient 0`: in one test, a damaged e26 policy recovered
better without the slope of the critic.

## Same as e26

- Flat ground, 4096 robots, episodes of 20 s, physics at 200 Hz and control at 50 Hz.
- Commands: vx ±1.0, vy ±0.4, yaw ±1.0, new ones every 10 s, 10 % standing. e26 had this full range from its first
  iteration, so its velocity curriculum had nothing left to raise and is left out.
- Trot clock, default pose, action scale, observations with their scales and noise.
- Motors: Kp 25, Kd 1.5, torque-speed curve, armature, dry and viscous friction, 0 or 5 ms delay.
- Randomization: foot friction, base mass and center of mass, joint friction, armature, gains, force and torque on the
  base, pushes, start pose and speed.
- All 24 rewards with their weights, terminations, and the network (512, 256, 128, ELU, no input normalization).
- Left-right symmetry: half of every batch is mirrored.

## Different from e26

- **Learning:** SuperMimic instead of PPO. The settings of PPO (entropy, clipping, 24 steps per iteration) have no
  counterpart. The critic also sees the randomized properties and the last steps of the feet.
- **Simulator:** MuJoCo Warp (mjlab) instead of PhysX (Isaac Lab). MuJoCo has one friction value where PhysX has a static
  and a dynamic one.
- **From scratch:** e26 continued e16, e21 and e25.
- **Pushes** happen in the simulator, but the world model does not learn from those steps, because it cannot foresee them.

## How it works

| File | Content |
|---|---|
| `rewards.py` | the 24 rewards, one function for the simulator and for imagination |
| `gait.py` | clock, kinematics and joint targets |
| `robot.py`, `contact.py`, `mdp.py`, `env_cfg.py` | the simulated environment |
| `state.py` | what the learner reads from the simulator, mirror image |
| `world_model.py` | predicts the robot, its foot contacts, landing speed and impact force |
| `imagine.py`, `train.py` | imagined rollouts and the training loop |
| `export.py` | ONNX, TorchScript and `deploy.yaml` |

## TensorBoard

The names are those of e26 (`Episode_Reward/...`, `Diagnostics/landing_speed`, ...), so both runs can be shown together.
The iterations are not comparable: here one iteration is one simulated step of all robots, in PPO it is 24. A quarter of
the robots explores with larger noise, which makes these curves worse than the exported policy.

`WorldModel/...` shows the errors of the world model after one step. If `landing_speed_error_mps` or
`impact_force_error_N` stay high, the policy cannot learn to step quietly.
