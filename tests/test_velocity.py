"""Checks of the e26 walking task. Only the last test needs the simulator.
Run: python -m pytest tests/test_velocity.py
"""

import pytest
import torch

from go2_supermimic.supermimic.world_model import mlp
from go2_supermimic.velocity import gait, rewards
from go2_supermimic.velocity import state as st
from go2_supermimic.velocity.contact_rules import NO_STEP
from go2_supermimic.velocity.export import deploy_cfg, export_policy
from go2_supermimic.velocity.imagine import ImagineCfg, Imagination
from go2_supermimic.velocity.world_model import DYNAMICS_DIM, WalkingWorldModel, advance_memory

DEFAULT = torch.tensor(gait.DEFAULT_JOINT_POS)


def random_step(n: int = 256) -> dict[str, torch.Tensor]:
  """Values of n random moments of walking."""
  u = lambda size, half: (torch.rand(n, size) * 2.0 - 1.0) * half  # noqa: E731
  command = torch.cat((u(1, 1.0), u(1, 0.4), u(1, 1.0)), 1)
  command[: n // 8] = 0.0
  phase = (torch.rand(n, 1) + torch.tensor(gait.PHASE_OFFSET)) % 1.0
  phase[: n // 8] = torch.tensor(gait.PHASE_OFFSET)
  gravity = torch.nn.functional.normalize(torch.cat((u(2, 0.1), -torch.ones(n, 1)), 1))
  s = torch.cat((0.34 + u(1, 0.02), gravity, u(3, 0.5), u(3, 0.5), DEFAULT + u(12, 0.2), u(12, 3.0)), 1)
  contact = (torch.rand(n, 4) < 0.6).float()
  memory = {
    "contact": contact, "current_air_time": (1.0 - contact) * torch.rand(n, 4) * 0.3, "last_air_time": 0.2 + u(4, 0.1),
    "current_contact_time": contact * (0.01 + torch.rand(n, 4) * 0.3), "last_contact_time": 0.3 + u(4, 0.1),
    "landing_speed": torch.rand(n, 4), "impact_force": 200.0 * torch.rand(n, 4), "step_age": torch.rand(n, 4),
    "tapped": (torch.rand(n, 4) < 0.1).float(),
  }
  flags = (torch.rand(n, 18) < 0.3).float()
  return {
    "s": s, "m": torch.cat([memory[name] for name in st.MEMORY], 1), "xi": u(st.CONTEXT_DIM, 1.0), "a": u(12, 1.0),
    "a_prev": u(12, 1.0), "command": command, "phase": phase, "events": torch.cat((u(12, 10.0), u(12, 50.0), flags), 1),
  }


def total_reward(x: dict[str, torch.Tensor]) -> torch.Tensor:
  step = st.step_result(x["s"], x["m"], x["events"], x["xi"], x["a"], x["a_prev"], x["command"], x["phase"])
  return rewards.total(rewards.compute(step))


def mirrored(x: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
  names = {"s": "state", "m": "memory", "a": "action", "a_prev": "action", "xi": "context"}
  mirror = st.Mirror("cpu")
  return {name: mirror(names.get(name, name), value) for name, value in x.items()}


def test_foot_velocity_is_the_derivative_of_the_foot_position():
  q, qd = (DEFAULT + 0.3 * torch.randn(64, 12)).double(), torch.randn(64, 12).double()
  h = 1e-6
  numeric = (gait.feet_in_base(q + h * qd) - gait.feet_in_base(q - h * qd)) / (2.0 * h)
  assert torch.allclose(gait.feet_velocity_in_base(q, qd), numeric, atol=1e-7)


def test_joint_target_returns_to_the_default_pose_and_lifts_the_foot():
  phase = torch.tensor([gait.PHASE_OFFSET])
  assert torch.allclose(gait.joint_target(phase, torch.zeros(1, 3)), DEFAULT.unsqueeze(0))
  middle_of_swing = torch.full((1, 4), 0.5 * (1.0 + gait.DUTY_FACTOR))
  command = torch.tensor([[0.5, 0.0, 0.0]])
  lift = gait.feet_in_base(gait.joint_target(middle_of_swing, command)) - gait.feet_in_base(DEFAULT.unsqueeze(0))
  assert torch.allclose(lift[..., 2], torch.full((1, 4), gait.SWING_HEIGHT), atol=1e-4)


def test_mirror_image_earns_the_same_reward():
  x = random_step()
  twice = mirrored(mirrored(x))
  assert all(torch.allclose(twice[name], x[name]) for name in x)
  assert torch.allclose(total_reward(mirrored(x)), total_reward(x), atol=1e-5)


def test_mirrored_state_gives_the_mirrored_observation():
  x = random_step()
  see = lambda z: st.policy_observation(z["s"], z["command"], z["a_prev"], z["phase"], noise=False)  # noqa: E731
  assert torch.allclose(see(mirrored(x)), st.Mirror("cpu")("observation", see(x)), atol=1e-6)


def test_foot_memory_records_a_step():
  """One foot lifts off, swings for 0.2 s and lands."""
  m = torch.zeros(1, st.MEMORY_DIM)
  m[:, st.MEMORY.index("contact") * 4 :][:, :4] = 1.0
  m[:, st.MEMORY.index("current_contact_time") * 4 :][:, :4] = 0.5
  m[:, st.MEMORY.index("step_age") * 4 :][:, :4] = NO_STEP
  zero, speed, force = torch.zeros(1, 4), torch.full((1, 4), 0.3), torch.full((1, 4), 70.0)
  for step in range(12):
    contact = torch.tensor([[float(step >= 10), 1.0, 1.0, 1.0]])
    m = advance_memory(m, contact, zero, speed, force if step == 10 else 0.5 * force)
  feet = st.split_memory(m)
  assert abs(float(feet["last_air_time"][0, 0]) - 0.2) < 0.021
  assert abs(float(feet["last_contact_time"][0, 0]) - 0.5) < 0.021
  assert torch.isclose(feet["landing_speed"][0, 0], torch.tensor(0.3))
  assert torch.isclose(feet["impact_force"][0, 0], torch.tensor(70.0))  # the peak, not the last value
  assert float(feet["step_age"][0, 0]) < 0.021 and float(feet["step_age"][0, 1]) >= NO_STEP
  assert float(feet["landing_speed"][0, 1]) == 0.0


def test_every_reward_reaches_the_policy():
  """The gradient of each term is finite, and only air_time_variance, which is made of timers, has none."""
  torch.manual_seed(0)
  x = random_step(512)
  x["s"][:50, st.JOINT_POS] += 3.0  # beyond the joint limits
  wm = WalkingWorldModel((64, 64))
  with torch.no_grad():
    wm.net[-1].bias[DYNAMICS_DIM : DYNAMICS_DIM + 8] = 2.0  # hard landings, soft ones cost nothing
  actor = mlp(53, (32,), 12)
  a = actor(st.policy_observation(x["s"], x["command"], x["a_prev"], x["phase"], noise=False))
  p = wm(x["s"], x["m"], a, x["a_prev"], x["xi"])
  terms = rewards.compute(st.step_result(p.s, p.m, p.events, x["xi"], a, x["a_prev"], x["command"], x["phase"]))
  assert terms.keys() == rewards.WEIGHTS.keys()
  for name, value in terms.items():
    grads = torch.autograd.grad(value.sum(), list(actor.parameters()), retain_graph=True, allow_unused=True)
    size = sum(float(g.abs().sum()) for g in grads if g is not None)
    assert size < float("inf") and (size > 0.0) == (name != "air_time_variance"), (name, size)


def test_imagined_rollout_trains_the_policy_and_values():
  x = random_step(16)
  actor, wm = mlp(53, (16,), 12), WalkingWorldModel((16,))
  critic = torch.nn.Sequential(torch.nn.LazyLinear(1))
  imagination = Imagination(ImagineCfg(horizon=5, compile=False))
  objective, data = imagination.rollout(wm, actor, critic, x)
  (-objective.mean()).backward()
  assert all(torch.isfinite(p.grad).all() for p in actor.parameters())
  assert imagination.value_targets(critic, {k: v.detach() for k, v in data.items()}).shape == (16, 5)


def test_export(tmp_path):
  actor = mlp(53, (512, 256, 128), 12, act=torch.nn.ELU)
  export_policy(actor, tmp_path)
  obs = torch.randn(1, 53)
  assert torch.allclose(torch.jit.load(str(tmp_path / "exported" / "policy.pt"))(obs), actor(obs), atol=1e-5)
  assert sum(len(term["scale"]) for term in deploy_cfg()["observations"].values()) == 53


def test_environment_and_imagination_agree():
  """The policy sees the same 53 values, and the clock and the commands advance in the same way."""
  pytest.importorskip("mjlab")
  from mjlab.envs import ManagerBasedRlEnv

  from go2_supermimic.velocity.env_cfg import e26_env_cfg

  cfg = e26_env_cfg()
  cfg.scene.num_envs, cfg.seed = 8, 0
  cfg.observations["actor"].enable_corruption = False
  env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0" if torch.cuda.is_available() else "cpu")
  env.reset()
  clock, command = env.command_manager.get_term("gait"), env.command_manager.get_term("base_velocity")
  assert float(st.read_context(env).abs().max()) <= 1.0 + 1e-4
  for _ in range(30):
    phase = clock.phase.clone()
    a = 0.5 * torch.randn(8, 12, device=env.device)
    obs, reward, terminated, timed_out, _ = env.step(a)
    going = ~(terminated | timed_out)
    seen = st.policy_observation(st.read_state(env), command.command, a, clock.phase, noise=False)
    assert torch.allclose(obs["actor"][going], seen[going], atol=1e-5)
    assert torch.allclose(clock.phase[going], gait.advance_phase(phase, command.command)[going], atol=1e-6)
    assert torch.isfinite(reward).all() and torch.isfinite(env.step_events).all()
  assert st.joint_ids(env).tolist() == [0, 3, 6, 9, 1, 4, 7, 10, 2, 5, 8, 11]
  assert env.action_manager.get_term("joint_pos").target_ids.tolist() == st.joint_ids(env).tolist()
