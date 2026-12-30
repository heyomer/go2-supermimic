"""Contacts of the Go2 at physics rate (200 Hz): the timers of the Isaac Lab contact sensor and, for each foot, the
landing speed, impact force and height of the last step, as Go2FootSensor in unitree_rl_lab records them."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from mjlab.sensor import ContactMatch, ContactSensor, ContactSensorCfg

from go2_supermimic.velocity import gait
from go2_supermimic.velocity.contact_rules import (
  FORCE_THRESHOLD,
  IMPACT_WINDOW,
  MIN_AIR_TIME,
  MIN_TAP_TIME,
  NO_STEP,
  TAP_WINDOW,
)
from go2_supermimic.velocity.robot import BASE_GEOM, FOOT_GEOMS, LINK_GEOMS


@dataclass
class Go2ContactSensorCfg(ContactSensorCfg):
  def build(self) -> Go2ContactSensor:
    return Go2ContactSensor(self)


def contact_sensor_cfg() -> Go2ContactSensorCfg:
  geoms = (*FOOT_GEOMS, *(name for link in LINK_GEOMS for name in link), BASE_GEOM)
  return Go2ContactSensorCfg(
    name="contact_forces",
    primary=ContactMatch(mode="geom", pattern=geoms, entity="robot"),
    fields=("force",),
    reduce="netforce",
  )


class Go2ContactSensor(ContactSensor):
  """Feet are ordered FL, FR, RL, RR. A step is a landing after at least MIN_AIR_TIME."""

  def edit_spec(self, scene_spec, entities) -> None:
    super().edit_spec(scene_spec, entities)
    self._robot = entities["robot"]

  def initialize(self, mj_model, model, data, device) -> None:
    super().initialize(mj_model, model, data, device)
    names = self.primary_names
    self._feet = torch.tensor([names.index(name) for name in FOOT_GEOMS], device=device)
    # Which geoms belong to which link: the feet, the penalized links and the base.
    links = [(name,) for name in FOOT_GEOMS] + list(LINK_GEOMS) + [(BASE_GEOM,)]
    self._link_of_geom = torch.zeros(len(links), len(names), device=device)
    for i, link in enumerate(links):
      for name in link:
        self._link_of_geom[i, names.index(name)] = 1.0
    self._sites, _ = self._robot.find_sites(gait.LEGS, preserve_order=True)
    n, shape = data.nworld, (data.nworld, 4)
    zeros = lambda: torch.zeros(shape, device=device)  # noqa: E731
    self.force_history = torch.zeros(n, 3, len(links), device=device)
    self.current_air_time, self.last_air_time = zeros(), zeros()
    self.current_contact_time, self.last_contact_time = zeros(), zeros()
    self.landing_speed, self.swing_height, self.impact_force = zeros(), zeros(), zeros()
    self.step_age = torch.full(shape, NO_STEP, device=device)
    self.tapped = torch.zeros(shape, device=device, dtype=torch.bool)
    self._down_speed, self._air_time, self._peak = zeros(), zeros(), zeros()
    self._touching, self._seen_ground = torch.zeros_like(self.tapped), torch.zeros_like(self.tapped)
    self._contact_ticks = torch.zeros(shape, device=device, dtype=torch.long)

  def reset(self, env_ids=None) -> None:
    super().reset(env_ids)
    ids = slice(None) if env_ids is None else env_ids
    for buffer in (
      self.force_history, self.current_air_time, self.last_air_time, self.current_contact_time, self.last_contact_time,
      self.landing_speed, self.swing_height, self.impact_force, self._down_speed, self._air_time, self._peak,
    ):
      buffer[ids] = 0.0
    self._contact_ticks[ids] = 0
    for flag in (self.tapped, self._touching, self._seen_ground):
      flag[ids] = False
    self.step_age[ids] = NO_STEP

  @property
  def feet_recently_touching(self) -> torch.Tensor:
    return self.force_history[:, :, :4].amax(1) > FORCE_THRESHOLD

  @property
  def links_touching(self) -> torch.Tensor:
    """Penalized links that touch something, (N, 14)."""
    return self.force_history[:, :, 4:-1].amax(1) > FORCE_THRESHOLD

  @property
  def base_touching(self) -> torch.Tensor:
    return self.force_history[:, :, -1].amax(1) > FORCE_THRESHOLD

  def update(self, dt: float) -> None:
    super().update(dt)
    force = self._extract_sensor_data().force  # (N, geoms, 3), global frame
    per_link = torch.einsum("lg,ngk->nlk", self._link_of_geom, force).norm(dim=-1)
    self.force_history = torch.cat((per_link.unsqueeze(1), self.force_history[:, :-1]), dim=1)
    touching = per_link[:, :4] > FORCE_THRESHOLD
    self._update_timers(touching, dt)
    data = self._robot.data
    self._update_steps(
      touching,
      # The lowest point of a sphere moves up and down as its center.
      (-data.site_lin_vel_w[:, self._sites, 2]).clamp_min(0.0),
      data.site_pos_w[:, self._sites, 2] - gait.FOOT_RADIUS,
      (-force[:, self._feet, 2]).clamp_min(0.0),  # MuJoCo gives the force of the foot on the ground
      dt,
    )

  def _update_timers(self, touching: torch.Tensor, dt: float) -> None:
    landed = (self.current_air_time > 0) & touching
    lifted = (self.current_contact_time > 0) & ~touching
    self.last_air_time = torch.where(landed, self.current_air_time + dt, self.last_air_time)
    self.current_air_time = torch.where(touching, 0.0, self.current_air_time + dt)
    self.last_contact_time = torch.where(lifted, self.current_contact_time + dt, self.last_contact_time)
    self.current_contact_time = torch.where(touching, self.current_contact_time + dt, 0.0)

  def _update_steps(self, touching, down_speed, sole_z, force, dt: float) -> None:
    self.step_age = (self.step_age + dt).clamp(max=NO_STEP)
    # The drop from the spawn height is not a step.
    landed = touching & ~self._touching & self._seen_ground
    step = landed & (self._air_time >= MIN_AIR_TIME)
    # A bounce is not a step. It only counts if it hits the ground harder than the step before it.
    bounce = torch.where(landed, torch.maximum(self.landing_speed, self._down_speed), self.landing_speed)
    self.landing_speed = torch.where(step, self._down_speed, bounce)
    self.swing_height = torch.where(step, self._peak, self.swing_height)
    # The small margin keeps the tick count exact in floating point.
    tap = landed & (self._air_time >= MIN_TAP_TIME - 0.1 * dt) & (self.step_age <= TAP_WINDOW)
    self.tapped = torch.where(step, False, self.tapped | tap)
    self.step_age = torch.where(step, 0.0, self.step_age)
    # Peak force of the first ticks after touchdown. The load carried later in the stance does not count.
    self._contact_ticks = torch.where(landed, 0, self._contact_ticks + 1)
    in_window = self._contact_ticks < max(1, round(IMPACT_WINDOW / dt))
    impact = torch.where(in_window, torch.maximum(self.impact_force, force), self.impact_force)
    self.impact_force = torch.where(step, force, impact)

    self._seen_ground = self._seen_ground | touching
    airborne = ~touching & self._seen_ground
    self._air_time = torch.where(airborne, self._air_time + dt, 0.0)
    self._peak = torch.where(airborne, torch.maximum(self._peak, sole_z), 0.0)
    self._touching = touching
    self._down_speed = down_speed
