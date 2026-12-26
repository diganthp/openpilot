import numpy as np

from openpilot.common.realtime import DT_MDL
from openpilot.selfdrive.modeld.constants import ModelConstants
from openpilot.sunnypilot.selfdrive.controls.lib.e2e_alerts_helper import GREEN_LIGHT_X_THRESHOLD

STOPPED_SPEED = 0.3  # m/s, below this the model calls it a stop
MAX_HOLD_SPEED = 1.5  # m/s, only ever finish or hold a stop, never brake a car that is driving
CLOSE_LEAD_DISTANCE = 15.0  # m
GO_FRAMES = int(0.5 / DT_MDL)
GO_FRAMES_BEHIND_LEAD = int(0.25 / DT_MDL)

# The last bit of a stop. Real drives: 38 of 38 times this was true, the car was meant to stop
ROLLING_SPEED = 1.2  # m/s
ROLLING_TIME = 4.0  # s
ROLLING_DISTANCE = 1.5  # m, planned over ROLLING_TIME. Just rolling on at half this speed is already 2.4 m
ROLLING_FRAMES = int(0.2 / DT_MDL)
FINISH_ACCEL = -1.0  # m/s^2, enough to win from the car's creep
FINISH_JERK = 1.5  # m/s^3


class StopHold:
  """
  Finishes an Experimental Mode stop, and keeps it from being released by a brief or half-hearted "go" from the driving
  model.

  Right before a stop the model only asks for very light braking. The car's creep can cancel that out, and then it keeps
  rolling at 1-2 mph until the model changes its mind and drives off, also at a red light. So once the model plans to be
  stopped within a few feet, brake firmly enough to really get there.

  The model also decides between stop and go again on every frame. At a red light, one stray "go" lets off the brakes and a
  weak one makes the car creep over the line. So once the car has stopped for the model, it stays stopped until the model
  has asked to go for a moment and, unless there is a car close ahead to follow, also plans to actually drive away.
  The driver can always go with the gas pedal.
  """

  def __init__(self):
    self.finishing = False
    self.holding = False
    self.rolling_frames = 0
    self.go_frames = 0
    self.finish_accel = 0.0

  def reset(self) -> None:
    self.finishing = False
    self.holding = False
    self.rolling_frames = 0
    self.go_frames = 0

  @staticmethod
  def _plans_to_stop(model) -> bool:
    if len(model.position.x) != ModelConstants.IDX_N or model.action.desiredAcceleration >= 0.0:
      return False
    return float(np.interp(ROLLING_TIME, ModelConstants.T_IDXS, model.position.x)) < ROLLING_DISTANCE

  def update(self, sm, e2e: bool, long_active: bool) -> bool:
    v_ego = sm['carState'].vEgo
    model = sm['modelV2']
    wants_stop = model.action.shouldStop

    if not long_active or not sm['selfdriveState'].experimentalMode or v_ego > MAX_HOLD_SPEED:
      self.reset()
      return False

    plans_to_stop = self._plans_to_stop(model)

    if not self.finishing and not self.holding:
      self.rolling_frames = self.rolling_frames + 1 if e2e and plans_to_stop and v_ego < ROLLING_SPEED else 0
      self.holding = e2e and wants_stop and v_ego < STOPPED_SPEED
      self.finishing = not self.holding and self.rolling_frames >= ROLLING_FRAMES
      return self.holding

    if self.finishing and v_ego < STOPPED_SPEED:
      self.finishing = False
      self.holding = True

    lead = sm['radarState'].leadOne
    behind_lead = lead.status and lead.dRel < CLOSE_LEAD_DISTANCE
    plans_to_leave = len(model.position.x) > 0 and model.position.x[-1] > GREEN_LIGHT_X_THRESHOLD

    go = not wants_stop and not plans_to_stop and (behind_lead or plans_to_leave)
    self.go_frames = self.go_frames + 1 if go else 0
    if self.go_frames >= (GO_FRAMES_BEHIND_LEAD if behind_lead else GO_FRAMES):
      self.reset()

    return self.holding

  def finish_stop(self, a_target: float) -> float:
    """Brake firmer, but smoothly, while the last bit of a stop has to be finished"""
    if not self.finishing:
      self.finish_accel = min(a_target, 0.0)
      return a_target

    self.finish_accel = max(self.finish_accel - FINISH_JERK * DT_MDL, FINISH_ACCEL)
    return min(a_target, self.finish_accel)
