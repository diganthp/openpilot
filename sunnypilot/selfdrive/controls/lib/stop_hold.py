from openpilot.common.realtime import DT_MDL
from openpilot.sunnypilot.selfdrive.controls.lib.e2e_alerts_helper import GREEN_LIGHT_X_THRESHOLD

STOPPED_SPEED = 0.3  # m/s, below this the model calls it a stop
MAX_HOLD_SPEED = 1.0  # m/s, only ever hold a stopped car, never brake a moving one
CLOSE_LEAD_DISTANCE = 15.0  # m
GO_FRAMES = int(0.5 / DT_MDL)
GO_FRAMES_BEHIND_LEAD = int(0.25 / DT_MDL)


class StopHold:
  """
  Keeps an Experimental Mode stop from being released by a brief or half-hearted "go" from the driving model.

  The model decides between stop and go again on every frame. At a red light, one stray "go" lets off the brakes and a
  weak one makes the car creep over the line. So once the car has stopped for the model, it stays stopped until the model
  has asked to go for a moment and, unless there is a car close ahead to follow, also plans to actually drive away.
  The driver can always go with the gas pedal.
  """

  def __init__(self):
    self.holding = False
    self.go_frames = 0

  def reset(self) -> None:
    self.holding = False
    self.go_frames = 0

  def update(self, sm, e2e: bool, long_active: bool) -> bool:
    v_ego = sm['carState'].vEgo
    model = sm['modelV2']
    wants_stop = model.action.shouldStop

    if not long_active or not sm['selfdriveState'].experimentalMode or v_ego > MAX_HOLD_SPEED:
      self.reset()
      return False

    if not self.holding:
      self.holding = e2e and wants_stop and v_ego < STOPPED_SPEED
      return self.holding

    lead = sm['radarState'].leadOne
    behind_lead = lead.status and lead.dRel < CLOSE_LEAD_DISTANCE
    plans_to_leave = len(model.position.x) > 0 and model.position.x[-1] > GREEN_LIGHT_X_THRESHOLD

    go = not wants_stop and (behind_lead or plans_to_leave)
    self.go_frames = self.go_frames + 1 if go else 0
    if self.go_frames >= (GO_FRAMES_BEHIND_LEAD if behind_lead else GO_FRAMES):
      self.reset()

    return self.holding
