from collections import deque

import numpy as np

from cereal import custom
from openpilot.common.realtime import DT_MDL
from openpilot.selfdrive.modeld.constants import ModelConstants
from openpilot.sunnypilot.selfdrive.controls.lib.stop_hold import STOPPED_SPEED

# Is this sign ours? The car's camera also reports signs for other roads, so the model has to slow down for it too
SIGN_RANGE = 75.0  # m, how far after its first report a sign can still be
SLOW_SPEED = 5.0  # m/s, the model slows down below this for a stop sign
ROLLING_SPEED = 2.6  # m/s, and below this it can't just be a turn
MAX_BEND = 0.05  # 1/m, a turn is tighter than this where the model is slowest
SLOW_DOWN = 0.7  # m/s, when it's hardly slower there than now, the slowest point could be anywhere
SPEED_UP = 1.0  # m/s, at a stop sign the model plans to drive on right away
STAY_SPEED = 0.5  # m/s, at a red light it plans to stay
RED_LIGHT_FRAMES = int(0.5 / DT_MDL)

MIN_SPEED = 1.0  # m/s
MAX_SPEED = 20.0  # m/s
MAX_DISTANCE = 60.0  # m
PLAN_FRAMES = int(0.5 / DT_MDL)
MIN_PLAN_FRAMES = int(0.2 / DT_MDL)
PLAN_MEMORY = 1.5  # s, the plan often doesn't show the sign for a moment
SLIDE_FRAMES = int(2.0 / DT_MDL)

LEAD_CLEARANCE = 8.0  # m, a car up to this far past the stopping point goes first, and then it is our turn to stop
LEAD_FRAMES = int(0.25 / DT_MDL)
LEAD_STOP_DISTANCE = (3.0, 10.0)  # m, the model stops this far behind a car

# The model is slowest with the camera 1.5 m past the line, and the nose of the car is 2 m ahead of the camera
STOP_SHORT = 3.0  # m
MAX_LATE = 2.0  # m, still stop when it takes this much more than there is
MAX_OVERSHOOT = 5.0  # m, rather drive on than stop further into the intersection than this
MAX_STOP_TIME = 15.0  # s
REARM_DISTANCE = 15.0  # m, after leaving a stop sign, so the same one doesn't count twice

MAX_DECEL_BP = [2.0, 8.0]  # m/s
MAX_DECEL_V = [2.5, 3.3]  # m/s^2
CLOSER_DECEL = 2.5  # m/s^2, only move the stopping point closer as long as this is enough to make it
MAX_FARTHER = 5.0  # m, ignore the plan when it moves to somewhere past the sign, like when the car is too fast to stop there
SETTLE_DISTANCE = 10.0  # m, and less than that over the last bit
BRAKE_JERK = 2.5  # m/s^3
RELEASE_JERK = 4.0  # m/s^3
HOLD_ACCEL = -1.0  # m/s^2

# Brakes harder when the car slows down less than asked, like downhill
BRAKE_DELAY = int(0.3 / DT_MDL)
SHORTFALL_TIME = 0.7  # s
MAX_SHORTFALL = 1.0  # m/s^2
MIN_SHORTFALL_SPEED = 3.0  # m/s, the Honda code does this itself below

# Ease off the brakes over the last bit, like a driver does
EASE_SPEED = 2.5  # m/s
EASE_DECEL = 0.8  # m/s^2, at standstill
EASE_SLOPE = 0.2  # 1/s, so 1.3 m/s^2 at EASE_SPEED

# Tell the driver when the car won't stop for a sign
WARN_FRAMES = int(0.5 / DT_MDL)
WARN_TIME = 3.0  # s


def ease_distance(v: float) -> float:
  """Distance to standstill when braking with EASE_DECEL + EASE_SLOPE * v"""
  return v / EASE_SLOPE - EASE_DECEL / EASE_SLOPE ** 2 * float(np.log1p(EASE_SLOPE * v / EASE_DECEL))


def stop_accel(v: float, distance: float) -> float:
  distance = max(distance, 0.3)
  room = distance - ease_distance(EASE_SPEED)
  if v <= EASE_SPEED:
    decel = (EASE_DECEL + EASE_SLOPE * v) * max(1.0, ease_distance(v) / distance)
    # already slow with room to spare: roll up to it first instead of stopping far away
    decel *= float(np.interp(distance - ease_distance(v), [0.3, 1.0], [1.0, 0.0]))
  elif room > 0.5:
    decel = (v ** 2 - EASE_SPEED ** 2) / (2 * room)
  else:
    decel = v ** 2 / (2 * distance)
  return -min(decel, float(np.interp(v, MAX_DECEL_BP, MAX_DECEL_V)))


class StopSign:
  """
  Makes a full stop at stop signs in Experimental Mode, and waits there for the driver.

  The driving model sees stop signs, but it plans to roll through them at 2-10 mph, like most people do. When the car's own
  camera reports a stop sign and the model slows down for it, turn that into a full stop at the line. It never starts a stop
  on its own and only ever adds braking.

  Red lights are left to StopHold, also with a stop sign next to them. The plan tells them apart: at a red light the model
  plans to stay, at a stop sign it slows down and speeds up again. In recordings of 23 stop signs and 20 red lights, day and
  night, it never planned to stay at a stop sign.

  Where the model is slowest can be a few meters off and it isn't there on every frame, more so far away. So keep correcting
  it and remember it for a moment, but don't follow it when it jumps away: too late is in the middle of the intersection.

  Nobody checks for crossing traffic, so the car stays stopped until the driver presses the gas pedal.

  Based on Stop-Line Assist by eyezenheim (github.com/eyezenheim2/openpilot), who found the 11th gen Accord's stop sign
  message and tuned the braking on a real one.
  """

  def __init__(self):
    self.odometer = 0.0
    self.sign_at: float | None = None  # odometer position where the camera first reported a sign
    self.reported = False
    self.used_until: float | None = None  # after leaving a sign, ignore it until here
    self.plan: deque[float | None] = deque(maxlen=PLAN_FRAMES)  # odometer positions where the model is slowest
    self.planned_stop: float | None = None
    self.plan_age = 0.0
    self.recent_stops: deque[float] = deque(maxlen=SLIDE_FRAMES)
    self.red_light_frames = 0
    self.stop_at: float | None = None
    self.stop_time = 0.0
    self.lead_frames = 0
    self.warn_frames = 0
    self.holding = False
    self.accel: float | None = None  # what this asks for, None when it has nothing to do
    self.asked: deque[float] = deque(maxlen=BRAKE_DELAY)
    self.shortfall = 0.0

  def _leave(self) -> None:
    """This sign is done, also if the camera still sees it"""
    self._cancel()
    self._forget_plan()
    self.sign_at = None
    self.used_until = self.odometer + REARM_DISTANCE

  def _cancel(self) -> None:
    self.stop_at = None
    self.holding = False
    self.stop_time = 0.0
    self.asked.clear()
    if self.accel is not None:
      self.accel -= self.shortfall
    self.shortfall = 0.0

  def _forget_plan(self) -> None:
    self.plan.clear()
    self.planned_stop = None
    self.recent_stops.clear()
    self.red_light_frames = 0

  def _update_sign(self, reported: bool) -> None:
    new = reported and not self.reported
    self.reported = reported

    if self.used_until is not None:
      if reported or self.odometer < self.used_until:
        return
      self.used_until = None

    if self.sign_at is not None and self.odometer - self.sign_at > SIGN_RANGE:
      self.sign_at = None
    if new and self.sign_at is None:
      self.sign_at = self.odometer
      self.warn_frames = 0

  @staticmethod
  def _slowest_point(model) -> float | None:
    """How far ahead the model is slowest, if it slows down and then drives on"""
    v, x, yaw_rate = (np.array(a) for a in (model.velocity.x, model.position.x, model.orientationRate.z))
    if not len(v) == len(x) == len(yaw_rate) == ModelConstants.IDX_N:
      return None

    i = int(np.argmin(v))
    if v[i] > SLOW_SPEED or v[0] < v[i] + SLOW_DOWN or v[-1] < v[i] + SPEED_UP:
      return None
    if v[i] > ROLLING_SPEED and abs(yaw_rate[i]) > MAX_BEND * v[i]:
      return None

    # where it's about to speed up again
    slow = v[i:] <= v[i] + 0.1
    return float(x[i + int(np.argmin(slow)) - 1])

  def _update_plan(self, model, lead) -> None:
    slowest = self._slowest_point(model)
    if slowest is not None and lead.status and LEAD_STOP_DISTANCE[0] < lead.dRel - slowest < LEAD_STOP_DISTANCE[1]:
      slowest = None  # that's for the car ahead
    self.plan.append(self.odometer + slowest if slowest is not None else None)

    points = [p for p in self.plan if p is not None]
    if len(points) >= MIN_PLAN_FRAMES:
      # not the average of the two in the middle: when the plan jumps, that's somewhere in between
      self.planned_stop = sorted(points)[(len(points) - 1) // 2] - STOP_SHORT
      self.plan_age = 0.0
      self.recent_stops.append(self.planned_stop)
    elif self.planned_stop is not None and self.lead_frames == 0:
      self.plan_age += DT_MDL
      if self.plan_age > PLAN_MEMORY:
        self.planned_stop = None
        self.recent_stops.clear()

    stays = len(model.velocity.x) > 0 and model.velocity.x[-1] < STAY_SPEED and not lead.status
    self.red_light_frames = self.red_light_frames + 1 if stays else 0

  def _start(self, v_ego: float) -> None:
    if self.planned_stop is None:
      return
    nearest = min(self.recent_stops)
    if self.odometer - nearest > MAX_OVERSHOOT:
      self._leave()  # missed it
      return
    stop_at = min(self.planned_stop, nearest + MAX_FARTHER)
    late = v_ego ** 2 / (2 * MAX_DECEL_V[1]) - (stop_at - self.odometer)
    if MIN_SPEED < v_ego < MAX_SPEED and late < MAX_LATE and stop_at - self.odometer < MAX_DISTANCE:
      self.stop_at = stop_at
      self.stop_time = 0.0

  def _follow(self, v_ego: float) -> None:
    assert self.stop_at is not None
    self.stop_time += DT_MDL

    # slower than the model wants to be, it only plans to speed up again
    if v_ego > ROLLING_SPEED and self.planned_stop is not None and self.plan_age == 0.0:
      reachable = self.odometer + v_ego ** 2 / (2 * CLOSER_DECEL)
      farther = MAX_FARTHER * float(np.clip((self.stop_at - self.odometer) / SETTLE_DISTANCE, 0.0, 1.0))
      if self.planned_stop < self.stop_at + farther:
        self.stop_at = max(self.planned_stop, min(self.stop_at, reachable))

    if v_ego < STOPPED_SPEED:
      self.holding = True
    elif self.odometer + v_ego ** 2 / (2 * MAX_DECEL_V[1]) - self.stop_at > MAX_OVERSHOOT or self.stop_time > MAX_STOP_TIME:
      self._leave()

  def update(self, sm, e2e: bool, long_active: bool, a_target: float, events_sp) -> tuple[float, bool]:
    """Returns the acceleration to ask for, and whether to stay stopped"""
    v_ego = max(sm['carState'].vEgo, 0.0)
    self.odometer += v_ego * DT_MDL
    self._update_sign(sm['carStateSP'].stopSign)

    if not long_active or not sm['selfdriveState'].experimentalMode or sm['carState'].gasPressed:
      if self.stop_at is not None:
        self._leave()
      self._forget_plan()
      self.lead_frames = 0
      self.accel = None
      return a_target, False

    if not self.holding:
      lead = sm['radarState'].leadOne
      self._update_plan(sm['modelV2'], lead)

      stop_at = self.stop_at if self.stop_at is not None else self.planned_stop
      distance = stop_at - self.odometer if stop_at is not None else 0.0
      self.lead_frames = self.lead_frames + 1 if lead.status and lead.dRel < distance + LEAD_CLEARANCE else 0

      if self.stop_at is not None and self.lead_frames >= LEAD_FRAMES:
        self._cancel()
      elif self.stop_at is None and self.sign_at is not None:
        if self.red_light_frames >= RED_LIGHT_FRAMES:
          self._leave()
        elif e2e and self.lead_frames == 0:
          self._start(v_ego)

      if self.stop_at is not None:
        self._follow(v_ego)
      elif self._needs_warning(v_ego, e2e):
        events_sp.add(custom.OnroadEventSP.EventName.stopSignAhead)

    if self.holding:
      events_sp.add(custom.OnroadEventSP.EventName.stopSignHold)

    return self._brake(v_ego, sm['carState'].aEgo, a_target), self.holding

  def _needs_warning(self, v_ego: float, e2e: bool) -> bool:
    """The camera sees a sign, but the model doesn't slow down for it, or there is not enough room left to stop"""
    if self.sign_at is None or not e2e or self.lead_frames > 0 or v_ego < SLOW_SPEED:
      return False
    self.warn_frames += 1
    return WARN_FRAMES < self.warn_frames <= WARN_FRAMES + int(WARN_TIME / DT_MDL)

  def _brake(self, v_ego: float, a_ego: float, a_target: float) -> float:
    if self.stop_at is None and self.accel is None:
      return a_target

    # start from what the car is already doing, and let go smoothly
    goal = a_target
    if self.holding:
      goal = min(HOLD_ACCEL, a_target)
    elif self.stop_at is not None:
      goal = min(stop_accel(v_ego, self.stop_at - self.odometer), a_target)
    if self.accel is None:
      self.accel = a_target
    self.accel = float(np.clip(goal, self.accel - BRAKE_JERK * DT_MDL, self.accel + RELEASE_JERK * DT_MDL))

    if self.stop_at is None and self.accel >= a_target:
      self.accel = None
      return a_target

    if self.stop_at is not None and not self.holding:
      if len(self.asked) == BRAKE_DELAY and v_ego > MIN_SHORTFALL_SPEED:
        missing = a_ego - self.asked[0]  # after what is already made up for
        self.shortfall = float(np.clip(self.shortfall + missing * DT_MDL / SHORTFALL_TIME, 0.0, MAX_SHORTFALL))
      self.asked.append(min(a_target, self.accel - self.shortfall) + self.shortfall)
    return min(a_target, self.accel - self.shortfall)
