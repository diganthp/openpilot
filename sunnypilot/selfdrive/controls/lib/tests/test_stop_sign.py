from types import SimpleNamespace

import numpy as np
import pytest

from cereal import custom
from openpilot.common.realtime import DT_MDL
from openpilot.selfdrive.modeld.constants import ModelConstants
from openpilot.sunnypilot.selfdrive.controls.lib.stop_sign import LEAD_CLEARANCE, MAX_DECEL_V, REARM_DISTANCE, SIGN_RANGE, STOP_SHORT, \
                                                                    StopSign, stop_accel
from openpilot.sunnypilot.selfdrive.selfdrived.events import ET, EVENTS_SP, EventsSP

T = np.array(ModelConstants.T_IDXS)
SIGN = 60.0  # m, where the model is slowest
HOLD_EVENT = custom.OnroadEventSP.EventName.stopSignHold
AHEAD_EVENT = custom.OnroadEventSP.EventName.stopSignAhead


def rolling_plan(v_ego, distance, slowest=2.0, cruise=12.0):
  """The model's plan: slow down to walking pace at `distance`, then drive on"""
  if distance <= 0.0:
    v = np.minimum(v_ego + 1.2 * T, cruise)
    return v, np.concatenate([[0.0], np.cumsum((v[1:] + v[:-1]) / 2 * np.diff(T))])
  t = np.linspace(0.0, 10.0, 1001)
  v, x = np.zeros_like(t), np.zeros_like(t)
  v[0] = v_ego
  decel = max(v_ego ** 2 - slowest ** 2, 0.0) / (2 * distance)
  for i in range(1, len(t)):
    if x[i - 1] < distance:
      v[i] = max(v[i - 1] - decel * 0.01, slowest) if v[i - 1] > slowest else min(v[i - 1] + 0.012, slowest)
    else:
      v[i] = min(v[i - 1] + 0.012, cruise)
    x[i] = x[i - 1] + v[i] * 0.01
  return np.interp(T, t, v), np.interp(T, t, x)


def red_light_plan(v_ego, distance):
  v = np.maximum(v_ego - v_ego ** 2 / (2 * max(distance, 0.3)) * T, 0.0)
  return v, np.concatenate([[0.0], np.cumsum((v[1:] + v[:-1]) / 2 * np.diff(T))])


def model_msg(v, x, yaw_rate=0.0):
  return SimpleNamespace(velocity=SimpleNamespace(x=list(v)), position=SimpleNamespace(x=list(x)), orientationRate=SimpleNamespace(z=[yaw_rate] * len(v)))


class Drive:
  """Drives towards a sign with a car that does what it's asked"""

  def __init__(self, v_ego=11.0, sign_seen=40.0, offset=lambda distance: 0.0, slows_down=True, brakes=lambda accel: accel,
               slowest=2.0, sign_time=6.0, visible=lambda distance: True, red_light=False, yaw_rate=0.0):
    self.stop_sign = StopSign()
    self.x, self.v, self.a = 0.0, v_ego, 0.0
    self.sign_seen, self.offset, self.slows_down, self.brakes = sign_seen, offset, slows_down, brakes
    self.slowest, self.visible, self.red_light, self.yaw_rate = slowest, visible, red_light, yaw_rate
    self.sign_time, self.max_sign_time = 0.0, sign_time
    self.log = []
    self.events = []

  def step(self, gas=False, lead=None, e2e=True, long_active=True, experimental=True, model_accel=None):
    distance = SIGN - self.x
    if self.sign_seen is not None and distance < self.sign_seen:
      self.sign_time += DT_MDL
    slows_down = self.slows_down and distance > 0.5
    v, x = rolling_plan(self.v, distance + self.offset(distance) if slows_down and self.visible(distance) else 0.0, self.slowest)
    if self.red_light:
      v, x = red_light_plan(self.v, distance)
    if model_accel is None and self.red_light:
      model_accel = -self.v ** 2 / (2 * max(distance, 0.3))
    elif model_accel is None:
      model_accel = -(self.v ** 2 - self.slowest ** 2) / (2 * distance) if slows_down and self.v > self.slowest else 1.0
      model_accel = float(np.clip(model_accel, -3.5, 1.0)) if model_accel > 0.0 or model_accel < -1.0 else 0.0

    sm = {
      'carState': SimpleNamespace(vEgo=self.v, aEgo=self.a, gasPressed=gas),
      'carStateSP': SimpleNamespace(stopSign=0.0 < self.sign_time < self.max_sign_time),
      'selfdriveState': SimpleNamespace(experimentalMode=experimental),
      'modelV2': model_msg(v, x, self.yaw_rate),
      'radarState': SimpleNamespace(leadOne=SimpleNamespace(status=lead is not None, dRel=lead or 0.0)),
    }
    events = EventsSP()
    accel, stop = self.stop_sign.update(sm, e2e, long_active, model_accel, events)
    assert accel <= model_accel, "never brakes less than the model"
    assert stop == (HOLD_EVENT in events.names)
    self.events += events.names

    self.a = 1.2 if gas else -1.0 if stop else self.brakes(accel)
    self.v = max(self.v + self.a * DT_MDL, 0.0)
    self.x += self.v * DT_MDL
    self.log.append((self.x, self.v, accel, model_accel, stop))
    return accel, stop

  def run(self, seconds, **kwargs):
    for _ in range(int(seconds / DT_MDL)):
      self.step(**kwargs)
    return self

  @property
  def interfered(self):
    return any(accel != model_accel for _, _, accel, model_accel, _ in self.log)


@pytest.fixture
def waiting():
  drive = Drive().run(20)
  assert drive.v == 0.0
  return drive


def too_fast():
  drive = Drive(19.0, sign_seen=25.0, offset=lambda distance: max(25.0 - distance, 0.0) * 0.6)
  drive.x = SIGN - 35.0
  return drive


class TestFullStop:
  @pytest.mark.parametrize('v_ego', [5.0, 8.0, 11.0, 13.0, 16.0])
  def test_stops_just_before_the_sign(self, v_ego):
    drive = Drive(v_ego, sign_seen=50.0).run(25)
    assert drive.v == 0.0
    assert STOP_SHORT - 1.0 < SIGN - drive.x < STOP_SHORT + 2.0
    assert min(accel for _, _, accel, _, _ in drive.log) > -MAX_DECEL_V[1]

  @pytest.mark.parametrize('slowest', [0.3, 1.0, 3.0, 4.5])
  def test_stops_however_fast_the_model_would_roll(self, slowest):
    drive = Drive(slowest=slowest).run(25)
    assert drive.v == 0.0
    assert 0.0 < SIGN - drive.x < STOP_SHORT + 2.0

  def test_rolls_up_to_the_sign_when_already_slow(self):
    drive = Drive(3.0, sign_seen=25.0)
    drive.x = SIGN - 25.0
    drive.run(40)
    assert drive.v == 0.0
    assert 0.0 < SIGN - drive.x < STOP_SHORT + 2.0

  def test_the_model_alone_would_roll_through(self):
    drive = Drive(sign_seen=None).run(25)
    assert min(v for _, v, _, _, _ in drive.log) > 1.5
    assert drive.x > SIGN + 50 and not drive.interfered

  def test_brakes_smoothly(self):
    accels = [(accel, model_accel) for _, _, accel, model_accel, stop in Drive().run(25).log if not stop]
    for (before, _), (after, model_accel) in zip(accels, accels[1:], strict=False):
      assert before - after < 0.2 or after == model_accel

  @pytest.mark.parametrize('v_ego, sign_seen', [(12.0, 27.0), (10.0, 19.0), (8.0, 13.0)])
  def test_stops_when_the_sign_is_seen_late(self, v_ego, sign_seen):
    drive = Drive(v_ego, sign_seen=sign_seen)
    drive.x = SIGN - sign_seen - 6.0
    drive.run(20)
    assert drive.v == 0.0
    assert -1.0 < SIGN - drive.x < STOP_SHORT + 2.0

  def test_remembers_the_plan_when_it_drops_out(self):
    # the model saw it, lets go for a second, and right then the camera reports the sign
    drive = Drive(12.0, sign_seen=28.0, visible=lambda distance: not 18.0 < distance < 31.0)
    while drive.stop_sign.stop_at is None and drive.x < SIGN:
      drive.step(model_accel=0.0)
    assert SIGN - drive.x > 25.0
    drive.run(20)
    assert drive.v == 0.0 and -1.0 < SIGN - drive.x < STOP_SHORT + 2.0

  def test_remembers_a_short_report(self):
    drive = Drive(sign_time=0.2).run(25)
    assert drive.v == 0.0 and 0.0 < SIGN - drive.x < STOP_SHORT + 2.0

  def test_corrects_a_stopping_point_that_starts_too_far(self):
    # like the real Accord: a quarter too far at first, right at the end
    drive = Drive(offset=lambda distance: 0.25 * distance)
    while drive.stop_sign.stop_at is None:
      drive.step()
    assert drive.stop_sign.stop_at - drive.stop_sign.odometer > SIGN - drive.x + 3.0
    drive.run(25)
    assert drive.v == 0.0
    assert -1.0 < SIGN - drive.x < STOP_SHORT + 2.0

  @pytest.mark.parametrize('jump', [9.0, 20.0])
  def test_ignores_a_stopping_point_that_jumps_away(self, jump):
    drive = Drive(offset=lambda distance: 0.0 if distance > 25.0 else jump).run(25)
    assert drive.v == 0.0
    assert 0.0 < SIGN - drive.x < STOP_SHORT + 2.0

  @pytest.mark.parametrize('brakes', [lambda a: 0.75 * a, lambda a: a + 0.4], ids=['weak_brakes', 'downhill'])
  def test_makes_up_for_missing_brakes(self, brakes):
    drive = Drive(brakes=brakes).run(25)
    assert drive.v == 0.0
    assert 0.0 < SIGN - drive.x < STOP_SHORT + 2.0

  def test_the_model_can_always_brake_harder(self):
    drive = Drive().run(4)
    assert drive.stop_sign.stop_at is not None
    assert drive.step(model_accel=-3.5)[0] <= -3.5

  def test_measures_the_missing_brakes(self):
    drive = Drive(brakes=lambda a: a + 0.4)
    while drive.v > 4.0:
      drive.step()
    assert drive.stop_sign.shortfall == pytest.approx(0.4, abs=0.15)

  def test_nothing_missing_with_good_brakes(self):
    drive = Drive()
    while drive.v > 4.0:
      drive.step()
      assert drive.stop_sign.shortfall < 0.15


class TestWaiting:
  def test_waits_for_the_driver(self, waiting):
    x = waiting.x
    waiting.run(120)
    assert waiting.x == x and all(stop for _, _, _, _, stop in waiting.log[-2400:])

  def test_crossing_traffic_does_not_let_go(self, waiting):
    x = waiting.x
    waiting.run(3, lead=6.0).run(10)
    assert waiting.x == x

  def test_gas_lets_go_and_the_same_sign_does_not_stop_it_again(self, waiting):
    waiting.run(1.5, gas=True)
    start = len(waiting.log)
    waiting.run(15)
    assert waiting.x > SIGN + 40
    assert all(accel == model_accel and not stop for _, _, accel, model_accel, stop in waiting.log[start:])

  @pytest.mark.parametrize('kwargs', [dict(long_active=False), dict(experimental=False), dict(gas=True)], ids=['disengaged', 'experimental_mode_off', 'gas'])
  def test_lets_go_immediately(self, waiting, kwargs):
    assert waiting.step(**kwargs) == (1.0, False)

  def test_holds_through_dynamic_experimental_control_leaving_e2e(self, waiting):
    x = waiting.x
    assert waiting.run(5, e2e=False).x == x

  def test_shows_what_to_do(self):
    alert = EVENTS_SP[HOLD_EVENT][ET.WARNING]
    assert "Gas" in alert.alert_text_1


class TestNotOurStop:
  @pytest.mark.parametrize('sign_seen', [None, 40.0])
  def test_leaves_the_model_alone(self, sign_seen):
    drive = Drive(sign_seen=sign_seen, slows_down=False)
    for i in range(400):
      model_accel = [1.0, -3.5, 0.0, 2.0][i // 7 % 4]
      assert drive.step(model_accel=model_accel) == (model_accel, False)

  def test_sign_for_another_road(self):
    assert not Drive(slows_down=False).run(20).interfered

  def test_one_strange_plan_is_not_enough(self):
    drive = Drive(slows_down=False)
    for i in range(400):
      drive.slows_down = i % 10 < 2
      drive.step(model_accel=0.0)
    assert not drive.interfered

  @pytest.mark.parametrize('kwargs', [dict(e2e=False), dict(experimental=False), dict(long_active=False)],
                           ids=['chill', 'experimental_mode_off', 'not_engaged'])
  def test_only_in_experimental_mode_and_engaged(self, kwargs):
    assert not Drive().run(20, **kwargs).interfered

  def test_sign_is_forgotten(self):
    drive = Drive(sign_seen=None)
    drive.stop_sign.sign_at = drive.x - SIGN_RANGE
    assert not drive.run(20).interfered

  @pytest.mark.parametrize('v, yaw_rate, expected', [
    (np.interp(T, [0.0, 4.0, 10.0], [8.0, 2.0, 9.0]), 0.0, 20.0),  # rolling stop
    (np.interp(T, [0.0, 4.0, 10.0], [8.0, 4.0, 9.0]), 0.0, 24.0),  # a fast one
    (np.interp(T, [0.0, 4.0, 10.0], [8.0, 4.0, 9.0]), 0.4, None),  # turn
    (np.interp(T, [0.0, 4.0, 10.0], [8.0, 2.0, 9.0]), 0.4, 20.0),  # rolling stop and turn
    (np.interp(T, [0.0, 4.0, 10.0], [8.0, 6.0, 9.0]), 0.0, None),  # just slowing down a bit
    (np.interp(T, [0.0, 4.0, 7.0, 10.0], [8.0, 2.0, 2.0, 5.0]), 0.0, 26.0),  # rolls on for a while, the sign is where it speeds up
    (np.interp(T, [0.0, 4.0], [8.0, 0.0]), 0.0, None),  # red light
    (np.interp(T, [0.0, 10.0], [8.0, 2.0]), 0.0, None),  # still slowing down at the end of the plan, the sign is farther
    (np.interp(T, [0.0, 10.0], [1.0, 9.0]), 0.0, None),  # driving away
    (np.interp(T, [0.0, 2.0, 10.0], [2.4, 2.0, 9.0]), 0.0, None),  # hardly slows down, could be anywhere
    (np.array([]), 0.0, None),
  ])
  def test_where_the_model_is_slowest(self, v, yaw_rate, expected):
    x = np.concatenate([[0.0], np.cumsum((v[1:] + v[:-1]) / 2 * np.diff(T))]) if len(v) else v
    slowest = StopSign._slowest_point(model_msg(v, x, yaw_rate))
    assert slowest == (expected if expected is None else pytest.approx(expected, abs=1.0))

  def test_drives_on_instead_of_stopping_in_the_intersection(self):
    drive = Drive(brakes=lambda a: 0.0).run(8)  # no brakes at all
    assert drive.x > SIGN + 10
    assert drive.stop_sign.stop_at is None and not drive.stop_sign.holding

  def test_does_not_chase_a_stopping_point_that_slides_away(self):
    # too fast to stop at the sign, so the model moves its slowest point into the intersection
    drive = too_fast().run(12)
    assert not drive.interfered
    assert drive.x > SIGN + 20.0


  @pytest.mark.parametrize('v_ego, planned, expected', [
    (5.0, [20.0, 20.0], 20.0),
    (5.0, [18.0, 21.0], 21.0),
    (5.0, [12.0, 21.0], 17.0),  # not much farther than where it was a moment ago
    (12.0, [20.0, 20.0], 20.0),
    (12.0, [19.0, 19.0], None),  # too late
    (12.0, [12.0, 21.0], None),
  ])
  def test_where_to_start(self, v_ego, planned, expected):
    stop_sign = StopSign()
    stop_sign.recent_stops.extend(planned)
    stop_sign.planned_stop = planned[-1]
    stop_sign._start(v_ego)
    assert stop_sign.stop_at == expected

  @pytest.mark.parametrize('stop_at, planned, expected', [
    (20.0, 24.0, 24.0),
    (20.0, 26.0, 20.0),
    (5.0, 7.0, 7.0),
    (5.0, 8.0, 5.0),  # settled on a point by now
    (20.0, 16.0, 16.0),
    (20.0, 2.0, 5.0),  # no closer than it can stop
  ])
  def test_how_far_to_correct(self, stop_at, planned, expected):
    stop_sign = StopSign()
    stop_sign.stop_at, stop_sign.planned_stop = stop_at, planned
    stop_sign._follow(5.0)
    assert stop_sign.stop_at == pytest.approx(expected)

  def test_gives_up_on_a_sign_it_drove_past(self):
    stop_sign = StopSign()
    stop_sign.sign_at = 0.0
    stop_sign.recent_stops.append(10.0)
    stop_sign.planned_stop = 10.0
    stop_sign.odometer = 16.0
    stop_sign._start(4.0)
    assert stop_sign.stop_at is None and stop_sign.sign_at is None


class TestRedLight:
  def test_leaves_red_lights_alone(self):
    drive = Drive(red_light=True).run(30)
    assert drive.v < 0.1
    assert not drive.interfered and HOLD_EVENT not in drive.events

  def test_sign_next_to_a_red_light_is_not_used_later(self):
    drive = Drive(red_light=True)
    while SIGN - drive.x > 15.0:
      drive.step()
    drive.red_light = False  # turns green, and the model slows down for something else
    assert not drive.run(10).interfered

  def test_needs_more_than_a_moment(self):
    drive = Drive()
    for i in range(500):
      drive.red_light = i % 20 < 5
      drive.step()
    assert drive.v == 0.0 and drive.stop_sign.holding

  def test_car_stopping_ahead_is_not_a_red_light(self):
    drive = Drive(red_light=True)
    while SIGN - drive.x > 20.0:
      drive.step(lead=SIGN - drive.x + 6.0)
    assert drive.stop_sign.sign_at is not None


class TestWarning:
  def test_warns_when_the_model_does_not_slow_down(self):
    drive = Drive(slows_down=False).run(1.0)
    assert AHEAD_EVENT not in drive.events
    drive.run(20)
    assert drive.events.count(AHEAD_EVENT) == int(3.0 / DT_MDL)
    assert "Stop Sign" in EVENTS_SP[AHEAD_EVENT][ET.WARNING].alert_text_1

  def test_warns_when_too_fast_to_stop(self):
    assert AHEAD_EVENT in too_fast().run(12).events

  @pytest.mark.parametrize('kwargs', [dict(), dict(sign_seen=None), dict(red_light=True), dict(sign_seen=None, slows_down=False)],
                           ids=['stops_for_it', 'no_sign', 'red_light', 'nothing'])
  def test_no_warning_when_not_needed(self, kwargs):
    assert AHEAD_EVENT not in Drive(**kwargs).run(25).events


class TestCarAhead:
  def test_follows_the_car_ahead_first(self):
    drive = Drive()
    while SIGN - drive.x > 8.0:
      drive.step(lead=SIGN - drive.x + LEAD_CLEARANCE - 2.0)
    assert not drive.interfered

  def test_then_stops_too(self):
    drive = Drive()
    while SIGN - drive.x > 25.0:
      drive.step(lead=SIGN - drive.x)
    assert not drive.interfered
    drive.run(20)
    assert drive.v == 0.0 and 0.0 < SIGN - drive.x < STOP_SHORT + 2.0

  def test_remembers_the_sign_while_waiting_behind_a_car(self):
    drive = Drive()
    while SIGN - drive.x > 10.0:
      drive.step(lead=SIGN - drive.x)
    drive.v = 0.5
    drive.visible = lambda distance: False  # from here the model only plans to drive on
    for _ in range(200):
      drive.v = 0.0
      drive.step(lead=SIGN - drive.x)
    drive.run(20)
    assert drive.v == 0.0 and 0.0 < SIGN - drive.x < STOP_SHORT + 2.0

  def test_car_across_the_intersection_is_ignored(self):
    drive = Drive()
    for _ in range(400):
      drive.step(lead=SIGN - drive.x + LEAD_CLEARANCE + 10.0)
    assert drive.v == 0.0 and 0.0 < SIGN - drive.x < STOP_SHORT + 2.0

  def test_car_cutting_in_takes_over(self):
    drive = Drive().run(3)
    assert drive.stop_sign.stop_at is not None
    drive.run(1, lead=8.0)
    assert drive.stop_sign.stop_at is None
    for i in range(100):
      model_accel = [1.0, -3.5, 0.0, 2.0][i // 7 % 4]
      assert drive.step(lead=8.0, model_accel=model_accel) == (model_accel, False)


class TestSameSign:
  def test_needs_a_new_report_after_leaving(self):
    stop_sign = StopSign()
    stop_sign._update_sign(True)
    stop_sign._leave()
    stop_sign.odometer += REARM_DISTANCE + 1.0
    stop_sign._update_sign(True)  # still the same report
    assert stop_sign.sign_at is None
    stop_sign._update_sign(False)
    stop_sign._leave()
    stop_sign._update_sign(True)  # too close to the last one
    stop_sign.odometer += REARM_DISTANCE + 1.0
    assert stop_sign.sign_at is None
    stop_sign._update_sign(False)
    stop_sign._update_sign(True)
    assert stop_sign.sign_at == stop_sign.odometer


def test_stop_accel_rolls_up_first_when_already_slow():
  assert stop_accel(2.0, 10.0) == 0.0
  assert stop_accel(2.0, 2.0) < -1.0


def test_stop_accel_reaches_the_stopping_point():
  for v_start in np.arange(1.0, 14.0, 1.0):
    v, x, distance = v_start, 0.0, max(v_start ** 2 / 4.0, 1.5)
    for _ in range(3000):
      v = max(v + stop_accel(v, distance - x) * 0.01, 0.0)
      x += v * 0.01
    assert v == 0.0 and -0.3 < distance - x < 1.0, v_start
