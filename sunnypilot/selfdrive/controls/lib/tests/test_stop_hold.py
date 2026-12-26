from types import SimpleNamespace

import pytest

from openpilot.common.realtime import DT_MDL
from openpilot.selfdrive.modeld.constants import ModelConstants
from openpilot.sunnypilot.selfdrive.controls.lib.stop_hold import CLOSE_LEAD_DISTANCE, FINISH_ACCEL, GO_FRAMES, GO_FRAMES_BEHIND_LEAD, MAX_HOLD_SPEED, StopHold

CREEP = 4.0  # m planned over 10 s, edging over the line
DRIVE_AWAY = 60.0  # m planned over 10 s, green light


def make_sm(should_stop, v_ego=0.0, plan=CREEP, lead=None, experimental=True):
  return {
    'carState': SimpleNamespace(vEgo=v_ego),
    'selfdriveState': SimpleNamespace(experimentalMode=experimental),
    'modelV2': SimpleNamespace(action=SimpleNamespace(shouldStop=should_stop),
                               position=SimpleNamespace(x=[] if plan is None else [0.0, plan / 2, plan])),
    'radarState': SimpleNamespace(leadOne=SimpleNamespace(status=lead is not None, dRel=lead or 0.0)),
  }


def run(hold, frames, **kwargs):
  e2e = kwargs.pop('e2e', True)
  long_active = kwargs.pop('long_active', True)
  return [hold.update(make_sm(**kwargs), e2e, long_active) for _ in range(frames)]


@pytest.fixture
def stopped():
  hold = StopHold()
  assert all(run(hold, 20, should_stop=True))
  return hold


class TestStopHold:
  def test_single_go_frames_never_release(self, stopped):
    for _ in range(50):
      assert all(run(stopped, 1, should_stop=False, plan=DRIVE_AWAY))
      assert all(run(stopped, 3, should_stop=True))

  def test_creeping_plan_never_releases(self, stopped):
    assert all(run(stopped, int(60 / DT_MDL), should_stop=False, plan=CREEP))

  def test_missing_plan_never_releases(self, stopped):
    assert all(run(stopped, int(5 / DT_MDL), should_stop=False, plan=None))

  def test_green_light_releases(self, stopped):
    held = run(stopped, 40, should_stop=False, plan=DRIVE_AWAY)
    assert held.count(True) == GO_FRAMES - 1
    assert not any(held[GO_FRAMES:])

  def test_close_lead_releases_sooner_without_a_long_plan(self, stopped):
    held = run(stopped, 40, should_stop=False, plan=CREEP, lead=7.0)
    assert held.count(True) == GO_FRAMES_BEHIND_LEAD - 1

  def test_car_across_the_intersection_is_not_a_lead(self, stopped):
    assert all(run(stopped, int(20 / DT_MDL), should_stop=False, plan=CREEP, lead=CLOSE_LEAD_DISTANCE + 10))

  @pytest.mark.parametrize('kwargs', [dict(long_active=False), dict(experimental=False), dict(v_ego=MAX_HOLD_SPEED + 0.1)],
                           ids=['driver_on_gas_or_disengaged', 'experimental_mode_off', 'already_moving'])
  def test_lets_go_immediately(self, stopped, kwargs):
    assert run(stopped, 1, should_stop=True, **kwargs) == [False]

  @pytest.mark.parametrize('kwargs', [dict(e2e=False), dict(v_ego=0.5), dict(v_ego=10.0), dict(experimental=False), dict(long_active=False)],
                           ids=['chill', 'slowing_down', 'driving', 'experimental_mode_off', 'not_engaged'])
  def test_never_starts_unless_stopped_by_the_model(self, kwargs):
    assert not any(run(StopHold(), 100, should_stop=True, **kwargs))

  def test_holds_through_dynamic_experimental_control_leaving_e2e(self, stopped):
    assert all(run(stopped, 100, should_stop=True, e2e=False))


def rolling_sm(v_ego, accel, in_4s, in_10s, should_stop=False, lead=None):
  """The model's full plan, given how far it goes in 4 s and in 10 s"""
  sm = make_sm(should_stop, v_ego=v_ego, lead=lead)
  plan = [t / 4 * in_4s if t < 4 else in_4s + (t - 4) / 6 * (in_10s - in_4s) for t in ModelConstants.T_IDXS]
  sm['modelV2'] = SimpleNamespace(action=SimpleNamespace(shouldStop=should_stop, desiredAcceleration=accel), position=SimpleNamespace(x=plan))
  return sm


def roll(hold, frames, *args, a_target=None, e2e=True, long_active=True, **kwargs):
  """Returns the acceleration that is asked for on every frame"""
  out = []
  for _ in range(frames):
    hold.update(rolling_sm(*args, **kwargs), e2e, long_active)
    out.append(hold.finish_stop(args[1] if a_target is None else a_target))
  return out


class TestFinishStop:
  # What the model really planned while cars kept rolling at a red light until the driver braked: speed, accel, m in 4 s, m in 10 s
  ROLLING_AT_RED = [(1.07, -0.67, 1.1, 2.9), (0.72, -0.44, 0.8, 3.3), (0.67, -0.20, 1.1, 5.8), (0.54, -0.09, 1.4, 6.4),
                    (0.72, -0.24, 0.7, 0.0), (0.71, -0.24, 0.6, 2.7), (0.58, -0.34, 0.5, 5.1), (0.54, -0.17, 0.5, 4.0)]
  # Slow on purpose: following slow traffic, edging forward, pulling away, still arriving
  ROLLING_ON = [(1.0, -0.1, 3.5, 9.0), (0.8, 0.0, 1.2, 4.0), (0.6, 0.3, 4.0, 40.0), (0.3, 0.1, 1.0, 12.0), (1.1, -0.5, 2.0, 2.5)]

  @pytest.mark.parametrize('plan', ROLLING_AT_RED)
  def test_brakes_until_stopped_instead_of_rolling(self, plan):
    accel = roll(StopHold(), 40, *plan)
    assert accel[:3] == [plan[1]] * 3
    assert accel[int(1.0 / DT_MDL)] == FINISH_ACCEL, "within a second"
    assert all(0 <= a - b <= 0.1 for a, b in zip(accel, accel[1:], strict=False)), "never more than 2 m/s^3, or it feels like a jolt"

  @pytest.mark.parametrize('plan', ROLLING_ON)
  def test_leaves_slow_driving_alone(self, plan):
    assert roll(StopHold(), 100, *plan) == [plan[1]] * 100

  @pytest.mark.parametrize('kwargs', [dict(e2e=False), dict(long_active=False)], ids=['chill', 'driver_on_gas_or_disengaged'])
  def test_only_in_experimental_mode_and_engaged(self, kwargs):
    assert roll(StopHold(), 100, 0.7, -0.25, 0.8, 1.0, **kwargs) == [-0.25] * 100

  def test_not_above_rolling_speed(self):
    assert roll(StopHold(), 100, 1.3, -0.6, 1.2, 1.2) == [-0.6] * 100

  def test_ignores_a_short_glitch(self):
    hold = StopHold()
    for _ in range(20):
      assert roll(hold, 3, 0.8, -0.1, 0.9, 1.0) == [-0.1] * 3
      assert roll(hold, 1, 0.8, -0.1, 3.0, 8.0) == [-0.1]

  def test_never_brakes_less_than_planned(self):
    assert roll(StopHold(), 40, 1.1, -2.5, 0.8, 0.8) == [-2.5] * 40

  def test_holds_once_stopped_even_if_the_model_does_not_call_it_a_stop(self):
    hold = StopHold()
    roll(hold, 10, 0.7, -0.25, 0.8, 4.0)
    assert hold.finishing and not hold.holding
    assert all(hold.update(rolling_sm(0.2, -0.05, 0.5, 6.0), True, True) for _ in range(200))

  def test_model_changing_its_mind_for_a_moment_does_not_let_go(self):
    hold = StopHold()
    roll(hold, 10, 0.7, -0.25, 0.8, 4.0)
    assert roll(hold, GO_FRAMES - 1, 0.5, 0.6, 9.0, 60.0)[-1] == FINISH_ACCEL
    assert roll(hold, 1, 0.5, -0.1, 0.6, 3.0) == [FINISH_ACCEL]

  def test_light_turns_green_while_rolling(self):
    hold = StopHold()
    roll(hold, 10, 0.7, -0.25, 0.8, 4.0)
    accel = roll(hold, 60, 0.7, 0.6, 9.0, 60.0)
    assert accel.index(0.6) == GO_FRAMES - 1 and accel[GO_FRAMES - 1:] == [0.6] * (60 - GO_FRAMES + 1)

  def test_driver_on_gas_lets_go_immediately(self):
    hold = StopHold()
    roll(hold, 20, 0.7, -0.25, 0.8, 4.0)
    assert roll(hold, 1, 0.7, -0.25, 0.8, 4.0, long_active=False) == [-0.25]
    assert not hold.finishing and not hold.holding
