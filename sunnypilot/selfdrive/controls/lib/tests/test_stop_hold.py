from types import SimpleNamespace

import pytest

from openpilot.common.realtime import DT_MDL
from openpilot.sunnypilot.selfdrive.controls.lib.stop_hold import CLOSE_LEAD_DISTANCE, GO_FRAMES, GO_FRAMES_BEHIND_LEAD, MAX_HOLD_SPEED, StopHold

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
