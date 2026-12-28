import os

import numpy as np
import pytest

from cereal import log
from openpilot.selfdrive.modeld.compile_modeld import check_answers, read_file_chunked_to_shm
from openpilot.selfdrive.modeld.get_model_metadata import make_metadata_dict
from openpilot.selfdrive.modeld.helpers import MODELS_DIR
from openpilot.selfdrive.modeld.modeld import get_action_from_model
from openpilot.selfdrive.modeld.parse_model_outputs import Parser

FRAME_SKIP = 4
CHECK_PATH = MODELS_DIR / 'driving_model_check.npz'


@pytest.fixture(scope='module')
def halves():
  return [make_metadata_dict(read_file_chunked_to_shm(str(MODELS_DIR / f'{name}.onnx'))) for name in ('driving_vision', 'driving_on_policy')]


def answers(halves, change=0.0):
  """a compiled model that gives the answers from the file, and is off by change"""
  reference = np.load(CHECK_PATH)

  class Out(np.ndarray):
    def numpy(self):
      return np.asarray(self)

  outs = []
  for metadata in halves:
    out = np.zeros(max(s.stop for s in metadata['output_slices'].values()), dtype=np.float32)
    for name, output_slice in metadata['output_slices'].items():
      if name in reference:
        out[output_slice] = reference[name] + change
    outs.append(out.view(Out))
  return lambda **kwargs: outs


class TestDrivingModel:
  def test_halves_fit_together(self, halves):
    vision, policy = halves
    assert vision['input_shapes'] == {'img': (1, 12, 128, 256), 'big_img': (1, 12, 128, 256)}
    assert policy['input_shapes']['features_buffer'][2] == vision['output_slices']['hidden_state'].stop - vision['output_slices']['hidden_state'].start
    assert not (set(vision['output_slices']) & set(policy['output_slices'])) - {'pad'}

  def test_every_output_modeld_needs(self, halves):
    outputs = {name: np.zeros((1, s.stop - s.start), dtype=np.float32) for metadata in halves for name, s in metadata['output_slices'].items()}
    parsed = Parser().parse_outputs(outputs)  # raises if one is missing
    assert parsed['plan'].shape == (1, 33, 15)
    assert parsed['lead'].shape == (1, 3, 6, 4)
    assert parsed['action'].shape == (1, 4)

  def test_check_covers_every_output(self, halves):
    names = {name for metadata in halves for name in metadata['output_slices']} - {'pad'}
    assert names <= set(np.load(CHECK_PATH).files)

  def test_check_accepts_rounding(self, halves):
    check_answers(answers(halves, 0.05), CHECK_PATH, FRAME_SKIP, *halves)

  @pytest.mark.parametrize('change', [5.0, -5.0, np.nan, np.inf])
  def test_check_rejects_wrong_answers(self, halves, change):
    with pytest.raises(AssertionError):
      check_answers(answers(halves, change), CHECK_PATH, FRAME_SKIP, *halves)

  def test_gentle_steering_at_walking_pace(self):
    # the model asks for sideways acceleration, dividing by a tiny speed would turn noise into full steering
    output = {'action': np.array([[0.5, 0.0, 0.0, 0.0]])}
    curvatures = [get_action_from_model(output, log.ModelDataV2.Action(), 0.3, 0.4, v).desiredCurvature for v in (0.5, 1.0, 2.5, 5.0)]
    assert curvatures[:3] == pytest.approx([0.08] * 3)
    assert curvatures[3] == pytest.approx(0.02)

  def test_previous_model_is_kept(self):
    assert all(os.path.getsize(MODELS_DIR / f'fallback_{name}.onnx') > 0 for name in ('driving_vision', 'driving_on_policy'))
