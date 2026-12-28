"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.
"""

from openpilot.sunnypilot.models.default_model import MODEL_HASH_PATH, get_model_hash


class TestDefaultModel:
  def test_compare_onnx_hashes(self):
    with open(MODEL_HASH_PATH) as f:
      current_hash = f.read().strip()

    assert get_model_hash() == current_hash, "Run sunnypilot/models/default_model.py to update the default model name and hash"
