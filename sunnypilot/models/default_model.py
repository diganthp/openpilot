import argparse
import os
import hashlib

from openpilot.common.basedir import BASEDIR
from openpilot.common.file_chunker import read_file_chunked
from openpilot.sunnypilot.models.model_name import DEFAULT_MODEL, FALLBACK_MODEL

DEFAULT_MODEL_NAME_PATH = os.path.join(BASEDIR, "sunnypilot", "models", "model_name.py")
MODEL_HASH_PATH = os.path.join(BASEDIR, "sunnypilot", "models", "tests", "model_hash")
VISION_ONNX_PATH = os.path.join(BASEDIR, "selfdrive", "modeld", "models", "driving_vision.onnx")
POLICY_ONNX_PATH = os.path.join(BASEDIR, "selfdrive", "modeld", "models", "driving_on_policy.onnx")
BUILT_MODEL_PATH = os.path.join(BASEDIR, "selfdrive", "modeld", "models", "driving_tinygrad.pkl.name")

# show the model that was really built on this device
if os.path.isfile(BUILT_MODEL_PATH):
  with open(BUILT_MODEL_PATH) as built_model:
    DEFAULT_MODEL = built_model.read().strip()


def get_model_hash() -> str:
  hashes = [hashlib.sha256(read_file_chunked(path)).hexdigest() for path in (VISION_ONNX_PATH, POLICY_ONNX_PATH)]
  return hashlib.sha256("".join(hashes).encode()).hexdigest()


def update_model_hash():
  with open(MODEL_HASH_PATH, "w") as f:
    f.write(get_model_hash())

  print(f"Generated and updated new combined model hash to {MODEL_HASH_PATH}")


def get_current_default_model_name():
  print("[GET DEFAULT MODEL NAME]")
  name = DEFAULT_MODEL
  print(f'Current default model name: "{name}"')

  return name


def update_default_model_name(name: str):
  print("[CHANGE DEFAULT MODEL NAME]")
  with open(DEFAULT_MODEL_NAME_PATH, "w") as f:
    f.write(f'DEFAULT_MODEL = "{name}"\nFALLBACK_MODEL = "{FALLBACK_MODEL}"  # built instead if the default model fails its check on the device\n')
  print(f'New default model name: "{name}"')
  print("[DONE]")


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description="Update default model name and hash")
  parser.add_argument("--new_name", type=str, help="New default model name")
  args = parser.parse_args()

  if not args.new_name:
    print("Warning: No new default model name provided. Use --new_name to specify")
    print("Default model name and hash will not be updated! (aborted)")
    exit(0)

  current_name = get_current_default_model_name()
  new_name = args.new_name
  if current_name == new_name:
    print(f'Proposed default model name: "{new_name}"')
    confirm = input("Proposed default model name is the same as the current default model name. Confirm? (y/n): ").upper().strip()
    if confirm != "Y":
      print("Default model name and hash will not be updated! (aborted)")
      exit(0)

  update_default_model_name(new_name)
  update_model_hash()
