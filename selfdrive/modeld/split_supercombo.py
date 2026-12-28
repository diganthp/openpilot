#!/usr/bin/env python3
"""
Splits openpilot 1.0's driving model into the two files this branch runs: driving_vision.onnx (camera pictures -> features)
and driving_on_policy.onnx (features of the last 6.4 s -> plan). Only needed to make those two files again:

  split_supercombo.py driving_supercombo.onnx driving_vision.onnx driving_on_policy.onnx

comma's file also keeps its own history of pictures and features. That part is left out, modeld already does the same here.
Weights and calculations are copied unchanged. Only the output layers that all read the same input are stacked into one,
because this branch's tinygrad can't compile them for the comma's GPU next to each other.
"""
import base64
import hashlib
import pickle
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

# driving_supercombo.onnx of openpilot v1.0 ("Scarab"). The names below are the ones in this file
SOURCE_SHA256 = "962396e7909556af6a9c7bfb7ad6db01a8d2c8da0760379eb71efda004cb3548"

VISION_INPUTS = {'_unsafe_view': 'img', '_unsafe_view_1': 'big_img'}
VISION_OUTPUTS = ['lane_lines', 'lane_lines_prob', 'road_edges', 'meta', 'desire_pred', 'pose', 'wide_from_device_euler', 'road_transform', 'hidden_state']
POLICY_INPUTS = {'cat_3': 'features', '_to_copy': 'desire_pulse', '_to_copy_2': 'traffic_convention', '_to_copy_3': 'action_t'}
POLICY_OUTPUTS = ['plan', 'lead', 'lead_prob', 'desire_state', 'action']


def stack_layers(graph, outputs):
  """several linear layers on the same input are one bigger linear layer"""
  made_by = {o: n for n in graph.node for o in n.output}
  weights = {w.name: numpy_helper.to_array(w) for w in graph.initializer}
  first = made_by[next(iter(outputs.values()))]
  shared = {name: made_by[t] for name, t in outputs.items() if made_by[t].op_type == 'Gemm' and made_by[t].input[0] == first.input[0]}
  if len(shared) < 2:
    return list(outputs), list(outputs.values())

  for i, name in ((1, 'fork_weight'), (2, 'fork_bias')):
    graph.initializer.append(numpy_helper.from_array(np.concatenate([weights[n.input[i]] for n in shared.values()]), name))
  layer = helper.make_node('Gemm', [first.input[0], 'fork_weight', 'fork_bias'], ['fork_layer'], transB=1)
  graph.node.insert(list(graph.node).index(list(shared.values())[-1]) + 1, layer)
  rest = {name: t for name, t in outputs.items() if name not in shared}
  return [*shared, *rest], ['fork_layer', *rest.values()]


def extract(source, inputs, renames, output_names, extra_nodes=(), extra_weights=()):
  """keep only what is needed to get from the inputs to the outputs"""
  model = onnx.load(source)
  graph = model.graph
  props = {p.key: p.value for p in model.metadata_props}
  slices = pickle.loads(base64.b64decode(props['output_slices']))
  made_by = {o: n for n in graph.node for o in n.output}

  # all outputs are joined at the very end, in the order of the slices
  joined = made_by[made_by['outputs'].input[0]].input
  tensors = dict(zip(sorted(slices, key=lambda k: slices[k].start), joined, strict=True))
  names, outputs = stack_layers(graph, {k: tensors[k] for k in output_names})

  for node in graph.node:
    node.input[:] = [renames.get(i, i) for i in node.input]
  graph.initializer.extend(extra_weights)
  given = {i.name for i in inputs} | {o for n in extra_nodes for o in n.output}
  needed, nodes = {*outputs, *(i for n in extra_nodes for i in n.input)}, []
  for node in reversed(graph.node):
    if any(o in needed for o in node.output):
      nodes.append(node)
      needed |= set(node.input) - given

  new_slices, size = {}, 0
  for name in names:
    length = slices[name].stop - slices[name].start
    new_slices[name] = slice(size, size + length)
    size += length
  pad = -size % 4 or 4  # the GPU works on groups of 4
  new_slices['pad'] = slice(size, size + pad)

  weights = [w for w in graph.initializer if w.name in needed] + [numpy_helper.from_array(np.zeros((1, pad), dtype=np.float16), 'pad')]
  join = helper.make_node('Concat', [*outputs, 'pad'], ['outputs'], axis=1)
  result = helper.make_tensor_value_info('outputs', TensorProto.FLOAT16, [1, size + pad])
  new = helper.make_model(helper.make_graph([*extra_nodes, *reversed(nodes), join], graph.name, inputs, [result], weights),
                          opset_imports=model.opset_import, ir_version=model.ir_version, producer_name=model.producer_name)
  helper.set_model_props(new, {'model_checkpoint': props['model_checkpoint'], 'output_slices': base64.b64encode(pickle.dumps(new_slices)).decode()})
  onnx.checker.check_model(new)
  return new


def main(source, vision_path, policy_path):
  with open(source, 'rb') as f:
    assert hashlib.sha256(f.read()).hexdigest() == SOURCE_SHA256, "not the driving model of openpilot v1.0"

  vision_inputs = [helper.make_tensor_value_info(name, TensorProto.UINT8, [1, 12, 128, 256]) for name in VISION_INPUTS.values()]
  onnx.save(extract(source, vision_inputs, VISION_INPUTS, VISION_OUTPUTS), vision_path)

  shapes = {'desire_pulse': [1, 33, 8], 'traffic_convention': [1, 2], 'features_buffer': [1, 33, 512], 'action_t': [1, 2]}
  policy_inputs = [helper.make_tensor_value_info(name, TensorProto.FLOAT16, shape) for name, shape in shapes.items()]
  reshape = helper.make_node('Reshape', ['features_buffer', 'features_shape'], ['features'])
  features_shape = numpy_helper.from_array(np.array([1, 33, 1, 512], dtype=np.int64), 'features_shape')
  onnx.save(extract(source, policy_inputs, POLICY_INPUTS, POLICY_OUTPUTS, [reshape], [features_shape]), policy_path)


if __name__ == '__main__':
  main(*sys.argv[1:4])
