"""Export the validated Lite3 DreamerV3 policy as a stateful FP32 ONNX graph.

Run on the training server, in the DreamerV3 repository root, next to
lite3_policy.py. Uses only the existing checkpoint and ONNX. Evaluate separately with
lite3_eval_onnx.py.
OFFLINE ONLY: no SDK, network, actuator or robot connection.
The graph uses explicit Gumbel and Gaussian random inputs. No hidden RNG
state, no training or model alteration. FP32 conversion must be validated in
simulation before considering deployment.
"""
import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper, TensorProto

# Reuse the already-tested checkpoint reader.
from lite3_policy import open_checkpoint, sha256


class Graph:
    """Static, batch-one graph. FP32 weights and standard opset 13 operators."""
    def __init__(self, params):
        self.params = params
        self.nodes, self.constants = [], []
        self.used = set()
        self.counter = 0

    def unique(self, prefix):
        self.counter += 1
        return f"{prefix}_{self.counter}"

    def const(self, value, dtype=np.float32):
        name = self.unique("const")
        self.constants.append(numpy_helper.from_array(np.asarray(value, dtype), name))
        return name

    def weight(self, name):
        if name not in self.used:
            data = np.asarray(self.params[name], np.float32)
            if not np.isfinite(data).all():
                raise ValueError(f"Nonfinite tensor {name}")
            self.constants.append(numpy_helper.from_array(data, name))
            self.used.add(name)
        return name

    def op(self, op, *inputs, **attrs):
        name = self.unique(op)
        self.nodes.append(helper.make_node(op, list(inputs), [name], **attrs))
        return name

    def reshape(self, x, shape):
        return self.op("Reshape", x, self.const(shape, np.int64))

    def concat(self, *xs):
        return self.op("Concat", *xs, axis=-1)

    def split(self, x, sizes):
        names = [self.unique("split") for _ in sizes]
        self.nodes.append(helper.make_node(
            "Split", [x, self.const(sizes, np.int64)], names, axis=-1))
        return names

    def linear(self, x, key):
        y = self.op("MatMul", x, self.weight(key + "/kernel"))
        return self.op("Add", y, self.weight(key + "/bias"))

    def block_linear(self, x, key):
        groups, insize, outsize = self.params[key + "/kernel"].shape
        # Batch one: group axis becomes the batched MatMul axis.
        x = self.reshape(x, [groups, 1, insize])
        y = self.op("MatMul", x, self.weight(key + "/kernel"))
        y = self.reshape(y, [1, groups * outsize])
        return self.op("Add", y, self.weight(key + "/bias"))

    def rms_silu(self, x, key):
        x2 = self.op("Mul", x, x)
        mean = self.op("ReduceMean", x2, axes=[-1], keepdims=1)
        den = self.op("Sqrt", self.op("Add", mean, self.const(1e-4)))
        factor = self.op("Mul", self.op("Div", self.const(1.), den),
                         self.weight(key + "/scale"))
        x = self.op("Mul", x, factor)
        return self.op("Mul", x, self.op("Sigmoid", x))

    def output(self, x, name):
        self.nodes.append(helper.make_node("Identity", [x], [name]))


def make_onnx(config, data, provenance):
    c = config.agent
    e, d, p = c.enc.simple, c.dyn.rssm, c.policy
    if (c.enc.typ, c.dyn.typ, c.dec.typ, c.policy_dist_cont) != (
        "simple", "rssm", "simple", "bounded_normal"
    ):
        raise ValueError("Unsupported DreamerV3 configuration")
    if any(x.act != "silu" or x.norm != "rms" for x in (e, d, p)):
        raise ValueError("Only the validated SiLU/RMS configuration is supported")
    D, S, C, G, H = map(int, (d.deter, d.stoch, d.classes, d.blocks, d.hidden))
    if D % G:
        raise ValueError("Invalid RSSM block dimensions")
    g = Graph(data["params"])

    # Encoder: physical observation preprocessing was already done by caller.
    x = "proprio"
    if e.symlog:
        x = g.op("Mul", g.op("Sign", x), g.op(
            "Log", g.op("Add", g.const(1.), g.op("Abs", x))))
    for i in range(int(e.layers)):
        x = g.rms_silu(g.linear(x, f"enc/mlp{i}"), f"enc/mlp{i}norm")
    tokens = x

    # Reset the old RSSM state and previous RAW action; do not reset the new obs.
    z = g.const(0.)
    deter = g.op("Where", "is_first", z, "deter")
    reset3 = g.reshape("is_first", [1, 1, 1])
    stoch = g.op("Where", reset3, z, "stoch")
    prevact = g.op("Where", "is_first", z, "prevact")
    prevact = g.op("Div", prevact, g.op("Max", g.const(1.), g.op("Abs", prevact)))

    # RSSM block-GRU update, matching dreamerv3/rssm.py::_core.
    stoch = g.reshape(stoch, [1, S * C])
    parts = []
    for i, value in enumerate((deter, stoch, prevact)):
        parts.append(g.rms_silu(g.linear(value, f"dyn/dynin{i}"),
                                f"dyn/dynin{i}norm"))
    x = g.reshape(g.concat(*parts), [1, 1, 3 * H])
    x = g.op("Expand", x, g.const([1, G, 3 * H], np.int64))
    x = g.concat(g.reshape(deter, [1, G, D // G]), x)
    x = g.reshape(x, [1, G * (D // G + 3 * H)])
    for i in range(int(d.dynlayers)):
        x = g.rms_silu(g.block_linear(x, f"dyn/dynhid{i}"), f"dyn/dynhid{i}norm")
    gates = g.reshape(g.block_linear(x, "dyn/dyngru"), [1, G, 3 * D // G])
    r, candidate, update = [g.reshape(t, [1, D]) for t in
                            g.split(gates, [D // G] * 3)]
    r = g.op("Sigmoid", r)
    candidate = g.op("Tanh", g.op("Mul", r, candidate))
    update = g.op("Sigmoid", g.op("Sub", update, g.const(1.)))
    new_deter = g.op("Add", g.op("Mul", update, candidate),
                     g.op("Mul", g.op("Sub", g.const(1.), update), deter))

    # Posterior categorical distribution, with the original uniform mixture.
    x = tokens if d.absolute else g.concat(new_deter, tokens)
    for i in range(int(d.obslayers)):
        x = g.rms_silu(g.linear(x, f"dyn/obs{i}"), f"dyn/obs{i}norm")
    logits = g.reshape(g.linear(x, "dyn/obslogit"), [1, S, C])
    if d.unimix:
        probs = g.op("Softmax", logits, axis=-1)
        probs = g.op("Add", g.op("Mul", probs, g.const(1. - d.unimix)),
                     g.const(d.unimix / C))
        logits = g.op("Log", probs)
    index = g.op("ArgMax", g.op("Add", logits, "gumbel"), axis=-1, keepdims=0)
    new_stoch = g.op("OneHot", index, g.const(C, np.int64),
                     g.const([0., 1.]), axis=-1)

    # Policy head: stochastic actions exactly as in bounded_normal, not argmax
    # or tanh of the sampled action. The raw sample can exceed [-1,1].
    x = g.concat(new_deter, g.reshape(new_stoch, [1, S * C]))
    for i in range(int(p.layers)):
        x = g.rms_silu(g.linear(x, f"pol/mlp/linear{i}"), f"pol/mlp/norm{i}")
    mean = g.op("Tanh", g.linear(x, "pol/head/action/mean"))
    std = g.op("Sigmoid", g.op("Add", g.linear(x, "pol/head/action/stddev"),
                              g.const(2.)))
    std = g.op("Add", g.op("Mul", std, g.const(p.maxstd - p.minstd)),
               g.const(p.minstd))
    raw = g.op("Add", mean, g.op("Mul", std, "normal"))
    clipped = g.op("Clip", raw, g.const(-1.), g.const(1.))
    for tensor, name in ((new_deter, "next_deter"), (new_stoch, "next_stoch"),
                         (raw, "raw_action"), (clipped, "action")):
        g.output(tensor, name)

    F, B = TensorProto.FLOAT, TensorProto.BOOL
    v = helper.make_tensor_value_info
    inputs = [v("proprio", F, [1, 45]), v("deter", F, [1, D]),
              v("stoch", F, [1, S, C]), v("prevact", F, [1, 12]),
              v("is_first", B, [1, 1]), v("gumbel", F, [1, S, C]),
              v("normal", F, [1, 12])]
    outputs = [v("next_deter", F, [1, D]), v("next_stoch", F, [1, S, C]),
               v("raw_action", F, [1, 12]), v("action", F, [1, 12])]
    graph = helper.make_graph(g.nodes, "Lite3DreamerV3", inputs, outputs, g.constants)
    model = helper.make_model(graph, producer_name="lite3_export",
                              opset_imports=[helper.make_opsetid("", 13)],
                              ir_version=8)
    helper.set_model_props(model, {
        "checkpoint": str(provenance),
        "compute_dtype_source": str(config.jax.compute_dtype),
        "compute_dtype_export": "float32",
        "control_interface": "offline_only",
        "prevact": "raw_action (not clipped)",
        "observation_last_action": "action (clipped)",
    })
    onnx.checker.check_model(model, full_check=True)
    print("Exported policy weight count:", sum(data["params"][k].size for k in g.used))
    return model


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--run", required=True)
    args.add_argument("--checkpoint", required=True,
                      help="Fixed timestamp directory name or absolute path")
    args.add_argument("--out", required=True)
    a = args.parse_args()
    out = Path(a.out).expanduser().resolve()
    if out.exists():
        raise FileExistsError(f"Will not overwrite {out}")
    config, data = open_checkpoint(a.run, a.checkpoint)
    run = Path(a.run).expanduser().resolve()
    ckpt = Path(a.checkpoint).expanduser()
    if not ckpt.is_absolute():
        ckpt = run / "ckpt" / ckpt
    model = make_onnx(config, data, ckpt.resolve())
    onnx.helper.set_model_props(model, {
        **{p.key: p.value for p in model.metadata_props},
        "config_sha256": sha256(run / "config.yaml"),
        "training_seed": str(config.seed),
        "agent_actions": str(data["counters"]["actions"]),
        **{f"{f.name}_sha256": sha256(f) for f in ckpt.glob("agent*.pkl")},
    })
    if out.exists():
        raise FileExistsError(f"Will not overwrite {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, out)
    print("ONNX file:", out)
    print("SHA256:", sha256(out))
    print("ONNX size bytes:", out.stat().st_size)
    print("PASS: ONNX graph export and structural validation")
    print("Run lite3_eval_onnx.py separately for numerical and rollout checks.")
    print("Offline only. NOT a real-robot deployment clearance.")


if __name__ == "__main__":
    main()
