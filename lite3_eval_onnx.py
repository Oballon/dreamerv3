"""Evaluate an existing Lite3 DreamerV3 ONNX model in MuJoCo.

No re-export and no training. By default only the ONNX file and the training
config.yaml are needed. With --checkpoint, additionally verify JAX FP32
recurrent parity and compare original-precision native rollouts.
OFFLINE ONLY: no SDK or hardware control.
"""
import argparse
from pathlib import Path
import time

import numpy as np
import onnxruntime as ort

# Import first: sets JAX_PLATFORMS=cpu before importing JAX.
# JAX provides the original RNG schedule for reproducible comparisons.
from lite3_policy import Lite3Policy, open_checkpoint, seed_for, sha256
import elements
import jax
import jax.numpy as jnp
import embodied.jax.nets as nn
from dreamerv3.main import make_env
from ruamel.yaml import YAML


def make_session(model):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    return ort.InferenceSession(str(model), sess_options=options,
                                providers=["CPUExecutionProvider"])


class OnnxPolicy:
    def __init__(self, session, config):
        self.session = session
        d = config.agent.dyn.rssm
        self.shape = (1, int(d.stoch), int(d.classes))
        self.D = int(d.deter)
        # Ninjax's first nj.seed() uses split(seed, reserve=16)[1],
        # its second uses [2]. Match the native CPU JAX RNG during validation.
        # On-device callers must provide independent draws of the same laws.
        self.noise = jax.jit(lambda key: (
            jax.random.gumbel(jax.random.split(key, 16)[1], self.shape, jnp.float32),
            jax.random.normal(jax.random.split(key, 16)[2], (1, 12), jnp.float32)))

    def initial(self):
        return (np.zeros((1, self.D), np.float32),
                np.zeros(self.shape, np.float32),
                np.zeros((1, 12), np.float32))

    def step(self, state, obs, first, seed):
        d, s, a = (np.asarray(x, np.float32) for x in state)
        g, n = map(np.asarray, self.noise(jnp.asarray(seed)))
        inputs = dict(proprio=np.asarray(obs, np.float32)[None],
                      deter=d, stoch=s, prevact=a, is_first=np.array([[first]], bool),
                      gumbel=g, normal=n)
        d, s, raw, clipped = self.session.run(None, inputs)
        if not all(np.isfinite(x).all() for x in (d, s, raw, clipped)):
            raise FloatingPointError("Nonfinite ONNX outputs")
        if not np.array_equal(clipped, np.clip(raw, -1., 1.)):
            raise AssertionError("Invalid ONNX action clipping")
        return (d, s, raw), raw[0], clipped[0]


def env_for(config, xml):
    kwargs = {"xml": xml} if xml else {}
    if "record_trajectory" in config.env.lite3:
        kwargs["record_trajectory"] = False
    return make_env(config, 0, **kwargs)


def reference_state(state):
    return (np.asarray(state[0]["deter"], np.float32),
            np.asarray(state[0]["stoch"], np.float32),
            np.asarray(state[1]["action"], np.float32))


def parity(config, data, onnx_policy, steps, xml):
    # Reuse original learned layers, now in FP32. Equivalent precision is
    # essential: FP32 vs BF16 is a separate numerical/rollout comparison.
    nn.COMPUTE_DTYPE = jnp.float32
    ref = Lite3Policy(config.agent, data["params"])
    state = ref.initial(seed_for(config.seed, 0))
    exported = onnx_policy.initial()
    env = env_for(config, xml)
    action, reset, resets = np.zeros(12, np.float32), True, 0
    max_errors = np.zeros(3)
    timings = []
    try:
        for i in range(steps):
            obs = env.step(dict(action=action, reset=np.bool_(reset or i == steps // 2)))
            first = bool(obs["is_first"])
            resets += int(first)
            seed = seed_for(config.seed, int(data["counters"]["actions"]) + i)
            state, action = ref.step(state, obs["proprio"], first, seed)
            # Both paths receive the same observations and noise; each retains
            # its own carry, checking continuous recurrent consistency.
            start = time.perf_counter()
            exported, out, _ = onnx_policy.step(exported, obs["proprio"], first, seed)
            timings.append((time.perf_counter() - start) * 1000)
            for j, (a, b) in enumerate(zip(reference_state(state), exported)):
                max_errors[j] = max(max_errors[j], float(np.max(np.abs(a - b))))
                tol = 0. if j == 1 else 3e-4
                if not np.allclose(a, b, rtol=tol, atol=tol):
                    raise AssertionError(f"frame={i} state={j} FP32 parity error={max_errors[j]}")
            if first:
                fresh, _, _ = onnx_policy.step(onnx_policy.initial(),
                                                obs["proprio"], True, seed)
                for a, b in zip(exported, fresh):
                    np.testing.assert_allclose(a, b, atol=1e-6, rtol=1e-6)
            reset = bool(obs["is_last"])
        if resets < 2:
            raise AssertionError("Reset test did not run")
        print("FP32 parity frames:", steps, "resets:", resets)
        print("Max deter/stoch/raw-action errors:", max_errors.tolist())
        print("Local CPU step p50/p95 (ms, including JAX noise):",
              np.percentile(timings[1:], [50, 95]).round(3).tolist())
        print("PASS: JAX FP32 / ONNX FP32 recurrent inference parity")
    finally:
        env.close()


def evaluate(config, data, onnx_policy, episodes, xml, backend, start_counter):
    # Independent complete simulation rollouts, same counter schedule as native.
    use_onnx = backend == "ONNX_FP32"
    if not use_onnx:
        nn.COMPUTE_DTYPE = getattr(jnp, config.jax.compute_dtype)
        ref = Lite3Policy(config.agent, data["params"])
    env = env_for(config, xml)
    counter = int(start_counter)
    all_rows = []
    try:
        for ep in range(episodes):
            carry = (onnx_policy.initial() if use_onnx else
                     ref.initial(seed_for(config.seed, 0)))
            act = np.zeros(12, np.float32)
            obs = env.step(dict(action=act, reset=np.bool_(True)))
            score, dx, fall, vx, heights = 0., 0., 0., [], []
            while True:
                seed = seed_for(config.seed, counter)
                counter += 1
                if use_onnx:
                    carry, act, _ = onnx_policy.step(
                        carry, obs["proprio"], bool(obs["is_first"]), seed)
                else:
                    carry, act = ref.step(
                        carry, obs["proprio"], bool(obs["is_first"]), seed)
                if obs["is_last"]:
                    break
                obs = env.step(dict(action=act, reset=np.bool_(False)))
                score += float(obs["reward"])
                dx += float(obs["log/dx"])
                fall += float(obs["log/fall"])
                vx.append(float(obs["log/vx"]))
                heights.append(float(obs["log/height"]))
            row = [score, np.mean(vx), dx, np.mean(heights), fall, len(vx),
                   np.sqrt(np.mean((np.asarray(vx) - float(config.env.lite3.speed)) ** 2))]
            all_rows.append(row)
            print(f"{backend} episode={ep+1}: score={row[0]:.3f} "
                  f"vx={row[1]:.4f} dx={row[2]:.4f} height={row[3]:.4f} "
                  f"falls={row[4]:.0f} steps={row[5]} vx_rmse={row[6]:.4f}",
                  flush=True)
        print(f"{backend} mean [score, vx, dx, height, falls, steps, vx_rmse]:",
              np.mean(all_rows, axis=0).round(4).tolist(), flush=True)
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Existing ONNX file")
    parser.add_argument("--run", required=True, help="Directory containing config.yaml")
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--checkpoint", help="Optional matching checkpoint for native comparison")
    parser.add_argument("--steps", type=int, default=1000,
                        help="Parity frames, used only with --checkpoint")
    parser.add_argument("--start-counter", type=int,
                        help="RNG counter; defaults to embedded counter (or 0 for older models)")
    parser.add_argument("--xml", help="Override XML if assets have moved")
    a = parser.parse_args()
    if a.episodes < 1 or a.steps < 4 or (a.start_counter is not None and a.start_counter < 0):
        parser.error("Require episodes >= 1, steps >= 4, and nonnegative start counter")
    model = Path(a.model).expanduser().resolve()
    run = Path(a.run).expanduser().resolve()
    cfgfile = run / "config.yaml"
    config = elements.Config(YAML(typ="safe").load(cfgfile.read_text()))
    if config.task != "lite3_walk" or config.random_agent:
        raise ValueError("Expected a trained lite3_walk configuration")
    session = make_session(model)
    meta = session.get_modelmeta().custom_metadata_map
    if meta.get("config_sha256") != sha256(cfgfile):
        raise ValueError("ONNX configuration hash mismatch or missing provenance")
    print("ONNX file:", model, flush=True)
    print("ONNX SHA256:", sha256(model))
    print("Source checkpoint:", meta.get("checkpoint", "unknown"))
    data = None
    if a.checkpoint:
        ckpt = Path(a.checkpoint).expanduser()
        if not ckpt.is_absolute():
            ckpt = run / "ckpt" / ckpt
        files = sorted(ckpt.glob("agent*.pkl"))
        expected = {k for k in meta if k.startswith("agent") and k.endswith(".pkl_sha256")}
        actual = {f.name + "_sha256" for f in files}
        if not expected or expected != actual or any(
            meta[f.name + "_sha256"] != sha256(f) for f in files
        ):
            raise ValueError("Checkpoint weight hashes do not match ONNX provenance")
        config, data = open_checkpoint(str(run), str(ckpt.resolve()))
    counter = (int(data["counters"]["actions"]) if data is not None else
               int(meta.get("agent_actions", "0")))
    if a.start_counter is not None:
        counter = a.start_counter
    print("Evaluation seed:", config.seed, "start counter:", counter)
    policy = OnnxPolicy(session, config)
    if data is not None:
        parity(config, data, policy, a.steps, a.xml)
        evaluate(config, data, policy, a.episodes, a.xml,
                 "NATIVE_" + str(config.jax.compute_dtype), counter)
    evaluate(config, data, policy, a.episodes, a.xml, "ONNX_FP32", counter)
    print("Offline evaluation only. NOT a real-robot deployment clearance.")


if __name__ == "__main__":
    main()
