"""Offline Lite3 policy inference and parity check for this DreamerV3 version.

Place in the DreamerV3 repository root. Reuses existing JAX/Ninjax layers.
No training, weight updates, network/SDK connections, or robot commands.
Only load trusted, locally produced DreamerV3 checkpoints (pickle format).
"""
import argparse
import hashlib
import os
from pathlib import Path

# The deployment-shaped validation runs on CPU, without CUDA initialization.
os.environ["JAX_PLATFORMS"] = "cpu"

import elements
import embodied.jax
import embodied.jax.nets as nn
import jax
import jax.numpy as jnp
import ninjax as nj
import numpy as np
from dreamerv3 import rssm
from ruamel.yaml import YAML


def seed_for(seed, counter):
    # Same RNG construction as embodied/jax/agent.py::_seeds.
    return np.random.default_rng([seed, counter]).integers(
        0, np.iinfo(np.uint32).max, (2,), np.uint32
    )


class Lite3Policy:
    """Only encoder, posterior RSSM update, and action distribution.

    Input: one already constructed 45-D proprio observation + reset flag.
    Explicit recurrent state: deter, stoch, previous raw policy action.
    Output: new state and a 12-D action; no joint target calculation.
    """

    def __init__(self, config, params):
        self.params = {
            k: jnp.asarray(v) for k, v in params.items()
            if k.startswith(("enc/", "dyn/", "pol/"))
        }
        for name in ("enc/", "dyn/", "pol/"):
            if not any(k.startswith(name) for k in self.params):
                raise ValueError(f"Missing trained weights: {name}")
        if (config.enc.typ, config.dyn.typ, config.dec.typ) != (
            "simple", "rssm", "simple"
        ):
            raise ValueError("Unsupported encoder/RSSM/decoder configuration")
        obs = {"proprio": elements.Space(np.float32, (45,))}
        act = {"action": elements.Space(np.float32, (12,), -1, 1)}
        self.enc = rssm.Encoder(obs, **config.enc.simple, name="enc")
        self.dyn = rssm.RSSM(act, **config.dyn.rssm, name="dyn")
        self.pol = embodied.jax.MLPHead(
            act, {"action": config.policy_dist_cont}, **config.policy, name="pol"
        )
        self._init = jax.jit(nj.pure(self._initial))
        self._step = jax.jit(nj.pure(self._forward))

    def _initial(self):
        return self.dyn.initial(1), {"action": jnp.zeros((1, 12), jnp.float32)}

    def _forward(self, state, proprio, reset):
        dyn, prevact = state
        _, _, tokens = self.enc(
            {}, {"proprio": proprio}, reset, training=False, single=True
        )
        dyn, _, feat = self.dyn.observe(
            dyn, tokens, prevact, reset, training=False, single=True
        )
        x = jnp.concatenate([
            nn.cast(feat["deter"]),
            nn.cast(feat["stoch"].reshape((1, -1))),
        ], -1)
        dist = self.pol(x, bdims=1)
        act = jax.tree.map(lambda x: x.sample(nj.seed()), dist)
        return (dyn, act), act["action"]

    def initial(self, seed):
        _, state = self._init(self.params, seed=jnp.asarray(seed),
                              create=False, modify=False)
        return state

    def step(self, state, proprio, is_first, seed):
        if np.shape(proprio) != (45,) or not np.isfinite(proprio).all():
            raise ValueError("Expected finite 45-D proprio observation")
        _, (new_state, action) = self._step(
            self.params, state, jnp.asarray(proprio, dtype=jnp.float32)[None],
            jnp.asarray([is_first], dtype=bool),
            seed=jnp.asarray(seed), create=False, modify=False,
        )
        action = np.asarray(action[0], dtype=np.float32)
        if action.shape != (12,) or not np.isfinite(action).all():
            raise ValueError("Invalid policy output")
        # bounded_normal bounds its mean, not its random sample.
        # Raw action is retained in RSSM carry; clip only at the env boundary.
        return new_state, action


class Capture:
    def load(self, data):
        self.data = data

    def save(self):
        raise RuntimeError("Read-only checkpoint loader")


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def open_checkpoint(run, checkpoint):
    run = Path(run).expanduser().resolve()
    if checkpoint:
        path = Path(checkpoint).expanduser()
        if not path.is_absolute():
            path = run / "ckpt" / path
    else:
        name = (run / "ckpt/latest").read_text().strip()
        path = run / "ckpt" / name
    path = path.resolve()
    if not (path / "done").is_file():
        raise ValueError(f"Incomplete checkpoint: {path}")
    config_file = run / "config.yaml"
    config = elements.Config(YAML(typ="safe").load(config_file.read_text()))
    if config.task != "lite3_walk" or config.random_agent:
        raise ValueError("Expected a trained lite3_walk task")
    cp = elements.Checkpoint()
    cp.agent, cp.step = Capture(), Capture()
    cp.load(str(path), keys=["agent", "step"])
    data = cp.agent.data
    print("Checkpoint:", path, flush=True)
    print("Checkpoint step:", cp.step.data)
    print("Agent counters:", data["counters"])
    print("Training ratio:", config.run.train_ratio)
    print("Training seed:", config.seed)
    print("Compute dtype:", config.jax.compute_dtype)
    print("Config SHA256:", sha256(config_file))
    for file in sorted(path.glob("agent*.pkl")):
        print(file.name + " SHA256:", sha256(file))
    return config, data


def check_equal(label, a, b, atol, rtol):
    a, b = np.asarray(a, np.float32), np.asarray(b, np.float32)
    if a.shape != b.shape:
        raise AssertionError(f"{label}: shape {a.shape} != {b.shape}")
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise AssertionError(f"{label}: nonfinite values")
    err = float(np.max(np.abs(a - b)))
    if not np.allclose(a, b, atol=atol, rtol=rtol):
        raise AssertionError(f"{label}: max_abs_error={err:.8g}")
    return err


def verify(config, data, steps, xml):
    # Import original agent only in the test harness, not independent inference.
    from dreamerv3.agent import Agent
    from dreamerv3.main import make_env

    nn.COMPUTE_DTYPE = getattr(jnp, config.jax.compute_dtype)
    print("JAX:", jax.__version__, jax.devices())

    # The original unwrapped Agent.policy is the reference. Bypass the
    # embodied training/sharding wrapper and its optimizer initialization.
    model_config = elements.Config(
        **config.agent, replay_context=config.replay_context
    )
    kwargs = {"xml": xml} if xml else {}
    # Do not record a second trajectory or change the training config.
    envcfg = config.env.lite3
    if "record_trajectory" in envcfg:
        kwargs["record_trajectory"] = False
    env = make_env(config, 0, **kwargs)
    try:
        obs_space = {k: v for k, v in env.obs_space.items()
                     if not k.startswith("log/")}
        act_space = {k: v for k, v in env.act_space.items() if k != "reset"}
        if set(obs_space) != {
            "proprio", "reward", "is_first", "is_last", "is_terminal"
        } or obs_space["proprio"].shape != (45,):
            raise ValueError(f"Unexpected observations: {obs_space}")
        if set(act_space) != {"action"} or act_space["action"].shape != (12,):
            raise ValueError(f"Unexpected actions: {act_space}")

        ref = object.__new__(Agent)
        ref.__init__(obs_space, act_space, model_config)
        ref_params = {
            k: jnp.asarray(v) for k, v in data["params"].items()
            if k.startswith(("enc/", "dyn/", "dec/", "pol/"))
        }
        ref_init = jax.jit(nj.pure(ref.init_policy), static_argnums=(1,))
        ref_step = jax.jit(nj.pure(ref.policy), static_argnums=(3,))
        seed0 = seed_for(config.seed, 0)
        _, ref_state = ref_init(ref_params, 1, seed=jnp.asarray(seed0),
                                create=False, modify=False)
        if ref_state[0] or ref_state[2]:
            raise ValueError("Unexpected nonempty encoder/decoder carry")
        policy = Lite3Policy(config.agent, data["params"])
        state = policy.initial(seed0)
        for name in ("deter", "stoch"):
            print(f"RSSM {name}:", state[0][name].shape[1:])
        print("Policy parameter count:", sum(x.size for x in policy.params.values()))

        # Both CPU functions preserve the training compute dtype. Discrete
        # latent samples must be identical; floating values allow roundoff.
        atol = rtol = 1e-5
        errors = dict(action=0.0, deter=0.0, stoch=0.0, prevact=0.0)
        reset_count = 0
        clipped_components = 0
        action = np.zeros(12, np.float32)
        reset = True
        for i in range(steps):
            # Force a mid-test reset without discarding state, as in the driver.
            reset = reset or i == steps // 2
            obs = env.step({"action": action, "reset": np.bool_(reset)})
            first = bool(obs["is_first"])
            x = obs["proprio"]
            seed = seed_for(config.seed, int(data["counters"]["actions"]) + i)
            if first:
                check_equal("reset previous observed action", x[33:45],
                            np.zeros(12), 0, 0)
            else:
                check_equal("observed previous clipped action", x[33:45],
                            np.clip(action, -1, 1), 1e-6, 1e-6)
            batch = {k: jnp.asarray(obs[k])[None] for k in obs_space}
            _, (ref_state, ref_act, outs) = ref_step(
                ref_params, ref_state, batch, "eval", seed=jnp.asarray(seed),
                create=False, modify=False,
            )
            for v in jax.tree.leaves(outs["finite"]):
                if not np.asarray(v).all():
                    raise ValueError("Native policy reports nonfinite values")
            state, actual = policy.step(state, x, first, seed)
            action = np.asarray(ref_act["action"][0], np.float32)
            clipped_components += int(np.count_nonzero(np.abs(action) > 1))
            pairs = {
                "action": (action, actual),
                "deter": (ref_state[1]["deter"], state[0]["deter"]),
                "stoch": (ref_state[1]["stoch"], state[0]["stoch"]),
                "prevact": (ref_state[3]["action"], state[1]["action"]),
            }
            for name, (a, b) in pairs.items():
                tol = 0 if name == "stoch" else atol
                error = check_equal(f"frame {i} {name}", a, b, tol, tol)
                errors[name] = max(errors[name], error)
            if first:
                reset_count += 1
                fresh, fresh_action = policy.step(
                    policy.initial(seed0), x, True, seed
                )
                check_equal("reset action", actual, fresh_action, atol, rtol)
                check_equal("reset deter", state[0]["deter"],
                            fresh[0]["deter"], atol, rtol)
                check_equal("reset stoch", state[0]["stoch"],
                            fresh[0]["stoch"], 0, 0)
            reset = bool(obs["is_last"])
            if i in (0, steps // 2, steps - 1):
                print(f"frame={i} reset={first} max_action_err="
                      f"{errors['action']:.8g}", flush=True)
        if reset_count < 2:
            raise AssertionError("Expected first frame and mid-test reset")
        print("Frames:", steps, "Resets:", reset_count)
        print(f"Raw action components outside [-1, 1]: "
              f"{clipped_components}/{steps * 12}")
        for name, error in errors.items():
            print(f"Max {name} error: {error:.8g}")
        print("PASS: native/independent action and RSSM carry parity, reset parity")
        print("Offline test only; NOT a real-robot deployment clearance.")
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, help="Training run directory")
    parser.add_argument("--checkpoint", help="Timestamp directory name or absolute path")
    parser.add_argument("--steps", type=int, default=120)
    parser.add_argument("--xml", help="Override XML path if the model has moved")
    args = parser.parse_args()
    if args.steps < 4:
        parser.error("--steps must be at least 4")
    config, data = open_checkpoint(args.run, args.checkpoint)
    verify(config, data, args.steps, args.xml)


if __name__ == "__main__":
    main()
