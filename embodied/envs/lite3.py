"""Flat-ground Lite3 velocity tracking in MuJoCo. Simulation only."""
import functools
from pathlib import Path

import elements
import embodied
import mujoco as mj
import numpy as np


class Lite3(embodied.Env):

  JOINTS = tuple(f'{leg}_{joint}_joint' for leg in ('FL', 'FR', 'HL', 'HR')
                 for joint in ('HipX', 'HipY', 'Knee'))
  Q0 = np.tile([0., -.65, 1.30], 4)
  SCALE = np.tile([.125, .25, .25], 4)
  # Official Lite3 max torque: HipX/HipY 24 Nm, Knee 36 Nm.
  TORQUE_LIMIT = np.tile([24., 24., 36.], 4)
  DT = .020

  def __init__(self, task, xml='', speed=.5, length=1000,
               trajectory_dir='', checkpoint=''):
    if task != 'walk' or length < 1 or not np.isfinite(speed) or speed <= 0:
      raise ValueError((task, speed, length))
    path = Path(xml).expanduser() if xml else (
        Path(__file__).resolve().parents[1] / 'mjcf' / 'lite3' / 'Lite3.xml')
    if not path.is_file():
      raise FileNotFoundError(f'{path} missing. Set --env.lite3.xml /path/to/Lite3.xml')
    self.model = m = mj.MjModel.from_xml_path(str(path.resolve()))
    self.data = mj.MjData(m)
    self._count = round(self.DT / m.opt.timestep)
    if self._count < 1 or not np.isclose(self._count * m.opt.timestep, self.DT):
      raise ValueError('Physics steps must exactly divide 20 ms')
    ids = np.array([m.joint(name).id for name in self.JOINTS])
    if ((m.nq, m.nv, m.nu) != (19, 18, 12) or
        not np.array_equal(m.actuator_trnid[:, 0], ids) or
        not np.all(m.actuator_trntype == mj.mjtTrn.mjTRN_JOINT) or
        not np.all(m.actuator_gear[:, 0] == 1) or
        not np.all(m.actuator_ctrllimited)):
      raise ValueError('Expected official Lite3 model with 12 ordered unit-gear motors')
    self._q, self._v = m.jnt_qposadr[ids], m.jnt_dofadr[ids]
    self._base = m.joint('floating_base').qposadr.item()
    # Keep the vendor XML unchanged; enforce hardware limits on the loaded model.
    m.actuator_ctrlrange[:] = np.stack(
        [-self.TORQUE_LIMIT, self.TORQUE_LIMIT], axis=-1)
    self._lo, self._hi = -self.TORQUE_LIMIT, self.TORQUE_LIMIT
    self._cmd = np.array([speed, 0., 0.])
    self._length = int(length)
    self._done = True
    self._trajectory_dir = Path(trajectory_dir).expanduser() if trajectory_dir else None
    self._trajectory_xml = str(path.resolve())
    self._trajectory_checkpoint = checkpoint
    self._trajectory_episode = 0

  @functools.cached_property
  def obs_space(self):
    return {
        'proprio': elements.Space(np.float32, (45,)),
        'reward': elements.Space(np.float32),
        'is_first': elements.Space(bool),
        'is_last': elements.Space(bool),
        'is_terminal': elements.Space(bool),
        'log/vx': elements.Space(np.float32),
        'log/height': elements.Space(np.float32),
        'log/fall': elements.Space(np.float32),
        'log/dx': elements.Space(np.float32),
    }

  @functools.cached_property
  def act_space(self):
    return {
        'action': elements.Space(np.float32, (12,), -1, 1),
        'reset': elements.Space(bool),
    }

  def step(self, action):
    m, d = self.model, self.data
    if self._done or action['reset']:
      mj.mj_resetData(m, d)
      d.qpos[self._q] = self.Q0
      # Near the floor, with clearance for the shank mesh as well as the foot.
      d.qpos[self._base + 2] = .350
      mj.mj_forward(m, d)
      self._prev = np.zeros(12, np.float32)
      self._steps = 0
      self._done = False
      return self._obs(first=True)
    a = np.asarray(action['action'], dtype=np.float32)
    if a.shape != (12,) or not np.isfinite(a).all():
      raise ValueError('Expected 12 finite actions')
    a = a.clip(-1., 1.)
    target = self.Q0 + self.SCALE * a
    old_x = d.qpos[self._base]
    for _ in range(self._count):
      torque = 30. * (target - d.qpos[self._q]) - d.qvel[self._v]
      d.ctrl[:] = torque.clip(self._lo, self._hi)
      mj.mj_step(m, d)
    # Synchronize derived poses and sensors with the last integrated state.
    mj.mj_forward(m, d)
    if (np.any(d.warning.number) or not np.isfinite(d.qacc).all() or
        not np.isclose(d.time, (self._steps + 1) * self.DT)):
      raise FloatingPointError(f'Unexpected MuJoCo state at t={d.time}')
    change = np.mean((a - self._prev) ** 2)
    self._prev = a
    self._steps += 1
    return self._obs(change=change, dx=d.qpos[self._base] - old_x)

  def _obs(self, first=False, change=0., dx=0.):
    d = self.data
    rot = d.body('TORSO').xmat.reshape(3, 3)
    omega = d.sensor('imu_gyro').data
    gravity = -rot[2]
    obs = np.concatenate((
        .25 * omega, gravity, self._cmd, d.qpos[self._q] - self.Q0,
        .05 * d.qvel[self._v], self._prev)).astype(np.float32)
    # Heading-frame velocity is privileged reward information only.
    heading = rot[:2, 0]
    heading = heading / max(1e-8, np.linalg.norm(heading))
    vel = d.sensor('TORSO_site_linvel').data
    vx = heading @ vel[:2]
    vy = heading[0] * vel[1] - heading[1] * vel[0]
    height = d.qpos[self._base + 2]
    upright = rot[2, 2]
    fall = height < .18 or upright < .60
    self._done = bool(fall or self._steps >= self._length)
    tracking = np.exp(-((vx - self._cmd[0]) ** 2 + vy ** 2) / .16)
    reward = (.8 * tracking + .2 * upright - .05 * omega[2] ** 2
              - .02 * change - float(fall))
    if not np.isfinite(obs).all() or not np.isfinite(reward):
      raise FloatingPointError('Invalid Lite3 observation or reward')
    result = {
        'proprio': obs,
        'reward': np.float32(0 if first else reward),
        'is_first': np.bool_(first),
        'is_last': np.bool_(self._done),
        'is_terminal': np.bool_(fall),
        'log/vx': np.float32(vx),
        'log/height': np.float32(height),
        'log/fall': np.float32(fall),
        'log/dx': np.float32(dx),
    }
    if self._trajectory_dir is not None:
      self._record_trajectory(result)
    return result

  def _record_trajectory(self, obs):
    # Record the exact evaluation state; do not add any policy observations.
    if obs['is_first']:
      self._trajectory_poses, self._trajectory_stats = [], []
    self._trajectory_poses.append(self.data.qpos.copy())
    self._trajectory_stats.append([
        self.data.time, obs['log/vx'], obs['log/dx'], obs['reward'],
        obs['log/fall'], obs['log/height']])
    if not obs['is_last']:
      return
    # Every worker has its own directory. Write only completed episodes.
    self._trajectory_dir.mkdir(parents=True, exist_ok=True)
    while True:
      self._trajectory_episode += 1
      path = self._trajectory_dir / f'trajectory_{self._trajectory_episode:06d}.npz'
      if not path.exists():
        break
    tmp = path.with_suffix('.tmp.npz')
    np.savez_compressed(
        tmp, qpos=np.asarray(self._trajectory_poses),
        stats=np.asarray(self._trajectory_stats, dtype=float),
        xml=self._trajectory_xml, checkpoint=self._trajectory_checkpoint,
        speed=float(self._cmd[0]))
    tmp.replace(path)
    print('Trajectory:', path, flush=True)
