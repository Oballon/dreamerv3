"""Render a recorded Lite3 evaluation trajectory. No policy inference.

From the DreamerV3 root (or any other directory):
    python lite3_video.py --replay /path/to/trajectory_000001.npz
    python lite3_video.py --replay /path/to/trajectory_000001.npz --size 640x480
"""
import argparse
import os
from pathlib import Path
import tempfile

os.environ.setdefault('MUJOCO_GL', 'egl')

import av
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

BASE = Path.home() / 'quadruped/logs/dreamerv3'
FPS = 25


def arguments():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--replay', required=True, type=Path, help='Recorded evaluation trajectory')
    ap.add_argument('--xml', type=Path, help='Override Lite3.xml path')
    ap.add_argument('--size', choices=['640x480', '1280x720'], default='1280x720')
    ap.add_argument('--out', type=Path, default=BASE / 'videos', help='MP4 output directory')
    return ap.parse_args()


class Frames:
    """Render one pose at a time; never stack episode images."""
    def __init__(self, model, renderer, trajectory, width, height, indices):
        self.d = mj.MjData(model)
        self.m, self.r, self.tr = model, renderer, trajectory
        self.idx = indices
        self.shape = (len(indices), height, width, 3)
        self.cam = mj.MjvCamera()
        self.cam.azimuth, self.cam.elevation = 111, -27
        self.cam.distance = 1.42
        self.opt = mj.MjvOption()
        self.opt.sitegroup[:] = 0
        self.opt.geomgroup[1] = 0
        self.opt.flags[mj.mjtVisFlag.mjVIS_RANGEFINDER] = False
        self.scale = height / 480
        self.dx = np.cumsum(trajectory['stats'][:, 2])
        def font(name, size):
            size = round(self.scale * size)
            try:
                return ImageFont.truetype(name, size)
            except OSError:
                try:
                    return ImageFont.load_default(size=size)
                except TypeError:
                    return ImageFont.load_default()
        self.title = font('DejaVuSans-Bold.ttf', 14)
        self.numbers = font('DejaVuSansMono.ttf', 14)

    def __getitem__(self, index):
        i = self.idx[index]
        self.d.qpos[:] = self.tr['qpos'][i]
        mj.mj_forward(self.m, self.d)
        # Fixed world orientation: turns and backward drift remain visible.
        x, y = self.d.body('TORSO').xpos[:2]
        self.cam.lookat[:] = [x + .025, y, .23]
        self.r.update_scene(self.d, camera=self.cam, scene_option=self.opt)
        image = Image.fromarray(self.r.render())
        draw = ImageDraw.Draw(image, 'RGBA')
        t, vx, _, _, fall, _ = self.tr['stats'][i]
        s = self.scale
        w, h = image.size
        draw.rectangle((0, 0, w, round(36*s)), fill=(13, 26, 43, 240))
        draw.text((12*s, 9*s), 'LITE3  /  SIM', font=self.title, fill='#78e3da')
        label = f'{t:05.2f} s   vx {vx:+.2f} m/s   X {self.dx[i]:+.2f} m'
        draw.text((w-12*s, 9*s), label, font=self.numbers, anchor='ra', fill='white')
        draw.rectangle((0, h-4*s, w*(index+1)/self.shape[0], h), fill='#31c8b6')
        if fall:
            draw.text((12*s, 43*s), 'FALL', font=self.title, fill='#ff5829')
        if (index+1) % 100 == 0:
            print(f'Rendered {index+1}/{self.shape[0]}', flush=True)
        return np.ascontiguousarray(image)


def export(args, video, tr):
    rows, poses = tr['stats'], tr['qpos']
    n = len(rows)-1
    if (n < 1 or rows.shape != (n+1, 6) or poses.shape != (n+1, 19) or
            not np.isfinite(rows).all() or not np.isfinite(poses).all() or
            not np.allclose(rows[:, 0], .02*np.arange(n+1))):
        raise ValueError('Expected a finite 50 Hz Lite3 trajectory with a reset frame')
    xml = Path(args.xml or str(tr['xml'])).expanduser().resolve()
    m = mj.MjModel.from_xml_path(str(xml))
    if (m.nq, m.nv, m.nu) != (19, 18, 12):
        raise ValueError('Incompatible MJCF')
    width, height = map(int, args.size.split('x'))
    # All visualization changes are confined to a separate model after evaluation.
    m.vis.global_.offwidth = width
    m.vis.global_.offheight = height
    m.vis.quality.shadowsize = 1024
    m.vis.quality.offsamples = 2
    m.vis.headlight.ambient[:] = [.32, .34, .38]
    m.vis.headlight.diffuse[:] = .38
    m.vis.headlight.specular[:] = .16
    m.vis.map.znear, m.vis.map.zfar = .04, 15.
    m.mat_specular[:] = .18
    floor = m.geom('floor').id
    if m.geom_matid[floor] >= 0:
        m.mat_rgba[m.geom_matid[floor], :3] = .77
    for i in range(m.ngeom):
        g = m.geom(i)
        if g.name.endswith('_visual'):
            light = 'TORSO' in g.name or 'THIGH' in g.name
            g.rgba[:] = [.64, .70, .76, 1.] if light else [.24, .32, .41, 1.]
    indices = list(range(2, n+1, 2))
    if n % 2:
        indices.append(n)
    # Keep the previous 25 FPS rendering, but write a single MP4 directly.
    fd, name = tempfile.mkstemp(prefix='.lite3-', suffix='.mp4', dir=video.parent)
    os.close(fd)
    tmp = Path(name)
    try:
        with mj.Renderer(m, height=height, width=width) as renderer:
            frames = Frames(m, renderer, tr, width, height, indices)
            with av.open(str(tmp), mode='w', format='mp4') as output:
                stream = output.add_stream('h264', rate=FPS)
                stream.width, stream.height = width, height
                stream.pix_fmt = 'yuv420p'
                for i in range(len(indices)):
                    frame = av.VideoFrame.from_ndarray(frames[i], format='rgb24')
                    frame.pts = i
                    output.mux(stream.encode(frame))
                output.mux(stream.encode(None))
        with av.open(str(tmp)) as src:
            stream = src.streams.video[0]
            codec = stream.codec_context
            if (codec.width, codec.height, stream.average_rate) != (width, height, FPS):
                raise RuntimeError('Unexpected video dimensions or frame rate')
            count = sum(1 for frame in src.decode(video=0))
            if count != len(indices):
                raise RuntimeError(f'Decoded {count} of {len(indices)} frames')
        tmp.replace(video)
    finally:
        tmp.unlink(missing_ok=True)
    print(f'PASS {count} frames at {FPS} fps | {count/FPS:.2f} s\nMP4: {video}')


def main():
    args = arguments()
    replay = args.replay.expanduser().resolve()
    with np.load(replay, allow_pickle=False) as src:
        tr = dict(src)
    parent = args.out.expanduser().resolve()
    parent.mkdir(parents=True, exist_ok=True)
    video = parent / f'{replay.parent.parent.name}_{replay.stem}_{args.size}.mp4'
    print('Trajectory:', replay, flush=True)
    if 'checkpoint' in tr:
        print('Checkpoint:', str(tr['checkpoint']), flush=True)
    export(args, video, tr)


if __name__ == '__main__':
    main()
