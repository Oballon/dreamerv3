DreamerV3 · DMC 四足行走核心命令

任务 `dmc_quadruped_walk` ｜ 配置 `dmc_proprio` ｜ Bash · Conda · NVIDIA GPU · EGL  
2026-12-16 更新 · 仅用于 DMC 仿真。默认使用 **Scope + PyAV** 生成本地 MP4

# 首次配置与旧环境迁移

## pip 用户级默认源

每台机器、每个用户配置一次。清华源写入当前用户的 pip 配置，供各项目共用，不修改 Conda 的 channels。

```bash
conda activate dreamerv3
python -m pip config --user set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple
```

## DreamerV3 的三个运行变量

只在 `dreamerv3` 中设置 CUDA 后端、显存预分配和 EGL。已配置好这三项可直接跳过。工程、日志和权重使用显式路径。

```bash
conda activate dreamerv3
conda env config vars set -n dreamerv3 \
    JAX_PLATFORMS=cuda \
    XLA_PYTHON_CLIENT_PREALLOCATE=false \
    MUJOCO_GL=egl
conda deactivate
conda activate dreamerv3
conda env config vars list -n dreamerv3
```

## 新机器配置与环境记录（按需）

仅在新机器首次配置时使用。假定已有 Conda、兼容的 NVIDIA 驱动和 EGL 系统库。保留官方 requirements.txt，不使用聚合文件。优先使用清华源。

```bash
mkdir -p "$HOME/quadruped/projects"
cd "$HOME/quadruped/projects"
git clone https://github.com/Oballon/dreamerv3.git &&
cd dreamerv3 &&
conda create -n dreamerv3 python=3.11 -y &&
conda activate dreamerv3 &&
python -m pip config --user set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple &&
conda env config vars set -n dreamerv3 \
    JAX_PLATFORMS=cuda \
    XLA_PYTHON_CLIENT_PREALLOCATE=false \
    MUJOCO_GL=egl &&
conda deactivate &&
conda activate dreamerv3
```

### 安装与复查依赖

适用于已有仓库和 `dreamerv3` 环境的机器。补充文件仅在缺失时创建，原文件保留。安装沿用 pip 用户级默认源。

```bash
conda activate dreamerv3
cd ~/quadruped/projects/dreamerv3

python -m pip install -r requirements-dmc.txt -r requirements-plot.txt
python -m pip check
```

新机器需要另行迁移实验目录和权重。

### 保存当前软件环境

在工程根目录执行，将信息保存到仓库外，便于后续复现。pip 快照不含操作系统驱动，也不能单独恢复完整系统。旧实验完成后才采集的版本仅代表采集时的环境。

```bash
conda activate dreamerv3
cd ~/quadruped/projects/dreamerv3
META="$HOME/quadruped/logs/dreamerv3_env/$(date +%Y%m%d_%H%M%S)"
mkdir -p "$META"
git rev-parse HEAD > "$META/commit.txt"
git status --short > "$META/git-status.txt"
python -m pip freeze > "$META/requirements-lock.txt"
conda env config vars list > "$META/conda-vars.txt"
nvidia-smi > "$META/nvidia-smi.txt"
```

# tmux 会话管理

用于保持服务器训练任务持续运行，SSH 断开不影响会话内正在运行的程序。

## 创建与进入会话

```bash
tmux new -s lite3_r256
tmux ls
tmux attach -t lite3_r256
```

## 会话管理

| 操作 | 命令 |
|---|---|
| 创建会话 | `tmux new -s 会话名` |
| 查看所有会话 | `tmux ls` |
| 进入会话 | `tmux attach -t 会话名` |
| 切换会话 | `tmux switch-client -t 会话名` |
| 重命名会话 | `tmux rename-session -t 旧名称 新名称` |
| 删除指定会话 | `tmux kill-session -t 会话名` |

## 常用快捷键

先按 `Ctrl+B`，松开后再按对应按键。

| 按键 | 功能 |
|---|---|
| `D` | 暂离会话，保持任务运行 |
| `S` | 查看并切换会话 |
| `C` | 创建新窗口 |
| `N` | 下一个窗口 |
| `P` | 上一个窗口 |
| `%` | 左右分屏 |
| `"` | 上下分屏 |
| 方向键 | 切换窗格 |
| `[` | 进入历史输出查看模式 |

进入历史输出查看模式后，可使用方向键及 PageUp、PageDown 滚动，按 `Q` 退出。

## 停止任务与关闭会话

- `Ctrl+C`：停止当前前台程序。
- `exit`：关闭当前 Shell。
- `tmux kill-session -t 会话名`：关闭指定会话及其中的任务。

注意：停止训练前应确认最新 checkpoint 已保存。仅需断开 SSH 时，使用 Ctrl+B 后按 D，无需停止训练。


# 常规训练

## 每次登录进入工程

```bash
nvidia-smi
export CUDA_VISIBLE_DEVICES=0
```

共享服务器的 GPU 编号按实际分配选择，不随环境固定。仅在手动分配给你的是 GPU 0 且调度器未设置可见设备时，执行 `export CUDA_VISIBLE_DEVICES=0`。


## 新训练、续训与监控

长任务可在服务器上使用 `tmux new -s dreamer` 启动会话。按 Ctrl+B，松开后按 D 暂离，使用 `tmux attach -t dreamer` 返回。按服务器分配使用 GPU。

### 新建训练

配置 `dmc_proprio` 的默认总目标为 1,100,000 步，训练比例 1024。短跑测试可增加 `--run.steps 10000`。默认种子为 0，调整种子时同步修改实验名末尾和 `--seed`。目录已存在时停止启动，防止误续训。

```bash
conda activate dreamerv3
cd ~/quadruped/projects/dreamerv3

export CUDA_VISIBLE_DEVICES=0

python dreamerv3/main.py \
    --configs dmc_proprio \
    --task dmc_quadruped_walk \
    --jax.platform cuda \
    --logdir ~/quadruped/logs/dreamerv3/train/{timestamp}-dmc_quadruped_walk-dreamerv3-0
```

### 断点续训

适用于 `dmc_proprio`、`dmc_quadruped_walk`、种子 0 的训练。核对原实验配置，确保模型、任务、种子一致。续训会向原目录追加日志并更新权重。`--run.steps` 表示训练总目标，已经达到目标时需显式指定更大的值才会继续采样。

```bash
conda activate dreamerv3
cd ~/quadruped/projects/dreamerv3

export CUDA_VISIBLE_DEVICES=0

python dreamerv3/main.py \
    --configs dmc_proprio \
    --task dmc_quadruped_walk \
    --jax.platform cuda \
    --logdir ~/quadruped/logs/dreamerv3/train/run-dmc_quadruped_walk-dreamerv3-0
```

指定原实验目录自动恢复训练。--run.steps 表示累计目标步数，已完成的实验需要提高目标步数才能继续训练。

### 监控指定训练

#### GPU 资源监控

```bash
watch -n 2 nvidia-smi
```

每隔 2 秒刷新 GPU 利用率、显存占用及运行进程。

查看最新一条训练指标：

```bash
tail -n 1 ~/quadruped/logs/dreamerv3/train/run-dmc_quadruped_walk-dreamerv3-0/metrics.jsonl | python -m json.tool
```

根据实际实验名称替换日志目录，按 `Ctrl+C` 退出监控。

#### Scope 网页可视化

服务器启动 Scope：

```bash
conda activate dreamerv3

SCOPE_BASEDIR="$HOME/quadruped/logs" \
python -c 'import uvicorn; uvicorn.run("scope_viewer.server:app", host="127.0.0.1", port=8000)'
```

本地终端建立 SSH 端口转发：

```bash
ssh -N -L 8000:127.0.0.1:8000 \
    -p <port> <user>@<train-host>
```

浏览器访问：http://localhost:8000



## 独立评估与得分统计

### 评估已训练模型

使用服务器分配的 GPU，只加载 Agent，不更新参数。运行 10,010 步，按每回合 1001 条记录预计得到 10 个完整回合。保留默认分辨率，输出 JSONL。

```bash
conda activate dreamerv3
cd ~/quadruped/projects/dreamerv3

python dreamerv3/main.py \
    --configs dmc_proprio \
    --task dmc_quadruped_walk \
    --jax.platform cuda \
    --script eval_only \
    --run.from_checkpoint ~/quadruped/logs/dreamerv3/train/run-dmc_quadruped_walk-dreamerv3-0/ckpt/20261216T031920F289933 \
    --run.envs 1 \
    --run.steps 10010 \
    --logger.outputs jsonl \
    --logdir ~/quadruped/logs/dreamerv3/eval/quadruped_walk_eval_{timestamp}
```

### 绘制训练曲线

只匹配当前实验，避免调试目录被解析为正式实验。目录名保持 `前缀-任务-方法-种子` 四段格式。

```bash
conda activate dreamerv3
cd ~/quadruped/projects/dreamerv3

python plot.py \
    --indirs \
        ~/quadruped/logs/dreamerv3/train/run-lite3_walk-dreamerv3_r64-0 \
    --pattern 'scores.jsonl' \
    --stats none \
    --bins 100 \
    --outdir ~/quadruped/logs/dreamerv3/plots \
    --filename lite3_walk_r64.png
```

`scores.jsonl` 记录回合得分，`metrics.jsonl` 包含训练指标。训练末尾的得分记录步数、保存权重时的步数和配置目标可能不同。

## 导出运动视频

### 生成一个回合

MuJoCo 渲染帧经 `log/image` 进入评估日志，Scope 用 PyAV 编码 MP4。本体感知策略的输入保持不变。PyAV 使用 FFmpeg 底层库，本流程不调用终端里的 `ffmpeg` 或 `ffprobe`。终端提示找不到这两个命令时，无需为本流程安装它们。

每次导出使用独立目录。默认权重为 `20261216T031920F289933`，换模型时直接修改 `--run.from_checkpoint`。使用服务器分配的 GPU。

```bash
conda activate dreamerv3
cd ~/quadruped/projects/dreamerv3

python dreamerv3/main.py \
    --configs dmc_proprio \
    --task dmc_quadruped_walk \
    --jax.platform cuda \
    --script eval_only \
    --run.from_checkpoint ~/quadruped/logs/dreamerv3/train/run-dmc_quadruped_walk-dreamerv3-0/ckpt/20261216T031920F289933 \
    --run.envs 1 \
    --run.steps 1010 \
    --run.log_every 0 \
    --env.dmc.size 480 640 \
    --logdir ~/quadruped/logs/dreamerv3/eval/quadruped_walk_video_{timestamp}
```

- logdir 不存在, 程序会自动新建
- `size` 按高、宽传参。省略 `--env.dmc.size 480 640` 时默认渲染 64×64。
- 单环境避开当前评估脚本的多 worker 图像断言。已观测到每回合 1001 条记录，驱动每批推进 10 步，1010 步覆盖一整个回合。
- `log_every 0` 让评估循环每次检查都写出已聚合的数据，适合短视频。Scope 编码帧率未必等于仿真控制频率，分析步频前先核对。


# Lite3 训练

各类机器人 MJCF 放在 `embodied/mjcf/<robot>/`。当前 Lite3 模型为 `embodied/mjcf/lite3/Lite3.xml`，网格在 `embodied/mjcf/lite3/meshes/`，许可证为 BSD 3-Clause。默认从该路径加载；也可通过 `--env.lite3.xml` 指定路径。导出依赖见 `requirements-export.txt`。

## 指定GPU 与 Train Ratio 256

```bash
conda activate dreamerv3
cd ~/quadruped/projects/dreamerv3

CUDA_VISIBLE_DEVICES=0 python dreamerv3/main.py \
    --configs lite3_walk \
    --jax.platform cuda \
    --jax.prealloc False \
    --seed 0 \
    --run.train_ratio 256 \
    --run.steps 1000000 \
    --run.log_every 30 \
    --run.save_every 120 \
    --logdir ~/quadruped/logs/dreamerv3/train/run-lite3_walk-dreamerv3_r256-0
```


## Lite3 独立评估与轨迹记录


### 评估并保存轨迹

```bash
conda activate dreamerv3
cd ~/quadruped/projects/dreamerv3

ckpt=~/quadruped/logs/dreamerv3/train/run-lite3_walk-dreamerv3_r1024-0/ckpt

python dreamerv3/main.py \
    --configs lite3_walk \
    --script eval_only \
    --jax.platform cuda \
    --jax.prealloc False \
    --run.from_checkpoint "$ckpt/$(cat "$ckpt/latest")" \
    --run.envs 1 \
    --run.steps 5010 \
    --run.log_every 0 \
    --env.lite3.record_trajectory True \
    --logger.outputs jsonl \
    --logdir ~/quadruped/logs/dreamerv3/eval/lite3_walk_r1024_1m
```

评估目录按任务、训练比例和训练步数命名，不使用日期及时间戳。
目录名称应与实际 checkpoint 步数相符，重复评估使用不同目录以避免混合日志。


## Lite3 视频生成

### 　渲染评估轨迹

```bash
conda activate dreamerv3
cd ~/quadruped/projects/dreamerv3

python lite3_video.py \
    --replay ~/quadruped/logs/dreamerv3/eval/lite3_walk_r1024_1m/env0/trajectory_000001.npz \
    --size 640x480
```

默认分辨率为1280×720，帧率为25 FPS。
仅进行轨迹回放及视频渲染，不执行策略推理。

# Lite3 Sim2Sim

## 独立策略推理一致性验证

```bash
python lite3_policy.py \
    --run ~/quadruped/logs/dreamerv3/train/run-lite3_walk-dreamerv3_r256-0 \
    --checkpoint 20261217T210035F891219 \
    --steps 1000
```

验证原生策略与独立策略的动作、RSSM 循环状态、历史动作及 Reset 逻辑的一致性。

## 导出 ONNX

```bash
python lite3_export.py \
    --run ~/quadruped/logs/dreamerv3/train/run-lite3_walk-dreamerv3_r256-0 \
    --checkpoint 20261217T210035F891219 \
    --out ~/quadruped/logs/dreamerv3/models/lite3_walk_r256.onnx
```

## ONNX 模型评估

```bash
python lite3_eval_onnx.py \
    --model ~/quadruped/logs/dreamerv3/models/lite3_walk_r256.onnx \
    --run ~/quadruped/logs/dreamerv3/train/run-lite3_walk-dreamerv3_r256-0 \
    --checkpoint 20261217T210035F891219 \
    --episodes 5 \
    --steps 1000
```

`--steps` 表示数值一致性验证的帧数，不是评估回合长度。

---


## 迁移 ONNX 模型
迁移至 Station 上, 在 Station 上编译验证 Sim2Sim

```bash
cd /path/to/Lite3_rl_deploy

mkdir -p policy/dreamerv3

scp -P <port> \
    <user>@<train-host>:~/quadruped/logs/dreamerv3/models/lite3_walk_r256.onnx \
    policy/dreamerv3/
```

## 配置仿真环境

首次配置时执行。

```bash
conda create -n lite3_sim python=3.11 -y

conda activate lite3_sim

cd /path/to/Lite3_rl_deploy

pip install -r requirements-dreamer-sim.txt

pip check
```

## 编译仿真程序

```bash
cd /path/to/Lite3_rl_deploy

cmake -S . -B build-sim \
    -DBUILD_PLATFORM=x86 \
    -DBUILD_SIM=ON \
    -DSEND_REMOTE=OFF \
    -DDREAMER_SIM_ONLY=ON
```

```bash
cmake --build build-sim \
    --target dreamer_sim_policy dreamer_state_sim \
    -j$(nproc)
```

## C++ Sim2Sim

```bash
conda activate lite3_sim

python interface/robot/simulation/dreamer_sim2sim.py \
    --model policy/dreamerv3/lite3_walk_r256.onnx \
    --xml /path/to/Lite3.xml \
    --episodes 5
```

可视化仿真增加 `--viewer` 参数。

## 官方状态机 Sim2Sim

```bash
python interface/robot/simulation/dreamer_state_sim.py \
    --model policy/dreamerv3/lite3_walk_r256.onnx \
    --xml /path/to/Lite3.xml \
    --episodes 2 \
    --steps 1000
```


## 核心程序分工

| 程序 | 平台 | 职责 |
|---|---|---|
| `dreamerv3/main.py` | Server | 训练及原生评估 |
| `lite3_video.py` | Server | 轨迹视频生成 |
| `lite3_policy.py` | Server | 独立策略推理及一致性验证 |
| `lite3_export.py` | Server | ONNX 导出 |
| `lite3_eval_onnx.py` | Server | ONNX 数值与闭环评估 |
| `dreamer_sim2sim.py` | Station | C++ 策略仿真 |
| `dreamer_state_sim.py` | Station | 官方状态机仿真 |
| ARM 独立推理程序（待实现） | Lite3 | 板载推理验证 |
| ARM Dreamer 控制程序（待实现） | Lite3 | 实机策略控制 |


# Lite3 实机仿真