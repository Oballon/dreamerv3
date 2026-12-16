# DreamerV3 · DMC 四足行走核心命令

任务 `dmc_quadruped_walk` ｜ 配置 `dmc_proprio` ｜ Bash · Conda · NVIDIA GPU · EGL  
2026-12-16 更新 · 仅用于 DMC 仿真。默认使用 **Scope + PyAV** 生成本地 MP4

## 0　首次配置与旧环境迁移

### 0.1　pip 用户级默认源

每台机器、每个用户配置一次。清华源写入当前用户的 pip 配置，供各项目共用，不修改 Conda 的 channels。

```bash
conda activate dreamerv3
python -m pip config --user set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple
```


### 0.2　DreamerV3 的三个运行变量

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

## 1　每次登录进入工程

```bash
nvidia-smi
export CUDA_VISIBLE_DEVICES=0
```

共享服务器的 GPU 编号按实际分配选择，不随环境固定。仅在手动分配给你的是 GPU 0 且调度器未设置可见设备时，执行 `export CUDA_VISIBLE_DEVICES=0`。

独立推理时，`--run.from_checkpoint` 接收实际时间戳目录的完整路径。不要传入 `latest` 文件本身。训练新模型无需先准备旧权重。

## 2　导出 640×480 MP4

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
    --run.from_checkpoint ~/quadruped/logs/dreamerv3/run-dmc_quadruped_walk-dreamerv3-0/ckpt/20261216T031920F289933 \
    --run.envs 1 \
    --run.steps 1010 \
    --run.log_every 0 \
    --env.dmc.size 480 640 \
    --logdir ~/quadruped/logs/dreamerv3_eval/quadruped_walk_video_{timestamp}
```

- logdir 不存在, 程序会自动新建
- `size` 按高、宽传参。省略 `--env.dmc.size 480 640` 时默认渲染 64×64。
- 单环境避开当前评估脚本的多 worker 图像断言。已观测到每回合 1001 条记录，驱动每批推进 10 步，1010 步覆盖一整个回合。
- `log_every 0` 让评估循环每次检查都写出已聚合的数据，适合短视频。Scope 编码帧率未必等于仿真控制频率，分析步频前先核对。

## 3　独立评估与得分统计

### 3.1　评估已训练模型

使用服务器分配的 GPU，只加载 Agent，不更新参数。运行 10,010 步，按每回合 1001 条记录预计得到 10 个完整回合。保留默认分辨率，输出 JSONL。

```bash
conda activate dreamerv3
cd ~/quadruped/projects/dreamerv3

python dreamerv3/main.py \
    --configs dmc_proprio \
    --task dmc_quadruped_walk \
    --jax.platform cuda \
    --script eval_only \
    --run.from_checkpoint ~/quadruped/logs/dreamerv3/run-dmc_quadruped_walk-dreamerv3-0/ckpt/20261216T031920F289933 \
    --run.envs 1 \
    --run.steps 10010 \
    --logger.outputs jsonl \
    --logdir ~/quadruped/logs/dreamerv3_eval/quadruped_walk_eval_{timestamp}
```

## 4　绘制训练曲线

只匹配当前实验，避免调试目录被解析为正式实验。目录名保持 `前缀-任务-方法-种子` 四段格式。

```bash
conda activate dreamerv3
cd ~/quadruped/projects/dreamerv3

python plot.py \
    --indirs ~/quadruped/logs/dreamerv3 \
    --outdir ~/quadruped/logs/dreamerv3/plots
```

`scores.jsonl` 记录回合得分，`metrics.jsonl` 包含训练指标。训练末尾的得分记录步数、保存权重时的步数和配置目标可能不同。

## 5　新训练、续训与监控

长任务可在服务器上使用 `tmux new -s dreamer` 启动会话。按 Ctrl+B，松开后按 D 暂离，使用 `tmux attach -t dreamer` 返回。按服务器分配使用 GPU。

### 5.1　新建训练

配置 `dmc_proprio` 的默认总目标为 1,100,000 步，训练比例 1024。短跑测试可增加 `--run.steps 10000`。默认种子为 0，调整种子时同步修改实验名末尾和 `--seed`。目录已存在时停止启动，防止误续训。

```bash
conda activate dreamerv3
cd ~/quadruped/projects/dreamerv3

export CUDA_VISIBLE_DEVICES=0

python dreamerv3/main.py \
    --configs dmc_proprio \
    --task dmc_quadruped_walk \
    --jax.platform cuda \
    --logdir ~/quadruped/logs/dreamerv3/{timestamp}-dmc_quadruped_walk-dreamerv3-0
```

### 5.2　断点续训

适用于 `dmc_proprio`、`dmc_quadruped_walk`、种子 0 的训练。核对原实验配置，确保模型、任务、种子一致。续训会向原目录追加日志并更新权重。`--run.steps` 表示训练总目标，已经达到目标时需显式指定更大的值才会继续采样。

```bash
conda activate dreamerv3
cd ~/quadruped/projects/dreamerv3

export CUDA_VISIBLE_DEVICES=0

python dreamerv3/main.py \
    --configs dmc_proprio \
    --task dmc_quadruped_walk \
    --jax.platform cuda \
    --logdir ~/quadruped/logs/dreamerv3/run-dmc_quadruped_walk-dreamerv3-0
```
指定原实验目录自动恢复训练。--run.steps 表示累计目标步数，已完成的实验需要提高目标步数才能继续训练。

### 5.3　监控指定训练

####  GPU 资源监控

```bash
watch -n 2 nvidia-smi
```

每隔 2 秒刷新 GPU 利用率、显存占用及运行进程。


查看最新一条训练指标：

```bash
tail -n 1 ~/quadruped/logs/dreamerv3/run-dmc_quadruped_walk-dreamerv3-0/metrics.jsonl | python -m json.tool
```

根据实际实验名称替换日志目录，按 `Ctrl+C` 退出监控。

####  Scope 网页可视化

服务器启动 Scope：

```bash
conda activate dreamerv3

SCOPE_BASEDIR="$HOME/quadruped/logs" \
python -c 'import uvicorn; uvicorn.run("scope_viewer.server:app", host="127.0.0.1", port=8000)'
```

本地终端建立 SSH 端口转发：

```bash
ssh -N -L 8000:127.0.0.1:8000 \
    -p 7004 blpan@dzhou.ltd
```

浏览器访问：http://localhost:8000

## 6　新机器配置与环境记录（按需）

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
