# torchqnep

基于 [TorchNEP](https://github.com/mushroomfire/torchnep) 的独立 QNEP2 / QNEP3 训练器。使用 PyTorch 和 AdamW 拟合能量、力、维里和体系总电荷，支持单卡 CUDA 加速、CPU 训练和多卡 DDP。项目与官方 WPT 独立。

仓库只提供代码和使用说明。请自备带参考标签的周期性结构数据。

## 1. 安装

在仓库根目录执行以下命令。建议使用独立的 Python 3.11 环境。使用 NVIDIA GPU 时，先按 [PyTorch 安装指南](https://pytorch.org/get-started/locally/) 安装与显卡及驱动兼容的 PyTorch。

```bash
python -m pip install '.[fast]'
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
qnep-train --help
```

只用 CPU 时可改用 `python -m pip install .`。如果找不到 `qnep-train` 命令，可以用 `python -m torchnep_qnep` 代替。

单卡加速使用 NVRTC 在运行时编译 CUDA 内核。已验证的组合为 Linux、NVIDIA TITAN V、PyTorch 2.12.1+cu126、TorchNEP 1.0.7、cuda-bindings 12.9.4 和 SciPy 1.16.1。

## 2. 准备数据和配置

新建工作目录，在其中放入 `train.xyz` 和 `nep.in`。下面的训练命令都在这个目录运行。

`train.xyz` 采用扩展 XYZ 格式，每帧依次写原子数、帧头和各原子记录。

- 帧头中的 `Lattice` 是按行排列的 3×3 晶胞矩阵，单位为 Å。`energy` 是整帧总能量，单位为 eV。
- 使用 `Properties=species:S:1:pos:R:3:forces:R:3` 时，每行依次是元素、三维坐标（Å）和三个力分量（eV/Å）。
- `charge` 表示整帧总电荷，省略时按 0 处理。带电体系请逐帧填写。
- 如需拟合维里，在每帧提供含 9 个分量的 `virial`（eV）。也可提供 `stress`（eV/Å³）。没有维里标签时将 `lambda_v` 设为 0。

以下是 Si/O 体系的 `nep.in` 示例。单卡训练时每批最多取 4 帧，共训练 600 轮。首次检查流程时，可暂时将 `epoch 600` 改为 `epoch 1`。

```text
type 2 Si O
model qnep3
cutoff 5 4
#l_max 4 2 0
#neuron 30
lambda_e 1.0
lambda_f 1.0
lambda_v 0.1
lambda_q 0.1
lr 0.001
stage2 0
batch 4
epoch 600
```

以 `#` 开头的两行是注释。保留注释时，TorchNEP 1.0.7 使用默认值 `l_max 4 1 0` 和 `neuron 30`。本训练器对 `l_max 4 2 0` 和 `l_max 4 1 0` 的处理相同，都会启用四体描述符 `q_222`。

换体系时修改 `type` 的元素数量和元素列表，例如 `type 3 Li P S`。按体系和验证结果选取截断半径、网络大小与损失权重。要使用 QNEP2，改为 `model qnep2`。正式训练时把 `epoch` 改为计划的总轮数。

## 3. 训练

以下命令用第一张可见 GPU 训练，随机留出 10% 的帧验证。训练集和验证集都需要有可用的结构。

```bash
qnep-train --config nep.in --data train.xyz --output output \
  --device cuda:0 --accelerator auto --valid-ratio 0.1 --seed 12345
```

若有独立验证集，把 `--valid-ratio 0.1` 换为 `--valid valid.xyz`。对连续分子动力学轨迹，建议按轨迹或时间段划分验证集，避免相邻帧分散到两个集合。

| 运行方式 | 参数 |
| --- | --- |
| 单卡，自动选择加速路径 | `--device cuda:0 --accelerator auto` |
| 单卡，强制使用缓存并在条件不满足时报错 | `--device cuda:0 --accelerator cuda` |
| 显存不足时使用流式计算 | `--device cuda:0 --accelerator eager` |
| CPU | `--device cpu --accelerator eager` |
| 两张 GPU，使用 DDP | `--device 0,1` |

缓存加速需要单张 NVIDIA GPU、FP32、紧凑邻居表、完整的能量和力标签，以及足够的显存。每个数据集内的维里标签应全部存在或全部缺省。缓存占用会随结构数量和单帧原子数增加。首次运行包含编译和预处理时间。

日志出现 `cached CUDA training ready` 表示已启用缓存。出现 `Using streaming training` 时，查看括号内的原因。使用多卡或双精度时请选择自动模式或流式计算。

## 4. 查看结果和续训

单卡训练完成后，在指定的输出目录查看以下文件。

| 文件 | 用途 |
| --- | --- |
| `nep_final.txt` | 最后一轮导出的势模型 |
| `nep_best.txt` | 有验证集且验证指标改善时保存的模型 |
| `checkpoint.pt` | 续训用的模型和优化器状态 |
| `loss.out`、`history.json` | 训练历史 |
| `metrics.json` | 最终误差、训练耗时和实际启用的加速路径 |
| `energy_train.out`、`force_train.out` | 预测值与参考值对照 |

续训时确认原输出目录中有 `checkpoint.pt`，保持数据、元素顺序、模型结构和验证划分不变，将 `epoch` 增加到新的总轮数，再运行以下命令。

```bash
qnep-train --config nep.in --data train.xyz --output output \
  --device cuda:0 --accelerator auto --valid-ratio 0.1 --seed 12345 --restart
```

## 5. 在带标签的测试集上评估

```bash
qnep-train --predict output/nep_final.txt --data test.xyz --output prediction
```

程序会输出 RMSE，并在 `prediction` 目录写入预测和参考值对照文件。需要评估验证集最佳模型时，将模型文件换成 `output/nep_best.txt`。
