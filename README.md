# torchqnep

同一条命令可以训练普通 NEP4、QNEP2 和 QNEP3。请在 `nep.in` 中明确指定模型。

三种模型共用本项目的 PyTorch + [TorchNEP](https://github.com/mushroomfire/torchnep) 训练器，使用 AdamW 和解析力。可在 CPU、单张 NVIDIA GPU 或多 GPU 上训练。单卡加速使用项目内的 CUDA 内核，无需外部训练程序。

| 配置 | 网络输出 | 静电项 |
| --- | --- | --- |
| `model nep` | 原子能量 | 无 |
| `model qnep2` | 原子能量和电荷 | 倒空间 Ewald |
| `model qnep3` | 原子能量和电荷 | 倒空间 Ewald 和自能修正 |

导出 GPUMD `format_version 1` 势文件。已在 [GPUMD master 13d9db3](https://github.com/brucefan1983/GPUMD/commit/13d9db3d3b74a5a204bfc7caf0307105cb0c2a5c) 上分别运行 `nep` 预测和 `gpumd` 单步静态计算。适用范围为三维周期体系和上述三种势。训练不调用 GPUMD 的 SNES。

仓库只提供代码和使用说明。请自备带参考标签的周期性结构数据。

## 1. 安装

在仓库根目录执行以下命令。建议使用独立的 Python 3.11 环境。使用 NVIDIA GPU 时，先按 [PyTorch 安装指南](https://pytorch.org/get-started/locally/) 安装与显卡及驱动兼容的 PyTorch。

```bash
python -m pip install '.[fast]'
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
qnep-train --help
```

只用 CPU 训练时可改用 `python -m pip install .`。如果找不到 `qnep-train` 命令，可以用 `python -m torchnep_qnep` 代替。

单卡加速使用 NVRTC 在运行时编译 CUDA 内核。已验证的组合为 Linux、NVIDIA TITAN V、PyTorch 2.12.1+cu126、TorchNEP 1.0.7、cuda-bindings 12.9.4 和 SciPy 1.16.1。

## 2. 准备数据和配置

新建工作目录，在其中放入 `train.xyz` 和 `nep.in`。下面的训练命令都在这个目录运行。

`train.xyz` 采用扩展 XYZ 格式，每帧依次写原子数、帧头和各原子记录。

- 帧头中的 `Lattice` 是按行排列的 3×3 晶胞矩阵，单位为 Å。`energy` 是整帧总能量，单位为 eV。
- 使用 `Properties=species:S:1:pos:R:3:forces:R:3` 时，每行依次是元素、三维坐标（Å）和三个力分量（eV/Å）。
- 对于 QNEP，`charge` 表示整帧总电荷，省略时按 0 处理。带电体系请逐帧填写。
- 如需拟合维里，在每帧提供含 9 个分量的 `virial`（eV）。也可提供 `stress`（eV/Å³）。没有维里标签时将 `lambda_v` 设为 0。

### 普通 NEP 配置

将以下内容保存为 `nep.in`。更换体系时按数据修改元素数量和顺序。初次检查可以先设 `epoch 1`。普通 NEP 只拟合能量、力和维里，训练时忽略帧中的电荷标签。

```text
type 2 Si O
model nep
cutoff 5 4
zbl 2.5
use_typewise_cutoff_zbl 0.7
#l_max 4 2 0
#neuron 30
lambda_e 1.0
lambda_f 1.0
lambda_v 0.1
lr 0.001
stage2 0
batch 4
epoch 600
```

新训练的 NEP、QNEP2 和 QNEP3 即使省略这两行，也默认启用 ZBL 短程排斥。每对元素的外截断半径取两者共价半径之和的 0.7 倍，上限为 2.5 Å。训练器也接受 `use_typewise_cutoff zbl 0.7`。显式填写其他半径或系数可覆盖对应默认值。

要复现以前未启用 ZBL 的训练，请用 `zbl off` 替换这两行。若只想使用固定截断半径，请保留 `zbl 2.5` 并将第二行改为 `use_typewise_cutoff_zbl off`。这两个关闭选项仅供本训练器使用。读取已有势文件时沿用文件中的设置。

若使用两阶段训练，请设 `stage2 1`。例如，`start_stage2 300` 表示完成前 300 轮后切换。用 `stage2_lr` 和 `stage2_lambda_e`、`stage2_lambda_f`、`stage2_lambda_v` 指定第二阶段学习率和损失权重。

### QNEP 配置

把普通 NEP 示例的 `model nep` 改为 `model qnep3` 或 `model qnep2`，并加上 `lambda_q 0.1`。普通 NEP 不拟合电荷，请删去 `lambda_q`。为兼容旧配置，省略 `model` 时，存在 `lambda_q`、`charge_init` 或 `flip_charge` 会选用 QNEP3，否则选用普通 NEP。

示例中的两行注释保留时，默认使用 `l_max 4 1 0` 和 `neuron 30`。本项目也接受 `l_max 4 2 0`，两种写法都启用四体描述符 q₂₂₂。导出的 GPUMD 模型文件中该开关为 2。可直接使用仓库中 [NEP 示例](examples/nep/nep.in) 或 [QNEP3 示例](examples/qnep3/nep.in)。

## 3. 训练

以下命令用第一张可见 GPU 训练，随机留出 10% 的帧验证。训练集和验证集都需要有可用的结构。

```bash
qnep-train --config nep.in --data train.xyz --output output \
  --device cuda:0 --accelerator auto --valid-ratio 0.1 --seed 12345
```

若有独立验证集，把 `--valid-ratio 0.1` 换为 `--valid valid.xyz`。对连续分子动力学轨迹，建议按轨迹或时间段划分验证集，避免相邻帧分散到两个集合。

三种模型均支持以下运行方式。

| 运行方式 | 参数 |
| --- | --- |
| 单卡，自动选择加速路径 | `--device cuda:0 --accelerator auto` |
| 单卡，强制使用缓存并在条件不满足时报错 | `--device cuda:0 --accelerator cuda` |
| 显存不足时使用流式计算 | `--device cuda:0 --accelerator eager` |
| CPU | `--device cpu --accelerator eager` |
| 两张 GPU，使用 DDP | `--device 0,1` |

单卡 FP32 下，盐冰专项损失可随训练步一起捕获为 CUDA Graph（`cuda-ion-graph`）。BaTiS₃ 保留逐步抽样，对缓存内的辅助结构重放能量、力和反向传播图。超出图容量的辅助批次沿用原计算路径。图准备失败时沿用原训练路径。

缓存加速需要单张 NVIDIA GPU、FP32、紧凑邻居表、完整的能量和力标签，以及足够的显存。每个数据集内的维里标签应全部存在或全部缺省。缓存占用会随结构数量和单帧原子数增加。首次运行包含编译和预处理时间。后续运行可复用相同硬件架构、内核源码和编译选项对应的 CUDA 二进制文件。设置环境变量 `TORCHNEP_CUDA_CACHE=0` 可关闭磁盘编译缓存。

日志出现 `cached CUDA training ready` 表示已启用缓存。出现 `Using streaming training` 时，查看括号内的原因。使用多卡或双精度时请选择自动模式或流式计算。

## 4. 查看结果和续训

训练和验证指标中的能量、维里和电荷误差按每原子归一化，力误差按三个笛卡尔分量统计；维里采用六个独立分量。E/F/V RMSE 使用数据帧权重，电荷项不加帧权重，力还使用元素权重。显示的损失为各分量 RMSE 的平方乘对应的 lambda 后求和；不同标签覆盖范围和权重会影响数值比较。

续训使用 checkpoint 恢复模型、优化器和训练进度。微调则使用已有势文件初始化模型并开始新的优化过程，不恢复旧优化器状态；模型种类、元素顺序和网络结构须匹配。读取旧版势时仅支持无 ZBL、统一截断半径的普通 NEP4 布局；旧版带电、ZBL 或逐元素截断布局不支持。format_version 1 的 NEP、QNEP2、QNEP3 格式继续支持。

每次新训练建议使用独立输出目录。普通 NEP 与 QNEP 的单卡训练都会生成以下文件。

| 文件 | 用途 |
| --- | --- |
| `nep_final.txt` | 最后一轮导出的势模型 |
| `nep_best.txt` | 有验证集时按验证损失选取，否则按训练损失选取 |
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


## 6. 交给 GPUMD

将挑选的模型复制到模拟目录，命名为 `nep.txt`。普通 NEP 的 `run.in` 使用 `potential nep.txt`。对 QNEP2 / QNEP3 再加一行 `kspace ewald`。下面的检查使用模拟目录中的 `model.xyz`，以零时间步输出第一帧的力。正式模拟请根据体系另设系综、时间步和步数。

```text
potential nep.txt
# QNEP2 或 QNEP3 请取消下一行的注释
# kspace ewald
velocity 1
ensemble nve
time_step 0
dump_xyz 1 dump.xyz force precision double
run 1
```

`--predict` 统一使用本项目的 PyTorch 预测程序，可读取上述三种 GPUMD 势。普通 NEP 不写电荷文件。使用 QNEP2 并设置 `energy_reference 0` 时，额外生成旧版 gpumd-wpe 的 `*_legacy.txt`，当前 GPUMD 使用普通的 `.txt`。

## 7. 检查安装

如已从源代码编译 GPUMD，可设置 `GPUMD_ROOT` 指向含有 `src` 和 `examples` 的源码根目录。运行以下命令测试普通 NEP 训练及其与 GPUMD 的预测一致性。缺少外部程序时会跳过对应测试。

```bash
python -m pytest -q tests/test_nep.py tests/test_gpumd_parity.py
```

用 `--pes-config pes_loss.json`（Python 接口 `pes_config=...`）启用 PES 和配置中的 directed 项。训练使用所选 dtype 和单进程，不支持 DDP 或随机验证划分。请使用独立验证集，或在 JSON 中设置 `train_only: true`。`holdout_only: true` 需要独立验证集。

物理训练默认用 FP32。省略 PES JSON 的 `difference_dtype` 时，差分和梯度跟随训练精度。显式设置时须与 `--dtype` 一致。小能量差对舍入敏感，可用 `--dtype float64` 对照。

CUDA 上 `--accelerator cuda` 或 `auto` 合并 PES 与 directed 的重叠结构。普通 NEP 的 FP32 紧凑邻居可缓存辅助结构，显存不足时回退到融合预测。固定原子数且无 ZBL 时，可按批次动态构建 CUDA 几何数据，保留原生损失的标签掩码。关闭物理损失时用 `auto` 可在全量缓存不可用时启用该路径。checkpoint 保存系数、采样状态与更新步数，续训须保持配置和标定一致。`history.json` 逐轮记录物理项和加权项均值，最佳模型仍按原生 E/F/V/Q 损失选择。

### 离子专项损失

需要独立响应验证时，指定 `--valid` 和单独的验证响应文件，并在已启用的 JSON 中添加 `"validation_response": {"file": "valid_pairs.xyz", "channels": ["lr_ii"], "pairs": [{"parent": 0, "plus": 1, "minus": 2, "ion": 0, "h": 0.02, "direction": [1, 0, 0]}]}`。每次常规验证时遍历验证对，记录到 `history.json` 的 `ion_validation`，不参与标定或优化；若在 accuracy 配置的 `score_weights` 中指定对应响应项，也可用于额外的物理选模。响应统计顺序为 SR-OH、LR-OH、SR-II、LR-II，各有四个方向组。OH 按目标原子统计，II 先在对内平均，再按微扰对等权。未请求 II 时仅保留前八列。

通过 `--ion-config ion.json` 或 `train_qnep(ion_config="ion.json")` 指定配置，只有 `enabled: true` 才启用。以下数值仅说明格式，实际训练须重新确定壳半径、配对和校准值。

```json
{
  "enabled": true,
  "alpha_ion": 0.05, "alpha_shell": 0.1,
  "alpha_sr": 1.0, "alpha_lr": 0.0,
  "beta_ii": 0.0, "gamma_ii": 0.0, "alpha_iso": 0.0,
  "ion_group_weights": [0.7, 0.3],
  "shell_layer_weights": [0.7, 0.3],
  "sharing_weights": [1.0, 1.5, 2.0],
  "r_ct": 2.6923, "shared_shell": true,
  "shells": {"Na-O": [3.5, 5.5], "Na-H": [3.5, 5.5], "Cl-O": [3.5, 5.5], "Cl-H": [3.5, 5.5]},
  "response": {
    "file": "pairs.xyz", "f0": 0.1,
    "k_min": {"sr": {"Na-O": 0.01}},
    "pairs": [{"parent": 0, "plus": 1, "minus": 2, "ion": 0, "h": 0.02, "direction": [1, 0, 0], "targets": [1]}]
  }
}
```

七个通道为 Ion、Shell、SR-OH、LR-OH、SR-II、LR-II 和 Iso。前四项分别由 `alpha_ion`、`alpha_shell`、`alpha_sr`、`alpha_lr` 指定，II 权重分别为 `alpha_sr * beta_ii` 和 `alpha_lr * gamma_ii`，Iso 权重为 `alpha_iso`。新格式中未指定的权重均为零。`effective_weights` 可覆盖响应通道最终权重，键为 `sr_oh`、`lr_oh`、`sr_ii`、`lr_ii`。例如 `"effective_weights": {"sr_ii": 0.2}` 可在 `alpha_sr` 为零时单独启用 SR-II。权重和比例必须有限且非负。

仅使用旧格式时可写 `"weights": {"ion": 0.05, "shell": 0.1, "sr": 1.0, "lr": 0.0}`。其默认值依次为 0.05、0.10、有 response 时 1 否则 0、0。顶层新格式字段会启用新模式，未指定项默认归零。仅训练 Ion 和 Shell 时省略 response 并显式将响应权重设为零。

`ion_group_weights` 对应每种离子内部的普通组与多接触组（异号接触数 ≥ 2），Na 和 Cl 之间按非空元素等权。`shell_layer_weights` 对应第一、第二层，`sharing_weights` 对应第一层共享离子数 1、2、≥ 3，使用时再除以共享元素种数。默认值分别为 `[0.7, 0.3]`、`[0.7, 0.3]`、`[1, 1.5, 2]`。`r_ct` 默认 2.6923 Å，`shared_shell` 默认 true。新格式静态统计先列 Na 普通、Na 多接触、Cl 普通、Cl 多接触，再按 Na-O、Na-H、Cl-O、Cl-H 各列第一、第二层权重和。

响应文件相对 JSON 路径，须与静态数据分开。`parent`、`plus`、`minus` 为响应 XYZ 中从零开始的帧索引，`ion` 和可选 `targets` 为该文件中从零开始的原子索引。预先筛选噪声和收敛合格的训练配对，`h` 用 Å，`direction` 为单位矢量。每步对 Na、Cl 分别轮取一对。OH 顺序为 Na-O、Na-H、Cl-O、Cl-H，II 顺序为 Na-Na、Na-Cl、Cl-Na、Cl-Cl。近场默认半径 5.5 Å，可通过 `r_sr` 指定，远场还须严格超过两倍最大局域截断加 h。

`f0` 是冻结基线在训练校准集的分量力 RMSE（eV/Å）。每个有效区域和组须提供正的 `k_ref` 或 `k_min`（eV/Å²），显式 `k_ref` 优先，否则用合格配对的响应 RMS 和 `k_min` 取较大值。示例仅覆盖有有效 Na-O 目标的情况，其他有效组须补齐。`log_only` 可列出上述响应通道，要求其有效训练权重为零，例如 `"log_only": ["lr_oh"]`。它只在训练流计算和记录，不加入训练目标，也不是独立验证。LR 没有 `lr_verified` 门槛，普通 NEP 的截断外长程响应物理上为零，程序会警告。启用 LR 前应自行完成数据和梯度验收。

启用 Iso 时设置正的 `alpha_iso` 和例如 `"iso": {"e0": 0.1, "d0": 0.01, "delta_e_min": 0.0, "pairs": [{"a": 0, "b": 1, "weight": 1.0}]}`。`a`、`b` 是静态训练帧的零起始索引，须不同且同组成、同晶胞和电荷，Na 和 Cl 数相等且非零，并有能量标签。配对前需核实 DFT 设置和弛豫协议一致。每步计算所有配置对，重复端点只预测一次。`e0`（eV/atom）、`d0`（eV/NaCl）为正的固定校准尺度，`weight` 默认为 1，`delta_e_min` 默认为 0，用于符号准确率筛选。

专项力和响应项乘当前阶段 `lambda_f`，Iso 乘当前阶段 `lambda_e`。静态项复用训练帧的力，不再乘帧权或元素权。响应校准在初始化时根据完整合格配对计算，训练中固定使用。续训允许修改权重等配置，配置完全相同时会检查响应标定是否改变。修改配置后应自行确认数据和标定一致，避免将不同目标的训练结果直接比较。使用独立验证集或不划分验证集，按母构型和来源轨迹在外部划分，启用时不支持随机划分和 DDP。训练项记录于 `history.json` 的 `ion`，最佳模型仍按原始验证目标选择。

## FP32 训练与初始化

单精度训练时，非零 `energy_reference` 按各帧组成从能量标签中扣除，输出的能量对照文件恢复绝对参考。模型导出仍保留原参考值。`type_weight` 对力残差先乘元素权重再平方，因此平方误差中的实际系数为该权重的平方。BTS 的 PES 和定向能差标签在转换为 FP32 前先做差。盐冰 Iso 对同组成结构直接使用去掉公共偏置和元素参考能的预测，保留 ZBL 和静电贡献。

qNEP 新训练中，显式设置 `charge_init` 可控制电荷头初始尺度，即使启用 `use_gpumd_qscaler` 也会保留。省略该参数时，启用 GPUMD 初始化会使用均匀分布，常规初始化沿用默认的高斯分布。尺度必须有限且非负。设置为零可能使电荷停留在对称零点。重启和微调保留已有参数。


### 可选初始化

新训练可选初始化，默认均为 0，仅支持单设备：

```text
radial_orthogonal 1
descriptor_standardize 1
```

径向系数对每个有序元素对的系数行做 QR，要求 `n_max_radial <= basis_size_radial`。描述符按中心元素计算均值，标准差下限为全局范围的 1/6；平移和缩放折入第一层，并保持各元素第一层原有的 Frobenius 范数。两者可组合，先正交化再标准化。不可与 `use_gpumd_qscaler 1` 同用；重启和微调跳过初始化，DDP 不支持。


### 可选训练实验

单卡运行时在原命令后加 `--accuracy-config accuracy.json`，Python 接口传入 `accuracy_config="accuracy.json"`。各项可独立省略。未指定时沿用原训练流程。下面是示例值，需按体系和单位调整。

```json
{
  "gradient_batches": 2,
  "gradient_targets": {"force_Na": 0.1, "ion": 0.05},
  "score_weights": {"rmse_e": 100, "rmse_f": 1, "sr": 0.1}
}
```

上例用于已配置 Ion 和独立 `validation_response` 的盐冰训练，选模还需提供 `--valid`。普通模型可只写 `{"gradient_batches": 2}`。

- `gradient_batches` 在本次训练或续训第一次更新前，用当前参数在首轮前若干个训练批次做额外的 PyTorch 反向计算，最多取一轮。专项采样使用独立状态。输出 `gradient_probe.json`，不应用权重、不写优化器梯度。各项 `norm` 为带权梯度二范数的均方根，`ratio` 相对于基础 E/F/V/Q 合计梯度。使用实际阶段权重，专项按预热完成后的强度计算，不含梯度裁剪。各分量可能抵消，比值不可直接相加。
- `gradient_targets` 设目标比值。报告中的 `multiplier` 是目标比值除以实测比值的局部估算，分母为零时给出 null。元素力项另给出 `type_weight_multiplier`，等于前者的平方根。基础权重改变后分母也会改变。不要根据单批次结果直接放大弱梯度或被物理截断的通道。名称包括 `E/F/V/Q`、`force_元素名`、`ion/shell/sr/lr/sr_ii/lr_ii/iso`、`pes_ang/pes_coop/pes_proj` 和 `directed_d3/axial/collective/fc/angular/thermal`（定向项均带 directed_ 前缀）。Gz 计入 directed_angular。
- `score_weights` 仅在原验证轮次额外选出 `nep_best_physics.txt`，不改变 `nep_best.txt`、早停和学习率监控。按正权重求和，值越小越好。`rmse_e/rmse_f/rmse_v/rmse_q` 取验证 RMSE 的平方。`sr/lr/sr_ii/lr_ii` 复用独立响应验证中各非空分组 RMSE 的平方均值。`pes_ang/pes_coop/pes_proj` 使用额外一次验证 PES 计算得到的归一化损失，不再平方。仅选择能量项时跳过力计算。各项单位不同，建议用目标容差平方的倒数设置 RMSE 权重。history.json 记录分项和分数。续训时请保持验证文件、标签和划分一致，并保留最佳模型文件。
- BTS 示例 `{"score_weights":{"rmse_f":1,"pes_coop":1,"pes_proj":1}}`。要求验证状态未参与训练。若协同能使用已知训练参考结构，则属于条件验证，历史中记录 `known_train_anchor_groups`。仅使用固定参考结构的 pes_ang 必须有独立验证参考。
- `groups` 可传长度等于训练帧数的整数或字符串数组，如四帧的 `[0,0,1,1]`。顺序对应切分后的训练帧，推荐显式指定验证文件。组内打乱，按组内相对位置交错混排，每帧每轮一次，不保证每批都有稀有组。不会改变专项抽样计划。
- `cosine_warmup` 是各阶段预热轮数。省略沿用原调度，0 表示无预热的余弦衰减。正整数必须小于各阶段长度，学习率升至该阶段初始 lr 后降到 stop_lr。续训按当前总轮数和绝对 epoch 计算，调整总轮数会改变轨迹。与分层混排一样，建议先独立对照。

训练集度量径向初始化可在 accuracy JSON 中单独启用：`{"radial_metric_ridge": 0.01}`。它按中心原子和有序元素对先求径向基之和，再构造经验 Gram 矩阵并加对角正则项，需要额外扫描一次训练集；缺失或退化的元素对回退原初始化。默认关闭；可与 `radial_orthogonal 1` 同时使用，新训练时执行，续训和微调时跳过，与 `use_gpumd_qscaler` 冲突。

`gradient_batches` 的 cosine 字段由跨批次内积之和及平方范数之和计算，表示各批次中各项梯度与 native 梯度的整体方向一致性；零范数时为 `null`，这些诊断不会自动应用权重。


### 分阶段、诊断和相对能量的附加选项

单卡 FP32 的日常训练、微调、分级梯度诊断、EMA 与平衡选模请看[配置说明及示例](examples/accuracy/README.md)。

下面的 `accuracy.json` 可用于已有 `nep.in`、`train.xyz` 和独立 `valid.xyz` 的单卡训练；数值仅为示例。若使用该 `stages`，请在 `nep.in` 中设置 `stage2 0`，并保证总 epoch 大于 200。按实际数据修改梯度目标、权重和切换轮数。

```json
{
  "lr_multipliers": {"radial": 0.8, "angular": 0.8, "hidden": 1.0, "output": 0.5},
  "stages": [
    {"after": 100, "lr": 0.0005, "keep_moments": true},
    {"after": 200, "lr": 0.0001, "lambda_e": 0.1, "keep_moments": false}
  ],
  "gradient_batches": 2,
  "gradient_interval": 50,
  "gradient_targets": {"F": 1.0},
  "gradient_bounds": [0.5, 2.0],
  "residual_top_k": 10,
  "score_weights": {"rmse_e": 100, "rmse_f": 1}
}
```

```bash
qnep-train --config nep.in --data train.xyz --valid valid.xyz --output output \
  --device cuda:0 --accelerator auto --accuracy-config accuracy.json
```

- `lr_multipliers` 为 AdamW 参数组的学习率正倍数，未列出的组为 1；`radial`、`angular` 对应描述符系数，`hidden` 对应隐藏层，`output` 对应输出层。qNEP 的两个 `w1` 输出均属于 `output`。这改变优化轨迹，需与基准训练比较。
- `stages` 的每一项描述一次切换：`after` 是已完成的轮数，必须严格递增；`lr` 必须明确指定且为正。可指定 `weight_decay`、`lambda_e/f/v/q`；未指定的值继承上一阶段。`keep_moments` 是布尔值，默认 false，每次切换独立设置，不继承；true 保留 AdamW 状态。批大小在所有阶段固定。`stages` 不可与 `stage2 1` 或 `stage2_keep_moments` 同用。沿用旧的 `stage2 1` 时，可单独在 accuracy JSON 写 `"stage2_keep_moments": true` 来保留切换时的优化器状态。定向 BTS 的第二阶段配置用于所有第 2 阶段及之后的阶段。续训请保持原训练选项及阶段计划，尤其 `lr_multipliers` 和 `stages`；改变计划应另开微调。
- `gradient_interval` 为正整数，需同时设置 `gradient_batches`；除本次运行首轮外，还在指定间隔和阶段切换时生成额外诊断，带轮次的文件为 `gradient_probe_<epoch>.json`，最新结果也写入 `gradient_probe.json`。`gradient_bounds` 需配合 `gradient_targets`，格式为 `[下限, 上限]`，满足 `0 < 下限 <= 1 <= 上限`；它对建议倍数做截断，报告基础项的建议权重及元素力项的类型权重倍数。所有建议均不会自动应用。
- `residual_top_k` 为正整数，启用最终 `residual_train.json` 和有验证集时的 `residual_test.json`。报告使用已有最终预测，按元素统计力分量 RMSE，按 extxyz 注释中的 `pressure_nominal_GPa`、`config_type` 分组统计每原子能量和力分量 RMSE，并列出力分量 RMSE 与每原子能量绝对误差最大的帧。索引从各自数据集的 0 开始；有 `case_id` 时一并记录。缺失标签不计入相应统计，缺失分组字段不归组。

对于 FP32 下相近的大总能量相减，PES 配置可在现有 `pes_loss.json` 顶层加 `"pairwise_energy": true`，以逐原子能量差计算相对能量；它要求适用的中心化能量参考，不能与不兼容的参考前向模型同用。Ion 配置中的训练 `iso` 也可加 `"pairwise_energy": true`；这只改变相对能量差的求法，不改变训练目标或标签。两者均需用实际体系对照精度和开销，不能保证消除所有 FP32 舍入误差。

独立的盐冰 Iso 验证可不启用训练 Ion 损失。下面是完整的 `ion-validation.json`；`a`、`b` 是 **valid.xyz** 内从 0 开始的帧索引，必须指向两个不同、同组成同晶胞同电荷的有能量标签结构，且 Na、Cl 数量相等且非零。训练 `iso` 中的索引则指向训练集。应另行确认计算设置和弛豫协议一致，验证结构也应与训练结构独立。

```json
{
  "enabled": true,
  "validation_iso": {
    "e0": 0.1,
    "d0": 0.01,
    "delta_e_min": 0.0,
    "pairwise_energy": true,
    "pairs": [{"a": 0, "b": 1, "weight": 1.0}]
  }
}
```

使用时增加 `--ion-config ion-validation.json` 和 `--valid valid.xyz`。常规验证轮次在 `history.json` 的 `iso_validation` 中记录按配对权重计算的每 NaCl 相对能量 RMSE、偏差、符号准确率及计数；没有符合阈值的符号对时准确率为 null。若还要用它选模，在 accuracy JSON 的 `score_weights` 中增加正权重，例如 `"iso": 1.0`；分数使用该 RMSE 的平方。该验证不参与训练损失或标定，`nep_best_physics.txt` 与普通最佳模型分别保存。
