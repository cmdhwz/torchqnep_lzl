# NEP / qNEP 单卡 FP32 训练与微调推荐设置

适用于本仓库精度优化分支。优先保留已验收的模型、数据划分、损失与采样。各个 JSON 均是 `--accuracy-config` 的完整示例，选一个使用。已有配置时只合并需要的字段，尤其保留原有分组、选模和阶段计划。关闭时可移除诊断键或指定 `gradient_mode` 为 `off`。这里的数字是实验起点。

## 1. 先选场景

| 场景 | 示例文件 | 作用 |
|---|---|---|
| 日常训练、计时、短微调 | [routine.json](routine.json) | 复用最终预测，输出误差最大的 20 帧及分组统计，无额外梯度诊断 |
| 换数据、检查权重、开始较长训练 | [diagnose_once.json](diagnose_once.json) | 本次启动首轮测 1 个批次。重要判断再单独测 2–4 个批次，检查跨批稳定性 |
| 微调实验 A | [finetune_cosine.json](finetune_cosine.json) | 在相同初始势下单独试无预热的余弦学习率衰减 |
| 微调实验 B | [finetune_descriptor.json](finetune_descriptor.json) | 只把径向、角向描述符的学习率乘以 0.8。隐藏层和输出层保持 1 倍 |

后两项尚未证明能稳定改善泛化。A、B 分别同日常配置比较，第一轮不要叠加。只想用原训练行为时可完全省略 `--accuracy-config`。示例均不设置损失权重，不改变专项采样频率。

## 2. 运行方法

以下命令在能导入本仓库的训练环境运行。示例假定当前是数据目录，已把选中的 JSON 放在该目录，文件名按实际输入对应。每一组使用新输出目录。保持 `--device cuda:0 --dtype float32 --accelerator auto`，从日志或 metrics.json 核对实际加速路径。

普通 NEP 或 qNEP 从头训练，模型由 nep.in 指定。

```bash
python -m torchnep_qnep --config nep.in --data train.xyz --valid valid.xyz --device cuda:0 --dtype float32 --accelerator auto --seed 42 --accuracy-config routine.json --output out_base
```

BTS 微调对照。保留原有 pes_loss.json、配对文件、定向配置及其相对位置。ready56 原始 run.in 是 2500 轮，短微调请在副本中设置实验轮数与初始学习率，确保各组一致。

```bash
python -m torchnep_qnep --config run.in --data train.xyz --valid valid.xyz --finetune-from initial.txt --pes-config pes_loss.json --device cuda:0 --dtype float32 --accelerator auto --seed 42 --accuracy-config routine.json --output out_bts_base
```

盐冰微调对照。使用与初始势匹配的 nep.in 和 ion.json。若只有训练数据，改用 `--valid-ratio 0` 并移除 `--valid valid.xyz`，同时不要设置独立验证或物理选模项。此时只能评价拟合和耗时。

```bash
python -m torchnep_qnep --config nep.in --data train.xyz --valid valid.xyz --finetune-from initial.txt --ion-config ion.json --device cuda:0 --dtype float32 --accelerator auto --seed 42 --accuracy-config routine.json --output out_salt_base
```

比较 A 或 B 时只替换 JSON 文件和输出目录。固定初始势、数据、种子、总更新步数、批大小与验证间隔。续训使用 `--restart` 和原输出目录，保持原阶段计划和参数分组。另开微调使用 `--finetune-from` 读入势文件，重新建立优化器。它不会带入旧 AdamW 动量。

## 3. 怎样避免梯度诊断拖慢训练

- 不需要梯度时移除 `gradient_batches`、`gradient_interval`、`gradient_targets`、`gradient_bounds`。前两个字段不能设 0。保留 `residual_top_k` 可以查看元素力误差，无需逐元素求参数梯度。
- 只设 `gradient_batches` 时，每次启动训练或续训的首次更新前诊断一次。上限为一个 epoch。频繁重启的短任务建议只在首个对照任务中做。
- 加入 `gradient_interval` 后会在启动、阶段切换和从 0 计数的 epoch 整除间隔时触发。例如 50 对应第 1、51、101 轮，阶段切换可能额外触发。可用第 6 节的独立开关控制。
- `gradient_targets` 仅决定哪些项输出权重建议。只填 F 仍计算所有有效分项的梯度。上下限只限制建议值。报告按专项预热完成后的强度计算，不含梯度裁剪，不会自动调权。分母是基础 E/F/V/Q 合成梯度的范数。比值不能直接相加，零梯度或极小梯度需先核查标签、掩码和物理截断。
- 单次成本记为 D，正常一轮耗时记为 T，目标额外耗时比例记为 p。周期诊断的间隔可从向上取整 D/(p×T) 开始。启动和阶段切换另计。短任务尤其要看总预算。这里的间隔只控制诊断，不能通过降低专项训练频率来节约诊断时间。

## 4. 微调时值得单独试的设置

1. **稳定相对能量。** BTS 在现有 pes_loss.json 顶层设置 `"pairwise_energy": true`。盐冰在 ion.json 的 `iso` 对象中设置同名字段，验证用 `validation_iso` 单独设置。保持两组的验证算法一致。适合 FP32 下比较微小能差。BTS 要求兼容的中心化能量参考。只改求差顺序，不补回单原子预测已经丢失的精度。不要把该键写进 accuracy JSON。
2. **余弦调度。** A 中 `cosine_warmup: 0` 会启用无预热余弦衰减。省略该键才沿用原调度。各阶段均须满足 0 ≤ stop_lr ≤ lr，正预热轮数须小于每阶段长度。对照时固定总轮数。极短阶段很难评价调度。
3. **描述符小步更新。** B 用相同的总学习率把描述符更新放慢，适合已有较好局域表示时单独试。各组倍数须大于 0。qNEP 能量和电荷共用 output 组。没有单独冻结电荷头的开关。
4. **阶段切换保留动量。** 沿用旧版 `stage2 1` 时可单独设 `"stage2_keep_moments": true`。自定义 `stages` 时用 `stage2 0` 并移除 `stage2_keep_moments`。例如 `{"stages":[{"after":100,"lr":0.00005,"keep_moments":true}]}` 从第 101 轮切换，训练总轮数须大于 100 才能观察到。每次切换默认重置动量。每阶段未指定的损失权重沿用上阶段，自定义阶段固定批大小。BTS 定向项从第二阶段起沿用第二组系数。若同时更换目标，单独对比保留与重置。
5. **物理验证。** BTS 保留原 ready56 的 lambda_e=3000、lambda_f=5、lambda_v=10 作为该数据集的对照。盐冰保持已有七通道设置，训练 iso 和 validation_iso 分别索引训练、验证文件。成对结构要同组成、同晶胞、同电荷，Na 与 Cl 数量相同且非零，有能量标签，计算与弛豫协议一致。不要把同一母结构的相邻帧或正负微扰拆到两个集合。任何通道均按真实标签和用户设置决定，阶段号不构成开关条件。

## 5. 如何选模

- `metrics.json`、`residual_train.json` 和 `residual_test.json` 对应训练结束时的参数。后者使用传入的验证集。检查元素 RMSE、压力组的帧数和最高误差的 case_id。已有训练中间模型需要在同一数据上另行评估。
- `nep_final.txt` 是最后模型。普通 `nep_best.txt` 在阶段切换后重新比较。配置 `score_weights` 后另存跨阶段的 `nep_best_physics.txt`，要求显式独立验证文件。评分不控制早停。检查 history.json 中的分项与最佳轮次。
- 普通 RMSE、响应与 Iso 指标按平方计分，PES 项直接使用已归一化损失。可按预先确定的容差给 RMSE 项取 1/容差²，PES 项取 1/可接受损失，再按研究优先级调整。不要把各项全设为 1 就假定贡献相等。训练锚点参与的 PES 结果应标为条件验证。
- 先用验证集比较，留一份未用于调参的最终测试集。至少比较能量、力、Virial、重点元素和专项指标。只有结果跨种子可复现且主要误差和耗时符合预设预算时，再更改生产配置。

## 6. 分级诊断、EMA 与平衡选模

| 当前示例 | 适用范围 | 前提 |
|---|---|---|
| [diagnose_basic.json](diagnose_basic.json) | 启动一次基础梯度，续训不重复 | 需要梯度时再开启 |
| [finetune_bts.json](finetune_bts.json) | Ti、Gz 所在的角向项、EMA 与平衡选模 | 提供 BTS 定向损失和独立验证，验证有 coop 与 proj 组 |
| [finetune_salt.json](finetune_salt.json) | 基础与专项梯度、EMA 与独立 SR 选模 | 提供 --valid 和含 validation_response 的离子配置，channels 包含 sr_oh |

这三份是功能示例。把第 2 节命令中的 JSON 名和输出目录替换为对应名称。目标容差和 EMA 系数是短程实验用值，正式实验请按独立物理标准设定。没有独立验证时移除 balanced 和 score_weights。没有相应标签时移除该指标，避免把缺失当成零误差。

### 诊断范围与时间预算

- gradient_mode 为 off 时覆盖本次所有梯度诊断设置。启用时需给出正整数 gradient_batches。未设置模式时沿用 full。basic 仅计算基础项 E/F/V/Q，physics 增加专项，full 再加逐元素力。selected 只报告 gradient_terms 列出的分项和 native 参考。未报告项不代表零。当前阶段权重为零或该批无力标签时，相应梯度可能为零。
- native 始终表示基础项合成梯度。完整模式会复用各元素梯度向量求和构造 F。selected 会合并未请求的基础项求导，跳过无关专项分支。相同分支内仍可能共享前向。累加顺序改变可带来 FP32 舍入差异。
- gradient_on_restart 默认为 true。gradient_on_transition 默认随 gradient_interval 启用，可显式单独打开或关闭。续训恰逢阶段切换且关闭重启检查时，明确打开的阶段检查仍然运行。周期与阶段重合只测一次。关闭阶段检查不会屏蔽独立周期。
- gradient_budget 是 (0,1] 的目标额外耗时比例。0.01 对应本次运行已用非诊断训练时间的 1%。首次触发照常测量，其余按已测平均成本预测，超过预算自动跳过。估算不包含报告写盘和初始化，不是硬性限时。重启重新计时。history.json 的 gradient_diagnostic 记录各轮触发原因、耗时或跳过原因。metrics.json 中有 probe_seconds 和 probe_count。短任务要严格控制开销可用 off。

### EMA 候选势

ema.decay 必须介于 0 与 1 之间，start 和 interval 默认为 1，单位是已完成的轮。首次在 start 轮完成偏置校正后直接复制所有参数，之后每隔 interval 轮按 decay × 旧平均 + (1 − decay) × 当前参数更新。单卡使用设备端批量运算。每轮更新一次时，系数不能直接套用每步更新的常见取值。

独立输出 nep_ema.txt、ema_updates，有验证集时额外评估一次常规指标 ema_validation。普通训练、早停和选模仍用当前参数，EMA 不反馈到训练。检查点保存平均参数，续训保留 EMA 配置，另开微调可以重设。未达到首次更新轮数时没有新 EMA 模型。对比微小误差应让导出势走相同评估路径。

### 跨阶段平衡选模

balanced.tolerances 是正数映射，指标名称同 score_weights，容差单位与输入指标一致。可选 weights 和 limits 只能引用已给容差的项目。每项相对重要性默认为 1。普通 RMSE、Iso 和响应贡献为权重乘 (指标/容差)²，PES 已为归一化损失，贡献为权重乘 指标/容差。limits 按原单位设合格上限。history.json 的 balanced 记录 score、eligible、fractions。参与选模的基础误差沿用训练验证口径，可能带结构或元素权重。

符合全部上限且总分最低的轮次保存为 nep_best_balanced.txt。未出现合格轮次时 best_balanced_epoch 和 best_balanced_score 为 null。改变评价定义重新比较。启用新规则时可能将旧的同名候选文件保留在 previous- 开头的目录。不要复用其他任务的输出目录。物理评分、平衡评分可以同时打开，复用验证预测。

### 分组指标

最终残差 JSON 新增 force_directions_by_element，groups 内各压力和结构类型也提供逐元素力分解。z 以 N 个分量计算，xy 以 2N 个分量计算。使用输入的笛卡尔轴，只有坐标已对齐才能把 z 解读为晶体链方向。盐冰独立响应验证在 history.json 的 ion_validation.by_channel 中按 sr_oh、lr_oh、sr_ii、lr_ii 和有向元素对列出有效原子计数、RMSE、相对误差和斜率。计数累计各配对的有效目标，空组无有效 RMSE。

## 7. 盐冰分组、方向验证与诊断提速

这一节沿用已有 SR、LR 数学定义。新权重仅调整同一通道内部的相对比例，分层、投影和冲突只生成诊断。BTS 也能使用梯度冲突分析和合并模型导出。

### 离子配置文件

下列片段合并到已有的 `--ion-config` JSON 顶层，保留原有 enabled、通道、训练文件、配对、参考尺度及标定设置。这里给的是实验倍率。要完全恢复旧权重，移除两个字段或将各项置为 1。

```json
{
  "sr_group_weights": {"Na-O": 1, "Na-H": 1, "Cl-O": 1, "Cl-H": 2},
  "lr_group_weights": {"Cl-H": 1, "Na-Cl": 1, "Cl-Na": 1}
}
```

- 两个字典分别控制短程与长程。允许的有向组是 Na-O、Na-H、Cl-O、Cl-H、Na-Na、Na-Cl、Cl-Na、Cl-Cl。前者为被微扰离子，后者为目标元素。缺省项为 1，可独立设为 0。不改变 alpha、beta、gamma、effective_weights 或采样池，不会自动开启关闭的通道。
- SR–OH、LR–OH、SR–II、LR–II 分别计算 Σ(w_g L_g) / Σw_g，只累计当前批存在目标的组。无正权重目标时贡献和梯度均为 0。II 沿用每对微扰等权，OH 沿用每个有效目标等权。训练仍需原有有效标签及标定。验证报告依然展示未加训练权重的物理误差。
- 四个 OH 组齐全且 Cl-H 设 4 时，它的份额为 4/7，原先为 1/4，其他各为 1/7。请勿同时通过修改 k_ref 再加权。对所有非空组同时乘相同倍数不会改变组内平均。单独一个有效组时，正权重相消。

### 多方向数据

原有的每行一对结构仍然有效。也可在 `response.pairs` 或 `validation_response.pairs` 中使用以下一条母结构记录。示例索引从 0 起，须按实际文件替换。数组按原顺序展开，每个方向照常参与原有轮转，方向数量增加会改变覆盖一次全池所需的步数。不会自动生成受力标签。

```json
{
  "parent": 0, "ion": 47, "h": 0.02,
  "directions": [
    {"plus": 1, "minus": 2, "direction": [1, 0, 0]},
    {"plus": 3, "minus": 4, "direction": [0, 1, 0]},
    {"plus": 5, "minus": 6, "direction": [0, 0, 1]}
  ]
}
```

每个子项可单独覆盖 h 和 targets。不可混用单对端点和 directions。检查单位向量、端点索引、晶胞、物种、位移、受力标签。同一条 directions 中拒绝同一步长重复的轴，反向也算重复。metrics.json 的 response_directions 按 train、valid 给出实际进入池的母帧、离子索引、方向数和线性秩。秩低于 3 表示没有覆盖完整三维方向。不同文件中的同源结构和正负微扰必须由建集者整体分配，文件不同并不保证物理独立。

### 只在验证时分层与投影

在已有 `validation_response` 内加 `"detail_radii": {"Cl-H": 2.8}`，单位 Å。保留对应 channels（如 sr_oh）、独立 file 和 pairs。2.8 只是示例，不是训练截断。按母结构的周期最小镜像离子到目标轴分解响应误差，半径等于边界时属于 inner。查看 history.json 的 `ion_validation.detail.sr_oh.Cl-H`，含 inner、outer、all。平行按 N 个分量，横向按 2N 个分量，整体按 3N 个分量。无目标的分层统计为 null，未观测的组不输出。这里按原子统计，II 原有 by_channel 使用微扰对等权，两者可不同。仅更改 detail_radii 不影响续训选优。

### 选模与梯度诊断

[示例 accuracy 文件](salt_group_diagnostics.json) 与离子配置分开。需要独立的 --valid，且 validation_response.channels 含 sr_oh，有实际 Cl-H 目标。可将 sr_cl_h 用于 score_weights 或 balanced.tolerances、weights、limits。键由 sr_ 或 lr_ 加 na_o、na_h、cl_o、cl_h、na_na、na_cl、cl_na、cl_cl 组成。原始指标是响应分量 RMSE（eV/Å²），与报告中的相对误差不同。未观测的指标不能用于选模。已有总通道 sr、lr、sr_ii、lr_ii 保留。若同时给总项和分组计分，会有重复贡献，请有意选择。

`gradient_conflicts: true` 配合 gradient_batches 和已有模式，只对参与求导的项报告 `gradient_probe.json` 中的 conflicts。负余弦表示当前样本上的梯度方向相反。零范数或没有共同观测批次时为 null。F 与 force_元素存在包含关系。分组评分键 sr_cl_h 不是独立训练损失，不能填入 gradient_terms。BTS 可在已有 finetune_bts.json 内增加上述冲突开关。该诊断不额外反传，启用时临时矩阵大小与分项数和参数量之积有关。单批结果不能作为自动调权依据。

开启异步导出时，同一轮选中的多个模型文件只按格式序列化一次，文件相互独立。常规最佳、物理最佳、平衡最佳仍按各自规则更新。
