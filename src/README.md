# LO logN → sigma emulator

当前输入网格为 **`np.logspace(-5, 2, 500)`**，输出为 HERA 163 个 NC + 34 个 ccbar σ。网络仍为 `500 → 256 → 256 → 128 → 128 → 256 → 256 → 197`，最后使用正 Softplus；输入取 log N，输出保持物理 σ。

## 入口

| 文件 | 用途 |
| --- | --- |
| `../generate_directional_dataset.ipynb` | 准备、预览、分批生成和检查 directional pairs |
| `../train_emulator_directional.ipynb` | 普通样本与 directional pairs 联合训练，分别验证 σ 和响应 |
| `../train_emulator_nc_ccbar.ipynb` | 普通训练入口，关闭 directional 功能 |
| `../inverse_mv_hera197_rawsigma_physics_loss_adamw.ipynb` | MV0 inverse 和 exact 检查 |
| `../inverse_mv1_hera197_rawsigma_physics_loss_adamw.ipynb` | MV1 inverse |
| `../inverse_experiment_hera197_rawsigma_physics_loss_adamw.ipynb` | 实验数据 inverse |

从项目根目录启动 notebook。当前可用 Python 为 `/home/a/下载/yes/envs/python3.12/bin/python`。

## 网格与原样本

`r_grid.make_emulator_r_grid()` 统一定义 log500 网格。`prepare_emulator_grid.prepare_regridded_samples()` 先在原始网格验证 seed=42、sample_count=1000 能逐样本重现现有 N 和 gamma，再把同一组随机曲线函数取值到新网格，写入 `data_random_rgrid500`。这里不会重新抽样，不重跑普通样本 BK，也不生成新的普通 σ labels。

普通 σ 使用 `../LO_exp/data_random_sigma_HERA318_nc_ccbar`。N0 是 emulator 接收的**初始振幅**，其标签包含后续 BK 演化和 LODIS 计算。需要读取其他网格上的离散振幅时，`interpolate_amplitudes` 做 log N–log r 插值，保留样本顺序，禁止外推。

每个 checkpoint 保存它实际训练时的 r_grid。旧 HERA197 checkpoint 仍是分段网格，保留供旧 inverse、六方向对照以及原始 split/输出顺序参考；新 directional notebook 从头训练，不载入旧权重。不能因为都是 500 个值就按下标直接传入旧模型或计算振幅比值。文件预测接口会根据文件 r 和 checkpoint r 自动插值。

## 小型 directional dataset

默认从原有 1000 个基准按原 train/validation 比例随机抽 100 个（约 90/10），每个 5 个方向，共 500 pairs。每个 pair 保存：

```
N0, phi, epsilon, sigma_plus, sigma_minus
N_plus  = N0 + epsilon * phi
N_minus = N0 - epsilon * phi
```

- 基准在原划分内均匀、不放回抽样；同一基准的全部方向只属于一个集合。
- phi 来自 log r 上随机正弦组合，默认局限在 `1 < r < 10`，乘平滑端点 taper 和 `(1-N0)`，再将 `phi/N0` 在该区间的 log r 加权 RMS 归一为 1。随机方向不依赖 emulator 的 Jacobian 或弱方向排序。
- 默认 epsilon=1e-3；必要时同时缩小正负步长以保证 `0 < N± <= 1`，不做 clipping，不额外施加 gamma 形状投影。保存每个方向实际使用的 epsilon。
- 每个正负振幅独立通过原 BK 求解器和 `exact_lodis`。默认 BK 参数保持原配置（NR=200、NY=201）；LODIS 使用 nr=1000、nz=160。训练 label 取 `sigma_exact`；原 base σ 仅用于 exact 程序的对照报告。
- 输入、方向、epsilon 和 σ labels 都以 FP64 保存。

接口：

```python
from src.directional_data import (
    prepare_directional_dataset, generate_directional_labels, load_directional_dataset,
)
from src.r_grid import make_emulator_r_grid

prepare_directional_dataset(
    'models/emulator_rawsigma_mse_HERA197_nc_ccbar_model44.pt',
    'data_random_rgrid500', '../LO_exp/data_random_sigma_HERA318_nc_ccbar',
    'directional_datasets/main',
    num_bases=100, directions_per_base=5, epsilon=1e-3,
    r_grid=make_emulator_r_grid(),
)
# 这是耗时操作，由生成 notebook 分批执行：
# generate_directional_labels('directional_datasets/main', device='cuda', pair_ids=[...])
```

目录中 `manifest.json` 和 `inputs.npz` 固定基准、方向、网格、输出顺序、求解器参数及来源哈希；`labels/` 按 pair 和符号原子保存结果，`exact_cache/` 保留演化及其来源信息。首次生成的 device 和运行库版本保存在 `execution.json`，续算拒绝混用环境。源码、输入或计划改变后使用新目录。训练前要求计划全部完成，并验证 pair 的 N0 与当前普通输入逐点一致；不能只依赖相同文件名。

生成 notebook 默认每次处理 **下一批 10 个未完成 pairs**，重复运行可继续。Python API 的 `max_pairs` 只截取所选 ID 列表的前若干个；要继续下一批应像 notebook 一样选出 pending IDs。

完整默认计划需要 1000 次 BK，按当前实测速度串行约 31 小时。本次只运行小规模验证，未运行完整 exact 生成或 5000 epoch 训练。

## 训练目标

原代码实际使用的普通目标一直是：

```
L_sigma = 0.3 * mean_NC((log sigma_pred - log sigma_target)^2)
        + 0.7 * mean_ccbar((log sigma_pred - log sigma_target)^2)
```

此次只修正旧 metadata 中误写的 `raw_sigma_mse` 名称，普通目标的运算不变。验证输出中的 raw-sigma MSE 是额外的物理 σ 指标，与训练目标有区别。

对于每个 pair，定义带符号的中心响应向量：

```
D = (log sigma_plus - log sigma_minus) / (2 * epsilon)
W(v) = 0.3 * mean_NC(v) + 0.7 * mean_ccbar(v)
L_directional = mean_pairs[ W((D_pred - D_exact)^2)
                           / max(W(D_exact^2), response_floor^2) ]
L_total = L_sigma + directional_weight * L_directional
```

这是逐输出比较响应向量，保留方向和符号；不会只拟合响应范数。默认 `directional_weight=1e-3`、`directional_response_floor=1e-4`，避免接近零的 exact 响应导致除零或无界权重。

每个普通 minibatch 独立随机抽 16 个训练 pairs（有放回，seed=22）。验证使用全部 held-out pairs，不影响训练抽样状态。directional 模式采用 FP64 模型、数据和差分，保存和重新加载 checkpoint 以及普通预测/验证保持 FP64；否则微小 σ 差值可能在相减前就被 FP32 舍入掉。

新 notebook 使用：batch=32、lr=2e-4、weight_decay=1e-3、warmup=100/start_factor=0.1、min_lr=1e-7、5000 epochs/cosine horizon=5000、split/shuffle/model seeds=22/22/44。emulator 训练不做梯度剪切。输出到 `models/emulator_directional_HERA197_nc_ccbar.pt`。

`train_emulator(..., directional_dataset=None)` 默认保持原路径。启用时传入 dataset 目录及 directional 参数；`initial_model_file` 支持相同网格、输出顺序和 split 的模型继续训练，但本次新均匀网格入口明确设为 None。

## 验证与清理

运行测试：

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLCONFIGDIR=/tmp/mpl-directional \
  /home/a/下载/yes/envs/python3.12/bin/python -m unittest discover -s tests
```

小规模真实流程输出保存在 `../directional_datasets/smoke_log500_2x1/`，使用 2 个基准、各 1 个方向，共 4 次完整 BK + LODIS。已完成 4 次真实 exact 和从头训练的前 2 个 epoch；训练、checkpoint 重载和 notebook 验证绘图通过。全项目 31 项测试通过，详情见该目录的 `verification_report.json`。该数据只验证链路、精度和样本对应，不能用于判断完整训练后的敏感度改善。

已按用户确认清理不用的旧模型、重复/旧 inverse 入口和旧实验结果；逐文件 SHA256、大小和保留范围见 `../cleanup_manifest.json`。保留原始数据、当前 HERA197 参考模型和最近的六方向 exact 对照实验。
