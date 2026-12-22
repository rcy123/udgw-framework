# udgw — 视网膜血管分割实验框架

面向学位论文实验重构的训练 / 评测 / 统计框架：**单路径训练循环 + 文件化配置 + 逐图指标 + 固定口径的统计检验 + 可审计的评测协议**。

框架不保存任何数据集或机器相关路径，也不复用旧仓库中以 argparse 默认值承载实验语义的写法。

---

## 1. 设计原则

1. **一个实验 = 一个 JSON 配置**。`train` 只接受 `--config`；配置中的未知字段直接报错，变体差异在 config diff 中可见。
2. **训练循环只有一条路径**。方法差异只体现在 `model.params`、`loss`、`optim` 等配置字段，循环里没有 `if udgw_stage / elif adaptation_mode` 分支。
3. **协议先于训练**。数据划分由 `(split_seed, strategy, val_fraction)` 确定并写成 `split.json`；官方测试集 id 由数据布局固定；同一 run 目录不允许混入不同划分。
4. **每个数字都能追溯**。checkpoint 内置 config、config_hash、split、split_hash、preprocess state；评测输出逐图 CSV；无法自洽的数字不会进入结果表。
5. **统计单元是图像**。单次运行、无多种子重复：配对 Wilcoxon 符号秩检验、Holm 校正、bootstrap CI 全部以图像为分析单元。

---

## 2. 目录结构

```
configs/                示例配置（unet_drive_bce / _bce_dice / _smoke）
src/udgw/
  config.py             严格类型的配置 schema（嵌套 dataclass，拒绝未知键）
  protocol.py           划分生成/校验、评测角色 registry、评测 ledger
  data.py               四个数据集布局发现、FOV 内预处理、patch 采样、Dataset
  models/               模型注册表与内置 U-Net
  losses.py             BCE / Dice / BCE+Dice
  metrics.py            逐图指标（像素、AUC、clDice、surface HD95、血管管径分层）
  infer.py              滑窗推理（验证与测试共用的唯一路径）
  train.py              fit()、EMA、AMP、warmup+cosine、resume
  evaluate.py           checkpoint 评测、逐图 CSV、ledger 记录
  stats.py              配对 Wilcoxon + Holm + bootstrap CI + rank-biserial
  cli.py                udgw {train, eval, stats, split, doctor}
tests/                  pytest 测试（合成数据，不依赖真实数据集与 GPU）
.github/workflows/ci.yml
```

---

## 3. 安装

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # 仅跑测试时用 CPU 版即可
pip install -e ".[dev]"
```

运行依赖：`numpy scipy scikit-image scikit-learn pillow opencv-python-headless torch`。

---

## 4. 数据布局

通过环境变量 `UDGW_DATA_ROOT`（或配置中的 `data_root`）指向一个 `dataset/` 目录：

```
<data_root>/
  DRIVE/
    training/images/{id}_training.tif    training/1st_manual/{id}_manual1.gif    training/mask/{id}_training_mask.gif
    test/images/{id}_test.tif            test/1st_manual/{id}_manual1.gif        test/mask/{id}_test_mask.gif
  STARE/
    images/imXXXX.ppm    1st_labels_ah/imXXXX.ah.ppm    mask/mask_XXXX.png
  CHASEDB1/
    images/Image_XXL.jpg 1st_label/Image_XXL_1stHO.png  mask/Image_XXL.png
  HRF/
    {healthy|diabetic_retinopathy|glaucoma}/*.jpg      {subset}_manualsegm/{stem}.tif
```

官方测试集由数据集布局固定（DRIVE 的 `01..20_test`；STARE 的 `im0255/im0291/im0319/im0324`；CHASEDB1 受试者 11–14 的 8 张；HRF 全部 45 张）。其余样本构成 development pool，由 `split` 字段划分为 train / val。

---

## 5. 快速开始

```bash
export UDGW_DATA_ROOT=/absolute/path/to/dataset

# 体检：数据、GPU、模型参数量、config hash
udgw doctor --config configs/unet_drive_bce.json

# 查看确定性划分（含 hash）
udgw split --config configs/unet_drive_bce.json

# 短程冒烟（2 epoch × 1600 patch），或正式训练
udgw train --config configs/unet_drive_smoke.json --device cuda
udgw train --config configs/unet_drive_bce.json --device cuda

# 中断后继续（配置必须与 checkpoint 中的一致）
udgw train --config configs/unet_drive_bce.json --device cuda --resume

# 评测（产出 per_image_test.csv / summary_test.json / 写入 ledger）
udgw eval --run runs/unet_drive_bce --checkpoint best --split test

# 配对统计（第一份为参考）
udgw stats --csv new=runs/a/eval_test/per_image_test.csv old=runs/b/eval_test/per_image_test.csv \
           --reference old --metrics f1,cl_dice,auc_roc --out stats.json
```

产出目录（`runs/<name>/`）：`split.json`、`preprocess.json`、`history.jsonl`、`latest.pt`、`best.pt`、`model_epoch_*.pt`、`summary.json`、`eval_test/{per_image_test.csv,summary_test.json}`。

---

## 6. 配置字段

| 字段 | 含义 |
|---|---|
| `name`, `seed`, `dataset`, `data_root`, `output_dir`, `protocol_dir` | 实验标识与路径；`data_root` 为 null 时取 `$UDGW_DATA_ROOT` |
| `split.strategy` | `image` 或 `subject`（CHASEDB1 必须用 `subject`，同一受试者左右眼不跨划分） |
| `split.val_fraction`, `split.split_seed` | 验证比例与划分种子 |
| `model.name`, `model.params` | 模型名（注册表）与构造参数；未知名或未知参数报错 |
| `loss.name`, `loss.dice_weight` | `bce` / `dice` / `bce_dice` |
| `optim.*` | `adam` / `adamw` / `sgd`，`lr`、`weight_decay`、`grad_clip` |
| `schedule.*` | `cosine` / `constant`；`unit=update|epoch`；`eta_min`；`warmup_updates` |
| `train.*` | 轮数、每轮 patch 数、batch、梯度累积、AMP、num_workers、早停、EMA、确定性、保存间隔、`init_from`（仅加载权重） |
| `patch.*` | patch 边长、前景中心采样比例、是否增强（rot90×k + 水平/垂直翻转） |
| `infer.*` | 滑窗 patch、stride、batch、AMP |
| `select.*` | 选点指标（`macro_auc` / `macro_f1` / `macro_cl_dice`）与固定阈值（默认 0.5） |

约束（config 校验失败即拒绝运行）：`patches_per_epoch % (batch_size * grad_accum) == 0`；`0 < threshold < 1`；`0 <= ema_decay < 1`。

---

## 7. 指标定义（`src/udgw/metrics.py`）

- 所有像素指标都在 **FOV 内**统计；FOV 外像素既不算 TP 也不算 TN。
- `f1/se/sp/precision/acc/iou_vessel/miou`：常规定义；无定义处返回 NaN（汇总时忽略）。
- `auc_roc`：FOV 内像素上的 `roc_auc_score`；`auc_pr`：PR 曲线梯形面积（与旧 `Evaluate` 口径一致）。
- `cl_dice`：2D 二值骨架 clDice（Shit et al., 2021），FOV 内计算；双空为 1，单空为 0。
- `cc_error`：前景 4 连通分量数之差的绝对值。
- **`hd95` 为 surface-based**：边界像素（4 邻域腐蚀求内边界）之间的两个方向各有向距离的 95 分位，取较大者；一侧为空返回 NaN。**与旧仓 `hausdorff95`（全体前景像素 95 分位）不可互换**，旧表 HD95 不能与文献 HD95 直接比较。
- **血管管径分层**：`caliber = 2·EDT(最近骨架点) − 1`（奇数宽度精确，偶数宽度偏小 1 px）。分层：`thin ≤ 3`、`3 < mid ≤ 6`、`thick > 6`。
- 层内指标：`recall_k = |P ∩ G_k| / |G_k|`；`dice_k = 2|P_region ∩ G_k| / (|P_region| + |G_k|)`，其中 `P_region = P ∩ dilate(G_k, 2)`（只评价该层附近 2 px 的预测）。

---

## 8. 评测协议与审计

- **划分校验**（`validate_split`）：三划分互不相交、覆盖全部样本、`strategy=subject` 时受试者不跨划分、官方测试集 id 必须原样出现在 `test_ids`。任一违反即抛 `SplitError`。
- **角色 registry**（`protocol/registry.json`，首次运行自动写入默认值）：
  - `DRIVE` / `CHASEDB1` / `STARE` 为 `exploratory`——官方测试集在方案冻结前已被查看，之后所有结果只能作为探索性证据；
  - `HRF` 为 `blind`——从未评测，只能使用一次（且不能用于验证/选点）；
  - 调用方不能通过 `--role` 给数据集"改名"（降级或升级都会被拒绝）。
- **评测 ledger**（`protocol/evaluation_ledger.jsonl`，只追加）：每次评测追加一条记录，含 dataset、split、role、config_hash、split_hash、checkpoint sha256、逐图 CSV 路径。`blind` 数据集第二次评测直接抛 `BlindReuseError`（除非显式 `--force-blind`，且 ledger 会标记 `overrode_blind_once`）。
- **阈值固定 0.5**（`select.threshold`），不通过测试集调阈值。旧实验已验证在 4 图验证集上选阈值会掉点。

---

## 9. 统计口径（`src/udgw/stats.py`）

- 分析单元 = 图像。`paired_test(a, b)`：`a - b` 的双侧 Wilcoxon 符号秩检验（零差值按 `wilcox` 剔除），返回 `mean_diff`、`n_improved/n_worse/n_tied`、`effect_size`（matched-pairs rank-biserial）、`p_value`。
- `holm_adjust`：对同一指标的多个比较做 Holm step-down 校正（单调、截断到 1）。
- `bootstrap_ci`：差值均值的百分位 bootstrap CI（默认 5000 次，seed 固定）。
- **小样本下限**：n 个非零差值的最小可达双侧精确 p 为 `2/2^n`（n=4 → 0.125）。4 张测试图的划分天然达不到 α=0.05——这是数据性质，不是等价性证据。
- `udgw stats --csv label=per_image.csv ...` 会按 `image_id` 对齐（只用共有图像）输出上述全部字段。

---

## 10. 可复现性与续训

- `seed_everything` 同时设置 `random` / `numpy` / `torch` / CUDA，并开启 cudnn deterministic（`warn_only`）。
- patch 坐标由 `(seed, epoch, ...)` 派生、增强由 `(seed, epoch, patch_index)` 派生，因此**续训不需要保存 RNG 状态**也能逐位一致。
- 用 `fit(..., max_epochs=k)` 或 `--max-epochs k` 截断后再 `--resume`，第 k+1 轮的 `train_loss` 与指标与不中断运行逐位相同（CPU 测试覆盖）。
- checkpoint 含 `raw_model_state`（继续训练用）与 `model_state`（评测用：启用 EMA 时为 EMA 权重），以及 optimizer / scheduler / scaler 状态。
- 同配置两次运行的 `split_hash`、`history.jsonl`（除 `seconds`）、`best` 完全一致（测试覆盖）。
- 注意：GPU 上 `amp=true` 不保证逐位复现；默认 `amp=false`。

---

## 11. 测试与 CI

```bash
pytest -q            # 54 个测试，CPU 上 < 10 s
ruff check src tests
```

测试使用 `tests/conftest.py` 生成的小型合成 DRIVE 布局（6 训练图 + 2 测试图），覆盖：配置严格性、划分与防泄漏、FOV-only 预处理、patch 采样可复现、指标手算校验、滑窗 padding、训练/续训逐位一致、EMA、评测 CSV 与 ledger、统计检验与 Holm、CLI。

GitHub Actions（`.github/workflows/ci.yml`）：`lint`（ruff）+ `test`（Python 3.10/3.11/3.12 矩阵，安装 CPU 版 torch，pytest + coverage）。

---

## 12. 扩展

- **新模型**：在 `src/udgw/models/` 写模块并用 `@register("name")` 注册工厂 `factory(params: dict) -> nn.Module`，在 `models/__init__.py` 导入即可；输入 `[N,C,H,W]`，输出 logits `[N,1,H,W]`（或 tuple/list，第一项为 logits）。
- **新数据集**：在 `data.py` 的 `_DISCOVER` 中加一个布局函数并加入 `config.DATASETS`。
- **新指标**：在 `metrics.py` 增加计算并在 `evaluate_image` 中汇入、在 `METRIC_KEYS` 登记列名（CSV 与统计自动生效）。

---

## 13. 与旧仓库（`VesselSeg-Pytorch-master`）的对应关系

| 旧实现 | 新实现 | 说明 |
|---|---|---|
| `config.py`（111 个 argparse 参数） | `config.py` + JSON | 实验语义文件化、严格校验 |
| `train.py` / `function.py`（分支多） | `train.py::fit` | 单路径；配方（warmup/cosine、EMA、AMP、累积）来自 nnU-Net / lwnet 的经验 |
| `lib/pre_processing.py` | `data.py` | 同样只在训练集 FOV 上拟合 mean/std/z-clip + CLAHE + gamma |
| `lib/extract_patches.py` | `data.py` | patch 采样按 `(seed, epoch)` 派生，增强确定性 |
| `models/UNet.py` | `models/unet.py` | 同结构（base 64 → 31,037,633 参数） |
| `lib/full_image.py` | `infer.py` | 同一滑窗/平均聚合规则 |
| `lib/metrics.py` | `metrics.py` | 像素指标同口径；**HD95 改为 surface-based**；新增 clDice/管径分层/薄血管 |
| 多种子 mean±SD | `stats.py` | 单次运行 + 逐图配对检验（Wilcoxon + Holm + bootstrap CI） |
| `experiments/` 目录归档 | `runs/<name>/` + ledger | run 自描述、评测可审计 |

尚未移植：UDGW/UDGR 模块与消融变体（通过 `model.params` 接入注册表即可）、HRF 端到端流程、TTA、多数据集联合训练。

---

## 14. 已知限制

- 合成数据测试只验证机制与可复现性，不替代真实数据上的水平验证。
- 4 图验证 / 4 图测试的划分噪声大（旧实验：DRIVE 4 图子集 macro F1 的 SD ≈ 0.78 pt）；正式结论应以 5 折 CV / 全开发集 OOF + HRF 单次盲测为主。
- 官方三个测试集已被标记 `probed`，其数字只能作为探索性证据。
- `metrics.py` 的 `caliber` 对偶数宽度血管偏小 1 px；薄层边界（3/4 px）的解释需在论文中写明。

---

## License

MIT（见 `LICENSE`）。
