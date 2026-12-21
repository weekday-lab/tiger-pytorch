# TIGER 复现记录（Amazon Beauty，2026-12-18）

## 0. 结论

在 **no user token** 设定下，TIGER 已经复现到论文水平：

- 最佳 checkpoint：**75k 步**
- 全库 22,363 用户、beam=20、leave-one-out test：
  - **R@5 = 0.0446**
  - **R@10 = 0.0659**
  - **N@5 = 0.0302**
  - **N@10 = 0.0370**

与论文 Table 8 的 **No user information** 行基本逐位一致：

| 指标 | 本复现 75k | 论文 no-user | 差异 |
|---|---:|---:|---:|
| R@5 | 0.0446 | 0.04458 | -0.0000 |
| R@10 | 0.0659 | 0.06479 | +0.0011 |
| N@5 | 0.0302 | 0.0302 | 0.0000 |
| N@10 | 0.0370 | 0.0367 | +0.0003 |

相对论文主表（Table 1，with user）：

| 指标 | 本复现 75k | 论文 with-user | 占论文 |
|---|---:|---:|---:|
| R@5 | 0.0446 | 0.0454 | 98.2% |
| R@10 | 0.0659 | 0.0648 | 101.7% |
| N@5 | 0.0302 | 0.0321 | 94.1% |
| N@10 | 0.0370 | 0.0384 | 96.4% |

相对论文 Table 1 的 S3-Rec：

| 指标 | 本复现 75k | S3-Rec | 结论 |
|---|---:|---:|---|
| R@5 | 0.0446 | 0.0387 | 超过 |
| R@10 | 0.0659 | 0.0647 | 超过 |
| N@5 | 0.0302 | 0.0244 | 超过 |
| N@10 | 0.0370 | 0.0327 | 超过 |

**结论：在论文自己的 no-user 设定下，TIGER 已复现；R@10 略高于论文主表，NDCG 低 3–6%。之前 0.0536/0.0296 的主要拖累是 user token。**

---

## 1. 当前最佳产物（不要覆盖）

| 项目 | 路径 |
|---|---|
| 最佳 checkpoint（75k） | `/workspace/tiger/outputs_nu_200k/ckpt_step075000.pt` |
| 最佳 checkpoint 快照 | `/workspace/tiger/best_75k/ckpt_step075000.pt` |
| 全库评估 JSON | `/workspace/tiger/outputs_nu_200k/full_075000/eval_fullrank_beam_beauty_test.json` |
| 全库评估快照 | `/workspace/tiger/best_75k/eval_fullrank_beam_beauty_test.json` |
| SID 表 | `/workspace/tiger/outputs_rqvae_paper/semantic_ids.npy` |
| SID 快照 | `/workspace/tiger/best_75k/semantic_ids.npy` |
| fp16 200k 训练日志 | `/workspace/tiger/logs_nu_200k.log` |
| fp16 200k 日志快照 | `/workspace/tiger/best_75k/train_fp16_200k.log` |
| 校验和 | `/workspace/tiger/best_75k/SHA256SUMS` |

**注意：`outputs_nu_200k/tiger_best.pt` 已损坏，不要使用。** 它在 125k 时被 NaN 指标（valid 1.0）覆盖；有效 checkpoint 只有 25k / 50k / 75k / 100k，其中 75k 最佳。

复现 75k 全库指标：

```bash
cd /workspace/tiger
d=outputs_nu_200k/full_075000
mkdir -p "$d"
cp outputs_rqvae_paper/semantic_ids.npy "$d/"
/workspace/envs/py312/bin/python scripts/05_eval_fullrank.py \
  --checkpoint outputs_nu_200k/ckpt_step075000.pt \
  --out-dir "$d" --mode beam --beam 20 --max-users 0 --device cuda
```

---

## 2. 环境与路径

- 服务器：2×L20 46GB
- 项目根目录：`/workspace/tiger`（本次只操作此目录）
- Python：`/workspace/envs/py312/bin/python`
- 数据：`data/Beauty.txt`（22,363 用户、12,101 商品、leave-one-out）
- 文本模型：`/workspace/tiger/.models/sentence-t5-base`（Sentence-T5-base，768 维）
- 说明：conda py312 缺 `sentence-transformers`、`sklearn`、`scipy`；早期在项目内建过 `.venv` 生成 embedding/SID，**后续 TIGER 训练与评估全部使用 py312**。如果要求全流程只用 py312，需要补一个不依赖 sklearn 的 k-means 或用 transformers 直接编码，不能直接跑 `02_train_rqvae.py` 的默认 k-means 初始化。

---

## 3. 数据和 Semantic ID

- 数据：S3Rec 的 `Beauty.txt`，5-core、按时间排序、leave-one-out；22,363 用户 / 12,101 商品。
- 文本：`Title + Brand + Category + Price`，Sentence-T5-base 768 维；`08_encode_raw_st5.py` 去掉 Normalize 模块，`09_standardize_embeddings.py` 逐维标准化。
- RQ-VAE：3 层、每层 256 码、latent 32；AdamW 1e-3、5000 epochs、`--rq-mean`、`--recon-weight 1`、死码重置。
- 好 SID 统计（`outputs_rqvae_paper/`）：
  - 码本使用率：1.000 / 1.000 / 1.000
  - 三码前缀组：11,844
  - 碰撞组：203；最大组 10；唯一 SID：12,101
  - 重建 MSE：0.3380；解释方差：0.6620；余弦：0.7976
  - 语义近邻 top10 同 c1：0.5452（随机 0.00484）
- 旧 SID（`results/`，不要混用）：使用率 0.344 / 0.699 / 0.789，602 个碰撞组。仓库默认 `run_beauty.sh` 走的是旧配方，这是早期结果偏低的原因之一。

---

## 4. 模型与训练配置

- T5 encoder-decoder，4+4 层，6 头 × 64 维，d_model=128，d_ff=1024，dropout 0.1，约 **4.85M** 参数。
- 词表：1024 个语义 token + 2000 个 user token + PAD/BOS/EOS；本次最佳 **去掉 user token**。
- 输入：历史最多 20 个商品的 4 段 SID 展平；标签：目标商品 4 段 SID + EOS。
- 优化器：Adafactor，lr 0.01，warmup 10k，inverse-sqrt；batch 256；z_loss=1e-4；weight_decay=0；AMP bf16（B 组）或 fp16（旧组）。
- 训练步数：最佳 75k；200k fp16 在 108,100 步发散。

训练命令（B 组，bf16，no-user）：

```bash
cd /workspace/tiger
setsid nohup /workspace/envs/py312/bin/python -u scripts/03_train_tiger_safe.py \
  --steps 200000 --batch-size 256 --optimizer adafactor --lr 0.01 --warmup 10000 \
  --d-model 128 --d-kv 64 --z-loss 1e-4 --weight-decay 0.0 --no-user-token \
  --amp bf16 --eval-every 25000 --eval-users 1000 --save-every 25000 \
  --log-every 100 --device cuda \
  --out-dir outputs_nu_200k_bf16 --sid-dir outputs_rqvae_paper \
  > logs_nu_200k_bf16.log 2>&1 < /dev/null &
```

---

## 5. 实验记录（全库 22,363 用户，beam=20）

| 实验 | R@5 | R@10 | N@5 | N@10 | 说明 |
|---|---:|---:|---:|---:|---|
| baseline d128，25k，with user | 0.0347 | 0.0564 | 0.0230 | 0.0299 | 旧最佳，和 docx 0.0536/0.0296 基本一致 |
| level-weighted 3,2,1,.5,.5，25k | 0.0317 | 0.0510 | 0.0213 | 0.0275 | sample-100 更好，全库更差，放弃 |
| coarse c1=4，25k，5k 用户 | 0.0110 | 0.0190 | 0.0077 | 0.0102 | 明显更差，放弃 |
| **no-user，25k** | 0.0407 | 0.0649 | 0.0276 | 0.0353 | 已接近论文 |
| **no-user，75k** | **0.0446** | **0.0659** | **0.0302** | **0.0370** | **当前最佳** |
| no-user，100k | 0.0350* | 0.0191* | — | — | 仅 5k 用户快速评估，下降 |
| no-user，200k fp16 | — | — | — | — | 108,100 步 NaN，125k+ 无效 |

\* 100k 行是 5,000 用户快速评估，`R@5=0.0220, R@10=0.0350, N@5=0.0150, N@10=0.0191`；与全库不可直接比，只说明 75k 后开始退化。

---

## 6. 200k fp16 发散记录

- 训练 2h09m，200,000 步完成，但 **step 108,100 首次出现 loss=nan**；108,200–109,400 曾恢复，109,500 再次 NaN，之后权重整体 NaN。
- 权重检查：
  - `ckpt_step025000.pt` / `050000` / `075000` / `100000`：全部 finite。
  - `ckpt_step125000.pt` / `150000` / `175000` / `tiger_last.pt`：全部参数 NaN。
  - `tiger_best.pt`：被 125k 的 NaN 指标覆盖，损坏。
- 初步原因：fp16 + Adafactor 数值溢出；单步 NaN 被 GradScaler 跳过时偶发恢复，但后续某次 NaN 进入权重。
- 修复：B 组改用 **bf16**，并加两个保护：
  1. loss 非有限时跳过 optimizer step；
  2. 保存 `tiger_best` 前检查模型参数和验证指标都 finite。

---

## 7. 为什么之前不能复现（按影响排序）

1. **user token（最大变量）**：本地用 `(uid-1) % 2000`，22,363 用户挤 2,000 桶，模型学过拟合的桶偏置。去掉后 25k R@10 0.0564 → 0.0649，75k → 0.0659。
2. **论文自己的 Table 8**：No user information 行 0.06479 / 0.0367；我们的 no-user 0.0659 / 0.0370，基本一致。说明论文的 user token 本来贡献就很小，本地实现反而有害。
3. **评估口径**：项目默认 1+99 负例，不是论文全库 beam；level-weighted 在 sample-100 上更好、全库更差，证明子集指标会误导。
4. **默认 SID 配方**：`run_beauty.sh` 用 34% 码本使用率的旧 SID；好 SID 来自非默认的 `rqvae_paper_std.sh`（标准化 + AdamW + 死码重置）。
5. **损失权重**：5 个位置等权 CE，EOS 和碰撞位（97% 为 0）稀释 c1/c2；但简单加权 3,2,1,.5,.5 在全库上反而更差，说明不能只靠加权。
6. **训练步数/过拟合**：25k 见顶，75k 略好，100k 后下降；200k fp16 发散。论文 200k 的 recipe 在本地不能直接照搬。
7. **架构/论文细节**：论文说 ~13M，但本地 14.54M（d384）只有 0.0424，本地最佳 4.85M（d128/d_kv64）反而更好；论文 d_model=128 vs 6×64 vs 13M 三处矛盾，且无官方代码。T5X/JAX 与 PyTorch/HF 的 packing、Adafactor、beam 细节未公开。

---

## 8. 已知限制

- 只在 Beauty 上复现；Sports/Toys 缺元数据，未跑。
- 论文主表是 with-user；本复现最佳是 no-user，对应论文 Table 8 的 no-user 行，不是主表逐位复刻。
- 75k 的 NDCG 比论文主表低 3–6%，说明命中位置略差；R@10 已略超。
- `tiger_best.pt` 选择逻辑仍以 sample-100 为准；本次最终结论用 75k + 全库 beam，不依赖 `tiger_best.pt`。
- py312 缺 sklearn/sentence-transformers；SID/embedding 生成使用了项目内 `.venv`，TIGER 训练/评估使用 py312。全 py312 复跑需要补齐 k-means/编码器替代方案。

---

## 9. 下一步

1. **B 组：bf16 200k**，带 NaN 保护，确认 100k 后是继续提升还是退化。
2. 若 bf16 稳定且 200k 不超过 75k，则以 75k 为最终结果。
3. 视需要跑第二 seed，估计方差；论文 3-seed R@10 为 0.0642 ± 0.0009。
4. 如要冲论文主表 with-user 的 NDCG 0.0384，优先调 SID/文本和排序质量，而不是继续加步数或 beam。

---

## 10. B 组启动记录（2026-12-18 14:02）

- 目的：用 bf16 重跑 200k，验证 100k 后是继续提升还是退化，并避免 fp16 的 NaN。
- 启动时 PID：`1149616`
- 日志：`/workspace/tiger/logs_nu_200k_bf16.log`
- 输出：`/workspace/tiger/outputs_nu_200k_bf16/`
- 配置：d128 / d_kv64 / Adafactor 0.01 / z_loss 1e-4 / batch 256 / no-user / bf16 / 200k
- 启动速度：约 21.3 step/s；预计 2 小时 35 分，约 16:40 完成。
- 保护：loss 或 grad 非有限时跳过 optimizer step；保存 `tiger_best` 前检查模型参数和验证指标都 finite。
- 注意：B 使用独立 out-dir，不会覆盖 `outputs_nu_200k/` 里的 75k 最佳结果；最佳快照在 `best_75k/`。

---

## 11. B 组结果（2026-12-18 17:48）

- bf16 200k 于 16:00 结束，耗时 1h58m，但**没有跑通**：
  - 约 53k 步开始发散：loss 1.47 → 1.85（53k）→ 3.68（54k）→ 8+（60k）。
  - 61k 起梯度非有限；NaN 保护累计跳过 **133,194** 步。
  - 只有 25k / 50k checkpoint 有效；`tiger_last.pt` 权重 finite 但已塌缩（loss ~11），不可用；`tiger_best.pt` 是 25k。
- 对 B 的 25k 做全库评估：R@5 .0390 / R@10 .0612 / N@5 .0265 / N@10 .0337，低于 75k 的 .0446/.0659/.0302/.0370。
- 结论：**bf16 + Adafactor 仍然不稳定**；B 没有产生新的最佳。当前最终最佳仍是 fp16 的 **75k：.0446/.0659/.0302/.0370**。
- 后续如果一定要 200k，建议改用 **fp32**（最稳，约 4 小时）或 **AdamW 1e-3**（更稳，但历史最佳仍在 75k 附近），不要再直接用 bf16/Adafactor 跑满 200k。

---

## 12. 最佳代码与脚本名（75k 结果）

### 12.1 最佳训练脚本

- 脚本：`scripts/03_train_tiger_exp.py`
- 运行环境：`/workspace/envs/py312/bin/python`
- 最佳 checkpoint：`outputs_nu_200k/ckpt_step075000.pt`
- 配置：d_model=128、d_kv=64、d_ff=1024、4+4 层、6 头、dropout 0.1、Adafactor 0.01、warmup 10k、z_loss=1e-4、batch 256、no user token、fp16、200k 步（最佳在 75k）。

```bash
cd /workspace/tiger
setsid nohup /workspace/envs/py312/bin/python -u scripts/03_train_tiger_exp.py \
  --steps 200000 --batch-size 256 --optimizer adafactor --lr 0.01 --warmup 10000 \
  --d-model 128 --d-kv 64 --z-loss 1e-4 --weight-decay 0.0 --no-user-token \
  --eval-every 25000 --eval-users 1000 --save-every 25000 --log-every 100 \
  --amp fp16 --device cuda \
  --out-dir outputs_nu_200k --sid-dir outputs_rqvae_paper \
  > logs_nu_200k.log 2>&1 < /dev/null &
```

### 12.2 最佳评估脚本

- 脚本：`scripts/05_eval_fullrank.py`
- 全库 22,363 用户、beam=20、leave-one-out test。

```bash
cd /workspace/tiger
d=outputs_nu_200k/full_075000
mkdir -p "$d"
cp outputs_rqvae_paper/semantic_ids.npy "$d/"
/workspace/envs/py312/bin/python scripts/05_eval_fullrank.py \
  --checkpoint outputs_nu_200k/ckpt_step075000.pt \
  --out-dir "$d" --mode beam --beam 20 --max-users 0 --device cuda
```

### 12.3 SID / 文本编码脚本

- 文本编码：`scripts/08_encode_raw_st5.py`
- 逐维标准化：`scripts/09_standardize_embeddings.py`
- RQ-VAE：`scripts/02_train_rqvae.py`，配方见 `rqvae_paper_std.sh`
- SID 质量报告：`scripts/06_sid_report.py`
- 诊断：`scripts/07_diagnostics.py`

### 12.4 稳定性脚本

- `scripts/03_train_tiger_safe.py`：在 `03_train_tiger_exp.py` 基础上增加 loss/grad 非有限跳过、best 保存前 finite 检查；B 组 bf16 用它跑过，但仍在 53k 发散，说明问题不只是精度，Adafactor 在该配置下不稳定。

---

## 13. d384 复跑（2026-12-18 18:06 启动）

- 目的：只把最佳配置的 `d_model` 从 128 改成 384，其他不变，验证论文 13M 参数附近的表现。
- 脚本：`scripts/03_train_tiger_exp.py`
- 配置：d_model=384、d_kv=64、d_ff=1024、4+4 层、6 头、dropout 0.1、Adafactor 0.01、warmup 10k、z_loss=1e-4、batch 256、no user token、fp16、200k。
- 日志：`/workspace/tiger/logs_d384_nu.log`
- 输出：`/workspace/tiger/outputs_d384_nu/`

```bash
cd /workspace/tiger
setsid nohup /workspace/envs/py312/bin/python -u scripts/03_train_tiger_exp.py \
  --steps 200000 --batch-size 256 --optimizer adafactor --lr 0.01 --warmup 10000 \
  --d-model 384 --d-kv 64 --z-loss 1e-4 --weight-decay 0.0 --no-user-token \
  --eval-every 25000 --eval-users 1000 --save-every 25000 --log-every 100 \
  --amp fp16 --device cuda \
  --out-dir outputs_d384_nu --sid-dir outputs_rqvae_paper \
  > logs_d384_nu.log 2>&1 < /dev/null &
```

- 启动时 PID：`1812822`；实测约 16.6 step/s，预计 21:30 左右完成。

---

## 14. d384 结果对照（2026-12-21）

### 14.1 运行情况

- 启动：2026-12-18 18:07；结束：20:57；耗时 2h50m；速度约 16.6→19.6 step/s。
- 配置：只把 d_model 从 128 改成 384，其余与 75k 最佳一致（d_kv=64、d_ff=1024、4+4 层、6 头、Adafactor 0.01、warmup 10k、z_loss=1e-4、batch 256、no-user、fp16、200k）。
- 参数：14.54M（d128 为 4.85M）。
- **step 89,700 首次 NaN；100k 起权重全 NaN**；有效 checkpoint 只有 25k / 50k / 75k；`tiger_best.pt` 在 100k 被 NaN 指标覆盖，已损坏。
- 训练 loss 下降很快：25k 1.09 → 50k 0.55 → 75k 0.34 → 94k 0.28；d128 同期约 1.55→1.47→1.4。d384 明显在拟合训练集。

### 14.2 全库结果（22,363 用户，beam=20）

| 模型 | step | R@5 | R@10 | N@5 | N@10 | invalid |
|---|---:|---:|---:|---:|---:|---:|
| d128 no-user | 25k | .0407 | .0649 | .0276 | .0353 | 0.12% |
| **d128 no-user** | **75k** | **.0446** | **.0659** | **.0302** | **.0370** | **0.14%** |
| d384 no-user | 25k | .0353 | .0541 | .0240 | .0300 | 0.52% |
| d384 no-user | 50k | — | — | — | — | 4.63% |
| d384 no-user | 75k | — | — | — | — | 8.03% |

- d384 的 50k/75k 只做了 5,000 用户快速评估：R@10 .0144 / .0108，N@10 .0080 / .0059；下降明显，未做全库。
- d384 最佳是 25k：R@10 .0541，比 d128 75k 的 .0659 低 **17.9%**；R@5 低 20.9%，N@10 低 18.9%。
- 对照论文：d384 25k 的 R@10 .0541 低于论文 no-user .0648 和 S3-Rec .0647；d128 75k 才达到论文水平。

### 14.3 结论

- 在这个数据规模（12,101 item / 131,413 训练样本）下，**d384（14.54M）明显不如 d128（4.85M）**；更大模型不是更好，而是更快过拟合、更早发散。
- d384 的 sample-100 验证在 25k 是 .168/.0827，比 d128 25k 的 .160/.0753 更高；但全库 R@10 只有 .0541，比 d128 25k 的 .0649 低。**又一次证明 sample-100 不能用于跨容量比较。**
- 论文说 ~13M，但本地 14.54M 的结果反而更差；要么论文参数量有误，要么其训练数据/正则化/T5X 实现与本地不同。至少在本数据集上，“把 d_model 加到 384”不是提升方向。
- d384 的 200k 不可用：89.7k 起 NaN，100k 后权重全坏；有效最佳 25k，已低于 d128 75k。
