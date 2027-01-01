# Cartoon 实验设计（100 张 230×179 卡通头像）

**目的**：检验 `x ≈ T(x) B A`（线性解码器 = 字典 `A`，其行为原子；编码器 = `T` 上的线性读出）在原生尺寸小图上能否学到可解释的字典，并给出特征图与生成样本。

## 步骤

1. **数据**：`datasets.cartoon_images(ravel=False)`（`statistical-learning-abc/codes`，`data/cartoon.png` 的 10×10 切块）→ 100×230×179×3 `uint8`，**保持原尺寸**不缩放；像素除以 255 进入 [0,1]。
2. **重构器 T（无监督）**：patch Transformer 自编码器，`image_size=(230,179)`、`patch_size=16`（内部零填充到 240×192，解码后裁回）、`in_channels=3`、`d_model=64`、4 头、编码器 2 层 / 解码器 1 层、`latent_dim=32`；损失 MSE，AdamW(lr 1e-3) + 余弦退火，200 epochs，batch 25 → 643 104 参数，耗时约 29 s。
3. **字典（线性解码器）**：固定 T，令 `H = T(X)`，解
   `min_{B,A} ‖X − H B A‖_F²,  rank(B A) ≤ r`（r = 4）。
   闭式解：先最小二乘 `G = (HᵀH)⁻¹HᵀX`，再对拟合值 `HG` 做 rank-r 截断；`A = V_rᵀ`（行正交原子）、`B = G V_r`。
   本数据 n = 100 < p = 123 510，走**样本空间对偶式**（n×n Gram 矩阵 + SVD），不形成 p×p 矩阵。
4. **指标**：`T(x)BA` 与 `T(x)` 的重建 RMSE（0–255 像素单位）；4 个原子各自携带的方差比例。
5. **图**（格式同 `image-pca-nmf.py`：`ImageEncoder.fit_array` + `utils.make_grid_image` / `image_clip`）：
   - 特征图：`A` 的 4 行 → 2×2 网格 → `figures/cartoon/tdl-atoms.png`；
   - 生成图：`z ~ 拟合的 latent 高斯先验 → T.decode(z) → B A`，9 个样本 → 3×3 网格 → `figures/cartoon/tdl-images-gen.png`。
6. **复现**：`python experiments/cartoon.py run --epochs=200`
   （`fit` 训练并写 `results/cartoon_model.pkl`、`results/cartoon_metrics.json`；`plot` 只重画图）。

## 判读

n < p 且 H 行满秩 ⇒ 最小二乘拟合精确（`X_fit = X`）⇒ rank-4 字典 ≡ 该 100 张图的 PCA；`T` 的贡献体现在生成侧（`T.decode` 后再做线性投影）。实测：rank-4 RMSE 73.32 / 255，`T(x)` 自身 60.85 / 255，原子方差 7.92 / 6.48 / 5.41 / 5.03 %（合计 24.84 %）。
