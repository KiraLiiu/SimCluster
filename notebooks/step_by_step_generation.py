"""
Step-by-Step Data Generation - Refactored Version
==================================================

Example: 2D, K=2 (最简单的情况)

每一步都会：
1. 展示代码
2. 输出结果
3. 可视化
4. 统计验证
"""

import sys
sys.path.append('..')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
from scipy import stats
from scipy.spatial.distance import cdist

# 设置绘图风格
plt.style.use('default')
plt.rcParams['figure.facecolor'] = 'white'
plt.rcParams['axes.facecolor'] = 'white'
plt.rcParams['axes.grid'] = True
plt.rcParams['grid.alpha'] = 0.3

print("=" * 60)
print("Step-by-Step Data Generation Tutorial")
print("=" * 60)
print("\n📊 Example: 2D, K=2, SPHERICAL")
print("=" * 60)

# ============================================================================
# 准备工作：定义参数
# ============================================================================

print("\n" + "=" * 60)
print("PREPARATION: Define Parameters")
print("=" * 60)

# 核心参数
n_samples = 400      # 总样本数
d = 2                # 维度（2D 方便可视化）
K = 2                # 聚类数量
random_state = 42    # 随机种子

# 形状参数
shape_mode = 'spherical'   # 'spherical' 或 'elliptical'
base_variance = 1.0        # 基础方差
elongation_ratio = 3.0     # 椭球伸长比（spherical模式下不使用）

print(f"\n✓ Parameters:")
print(f"  - n_samples = {n_samples}")
print(f"  - d = {d}")
print(f"  - K = {K}")
print(f"  - random_state = {random_state}")
print(f"  - shape_mode = '{shape_mode}'")
print(f"  - base_variance = {base_variance}")
print(f"  - elongation_ratio = {elongation_ratio}")

# 初始化随机数生成器
rng = np.random.RandomState(random_state)
print(f"\n✓ Random number generator initialized with seed={random_state}")

# 创建输出目录
import os
output_dir = 'output_2k_spherical'
os.makedirs(output_dir, exist_ok=True)
print(f"\n✓ Output directory: {output_dir}/")


# ============================================================================
# STEP 1: 计算聚类大小 (Balanced Allocation)
# ============================================================================

print("\n" + "=" * 60)
print("STEP 1: Compute Cluster Sizes")
print("=" * 60)

def compute_cluster_sizes(n_samples, K):
    """
    计算均衡的聚类大小
    
    算法：
    1. 计算基础大小 = n_samples // K
    2. 计算余数 = n_samples % K
    3. 前 r 个聚类 +1
    """
    base_size = n_samples // K
    sizes = np.full(K, base_size)
    remainder = n_samples % K
    sizes[:remainder] += 1
    return sizes

sizes = compute_cluster_sizes(n_samples, K)

print(f"\n📊 Result:")
print(f"  - Base size: {n_samples // K}")
print(f"  - Remainder: {n_samples % K}")
print(f"  - Cluster sizes: {sizes}")
print(f"  - Sum: {sizes.sum()} (should equal {n_samples})")

# 验证
assert sizes.sum() == n_samples, "Sum of sizes must equal n_samples"
assert max(sizes) - min(sizes) <= 1, "Sizes should differ by at most 1"
print("\n✓ Validation passed!")

# 可视化
fig, ax = plt.subplots(figsize=(8, 4))
bars = ax.bar(range(K), sizes, color=['#1f77b4', '#ff7f0e'])
ax.set_xlabel('Cluster ID', fontsize=12)
ax.set_ylabel('Number of Samples', fontsize=12)
ax.set_title('Step 1: Cluster Sizes (Balanced)', fontsize=14, fontweight='bold')
ax.set_xticks(range(K))
ax.grid(axis='y', alpha=0.3)

# 添加数值标签
for i, (bar, size) in enumerate(zip(bars, sizes)):
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., height,
            f'{int(size)}',
            ha='center', va='bottom', fontsize=12, fontweight='bold')

plt.tight_layout()
output_path = os.path.join(output_dir, 'step1_cluster_sizes.png')
plt.savefig(output_path, dpi=300, bbox_inches='tight')
print(f"\n📁 Figure saved: {output_path}")
plt.show()


# ============================================================================
# STEP 2: 生成聚类中心 (Random Centers)
# ============================================================================

print("\n" + "=" * 60)
print("STEP 2: Generate Cluster Centers")
print("=" * 60)

def generate_centers(K, d, rng, scale=3.0):
    """
    生成随机聚类中心
    
    分布：μ_k ~ N(0, scale² I)
    
    scale=3.0 意味着：
    - 99.7% 的质量在 [-9, 9] 范围内
    - 期望中心间距离 ≈ scale * sqrt(2*d)
    """
    centers = rng.randn(K, d) * scale
    return centers

centers = generate_centers(K, d, rng, scale=3.0)

print(f"\n📊 Result:")
print(f"  - Centers shape: {centers.shape}")
print(f"  - Centers:")
for k in range(K):
    print(f"    Cluster {k}: [{centers[k, 0]:6.3f}, {centers[k, 1]:6.3f}]")

# 计算中心间距离
center_dist = np.linalg.norm(centers[0] - centers[1])
expected_dist = 3.0 * np.sqrt(2 * d)
print(f"\n📏 Center separation:")
print(f"  - Distance: {center_dist:.3f}")
print(f"  - Expected (avg): {expected_dist:.3f}")
print(f"  - Ratio: {center_dist / expected_dist:.3f}")

# 可视化
fig, ax = plt.subplots(figsize=(8, 8))

# 绘制中心点
scatter = ax.scatter(centers[:, 0], centers[:, 1], 
                    s=500, c=range(K), cmap='Set1',
                    marker='*', edgecolors='black', linewidths=2,
                    zorder=10)

# 添加标签
for k in range(K):
    ax.annotate(f'Center {k}', 
               xy=(centers[k, 0], centers[k, 1]),
               xytext=(10, 10), textcoords='offset points',
               fontsize=12, fontweight='bold',
               bbox=dict(boxstyle='round,pad=0.5', facecolor='yellow', alpha=0.7))

# 绘制连接线
ax.plot([centers[0, 0], centers[1, 0]], 
        [centers[0, 1], centers[1, 1]], 
        'k--', alpha=0.5, linewidth=2)
mid_x = (centers[0, 0] + centers[1, 0]) / 2
mid_y = (centers[0, 1] + centers[1, 1]) / 2
ax.text(mid_x, mid_y, f'd={center_dist:.2f}',
        fontsize=10, ha='center',
        bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

ax.set_xlabel('x₀', fontsize=12)
ax.set_ylabel('x₁', fontsize=12)
ax.set_title('Step 2: Cluster Centers', fontsize=14, fontweight='bold')
ax.grid(True, alpha=0.3)
ax.axhline(y=0, color='k', linestyle='-', linewidth=0.5)
ax.axvline(x=0, color='k', linestyle='-', linewidth=0.5)
ax.set_aspect('equal')

plt.tight_layout()
output_path = os.path.join(output_dir, 'step2_centers.png')
plt.savefig(output_path, dpi=300, bbox_inches='tight')
print(f"\n📁 Figure saved: {output_path}")
plt.show()

print("\n✓ Centers generated successfully!")


# ============================================================================
# STEP 3: 生成协方差矩阵 (Covariance Matrices)
# ============================================================================

print("\n" + "=" * 60)
print("STEP 3: Generate Covariance Matrices")
print("=" * 60)

def random_orthogonal_matrix(d, rng):
    """生成随机正交矩阵（QR分解）"""
    A = rng.randn(d, d)
    Q, R = np.linalg.qr(A)
    return Q

def generate_covariances_spherical(K, d, base_variance):
    """生成球形协方差矩阵"""
    covariances = []
    for k in range(K):
        cov = base_variance * np.eye(d)
        covariances.append(cov)
    return covariances

def generate_covariances_elliptical(K, d, base_variance, elongation_ratio, rng):
    """生成椭球形协方差矩阵"""
    covariances = []
    for k in range(K):
        # 特征值：对数衰减
        eigs = np.logspace(np.log10(elongation_ratio), 0, d) * base_variance
        
        # 随机正交矩阵
        Q = random_orthogonal_matrix(d, rng)
        
        # 构造协方差矩阵
        cov = Q @ np.diag(eigs) @ Q.T
        covariances.append(cov)
    
    return covariances

# 根据 shape_mode 生成协方差
if shape_mode == 'spherical':
    covariances = generate_covariances_spherical(K, d, base_variance)
    print(f"\n✓ Generated SPHERICAL covariances")
elif shape_mode == 'elliptical':
    covariances = generate_covariances_elliptical(K, d, base_variance, elongation_ratio, rng)
    print(f"\n✓ Generated ELLIPTICAL covariances")

print(f"\n📊 Result:")
for k in range(K):
    print(f"\n  Cluster {k} covariance:")
    print(f"    {covariances[k]}")
    
    # 特征值分析
    eigvals = np.linalg.eigvalsh(covariances[k])
    print(f"    Eigenvalues: {eigvals}")
    print(f"    Condition number: {eigvals.max() / eigvals.min():.3f}")
    print(f"    Det: {np.linalg.det(covariances[k]):.3f}")

# 验证正定性
for k, cov in enumerate(covariances):
    eigvals = np.linalg.eigvalsh(cov)
    assert np.all(eigvals > 0), f"Cluster {k} covariance not positive definite"
    assert np.allclose(cov, cov.T), f"Cluster {k} covariance not symmetric"

print("\n✓ Validation passed: All covariances are positive definite and symmetric!")

# 可视化协方差椭圆
fig, axes = plt.subplots(1, K, figsize=(6*K, 5))
if K == 1:
    axes = [axes]

for k, ax in enumerate(axes):
    cov = covariances[k]
    
    # 计算椭圆参数
    eigvals, eigvecs = np.linalg.eigh(cov)
    angle = np.arctan2(eigvecs[1, 1], eigvecs[0, 1]) * 180 / np.pi
    width, height = 2 * np.sqrt(eigvals)
    
    # 绘制协方差椭圆（1-sigma, 2-sigma, 3-sigma）
    colors = ['red', 'orange', 'yellow']
    alphas = [0.3, 0.2, 0.1]
    
    for i, (scale, color, alpha) in enumerate(zip([1, 2, 3], colors, alphas)):
        ellipse = Ellipse(xy=(0, 0), 
                         width=width*scale, height=height*scale,
                         angle=angle, 
                         facecolor=color, alpha=alpha, 
                         edgecolor=color, linewidth=2)
        ax.add_patch(ellipse)
    
    # 绘制主轴
    for i in range(2):
        vec = eigvecs[:, i] * np.sqrt(eigvals[i])
        ax.arrow(0, 0, vec[0], vec[1], 
                head_width=0.1, head_length=0.1, 
                fc='blue', ec='blue', linewidth=2)
    
    ax.set_xlim(-5, 5)
    ax.set_ylim(-5, 5)
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.3)
    ax.axhline(y=0, color='k', linestyle='-', linewidth=0.5)
    ax.axvline(x=0, color='k', linestyle='-', linewidth=0.5)
    ax.set_xlabel('x₀', fontsize=12)
    ax.set_ylabel('x₁', fontsize=12)
    ax.set_title(f'Cluster {k} Covariance\n(1σ, 2σ, 3σ)', 
                fontsize=12, fontweight='bold')
    
    # 添加特征值信息
    info_text = f"λ₁={eigvals[1]:.2f}\nλ₂={eigvals[0]:.2f}\nκ={eigvals.max()/eigvals.min():.2f}"
    ax.text(0.05, 0.95, info_text, 
           transform=ax.transAxes, fontsize=10,
           verticalalignment='top',
           bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

plt.tight_layout()
output_path = os.path.join(output_dir, 'step3_covariances.png')
plt.savefig(output_path, dpi=300, bbox_inches='tight')
print(f"\n📁 Figure saved: {output_path}")
plt.show()


# ============================================================================
# STEP 4: 生成聚类数据 (Sample from MVN)
# ============================================================================

print("\n" + "=" * 60)
print("STEP 4: Generate Cluster Data")
print("=" * 60)

def generate_cluster_data(sizes, centers, covariances, rng):
    """
    从多元正态分布采样
    
    对每个聚类 k:
      X_k ~ N(μ_k, Σ_k)
    """
    X_parts = []
    y_parts = []
    
    for k in range(len(sizes)):
        # 采样
        X_k = rng.multivariate_normal(
            centers[k], 
            covariances[k], 
            size=sizes[k]
        )
        y_k = np.full(sizes[k], k)
        
        X_parts.append(X_k)
        y_parts.append(y_k)
    
    # 合并
    X = np.vstack(X_parts)
    y = np.concatenate(y_parts)
    
    return X, y

X, y = generate_cluster_data(sizes, centers, covariances, rng)

print(f"\n📊 Result:")
print(f"  - X shape: {X.shape}")
print(f"  - y shape: {y.shape}")
print(f"  - Unique labels: {np.unique(y)}")
print(f"  - Label counts: {np.bincount(y.astype(int))}")

# 统计验证
print(f"\n📈 Statistical Verification:")
for k in range(K):
    X_k = X[y == k]
    
    # 经验均值
    empirical_mean = X_k.mean(axis=0)
    true_mean = centers[k]
    mean_error = np.linalg.norm(empirical_mean - true_mean)
    
    # 经验协方差
    empirical_cov = np.cov(X_k.T)
    true_cov = covariances[k]
    cov_error = np.linalg.norm(empirical_cov - true_cov, 'fro')
    
    print(f"\n  Cluster {k}:")
    print(f"    True mean:      [{true_mean[0]:6.3f}, {true_mean[1]:6.3f}]")
    print(f"    Empirical mean: [{empirical_mean[0]:6.3f}, {empirical_mean[1]:6.3f}]")
    print(f"    Mean error:     {mean_error:.4f}")
    print(f"    Cov error:      {cov_error:.4f}")

print("\n✓ Data generated successfully!")

# 可视化：散点图
fig, ax = plt.subplots(figsize=(10, 8))

# 绘制数据点
for k in range(K):
    mask = y == k
    ax.scatter(X[mask, 0], X[mask, 1], 
              s=50, alpha=0.6, label=f'Cluster {k} (n={sizes[k]})')

# 绘制真实中心
ax.scatter(centers[:, 0], centers[:, 1], 
          s=500, c='red', marker='*', 
          edgecolors='black', linewidths=2,
          label='True Centers', zorder=10)

# 绘制经验中心
for k in range(K):
    X_k = X[y == k]
    empirical_center = X_k.mean(axis=0)
    ax.scatter(empirical_center[0], empirical_center[1],
              s=300, c='yellow', marker='X',
              edgecolors='black', linewidths=2,
              zorder=9)

ax.set_xlabel('x₀', fontsize=12)
ax.set_ylabel('x₁', fontsize=12)
ax.set_title('Step 4: Generated Data', fontsize=14, fontweight='bold')
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3)
ax.set_aspect('equal')

plt.tight_layout()
output_path = os.path.join(output_dir, 'step4_data.png')
plt.savefig(output_path, dpi=300, bbox_inches='tight')
print(f"\n📁 Figure saved: {output_path}")
plt.show()


# ============================================================================
# STEP 5: 创建 DataFrame
# ============================================================================

print("\n" + "=" * 60)
print("STEP 5: Create DataFrame")
print("=" * 60)

# 创建 DataFrame
feature_cols = [f'x{i}' for i in range(d)]
df = pd.DataFrame(X, columns=feature_cols)
df['y_true'] = y.astype(int)

print(f"\n📊 DataFrame Info:")
print(f"  - Shape: {df.shape}")
print(f"  - Columns: {list(df.columns)}")
print(f"\n  First 10 rows:")
print(df.head(10))

print(f"\n  Summary statistics:")
print(df.describe())

print("\n✓ DataFrame created successfully!")


# ============================================================================
# 最终可视化：完整的生成结果
# ============================================================================

print("\n" + "=" * 60)
print("FINAL: Complete Visualization")
print("=" * 60)

fig = plt.figure(figsize=(16, 12))

# 1. 数据散点图 + 协方差椭圆
ax1 = plt.subplot(2, 2, 1)
for k in range(K):
    mask = y == k
    ax1.scatter(X[mask, 0], X[mask, 1], 
               s=30, alpha=0.5, label=f'Cluster {k}')
    
    # 绘制协方差椭圆
    cov = covariances[k]
    center = centers[k]
    eigvals, eigvecs = np.linalg.eigh(cov)
    angle = np.arctan2(eigvecs[1, 1], eigvecs[0, 1]) * 180 / np.pi
    width, height = 2 * np.sqrt(eigvals)
    
    for scale, alpha_val in zip([1, 2], [0.3, 0.15]):
        ellipse = Ellipse(xy=center, 
                         width=width*scale, height=height*scale,
                         angle=angle, 
                         facecolor='none', 
                         edgecolor=f'C{k}', 
                         linewidth=2, 
                         linestyle='--',
                         alpha=alpha_val)
        ax1.add_patch(ellipse)

ax1.scatter(centers[:, 0], centers[:, 1], 
           s=500, c='red', marker='*', 
           edgecolors='black', linewidths=2, zorder=10)
ax1.set_xlabel('x₀', fontsize=12)
ax1.set_ylabel('x₁', fontsize=12)
ax1.set_title('(A) Data + True Covariances', fontsize=12, fontweight='bold')
ax1.legend()
ax1.grid(True, alpha=0.3)
ax1.set_aspect('equal')

# 2. 密度图
ax2 = plt.subplot(2, 2, 2)
for k in range(K):
    mask = y == k
    ax2.hexbin(X[mask, 0], X[mask, 1], 
              gridsize=20, cmap=f'Blues' if k==0 else 'Oranges', 
              alpha=0.5, mincnt=1)
ax2.scatter(centers[:, 0], centers[:, 1], 
           s=500, c='red', marker='*', 
           edgecolors='black', linewidths=2, zorder=10)
ax2.set_xlabel('x₀', fontsize=12)
ax2.set_ylabel('x₁', fontsize=12)
ax2.set_title('(B) Density Heatmap', fontsize=12, fontweight='bold')
ax2.grid(True, alpha=0.3)

# 3. 各维度的直方图
ax3 = plt.subplot(2, 2, 3)
for k in range(K):
    mask = y == k
    ax3.hist(X[mask, 0], bins=30, alpha=0.5, label=f'Cluster {k}')
ax3.set_xlabel('x₀', fontsize=12)
ax3.set_ylabel('Frequency', fontsize=12)
ax3.set_title('(C) Distribution of x₀', fontsize=12, fontweight='bold')
ax3.legend()
ax3.grid(True, alpha=0.3)

ax4 = plt.subplot(2, 2, 4)
for k in range(K):
    mask = y == k
    ax4.hist(X[mask, 1], bins=30, alpha=0.5, label=f'Cluster {k}')
ax4.set_xlabel('x₁', fontsize=12)
ax4.set_ylabel('Frequency', fontsize=12)
ax4.set_title('(D) Distribution of x₁', fontsize=12, fontweight='bold')
ax4.legend()
ax4.grid(True, alpha=0.3)

plt.tight_layout()
output_path = os.path.join(output_dir, 'step5_final_visualization.png')
plt.savefig(output_path, dpi=300, bbox_inches='tight')
print(f"\n📁 Figure saved: {output_path}")
plt.show()


# ============================================================================
# 统计检验
# ============================================================================

print("\n" + "=" * 60)
print("STATISTICAL TESTS")
print("=" * 60)

from scipy.stats import kstest, normaltest

print("\n📊 Normality Tests (Kolmogorov-Smirnov):")
for k in range(K):
    X_k = X[y == k]
    print(f"\n  Cluster {k}:")
    
    for dim in range(d):
        # 标准化
        x_std = (X_k[:, dim] - centers[k, dim]) / np.sqrt(covariances[k][dim, dim])
        
        # KS 检验
        stat, pval = kstest(x_std, 'norm')
        result = "✓ PASS" if pval > 0.05 else "✗ FAIL"
        print(f"    Dimension {dim}: statistic={stat:.4f}, p-value={pval:.4f} {result}")

print("\n" + "=" * 60)
print("✅ GENERATION COMPLETE!")
print("=" * 60)
print(f"\n📁 Generated files in {output_dir}/:")
print(f"  - step1_cluster_sizes.png")
print(f"  - step2_centers.png")
print(f"  - step3_covariances.png")
print(f"  - step4_data.png")
print(f"  - step5_final_visualization.png")
print(f"  - generated_data.csv")

print(f"\n📊 Final dataset:")
print(f"  - Shape: {df.shape}")
print(f"  - Features: {feature_cols}")
print(f"  - Clusters: {K}")
print(f"  - Total samples: {n_samples}")
print(f"  - Shape mode: {shape_mode}")

# 保存数据
csv_path = os.path.join(output_dir, 'generated_data.csv')
df.to_csv(csv_path, index=False)
print(f"\n💾 Data saved to: {csv_path}")

print("\n" + "=" * 60)
