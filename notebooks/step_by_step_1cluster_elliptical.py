"""
Step-by-Step Data Generation - Single Cluster (Elliptical)
===========================================================

Example: 2D, K=1, Elliptical shape

单个椭球形聚类，展示各向异性的协方差结构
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
print("\n📊 Example: 2D, K=1, ELLIPTICAL")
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
K = 1                # 聚类数量
random_state = 42    # 随机种子

# 形状参数
shape_mode = 'elliptical'  # 椭球形
base_variance = 1.0        # 基础方差
elongation_ratio = 3.0     # 椭球伸长比

print("\n✓ Parameters:")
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


# ============================================================================
# STEP 1: 计算聚类大小
# ============================================================================

print("\n" + "=" * 60)
print("STEP 1: Compute Cluster Sizes")
print("=" * 60)

def compute_cluster_sizes(n_samples, K):
    """计算均衡的聚类大小"""
    base_size = n_samples // K
    sizes = np.full(K, base_size)
    remainder = n_samples % K
    sizes[:remainder] += 1
    return sizes

sizes = compute_cluster_sizes(n_samples, K)

print("\n📊 Result:")
print(f"  - Cluster sizes: {sizes}")
print(f"  - Sum: {sizes.sum()} (should equal {n_samples})")

assert sizes.sum() == n_samples, "Sum of sizes must equal n_samples"
print("\n✓ Validation passed!")

# 可视化
fig, ax = plt.subplots(figsize=(8, 4))
bars = ax.bar(range(K), sizes, color=['#ff7f0e'])
ax.set_xlabel('Cluster ID', fontsize=12)
ax.set_ylabel('Number of Samples', fontsize=12)
ax.set_title('Step 1: Cluster Sizes', fontsize=14, fontweight='bold')
ax.set_xticks(range(K))
ax.grid(axis='y', alpha=0.3)

for i, (bar, size) in enumerate(zip(bars, sizes)):
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., height,
            f'{int(size)}',
            ha='center', va='bottom', fontsize=12, fontweight='bold')

plt.tight_layout()
plt.savefig('1k_elliptical_step1_cluster_sizes.png', dpi=300, bbox_inches='tight')
print("\n📁 Figure saved: 1k_elliptical_step1_cluster_sizes.png")
plt.show()


# ============================================================================
# STEP 2: 生成聚类中心
# ============================================================================

print("\n" + "=" * 60)
print("STEP 2: Generate Cluster Centers")
print("=" * 60)

def generate_centers(K, d, rng, scale=3.0):
    """生成随机聚类中心"""
    centers = rng.randn(K, d) * scale
    return centers

centers = generate_centers(K, d, rng, scale=3.0)

print("\n📊 Result:")
print(f"  - Centers shape: {centers.shape}")
print(f"  - Center: [{centers[0, 0]:6.3f}, {centers[0, 1]:6.3f}]")

# 可视化
fig, ax = plt.subplots(figsize=(8, 8))

# 绘制中心点
ax.scatter(centers[:, 0], centers[:, 1], 
          s=500, c='red', marker='*',
          edgecolors='black', linewidths=2,
          zorder=10, label='Center')

# 添加标签
ax.annotate('Center', 
           xy=(centers[0, 0], centers[0, 1]),
           xytext=(10, 10), textcoords='offset points',
           fontsize=12, fontweight='bold',
           bbox=dict(boxstyle='round,pad=0.5', facecolor='yellow', alpha=0.7))

ax.set_xlabel('x₀', fontsize=12)
ax.set_ylabel('x₁', fontsize=12)
ax.set_title('Step 2: Cluster Center', fontsize=14, fontweight='bold')
ax.grid(True, alpha=0.3)
ax.axhline(y=0, color='k', linestyle='-', linewidth=0.5)
ax.axvline(x=0, color='k', linestyle='-', linewidth=0.5)
ax.set_aspect('equal')
ax.set_xlim(-5, 8)
ax.set_ylim(-5, 5)

plt.tight_layout()
plt.savefig('1k_elliptical_step2_centers.png', dpi=300, bbox_inches='tight')
print("\n📁 Figure saved: 1k_elliptical_step2_centers.png")
plt.show()

print("\n✓ Centers generated successfully!")


# ============================================================================
# STEP 3: 生成协方差矩阵 (Elliptical)
# ============================================================================

print("\n" + "=" * 60)
print("STEP 3: Generate Covariance Matrices (ELLIPTICAL)")
print("=" * 60)

def random_orthogonal_matrix(d, rng):
    """生成随机正交矩阵（QR分解）"""
    A = rng.randn(d, d)
    Q, R = np.linalg.qr(A)
    return Q

def generate_covariances_elliptical(K, d, base_variance, elongation_ratio, rng):
    """生成椭球形协方差矩阵: Σ = QΛQ^T"""
    covariances = []
    for k in range(K):
        # 特征值：对数衰减从elongation_ratio到1
        eigs = np.logspace(np.log10(elongation_ratio), 0, d) * base_variance
        
        # 随机正交矩阵
        Q = random_orthogonal_matrix(d, rng)
        
        # 构造协方差矩阵
        cov = Q @ np.diag(eigs) @ Q.T
        covariances.append(cov)
    
    return covariances

covariances = generate_covariances_elliptical(K, d, base_variance, elongation_ratio, rng)

print("\n✓ Generated ELLIPTICAL covariances")
print("\n📊 Result:")
print(f"\n  Cluster 0 covariance:")
print(f"    {covariances[0]}")

# 特征值分析
eigvals = np.linalg.eigvalsh(covariances[0])
print(f"    Eigenvalues: {eigvals}")
print(f"    Condition number: {eigvals.max() / eigvals.min():.3f}")
print(f"    Det: {np.linalg.det(covariances[0]):.3f}")

# 验证正定性
eigvals = np.linalg.eigvalsh(covariances[0])
assert np.all(eigvals > 0), "Covariance not positive definite"
assert np.allclose(covariances[0], covariances[0].T), "Covariance not symmetric"

print("\n✓ Validation passed: Covariance is positive definite and symmetric!")

# 可视化协方差椭圆
fig, ax = plt.subplots(figsize=(8, 8))

cov = covariances[0]

# 计算椭圆参数
eigvals, eigvecs = np.linalg.eigh(cov)
angle = np.arctan2(eigvecs[1, 1], eigvecs[0, 1]) * 180 / np.pi
width, height = 2 * np.sqrt(eigvals)

print(f"\n📐 Ellipse parameters:")
print(f"  - Width (2√λ_max): {width:.3f}")
print(f"  - Height (2√λ_min): {height:.3f}")
print(f"  - Rotation angle: {angle:.1f}°")
print(f"  - Aspect ratio: {width/height:.3f}")

# 绘制协方差椭圆（1-sigma, 2-sigma, 3-sigma）
colors = ['red', 'orange', 'yellow']
alphas = [0.3, 0.2, 0.1]

for i, (scale, color, alpha) in enumerate(zip([1, 2, 3], colors, alphas)):
    ellipse = Ellipse(xy=(0, 0), 
                     width=width*scale, height=height*scale,
                     angle=angle, 
                     facecolor=color, alpha=alpha, 
                     edgecolor=color, linewidth=2,
                     label=f'{scale}σ')
    ax.add_patch(ellipse)

# 绘制主轴
for i in range(2):
    vec = eigvecs[:, i] * np.sqrt(eigvals[i])
    ax.arrow(0, 0, vec[0], vec[1], 
            head_width=0.15, head_length=0.15, 
            fc='blue', ec='blue', linewidth=2.5,
            label=f'Axis {i+1} (λ={eigvals[i]:.2f})')

ax.set_xlim(-6, 6)
ax.set_ylim(-6, 6)
ax.set_aspect('equal')
ax.grid(True, alpha=0.3)
ax.axhline(y=0, color='k', linestyle='-', linewidth=0.5)
ax.axvline(x=0, color='k', linestyle='-', linewidth=0.5)
ax.set_xlabel('x₀', fontsize=12)
ax.set_ylabel('x₁', fontsize=12)
ax.set_title('Step 3: Elliptical Covariance\n(1σ, 2σ, 3σ)', 
            fontsize=14, fontweight='bold')
ax.legend(fontsize=10, loc='upper right')

# 添加特征值信息
info_text = f"Σ = QΛQ^T\nλ₁={eigvals[1]:.2f}\nλ₂={eigvals[0]:.2f}\nκ={eigvals.max()/eigvals.min():.2f}"
ax.text(0.05, 0.95, info_text, 
       transform=ax.transAxes, fontsize=11,
       verticalalignment='top',
       bbox=dict(boxstyle='round', facecolor='white', alpha=0.9))

plt.tight_layout()
plt.savefig('1k_elliptical_step3_covariances.png', dpi=300, bbox_inches='tight')
print("\n📁 Figure saved: 1k_elliptical_step3_covariances.png")
plt.show()


# ============================================================================
# STEP 4: 生成聚类数据
# ============================================================================

print("\n" + "=" * 60)
print("STEP 4: Generate Cluster Data")
print("=" * 60)

def generate_cluster_data(sizes, centers, covariances, rng):
    """从多元正态分布采样"""
    X_parts = []
    y_parts = []
    
    for k in range(len(sizes)):
        X_k = rng.multivariate_normal(
            centers[k], 
            covariances[k], 
            size=sizes[k]
        )
        y_k = np.full(sizes[k], k)
        
        X_parts.append(X_k)
        y_parts.append(y_k)
    
    X = np.vstack(X_parts)
    y = np.concatenate(y_parts)
    
    return X, y

X, y = generate_cluster_data(sizes, centers, covariances, rng)

print("\n📊 Result:")
print(f"  - X shape: {X.shape}")
print(f"  - y shape: {y.shape}")
print(f"  - Unique labels: {np.unique(y)}")
print(f"  - Label counts: {np.bincount(y.astype(int))}")

# 统计验证
print("\n📈 Statistical Verification:")
X_k = X[y == 0]

# 经验均值
empirical_mean = X_k.mean(axis=0)
true_mean = centers[0]
mean_error = np.linalg.norm(empirical_mean - true_mean)

# 经验协方差
empirical_cov = np.cov(X_k.T)
true_cov = covariances[0]
cov_error = np.linalg.norm(empirical_cov - true_cov, 'fro')

print(f"\n  Cluster 0:")
print(f"    True mean:      [{true_mean[0]:6.3f}, {true_mean[1]:6.3f}]")
print(f"    Empirical mean: [{empirical_mean[0]:6.3f}, {empirical_mean[1]:6.3f}]")
print(f"    Mean error:     {mean_error:.4f}")
print(f"    Cov error:      {cov_error:.4f}")

print("\n✓ Data generated successfully!")

# 可视化：散点图
fig, ax = plt.subplots(figsize=(10, 10))

# 绘制数据点
ax.scatter(X[:, 0], X[:, 1], 
          s=50, alpha=0.6, c='#ff7f0e', label=f'Data (n={sizes[0]})')

# 绘制真实中心
ax.scatter(centers[:, 0], centers[:, 1], 
          s=500, c='red', marker='*', 
          edgecolors='black', linewidths=2,
          label='True Center', zorder=10)

# 绘制经验中心
empirical_center = X.mean(axis=0)
ax.scatter(empirical_center[0], empirical_center[1],
          s=300, c='yellow', marker='X',
          edgecolors='black', linewidths=2,
          label='Empirical Center', zorder=9)

# 添加协方差椭圆
cov = covariances[0]
center = centers[0]
eigvals, eigvecs = np.linalg.eigh(cov)
angle = np.arctan2(eigvecs[1, 1], eigvecs[0, 1]) * 180 / np.pi
width, height = 2 * np.sqrt(eigvals)

for scale, alpha_val, ls in zip([1, 2, 3], [0.5, 0.3, 0.15], ['-', '--', ':']):
    ellipse = Ellipse(xy=center, 
                     width=width*scale, height=height*scale,
                     angle=angle, 
                     facecolor='none', 
                     edgecolor='red', 
                     linewidth=2, 
                     linestyle=ls,
                     alpha=alpha_val)
    ax.add_patch(ellipse)

ax.set_xlabel('x₀', fontsize=12)
ax.set_ylabel('x₁', fontsize=12)
ax.set_title('Step 4: Generated Data (Elliptical)', fontsize=14, fontweight='bold')
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3)
ax.set_aspect('equal')

plt.tight_layout()
plt.savefig('1k_elliptical_step4_data.png', dpi=300, bbox_inches='tight')
print("\n📁 Figure saved: 1k_elliptical_step4_data.png")
plt.show()


# ============================================================================
# STEP 5: 创建 DataFrame
# ============================================================================

print("\n" + "=" * 60)
print("STEP 5: Create DataFrame")
print("=" * 60)

feature_cols = [f'x{i}' for i in range(d)]
df = pd.DataFrame(X, columns=feature_cols)
df['y_true'] = y.astype(int)

print("\n📊 DataFrame Info:")
print(f"  - Shape: {df.shape}")
print(f"  - Columns: {list(df.columns)}")
print("\n  First 10 rows:")
print(df.head(10))

print("\n  Summary statistics:")
print(df.describe())

print("\n✓ DataFrame created successfully!")


# ============================================================================
# 最终可视化
# ============================================================================

print("\n" + "=" * 60)
print("FINAL: Complete Visualization")
print("=" * 60)

fig = plt.figure(figsize=(16, 12))

# 1. 数据散点图 + 协方差椭圆
ax1 = plt.subplot(2, 2, 1)
ax1.scatter(X[:, 0], X[:, 1], s=30, alpha=0.5, c='#ff7f0e')

cov = covariances[0]
center = centers[0]
eigvals, eigvecs = np.linalg.eigh(cov)
angle = np.arctan2(eigvecs[1, 1], eigvecs[0, 1]) * 180 / np.pi
width, height = 2 * np.sqrt(eigvals)

for scale, alpha_val in zip([1, 2], [0.3, 0.15]):
    ellipse = Ellipse(xy=center, 
                     width=width*scale, height=height*scale,
                     angle=angle, 
                     facecolor='none', 
                     edgecolor='C1', 
                     linewidth=2, 
                     linestyle='--',
                     alpha=alpha_val)
    ax1.add_patch(ellipse)

ax1.scatter(centers[:, 0], centers[:, 1], 
           s=500, c='red', marker='*', 
           edgecolors='black', linewidths=2, zorder=10)
ax1.set_xlabel('x₀', fontsize=12)
ax1.set_ylabel('x₁', fontsize=12)
ax1.set_title('(A) Data + True Covariance', fontsize=12, fontweight='bold')
ax1.grid(True, alpha=0.3)
ax1.set_aspect('equal')

# 2. 密度图
ax2 = plt.subplot(2, 2, 2)
ax2.hexbin(X[:, 0], X[:, 1], 
          gridsize=20, cmap='Oranges', 
          alpha=0.7, mincnt=1)
ax2.scatter(centers[:, 0], centers[:, 1], 
           s=500, c='red', marker='*', 
           edgecolors='black', linewidths=2, zorder=10)
ax2.set_xlabel('x₀', fontsize=12)
ax2.set_ylabel('x₁', fontsize=12)
ax2.set_title('(B) Density Heatmap', fontsize=12, fontweight='bold')
ax2.grid(True, alpha=0.3)

# 3. x₀维度的直方图
ax3 = plt.subplot(2, 2, 3)
ax3.hist(X[:, 0], bins=30, alpha=0.7, color='#ff7f0e', edgecolor='black')
ax3.axvline(true_mean[0], color='red', linestyle='--', linewidth=2, label='True mean')
ax3.axvline(empirical_mean[0], color='darkred', linestyle='--', linewidth=2, label='Empirical mean')
ax3.set_xlabel('x₀', fontsize=12)
ax3.set_ylabel('Frequency', fontsize=12)
ax3.set_title('(C) Distribution of x₀', fontsize=12, fontweight='bold')
ax3.legend()
ax3.grid(True, alpha=0.3)

# 4. x₁维度的直方图
ax4 = plt.subplot(2, 2, 4)
ax4.hist(X[:, 1], bins=30, alpha=0.7, color='#ff7f0e', edgecolor='black')
ax4.axvline(true_mean[1], color='red', linestyle='--', linewidth=2, label='True mean')
ax4.axvline(empirical_mean[1], color='darkred', linestyle='--', linewidth=2, label='Empirical mean')
ax4.set_xlabel('x₁', fontsize=12)
ax4.set_ylabel('Frequency', fontsize=12)
ax4.set_title('(D) Distribution of x₁', fontsize=12, fontweight='bold')
ax4.legend()
ax4.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('1k_elliptical_step5_final_visualization.png', dpi=300, bbox_inches='tight')
print("\n📁 Figure saved: 1k_elliptical_step5_final_visualization.png")
plt.show()


# ============================================================================
# 统计检验
# ============================================================================

print("\n" + "=" * 60)
print("STATISTICAL TESTS")
print("=" * 60)

from scipy.stats import kstest, normaltest

print("\n📊 Normality Tests (Kolmogorov-Smirnov):")
X_k = X[y == 0]
print(f"\n  Cluster 0:")

for dim in range(d):
    # 标准化
    x_std = (X_k[:, dim] - centers[0, dim]) / np.sqrt(covariances[0][dim, dim])
    
    # KS 检验
    stat, pval = kstest(x_std, 'norm')
    result = "✓ PASS" if pval > 0.05 else "✗ FAIL"
    print(f"    Dimension {dim}: statistic={stat:.4f}, p-value={pval:.4f} {result}")

print("\n" + "=" * 60)
print("✅ GENERATION COMPLETE!")
print("=" * 60)
print("\n📁 Generated files:")
print("  - 1k_elliptical_step1_cluster_sizes.png")
print("  - 1k_elliptical_step2_centers.png")
print("  - 1k_elliptical_step3_covariances.png")
print("  - 1k_elliptical_step4_data.png")
print("  - 1k_elliptical_step5_final_visualization.png")

print("\n📊 Final dataset:")
print(f"  - Shape: {df.shape}")
print(f"  - Features: {feature_cols}")
print(f"  - Clusters: {K}")
print(f"  - Total samples: {n_samples}")
print(f"  - Shape mode: {shape_mode}")
print(f"  - Elongation ratio: {elongation_ratio}")

# 保存数据
df.to_csv('generated_data_1k_elliptical.csv', index=False)
print("\n💾 Data saved to: generated_data_1k_elliptical.csv")

print("\n" + "=" * 60)
