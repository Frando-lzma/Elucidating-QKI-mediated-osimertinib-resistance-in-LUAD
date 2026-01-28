import scanpy as sc
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os
import matplotlib

# --- 1. 全局设置 ---
sc.settings.n_jobs = 1  # 强制单线程 (稳)
matplotlib.use('Agg')   # 后台绘图
sc.settings.set_figure_params(dpi=150, facecolor='white')

# --- 2. 路径设置 (请修改为你的实际路径) ---
base_dir = r"D:\user\Watermelon Sword\(important)biomessage\Osi-proteinandtranscript-combine-analysis\code\PAGA"
counts_file = os.path.join(base_dir, "pc9_counts.csv")
umap_file = os.path.join(base_dir, "monocle_umap_coords.csv")
time_file = os.path.join(base_dir, "monocle_pseudotime.csv")

# --- 3. 读取并整合数据 ---
print("1. 正在读取数据...")
if not os.path.exists(counts_file) or not os.path.exists(umap_file):
    print("❌ 错误: 找不到 counts 或 UMAP csv 文件。请检查路径！")
    exit()

adata = sc.read_csv(counts_file)

# 加载 R 的 UMAP 坐标
df_umap = pd.read_csv(umap_file, index_col=0)
valid_cells = df_umap.index.intersection(adata.obs_names)
adata = adata[valid_cells, :].copy()
adata.obsm['X_umap'] = df_umap.loc[valid_cells].values
print("✅ R UMAP 坐标已导入。")

# 加载 R 的拟时序 (用于上色)
if os.path.exists(time_file):
    df_time = pd.read_csv(time_file, index_col=0)
    adata.obs['Monocle3_Pseudotime'] = adata.obs_names.map(df_time['pseudotime'])

# 提取分组 Condition
def extract_condition(index_name):
    if 'DMSO' in index_name: return 'DMSO'
    elif 'Osi' in index_name: return 'Osi'
    else: return 'Other'
adata.obs['condition'] = adata.obs_names.map(extract_condition)

# --- 4. 预处理与 PAGA 计算 ---
print("2. 正在计算 PAGA 拓扑结构...")
# PAGA 需要基于 PCA 算出的邻接图
sc.pp.normalize_total(adata, target_sum=1e4)
sc.pp.log1p(adata)
sc.pp.highly_variable_genes(adata, min_mean=0.0125, max_mean=3, min_disp=0.5)
sc.tl.pca(adata, svd_solver='arpack')
sc.pp.neighbors(adata, n_neighbors=15, n_pcs=40)

# 运行 Leiden 聚类 (PAGA 的节点是 Cluster)
# resolution 调小一点(比如 0.3-0.5)，簇少一点，PAGA 的线会更清晰
sc.tl.leiden(adata, resolution=0.4) 

# 运行 PAGA
sc.tl.paga(adata, groups='leiden')

# --- 5. 【移花接木】将 PAGA 节点钉在 R UMAP 上 ---
print("3. 正在将 PAGA 节点对齐到 R UMAP 坐标...")

# 获取 Leiden 的所有簇 ID
clusters = adata.obs['leiden'].cat.categories
# 创建一个空的坐标矩阵
paga_pos = np.zeros((len(clusters), 2))

# 遍历每个簇，计算它在 R UMAP 图上的中心点 (中位数)
for i, cluster in enumerate(clusters):
    # 找到属于该簇的细胞
    cells_in_cluster = adata.obs['leiden'] == cluster
    # 获取这些细胞的 R UMAP 坐标
    coords = adata.obsm['X_umap'][cells_in_cluster]
    # 计算中位数作为该簇的中心 (比均值更抗干扰)
    paga_pos[i] = np.median(coords, axis=0)

# 强制将这些位置赋值给 PAGA
adata.uns['paga']['pos'] = paga_pos
print("✅ PAGA 坐标对齐完成。")

# --- 6. 绘图：R UMAP 底图 + PAGA 连线 ---
print("4. 正在绘图...")

fig, ax = plt.subplots(figsize=(8, 8))

# 步骤 A: 画底图 (细胞点)，按 Monocle 拟时序上色
sc.pl.umap(
    adata, 
    color='Monocle3_Pseudotime', 
    color_map='plasma', 
    size=30, # 点的大小
    ax=ax, 
    show=False, 
    title="PAGA Trajectory on R-UMAP"
)

# 步骤 B: 叠加 PAGA 连线
# threshold: 连通性阈值，越小线越多，越大线越少 (只保留强连接)
# 【修正】这里将 text_kw 改为了 text_kwds
sc.pl.paga(
    adata, 
    pos=adata.uns['paga']['pos'], # 明确使用我们计算的坐标
    show=False, 
    ax=ax, 
    text_kwds={'alpha': 0},    # <--- 这里修正了参数名，隐藏 Cluster 标签
    node_size_scale=0.5,       # 节点大小
    node_size_power=0.9,
    edge_width_scale=1.0,      # 线条粗细
    threshold=0.15,            # 【关键】调节这个值来控制显示多少条线
    frameon=False
)

# 保存图片
output_dir = os.path.join(os.path.dirname(os.path.dirname(counts_file)), "figures")
if not os.path.exists(output_dir): os.makedirs(output_dir)
save_path = os.path.join(output_dir, "PAGA_overlay_on_R_UMAP.png")

plt.savefig(save_path, bbox_inches='tight', dpi=300)

print("-" * 50)
print(f"🎉 成功！\n底图是 R 的 UMAP，颜色是 Monocle 拟时序，线条是 PAGA 发展轨迹。")
print(f"图片已保存至: {save_path}")
print("-" * 50)