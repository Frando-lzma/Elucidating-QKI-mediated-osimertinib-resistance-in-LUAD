import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from scipy import stats
import os
import re

# ==============================================================================
# 1. 配置路径
# ==============================================================================
# 拟时序文件
PATH_PSEUDOTIME = r"D:\user\Watermelon Sword\(important)biomessage\Osi-proteinandtranscript-combine-analysis\output\monocle3\PC9_Pseudotime_Data.csv"

# SCENIC 文件 (使用刚刚修复好的那个)
PATH_SCENIC = r"D:\user\Watermelon Sword\(important)biomessage\Osi-proteinandtranscript-combine-analysis\code\PythonProjects\pyscenic_output_fixed_names.csv"

# 输出目录
OUTPUT_DIR = os.path.dirname(PATH_SCENIC)

def main():
    print(">>> [1/5] 正在读取数据...")
    
    # --- 1. 读取拟时序数据 ---
    try:
        df_time = pd.read_csv(PATH_PSEUDOTIME, index_col=0)
        if not isinstance(df_time.index[0], str) and 'CellID' in df_time.columns:
            df_time = df_time.set_index('CellID')
        df_time.index = df_time.index.astype(str).str.strip()
    except Exception as e:
        print(f"❌ 读取拟时序文件失败: {e}")
        return

    # --- 2. 读取 SCENIC 数据 ---
    print(f"    - 正在加载 SCENIC 矩阵...")
    try:
        df_auc = pd.read_csv(PATH_SCENIC, index_col=0, engine='c', low_memory=False)
        df_auc.index = df_auc.index.astype(str).str.strip()
    except Exception as e:
        print(f"❌ 读取 SCENIC 文件失败: {e}")
        return

    # ==============================================================================
    # 2. 对齐与合并
    # ==============================================================================
    print(">>> [2/5] 正在对齐细胞 ID...")
    common_cells = df_time.index.intersection(df_auc.index)
    
    if len(common_cells) < 10:
        print("❌ 匹配失败！请检查细胞ID格式。")
        return

    # 仅保留匹配的行
    df_auc_sub = df_auc.loc[common_cells]
    # 转为 float32 优化
    df_auc_sub = df_auc_sub.apply(pd.to_numeric, errors='coerce').astype('float32')
    
    df_merged = pd.concat([df_time.loc[common_cells], df_auc_sub], axis=1)
    
    # 找拟时序列
    target_time_col = None
    for col in df_merged.columns:
        if 'time' in str(col).lower() or 'pseudo' in str(col).lower():
            target_time_col = col
            break
            
    if not target_time_col:
        print("❌ 找不到 Pseudotime 列")
        return

    # ==============================================================================
    # 3. 计算相关性并筛选 Top 100
    # ==============================================================================
    print(">>> [3/5] 正在计算相关性...")
    
    tf_cols = df_auc_sub.columns.tolist()
    correlations = df_merged[tf_cols].corrwith(df_merged[target_time_col])
    
    res_df = correlations.to_frame(name='Correlation')
    
    # 筛选正相关 (R > 0) 并降序
    positive_df = res_df[res_df['Correlation'] > 0].sort_values(by='Correlation', ascending=False)
    top_100_df = positive_df.head(100)
    
    print(f"    - Top 5 正相关 TF:\n{top_100_df.head(5)}")
    
    # 保存 CSV
    save_path = os.path.join(OUTPUT_DIR, "Top100_Positive_TFs.csv")
    top_100_df.to_csv(save_path)
    print(f"✅ Top 100 列表已保存: {save_path}")

    # ==============================================================================
    # 4. 绘图 (Top 1 验证)
    # ==============================================================================
    if not top_100_df.empty:
        top_tf = top_100_df.index[0]
        print(f">>> [4/5] 正在绘制 Top 1 ({top_tf}) ...")
        plot_tf_correlation(df_merged, top_tf, target_time_col, OUTPUT_DIR)
    
    print(">>> [5/5] 全部完成！")

def plot_tf_correlation(df, tf_name, time_col, out_dir):
    """绘制散点图 (固定坐标轴范围)"""
    data = df[[tf_name, time_col]].dropna()
    x = data[tf_name]
    y = data[time_col]
    
    if len(x) < 10: return

    r, p = stats.pearsonr(x, y)
    
    sns.set_theme(style="ticks", font_scale=1.2)
    plt.figure(figsize=(6, 5))
    
    # 散点
    plt.scatter(x, y, c=y, cmap='viridis', s=15, alpha=0.6, edgecolors='none')
    
    # 拟合线
    sns.regplot(x=x, y=y, scatter=False, color='#d62728', line_kws={'linestyle':'--', 'linewidth': 2})
    
    # 标注 R 值
    plt.text(0.05, 0.95, f'R = {r:.3f}', transform=plt.gca().transAxes, 
             verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.9))
    
    display_name = str(tf_name)
    if len(display_name) > 30: display_name = display_name[:30] + "..."
    
    plt.title(f"Top 1 Positive Driver: {display_name}", fontweight='bold')
    plt.xlabel(f"{display_name} Activity (AUC)")
    plt.ylabel("Pseudotime")
    
    # ==============================================================================
    # 【关键修改】锁定坐标轴范围
    # ==============================================================================
    plt.ylim(0, 30)      # Y轴: 拟时序 0-30
    plt.xlim(0, 0.15)    # X轴: AUC值 0-0.15
    # ==============================================================================
    
    sns.despine()
    
    safe_name = re.sub(r'[^a-zA-Z0-9]', '_', str(tf_name))[:50]
    # 文件名加个标记 "_FixedAxes" 以示区别
    out_path = os.path.join(out_dir, f"Scatter_Top1_Positive_{safe_name}_FixedAxes.pdf")
    
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"    - 图片已保存 (坐标轴已调整): {out_path}")

if __name__ == "__main__":
    main()