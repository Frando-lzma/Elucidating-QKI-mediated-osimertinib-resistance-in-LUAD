import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from scipy import stats
import numpy as np
import os
import re

# ==============================================================================
# 1. 配置路径
# ==============================================================================
PATH_PSEUDOTIME = r"D:\user\Watermelon Sword\(important)biomessage\Osi-proteinandtranscript-combine-analysis\output\monocle3\PC9_Pseudotime_Data.csv"
PATH_SCENIC     = r"D:\user\Watermelon Sword\(important)biomessage\Osi-proteinandtranscript-combine-analysis\code\PythonProjects\pyscenic_output_fixed_names.csv"
OUTPUT_DIR      = os.path.dirname(PATH_SCENIC)

def main():
    print(">>> [1/5] 正在读取数据...")
    
    # --- 读取拟时序 ---
    try:
        df_time = pd.read_csv(PATH_PSEUDOTIME, index_col=0)
        if not isinstance(df_time.index[0], str) and 'CellID' in df_time.columns:
            df_time = df_time.set_index('CellID')
        df_time.index = df_time.index.astype(str).str.strip()
    except Exception as e:
        print(f"❌ 拟时序文件读取失败: {e}")
        return

    # --- 读取 SCENIC ---
    print("    - 加载 SCENIC 矩阵...")
    try:
        # engine='c' 加快读取
        df_auc = pd.read_csv(PATH_SCENIC, index_col=0, engine='c', low_memory=False)
        df_auc.index = df_auc.index.astype(str).str.strip()
    except Exception as e:
        print(f"❌ SCENIC 文件读取失败: {e}")
        return

    # --- 对齐细胞 ---
    common_cells = df_time.index.intersection(df_auc.index)
    if len(common_cells) < 10:
        print("❌ 细胞 ID 匹配失败！")
        return
        
    df_auc = df_auc.loc[common_cells]
    # 内存优化：转为 float32
    df_auc = df_auc.apply(pd.to_numeric, errors='coerce').astype('float32')
    
    # 获取拟时序列
    df_time_sub = df_time.loc[common_cells]
    time_col = [c for c in df_time_sub.columns if 'time' in c.lower() or 'pseudo' in c.lower()][0]
    pseudotime = df_time_sub[time_col].astype('float32')

    # ==============================================================================
    # 2. 计算全局统计量 & 筛选 Top 4
    # ==============================================================================
    print(">>> [2/5] 计算相关性并筛选 Top 4...")
    
    # 1. 计算相关性
    corrs = df_auc.corrwith(pseudotime)
    
    # 2. 计算平均活性 (Mean AUC)
    mean_auc = df_auc.mean(axis=0)
    
    # 3. 合并数据
    df_summary = pd.DataFrame({
        'TF': df_auc.columns,
        'Correlation': corrs.values,
        'Mean_AUC': mean_auc.values
    }).set_index('TF')
    
    # 4. 【核心步骤】筛选 Top 4 (正相关)
    # 我们按 Correlation 降序排列，取前 4 个
    top_4_df = df_summary.sort_values(by='Correlation', ascending=False).head(4)
    target_genes = top_4_df.index.tolist()
    
    print(f"    🌟 自动锁定的 Top 4 驱动因子: {target_genes}")
    print(top_4_df)

    # 保存一下排名结果
    df_summary.to_csv(os.path.join(OUTPUT_DIR, "TF_Global_Ranking_Summary.csv"))

    # ==============================================================================
    # 3. 绘制“关键驱动因子汇总图” (自动高亮 Top 4)
    # ==============================================================================
    print(">>> [3/5] 生成汇总散点图 (Top 4 Highlight)...")
    plot_summary_volcano(df_summary, target_genes, OUTPUT_DIR)

    # ==============================================================================
    # 4. 生成 Top 4 的单独轨迹图
    # ==============================================================================
    print(f">>> [4/5] 正在为 Top 4 生成独立轨迹图...")
    
    df_merged = pd.concat([pseudotime, df_auc], axis=1)
    
    for tf_name in target_genes:
        print(f"    - 绘图: {tf_name}")
        plot_single_trace(df_merged, tf_name, time_col, OUTPUT_DIR)

    print(">>> [5/5] ✅ 全部完成！")


def plot_summary_volcano(df, targets, out_dir):
    """
    绘制汇总图：
    X轴 = Mean AUC (0.0 - 0.15)
    Y轴 = Correlation (0.0 - 1.0)
    高亮 = targets 列表 (Top 4)
    """
    plt.figure(figsize=(8, 7))
    sns.set_theme(style="ticks", font_scale=1.2)
    
    # 1. 绘制背景点 (灰色)
    # 过滤掉 targets 以免重叠绘制
    bg_df = df[~df.index.isin(targets)]
    plt.scatter(bg_df['Mean_AUC'], bg_df['Correlation'], color='lightgrey', s=20, alpha=0.6, label='Other TFs')
    
    # 2. 高亮 Top 4 (红色)
    target_df = df.loc[targets]
    plt.scatter(target_df['Mean_AUC'], target_df['Correlation'], color='#d62728', s=100, edgecolors='white', linewidth=1.5, zorder=10)
    
    # 3. 添加标签
    # 使用 adjust_text 逻辑防止重叠（这里用简单的偏移）
    for tf_name, row in target_df.iterrows():
        x = row['Mean_AUC']
        y = row['Correlation']
        # 标签稍微往上偏一点
        plt.text(x, y + 0.02, tf_name, fontsize=12, fontweight='bold', color='#d62728', ha='center')

    # 4. 装饰与坐标轴锁定
    plt.axhline(0, color='black', linestyle='--', linewidth=0.8, alpha=0.5)
    plt.title("Key Driver Analysis: Top 4 Identified", fontweight='bold', pad=15)
    plt.xlabel("Mean TF Activity (Mean AUC)")
    plt.ylabel("Correlation with Pseudotime")
    
    # 【锁定坐标轴】
    plt.xlim(0.0, 0.15)
    plt.ylim(0.0, 1.0)
    
    sns.despine()
    
    save_path = os.path.join(out_dir, "Summary_Plot_Top4_Auto_FixedAxes.pdf")
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"    - 汇总图已保存: {save_path}")
    plt.close()


def plot_single_trace(df, tf_name, time_col, out_dir):
    """绘制单个分子的轨迹散点图 (X:0-0.15, Y:0-30)"""
    data = df[[tf_name, time_col]].dropna()
    x = data[tf_name]
    y = data[time_col]
    
    if len(x) < 10: return

    r, p = stats.pearsonr(x, y)
    
    plt.figure(figsize=(5, 4))
    sns.set_theme(style="ticks")
    
    # 散点
    plt.scatter(x, y, c=y, cmap='viridis', s=10, alpha=0.5, edgecolors='none')
    # 拟合线
    sns.regplot(x=x, y=y, scatter=False, color='red', line_kws={'linestyle':'--', 'linewidth': 1.5})
    
    # 标注
    plt.text(0.05, 0.90, f'R = {r:.3f}', transform=plt.gca().transAxes, fontsize=10,
             bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    # 清理名字用于标题 (去掉后缀)
    clean_name = re.sub(r'[\(\)_].*', '', tf_name)
    plt.title(f"{clean_name}", fontweight='bold')
    plt.xlabel("Activity (AUC)")
    plt.ylabel("Pseudotime")
    
    # 【锁定坐标轴】
    plt.xlim(0.0, 0.15)
    plt.ylim(0, 30)
    
    sns.despine()
    
    # 文件名安全处理
    safe_name = re.sub(r'[^a-zA-Z0-9]', '_', clean_name)
    save_path = os.path.join(out_dir, f"Trace_Top4_{safe_name}.pdf")
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

if __name__ == "__main__":
    main()