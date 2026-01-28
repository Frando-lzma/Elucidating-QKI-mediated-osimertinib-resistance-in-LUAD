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
# 拟时序文件
PATH_PSEUDOTIME = r"D:\user\Watermelon Sword\(important)biomessage\Osi-proteinandtranscript-combine-analysis\output\monocle3\PC9_Pseudotime_Data.csv"
# SCENIC 文件 (Fixed Names 版本)
PATH_SCENIC     = r"D:\user\Watermelon Sword\(important)biomessage\Osi-proteinandtranscript-combine-analysis\code\PythonProjects\pyscenic_output_fixed_names.csv"
# 汇总排名表 (如果没有这个文件，脚本会自动重新计算)
PATH_SUMMARY    = r"D:\user\Watermelon Sword\(important)biomessage\Osi-proteinandtranscript-combine-analysis\code\PythonProjects\TF_Global_Ranking_Summary.csv"

OUTPUT_DIR      = os.path.dirname(PATH_SCENIC)

# ==============================================================================
# 2. 【核心】设置筛选范围 (蓝线框住的区域)
# ==============================================================================
# Mean AUC 范围
MIN_AUC = 0.07
MAX_AUC = 0.12

# Correlation 范围 (0.6 附近)
MIN_CORR = 0.55  #稍微放宽一点下限，防止漏掉
MAX_CORR = 0.68  #稍微放宽一点上限

def main():
    print(">>> [1/5] 正在准备数据...")
    
    # ------------------------------------------------------------------
    # 步骤 A: 获取汇总数据 (TF, Correlation, Mean_AUC)
    # ------------------------------------------------------------------
    if os.path.exists(PATH_SUMMARY):
        print(f"    - 读取已有的汇总表: {os.path.basename(PATH_SUMMARY)}")
        df_summary = pd.read_csv(PATH_SUMMARY, index_col=0)
    else:
        print("    - 汇总表不存在，正在重新计算全局相关性 (可能需要几秒钟)...")
        # 如果找不到 summary 文件，就现场算一遍
        df_summary = calculate_summary()
        if df_summary is None: return

    # ------------------------------------------------------------------
    # 步骤 B: 在指定范围内筛选 TF
    # ------------------------------------------------------------------
    print(f"\n>>> [2/5] 正在筛选目标区域的 TF...")
    print(f"    - Mean AUC:    {MIN_AUC} ~ {MAX_AUC}")
    print(f"    - Correlation: {MIN_CORR} ~ {MAX_CORR}")
    
    # 筛选条件
    mask = (df_summary['Mean_AUC'] >= MIN_AUC) & \
           (df_summary['Mean_AUC'] <= MAX_AUC) & \
           (df_summary['Correlation'] >= MIN_CORR) & \
           (df_summary['Correlation'] <= MAX_CORR)
    
    candidates = df_summary[mask]
    
    print(f"    - 找到符合条件的候选 TF 数量: {len(candidates)}")
    
    if candidates.empty:
        print("❌ 错误：在该范围内没有找到任何 TF！请尝试微调 MIN_CORR/MAX_CORR 范围。")
        return

    # 按相关性降序排列
    candidates = candidates.sort_values(by='Correlation', ascending=False)
    
    # 取前 4 个 (如果不足 4 个则取全部)
    target_df = candidates.head(4)
    target_genes = target_df.index.tolist()
    
    print(f"\n🌟 锁定目标 (Top 4 in Box):")
    print(target_df)
    
    # ------------------------------------------------------------------
    # 步骤 C: 绘制汇总图 (Highlight这4个)
    # ------------------------------------------------------------------
    print("\n>>> [3/5] 生成汇总图 (Highlight Selected)...")
    plot_summary_volcano(df_summary, target_genes, OUTPUT_DIR)
    
    # ------------------------------------------------------------------
    # 步骤 D: 绘制单分子轨迹图
    # ------------------------------------------------------------------
    print("\n>>> [4/5] 生成单分子轨迹图...")
    # 为了画轨迹，需要加载原始大矩阵
    df_merged, time_col = load_raw_data_for_plotting(target_genes)
    
    if df_merged is not None:
        for tf in target_genes:
            print(f"    - 绘图: {tf}")
            plot_single_trace(df_merged, tf, time_col, OUTPUT_DIR)
    
    print("\n>>> [5/5] ✅ 全部完成！")


# ==============================================================================
# 辅助函数库
# ==============================================================================

def calculate_summary():
    """重新计算相关性和AUC均值 (仅当CSV不存在时调用)"""
    try:
        # 1. 读拟时序
        df_time = pd.read_csv(PATH_PSEUDOTIME, index_col=0)
        if not isinstance(df_time.index[0], str) and 'CellID' in df_time.columns:
            df_time = df_time.set_index('CellID')
        df_time.index = df_time.index.astype(str).str.strip()
        
        # 2. 读 SCENIC
        df_auc = pd.read_csv(PATH_SCENIC, index_col=0, engine='c', low_memory=False)
        df_auc.index = df_auc.index.astype(str).str.strip()
        
        # 3. 对齐
        common = df_time.index.intersection(df_auc.index)
        if len(common) < 10: return None
        
        df_auc = df_auc.loc[common].astype('float32')
        df_time = df_time.loc[common]
        
        time_col = [c for c in df_time.columns if 'time' in c.lower() or 'pseudo' in c.lower()][0]
        pseudotime = df_time[time_col].astype('float32')
        
        # 4. 计算
        corrs = df_auc.corrwith(pseudotime)
        means = df_auc.mean(axis=0)
        
        summary = pd.DataFrame({'Correlation': corrs, 'Mean_AUC': means})
        summary.to_csv(PATH_SUMMARY)
        return summary
    except Exception as e:
        print(f"计算失败: {e}")
        return None

def load_raw_data_for_plotting(targets):
    """加载原始数据用于画轨迹图"""
    try:
        df_time = pd.read_csv(PATH_PSEUDOTIME, index_col=0)
        if not isinstance(df_time.index[0], str) and 'CellID' in df_time.columns:
            df_time = df_time.set_index('CellID')
        df_time.index = df_time.index.astype(str).str.strip()
        
        # 只读取需要的列 (优化内存)
        # 但 read_csv 不支持按列名筛选未知列，还是得全读
        df_auc = pd.read_csv(PATH_SCENIC, index_col=0, engine='c', low_memory=False)
        df_auc.index = df_auc.index.astype(str).str.strip()
        
        common = df_time.index.intersection(df_auc.index)
        
        # 只保留 targets 列 + 拟时序列
        df_auc_sub = df_auc.loc[common, targets].astype('float32')
        df_time_sub = df_time.loc[common]
        
        time_col = [c for c in df_time_sub.columns if 'time' in c.lower() or 'pseudo' in c.lower()][0]
        
        merged = pd.concat([df_time_sub[[time_col]], df_auc_sub], axis=1)
        return merged, time_col
    except Exception as e:
        print(f"加载原始数据失败: {e}")
        return None, None

def plot_summary_volcano(df, targets, out_dir):
    plt.figure(figsize=(8, 7))
    sns.set_theme(style="ticks", font_scale=1.2)
    
    # 背景
    bg = df[~df.index.isin(targets)]
    plt.scatter(bg['Mean_AUC'], bg['Correlation'], c='lightgrey', s=20, alpha=0.6, label='Other TFs')
    
    # 高亮
    tg = df.loc[targets]
    plt.scatter(tg['Mean_AUC'], tg['Correlation'], c='#d62728', s=100, edgecolors='white', linewidth=1.5, zorder=10)
    
    # 标签
    for tf, row in tg.iterrows():
        plt.text(row['Mean_AUC'], row['Correlation']+0.015, tf, 
                 fontsize=12, fontweight='bold', color='#d62728', ha='center')

    plt.axhline(0, color='black', linestyle='--', linewidth=0.8, alpha=0.5)
    plt.title("Key Driver Analysis: Selected Region", fontweight='bold')
    plt.xlabel("Mean TF Activity (Mean AUC)")
    plt.ylabel("Correlation with Pseudotime")
    
    plt.xlim(0.0, 0.15)
    plt.ylim(0.0, 1.0)
    sns.despine()
    
    save_path = os.path.join(out_dir, "Summary_Selected_Box.pdf")
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

def plot_single_trace(df, tf_name, time_col, out_dir):
    data = df[[tf_name, time_col]].dropna()
    x = data[tf_name]
    y = data[time_col]
    
    if len(x) < 5: return
    r, p = stats.pearsonr(x, y)
    
    plt.figure(figsize=(5, 4))
    sns.set_theme(style="ticks")
    
    plt.scatter(x, y, c=y, cmap='viridis', s=10, alpha=0.5, edgecolors='none')
    sns.regplot(x=x, y=y, scatter=False, color='red', line_kws={'linestyle':'--', 'linewidth': 1.5})
    
    plt.text(0.05, 0.90, f'R = {r:.3f}', transform=plt.gca().transAxes, fontsize=10,
             bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    clean_name = re.sub(r'[\(\)_].*', '', tf_name)
    plt.title(f"{clean_name}", fontweight='bold')
    plt.xlabel("Activity (AUC)")
    plt.ylabel("Pseudotime")
    
    plt.xlim(0.0, 0.15)
    plt.ylim(0, 30)
    sns.despine()
    
    safe_name = re.sub(r'[^a-zA-Z0-9]', '_', clean_name)
    plt.savefig(os.path.join(out_dir, f"Trace_BoxSelect_{safe_name}.pdf"), dpi=300, bbox_inches='tight')
    plt.close()

if __name__ == "__main__":
    main()