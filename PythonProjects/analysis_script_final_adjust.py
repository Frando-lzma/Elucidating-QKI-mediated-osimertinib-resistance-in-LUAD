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
PATH_SUMMARY    = r"D:\user\Watermelon Sword\(important)biomessage\Osi-proteinandtranscript-combine-analysis\code\PythonProjects\TF_Global_Ranking_Summary.csv"
OUTPUT_DIR      = os.path.dirname(PATH_SCENIC)

# ==============================================================================
# 2. 筛选范围设置 (Correlation 0.5-0.7)
# ==============================================================================
MIN_AUC = 0.07
MAX_AUC = 0.12

MIN_CORR = 0.50  # 调整为 0.5
MAX_CORR = 0.70  # 调整为 0.7

def main():
    print(">>> [1/5] 正在准备数据...")
    
    # 读取或计算汇总表
    if os.path.exists(PATH_SUMMARY):
        print(f"    - 读取汇总表: {os.path.basename(PATH_SUMMARY)}")
        df_summary = pd.read_csv(PATH_SUMMARY, index_col=0)
    else:
        print("    - 汇总表不存在，正在重新计算...")
        df_summary = calculate_summary()
        if df_summary is None: return

    # ------------------------------------------------------------------
    # 筛选 TF
    # ------------------------------------------------------------------
    print(f"\n>>> [2/5] 筛选 TF (Corr: {MIN_CORR}-{MAX_CORR}, AUC: {MIN_AUC}-{MAX_AUC})...")
    
    mask = (df_summary['Mean_AUC'] >= MIN_AUC) & \
           (df_summary['Mean_AUC'] <= MAX_AUC) & \
           (df_summary['Correlation'] >= MIN_CORR) & \
           (df_summary['Correlation'] <= MAX_CORR)
    
    candidates = df_summary[mask]
    
    print(f"    - 找到候选 TF 数量: {len(candidates)}")
    
    if candidates.empty:
        print("❌ 错误：在该范围内没有找到 TF！")
        return

    # 按相关性降序，取前 4 个
    target_df = candidates.sort_values(by='Correlation', ascending=False).head(4)
    target_genes = target_df.index.tolist()
    
    print(f"\n🌟 最终锁定的 Top 4:")
    print(target_df)
    
    # ------------------------------------------------------------------
    # 绘制汇总图 (两个版本)
    # ------------------------------------------------------------------
    print("\n>>> [3/5] 生成汇总图...")
    
    # 1. 带标注版 (无框)
    plot_summary_volcano(df_summary, target_genes, OUTPUT_DIR, label_text=True, filename="Summary_Highlight_Labelled.pdf")
    
    # 2. 无标注版 (无框，无字)
    plot_summary_volcano(df_summary, target_genes, OUTPUT_DIR, label_text=False, filename="Summary_Highlight_Clean.pdf")
    
    # ------------------------------------------------------------------
    # 绘制单分子轨迹
    # ------------------------------------------------------------------
    print("\n>>> [4/5] 生成单分子轨迹图...")
    df_merged, time_col = load_raw_data_for_plotting(target_genes)
    
    if df_merged is not None:
        for tf in target_genes:
            print(f"    - 绘图: {tf}")
            plot_single_trace(df_merged, tf, time_col, OUTPUT_DIR)
    
    print("\n>>> [5/5] ✅ 全部完成！")


# ==============================================================================
# 绘图函数
# ==============================================================================

def plot_summary_volcano(df, targets, out_dir, label_text=True, filename="summary.pdf"):
    plt.figure(figsize=(8, 7))
    sns.set_theme(style="ticks", font_scale=1.2)
    
    # 1. 背景点 (灰色)
    bg = df[~df.index.isin(targets)]
    plt.scatter(bg['Mean_AUC'], bg['Correlation'], c='lightgrey', s=20, alpha=0.6, label='Other TFs')
    
    # 2. 高亮点 (红色)
    tg = df.loc[targets]
    plt.scatter(tg['Mean_AUC'], tg['Correlation'], c='#d62728', s=100, edgecolors='white', linewidth=1.5, zorder=10)
    
    # 3. 文字标注 (仅当 label_text=True 时绘制)
    if label_text:
        for tf, row in tg.iterrows():
            # 标签位置微调
            plt.text(row['Mean_AUC'], row['Correlation']+0.015, tf, 
                     fontsize=12, fontweight='bold', color='#d62728', ha='center')

    # 4. 装饰
    plt.axhline(0, color='black', linestyle='--', linewidth=0.8, alpha=0.5)
    
    # 标题区分
    title_suffix = "(Labelled)" if label_text else "(Clean)"
    plt.title(f"Key Driver Analysis {title_suffix}", fontweight='bold')
    plt.xlabel("Mean TF Activity (Mean AUC)")
    plt.ylabel("Correlation with Pseudotime")
    
    # 锁定坐标轴
    plt.xlim(0.0, 0.15)
    plt.ylim(0.0, 1.0)
    sns.despine()
    
    save_path = os.path.join(out_dir, filename)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"    - 已保存: {filename}")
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
    plt.savefig(os.path.join(out_dir, f"Trace_Final_{safe_name}.pdf"), dpi=300, bbox_inches='tight')
    plt.close()

def calculate_summary():
    """重新计算 (备用)"""
    try:
        df_time = pd.read_csv(PATH_PSEUDOTIME, index_col=0)
        if not isinstance(df_time.index[0], str) and 'CellID' in df_time.columns:
            df_time = df_time.set_index('CellID')
        df_time.index = df_time.index.astype(str).str.strip()
        
        df_auc = pd.read_csv(PATH_SCENIC, index_col=0, engine='c', low_memory=False)
        df_auc.index = df_auc.index.astype(str).str.strip()
        
        common = df_time.index.intersection(df_auc.index)
        if len(common) < 10: return None
        
        df_auc = df_auc.loc[common].astype('float32')
        df_time = df_time.loc[common]
        time_col = [c for c in df_time.columns if 'time' in c.lower() or 'pseudo' in c.lower()][0]
        pseudotime = df_time[time_col].astype('float32')
        
        corrs = df_auc.corrwith(pseudotime)
        means = df_auc.mean(axis=0)
        
        summary = pd.DataFrame({'Correlation': corrs, 'Mean_AUC': means})
        summary.to_csv(PATH_SUMMARY)
        return summary
    except Exception as e:
        print(f"计算失败: {e}")
        return None

def load_raw_data_for_plotting(targets):
    """加载原始数据"""
    try:
        df_time = pd.read_csv(PATH_PSEUDOTIME, index_col=0)
        if not isinstance(df_time.index[0], str) and 'CellID' in df_time.columns:
            df_time = df_time.set_index('CellID')
        df_time.index = df_time.index.astype(str).str.strip()
        
        df_auc = pd.read_csv(PATH_SCENIC, index_col=0, engine='c', low_memory=False)
        df_auc.index = df_auc.index.astype(str).str.strip()
        
        common = df_time.index.intersection(df_auc.index)
        
        df_auc_sub = df_auc.loc[common, targets].astype('float32')
        df_time_sub = df_time.loc[common]
        
        time_col = [c for c in df_time_sub.columns if 'time' in c.lower() or 'pseudo' in c.lower()][0]
        merged = pd.concat([df_time_sub[[time_col]], df_auc_sub], axis=1)
        return merged, time_col
    except Exception as e:
        print(f"加载失败: {e}")
        return None, None

if __name__ == "__main__":
    main()