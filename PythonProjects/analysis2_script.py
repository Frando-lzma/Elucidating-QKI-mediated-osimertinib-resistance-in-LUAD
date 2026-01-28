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

# 感兴趣的 6 个分子
TARGET_GENES = ["E2F4", "BCLAF1", "MEF2A", "CTCF", "YY1", "MXI1"]

def main():
    print(">>> [1/6] 正在读取数据...")
    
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
    # 转为 float32 优化内存
    df_auc = df_auc.apply(pd.to_numeric, errors='coerce').astype('float32')
    
    # 获取拟时序列
    df_time_sub = df_time.loc[common_cells]
    # 自动找名字里带 time 或 pseudo 的列
    time_col = [c for c in df_time_sub.columns if 'time' in c.lower() or 'pseudo' in c.lower()][0]
    pseudotime = df_time_sub[time_col].astype('float32')

    # ==============================================================================
    # 2. 计算全局统计量
    # ==============================================================================
    print(">>> [2/6] 计算所有 TF 的相关性和平均活性...")
    
    # 1. 计算相关性
    corrs = df_auc.corrwith(pseudotime)
    
    # 2. 计算平均活性 (Mean AUC)
    mean_auc = df_auc.mean(axis=0)
    
    # 合并数据
    df_summary = pd.DataFrame({
        'TF': df_auc.columns,
        'Correlation': corrs.values,
        'Mean_AUC': mean_auc.values
    }).set_index('TF')
    
    # 保存汇总表
    df_summary.to_csv(os.path.join(OUTPUT_DIR, "TF_Global_Ranking_Summary.csv"))

    # ==============================================================================
    # 3. 绘制“关键驱动因子汇总图” (Summary Plot) - 坐标轴已锁定
    # ==============================================================================
    print(">>> [3/6] 生成带标注的汇总散点图 (Fixed Axes)...")
    plot_summary_volcano(df_summary, TARGET_GENES, OUTPUT_DIR)

    # ==============================================================================
    # 4. 生成 6 个分子的单独轨迹图 (Figure 4e Style)
    # ==============================================================================
    print(f">>> [4/6] 正在为 {len(TARGET_GENES)} 个目标分子生成独立轨迹图...")
    
    df_merged = pd.concat([pseudotime, df_auc], axis=1)
    
    for gene in TARGET_GENES:
        # 模糊匹配列名
        matched_col = None
        for col in df_auc.columns:
            clean_col = re.sub(r'[\(\)_].*', '', col) 
            if clean_col == gene or col == gene or f"{gene}(+)" in col:
                matched_col = col
                break
        
        if matched_col:
            print(f"    - 绘图: {gene} (对应列: {matched_col})")
            plot_single_trace(df_merged, matched_col, time_col, OUTPUT_DIR)
        else:
            print(f"    ⚠️ 未找到分子: {gene}")

    print(">>> [6/6] ✅ 全部完成！")


def plot_summary_volcano(df, targets, out_dir):
    """
    绘制汇总图：
    X轴 = Mean AUC (0.0 - 0.15)
    Y轴 = Correlation (0.0 - 1.0)
    """
    plt.figure(figsize=(8, 7))
    sns.set_theme(style="ticks", font_scale=1.2)
    
    # 1. 绘制背景点
    plt.scatter(df['Mean_AUC'], df['Correlation'], color='lightgrey', s=20, alpha=0.6, label='Other TFs')
    
    # 2. 高亮目标点
    for gene in targets:
        found = False
        for tf_name in df.index:
            # 匹配逻辑：名字开头匹配，且后续是括号或下划线
            if tf_name.startswith(gene) and (len(tf_name) == len(gene) or tf_name[len(gene)] in ['(', '_']):
                
                x = df.loc[tf_name, 'Mean_AUC']
                y = df.loc[tf_name, 'Correlation']
                
                # 绘制红点
                plt.scatter(x, y, color='#d62728', s=80, edgecolors='white', linewidth=1.5, zorder=10)
                
                # 添加标签
                plt.text(x, y + 0.02, tf_name, fontsize=11, fontweight='bold', color='#d62728', ha='center')
                
                print(f"    - 高亮: {tf_name} (Mean={x:.3f}, R={y:.3f})")
                found = True
                break
        
        if not found:
            print(f"    ⚠️ 在数据中未找到 TF: {gene}")

    # 3. 装饰与坐标轴锁定
    plt.axhline(0, color='black', linestyle='--', linewidth=0.8, alpha=0.5)
    plt.title("Key Driver Analysis: Global Ranking", fontweight='bold', pad=15)
    plt.xlabel("Mean TF Activity (Mean AUC)")
    plt.ylabel("Correlation with Pseudotime")
    
    # 【核心修改】锁定坐标轴范围
    plt.xlim(0.0, 0.15)
    plt.ylim(0.0, 1.0)
    
    sns.despine()
    
    save_path = os.path.join(out_dir, "Summary_Plot_Highlight_6_TFs_FixedAxes.pdf")
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"    - 汇总图已保存: {save_path}")
    plt.close()


def plot_single_trace(df, tf_name, time_col, out_dir):
    """绘制单个分子的轨迹散点图"""
    data = df[[tf_name, time_col]].dropna()
    x = data[tf_name]
    y = data[time_col]
    
    if len(x) < 10: return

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
    
    # 单个分子的图也稍微统一一下视觉 (可选)
    # plt.ylim(0, 30)
    # plt.xlim(0, 0.15)
    
    sns.despine()
    
    safe_name = re.sub(r'[^a-zA-Z0-9]', '_', clean_name)
    save_path = os.path.join(out_dir, f"Trace_{safe_name}.pdf")
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

if __name__ == "__main__":
    main()