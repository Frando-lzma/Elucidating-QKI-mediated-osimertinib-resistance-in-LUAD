import pandas as pd
import numpy as np
import anndata
import os

# ================= 配置区域 =================
# 您的文件名是 HiSeqV2 (解压后通常没有后缀)
DATA_FILE = 'HiSeqV2' 

# 目标基因
TARGET_GENE = 'QKI'

# 输出文件名
OUTPUT_H5AD = 'input_signature.h5ad'
# ===========================================

def main():
    print(f"--- 开始处理 ---")
    
    # 1. 检查文件是否存在
    if not os.path.exists(DATA_FILE):
        print(f"错误：在当前文件夹找不到文件 '{DATA_FILE}'")
        print("请确认文件名是否完全一致 (有没有 .txt 后缀?)")
        # 尝试智能容错：检查是不是加了.txt
        if os.path.exists(DATA_FILE + '.txt'):
            print(f"提示：发现了 '{DATA_FILE}.txt'，将使用该文件。")
            real_file = DATA_FILE + '.txt'
        else:
            return
    else:
        real_file = DATA_FILE

    print(f"1. 正在读取 {real_file} ... (这是解压版，速度会快一些)")
    
    # 【关键修改】这里去掉了 compression='gzip'，因为您已经解压了
    try:
        df = pd.read_csv(real_file, sep='\t', index_col=0)
    except Exception as e:
        print(f"读取出错: {e}")
        return

    print(f"   数据加载成功: {df.shape[0]} 个基因, {df.shape[1]} 个样本")

    # 检查 QKI 是否在数据中
    if TARGET_GENE not in df.index:
        raise ValueError(f"错误: 在数据中找不到基因 {TARGET_GENE}。")

    # 2. 根据 QKI 表达量对样本进行排序
    print(f"2. 正在根据 {TARGET_GENE} 表达量进行分组...")
    qki_expression = df.loc[TARGET_GENE]
    sorted_samples = qki_expression.sort_values(ascending=False)

    # 3. 切分 Top 25% (High) 和 Bottom 25% (Low)
    n_samples = len(sorted_samples)
    n_cutoff = int(n_samples * 0.25)

    high_group_samples = sorted_samples.index[:n_cutoff]
    low_group_samples = sorted_samples.index[-n_cutoff:]

    print(f"   High 组: {len(high_group_samples)} 个样本")
    print(f"   Low  组: {len(low_group_samples)} 个样本")

    # 4. 计算差异表达 (LogFC)
    print("3. 正在计算全基因组差异 (LogFC)...")

    high_matrix = df.loc[:, high_group_samples]
    low_matrix = df.loc[:, low_group_samples]

    mean_high = high_matrix.mean(axis=1)
    mean_low = low_matrix.mean(axis=1)
    logfc = mean_high - mean_low

    # 提取前 150 个特征基因
    top_genes = logfc.abs().sort_values(ascending=False).head(150)
    signature_dict = logfc.loc[top_genes.index].to_dict()

    print("\n--- 特征提取完成 ---")
    print(f"已提取 150 个基因特征。预览前 3 个:")
    for gene, val in list(signature_dict.items())[:3]:
        print(f"  {gene}: {val:.4f}")

    # 5. 保存
    print(f"\n4. 正在保存为 {OUTPUT_H5AD} ...")
    sig_df = pd.DataFrame([signature_dict])
    adata = anndata.AnnData(X=sig_df.values, var=pd.DataFrame(index=sig_df.columns))
    adata.obs_names = ['TCGA_LUAD_QKI_Signature']
    adata.write(OUTPUT_H5AD)
    
    print(f"成功！下一步请运行: python cli.py {OUTPUT_H5AD} --output result_drugs.csv")

if __name__ == "__main__":
    main()