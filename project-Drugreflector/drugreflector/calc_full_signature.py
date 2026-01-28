import pandas as pd
import numpy as np
import anndata
import os
import torch
import sys

# ================= 配置区域 =================
DATA_FILE = 'HiSeqV2'        # TCGA 数据文件名
TARGET_GENE = 'QKI'          # 分组基因
CHECKPOINT = 'checkpoints/model_fold_0.pt' # 用来提取基因列表的模型
OUTPUT_H5AD = 'input_signature_978.h5ad'   # 新的输出文件名
# ===========================================

# 1. 必要的补丁（为了能成功读取模型里的基因列表）
import drugreflector
import drugreflector.models
class FocalLoss:
    def __init__(self, *args, **kwargs): pass
def softmax_focal_loss_with_logits(*args, **kwargs):
    return torch.tensor(0.0)

drugreflector.FocalLoss = FocalLoss
drugreflector.softmax_focal_loss_with_logits = softmax_focal_loss_with_logits
sys.modules['cifra'] = drugreflector
sys.modules['cifra.models'] = drugreflector.models
sys.modules['cifra.torch'] = drugreflector
sys.modules['cifra.torch.losses'] = drugreflector
sys.modules['cifra.torch.losses.focal_loss'] = drugreflector
if hasattr(drugreflector.models, 'nnFC'):
    drugreflector.nnFC = drugreflector.models.nnFC

def main():
    print(f"--- 开始高精度特征提取 ---")

    # -------------------------------------------------------
    # 第一步：从模型中获取标准的 978 个地标基因列表
    # -------------------------------------------------------
    print(f"1. 正在读取模型 {CHECKPOINT} 以获取目标基因列表...")
    if not os.path.exists(CHECKPOINT):
        print("错误：找不到模型文件。请确保 checkpoints 文件夹就在当前目录下。")
        return

    try:
        # 加载模型权重
        ckpt = torch.load(CHECKPOINT, map_location='cpu', weights_only=False)
        # 提取模型所需的基因名列表 (L1000 Landmarks)
        target_genes = ckpt['dimensions']['input_names']
        print(f"   成功！模型需要 {len(target_genes)} 个特定基因。")
        # 预览前几个
        print(f"   (例如: {target_genes[:5]} ...)")
    except Exception as e:
        print(f"   读取模型失败: {e}")
        return

    # -------------------------------------------------------
    # 第二步：读取 TCGA 数据
    # -------------------------------------------------------
    print(f"\n2. 正在读取 TCGA 数据 {DATA_FILE} ...")
    real_file = DATA_FILE
    if not os.path.exists(real_file) and os.path.exists(real_file + '.txt'):
        real_file = real_file + '.txt'
    
    try:
        # 读取表达矩阵
        df = pd.read_csv(real_file, sep='\t', index_col=0)
        print(f"   数据加载成功: {df.shape[0]} 个基因, {df.shape[1]} 个样本")
    except Exception as e:
        print(f"   读取 TCGA 数据出错: {e}")
        return

    if TARGET_GENE not in df.index:
        raise ValueError(f"错误: 数据中找不到分组基因 {TARGET_GENE}")

    # -------------------------------------------------------
    # 第三步：计算差异表达 (LogFC)
    # -------------------------------------------------------
    print(f"\n3. 正在根据 {TARGET_GENE} 进行分组计算...")
    
    # 分组
    qki_expression = df.loc[TARGET_GENE]
    sorted_samples = qki_expression.sort_values(ascending=False)
    n_cutoff = int(len(sorted_samples) * 0.25)
    
    high_samples = sorted_samples.index[:n_cutoff]
    low_samples = sorted_samples.index[-n_cutoff:]
    
    # 计算均值
    print("   计算 High/Low 组均值...")
    mean_high = df.loc[:, high_samples].mean(axis=1)
    mean_low = df.loc[:, low_samples].mean(axis=1)
    
    # 得到全基因组的 LogFC
    full_logfc = mean_high - mean_low
    print(f"   全基因组差异计算完毕。")

    # -------------------------------------------------------
    # 第四步：精准匹配 978 个基因
    # -------------------------------------------------------
    print(f"\n4. 正在匹配模型所需的 978 个基因...")
    
    # 在 TCGA 数据中找这 978 个基因
    # reindex 会自动匹配：存在的保留数值，不存在的填 NaN
    signature_series = full_logfc.reindex(target_genes)
    
    # 检查缺失情况
    missing_count = signature_series.isna().sum()
    found_count = len(target_genes) - missing_count
    
    print(f"   匹配结果: 找到 {found_count} 个, 缺失 {missing_count} 个")
    
    if missing_count > 0:
        print(f"   提示: 缺失的基因将用 0 (无差异) 填充。")
        signature_series = signature_series.fillna(0)

    # -------------------------------------------------------
    # 第五步：保存结果
    # -------------------------------------------------------
    print(f"\n5. 正在保存为 {OUTPUT_H5AD} ...")
    
    # 转换为 DataFrame (1行, 978列)
    sig_df = pd.DataFrame([signature_series.values], columns=signature_series.index)
    
    # 创建 AnnData
    adata = anndata.AnnData(X=sig_df.values, var=pd.DataFrame(index=sig_df.columns))
    adata.obs_names = ['TCGA_LUAD_QKI_Full_Signature']
    
    adata.write(OUTPUT_H5AD)
    print(f"✅ 成功！已生成高精度输入文件: {OUTPUT_H5AD}")
    print(f"   下一步请运行: python cli.py {OUTPUT_H5AD} --output result_drugs_978.csv")

if __name__ == "__main__":
    main()