import loompy as lp
import pandas as pd
import os
import numpy as np

# ==============================================================================
# 1. 配置路径
# ==============================================================================
# 注意：我们要处理的是 output.loom 文件
loom_file = r'D:\user\Watermelon Sword\(important)biomessage\Osi-proteinandtranscript-combine-analysis\code\PythonProjects\pyscenic_output.loom'

# 输出一个新的 CSV，避免覆盖旧的
csv_output = r'D:\user\Watermelon Sword\(important)biomessage\Osi-proteinandtranscript-combine-analysis\code\PythonProjects\pyscenic_output_fixed_names.csv'

def main():
    print(f"📂 正在打开 Loom 文件: {os.path.basename(loom_file)}")
    
    if not os.path.exists(loom_file):
        print(f"❌ 错误：找不到文件 {loom_file}")
        return

    with lp.connect(loom_file, mode='r', validate=False) as ds:
        
        # ------------------------------------------------------------------
        # 1. 寻找正确的【细胞 ID】(列属性)
        # ------------------------------------------------------------------
        print("\n🔎 [1/3] 正在检查列属性 (Cell IDs)...")
        print(f"    - 可用属性: {list(ds.ca.keys())}")
        
        cell_key = None
        # 优先寻找 'CellID', 'obs_names'
        for key in ['CellID', 'obs_names', 'Cell', 'cells']:
            if key in ds.ca:
                cell_key = key
                break
        
        # 如果没找到常用名，就用第一个
        if cell_key is None:
            cell_key = list(ds.ca.keys())[0]
            
        print(f"    ✅ 选定细胞列名: '{cell_key}'")

        # ------------------------------------------------------------------
        # 2. 寻找正确的【Regulon 名字】(行属性) - 关键步骤！
        # ------------------------------------------------------------------
        print("\n🔎 [2/3] 正在检查行属性 (Regulon Names)...")
        available_ra = list(ds.ra.keys())
        print(f"    - 可用属性: {available_ra}")
        
        regulon_key = None
        
        # 策略 A: 优先寻找标准名字 'Regulons'
        if 'Regulons' in ds.ra:
            regulon_key = 'Regulons'
        # 策略 B: 其次寻找 'Gene'
        elif 'Gene' in ds.ra:
            regulon_key = 'Gene'
        # 策略 C: 智能扫描 - 找一个看起来像字符串的列
        else:
            print("    ⚠️ 未找到标准键名，正在扫描内容...")
            for key in available_ra:
                # 读取前5个值看看长什么样
                sample_data = ds.ra[key][:5]
                # 如果是字符串，且包含 '+' (SCENIC 的特征，如 NFKB1(+))
                if isinstance(sample_data[0], str) and '(+)' in str(sample_data[0]):
                    regulon_key = key
                    break
                # 或者仅仅是字符串
                elif isinstance(sample_data[0], str):
                    regulon_key = key

        if regulon_key is None:
            # 最后的保底
            regulon_key = available_ra[0]
            print(f"    ⚠️ 警告：无法自动识别名字，将被迫使用第一个键: {regulon_key}")
        
        # 打印一下我们将要使用的名字，给用户确认
        preview_names = ds.ra[regulon_key][:5]
        print(f"    ✅ 选定 Regulon 列名: '{regulon_key}'")
        print(f"    👀 名字预览 (前5个): {preview_names}")

        # ------------------------------------------------------------------
        # 3. 导出矩阵
        # ------------------------------------------------------------------
        print("\n🚀 [3/3] 正在导出矩阵 (这可能需要几秒钟)...")
        
        # 获取名字数组
        index_names = ds.ra[regulon_key]
        col_names = ds.ca[cell_key]
        
        # 读取数据 (Loom 存储方式通常是 output[Regulon, Cell])
        matrix = ds[:, :]
        
        # 创建 DataFrame 并转置 (变成 Cell x Regulon)
        df = pd.DataFrame(matrix, index=index_names, columns=col_names).T
        
        # 保存
        df.to_csv(csv_output)
        print(f"🎉 成功！文件已保存至:\n{csv_output}")
        print(f"📊 最终维度: {df.shape} (Cells x Regulons)")

if __name__ == "__main__":
    main()