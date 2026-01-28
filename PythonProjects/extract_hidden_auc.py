import loompy as lp
import pandas as pd
import numpy as np
import os

# ==============================================================================
# 配置路径
# ==============================================================================
loom_file = r"D:\user\Watermelon Sword\(important)biomessage\Osi-proteinandtranscript-combine-analysis\code\PythonProjects\pyscenic_output.loom"
csv_output = r"D:\user\Watermelon Sword\(important)biomessage\Osi-proteinandtranscript-combine-analysis\code\PythonProjects\pyscenic_output_fixed_names.csv"

def main():
    print(f"🕵️‍♀️ 正在从列属性中挖掘 AUC 数据: {os.path.basename(loom_file)}")
    
    if not os.path.exists(loom_file):
        print("❌ 文件不存在！")
        return

    with lp.connect(loom_file, mode='r', validate=False) as ds:
        
        # 1. 检查是否存在 'RegulonsAUC'
        if 'RegulonsAUC' in ds.ca:
            print("✅ 发现目标：'RegulonsAUC' 属性！")
            
            # 获取数据对象 (这是一个 NumPy 结构化数组)
            data_struct = ds.ca['RegulonsAUC']
            
            # 2. 提取 TF 名字 (字段名)
            # 结构化数组的 dtype.names 就是列名 (即 TF 名字)
            if data_struct.dtype.names:
                tf_names = list(data_struct.dtype.names)
                print(f"🎉 成功提取到 {len(tf_names)} 个 TF 名字！")
                print(f"    - 预览: {tf_names[:5]}")
                
                # 3. 提取细胞 ID
                # 优先找 obs_names, 没有就找 CellID
                cell_key = 'obs_names' if 'obs_names' in ds.ca else 'CellID'
                if cell_key not in ds.ca:
                    cell_key = list(ds.ca.keys())[0] # 盲选一个
                
                cell_ids = ds.ca[cell_key]
                print(f"    - 使用细胞列: {cell_key} ({len(cell_ids)} cells)")
                
                # 4. 构建 DataFrame
                # 直接将结构化数组转换为 DataFrame，列名会自动对齐
                print("⏳ 正在转换数据格式 (可能需要几秒钟)...")
                df = pd.DataFrame(data_struct, index=cell_ids)
                
                # 5. 保存
                print(f"💾 正在保存至 CSV: {os.path.basename(csv_output)} ...")
                df.to_csv(csv_output)
                print("✅ 导出完成！")
                print(f"📊 最终矩阵大小: {df.shape}")
                
            else:
                print("❌ 'RegulonsAUC' 存在，但无法读取字段名 (dtype.names is None)。")
        
        else:
            print("❌ 未在列属性中找到 'RegulonsAUC'。请检查上一步的检查输出。")

if __name__ == "__main__":
    main()