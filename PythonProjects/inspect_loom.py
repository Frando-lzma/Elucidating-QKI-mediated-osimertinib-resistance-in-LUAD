import loompy as lp
import numpy as np
import os

# ==============================================================================
# 配置路径 (请确认文件名是否正确)
# ==============================================================================
loom_file = r"D:\user\Watermelon Sword\(important)biomessage\Osi-proteinandtranscript-combine-analysis\code\PythonProjects\pyscenic_output.loom"

def inspect_loom():
    print(f"🕵️‍♀️ 正在检查 Loom 文件: {os.path.basename(loom_file)}")
    
    if not os.path.exists(loom_file):
        print("❌ 文件不存在，请检查路径！")
        return

    # 连接 Loom 文件
    with lp.connect(loom_file, mode='r', validate=False) as ds:
        
        print("\n" + "="*50)
        print("📂 [行属性] (Row Attributes) - 这里通常存放 TF 名字")
        print("="*50)
        
        # 遍历所有的行属性键
        for key in ds.ra.keys():
            # 获取前 3 个值作为样本
            sample_values = ds.ra[key][:3]
            
            # 检查值的类型
            dtype = type(sample_values[0])
            
            print(f"🔑 属性名: '{key}'")
            print(f"   类型: {dtype}")
            print(f"   预览: {sample_values}")
            
            # 智能判断
            if isinstance(sample_values[0], str) and "(+)" in str(sample_values[0]):
                print("   ✅ 🟢 这看起来像是正确的 TF 名字！")
            elif isinstance(sample_values[0], (tuple, np.ndarray)) or str(sample_values[0]).startswith('('):
                print("   ❌ 🔴 这是二进制数据（就是那个错误的元组），不要用这个！")
            print("-" * 30)

        print("\n" + "="*50)
        print("📂 [列属性] (Column Attributes) - 这里存放细胞 ID")
        print("="*50)
        for key in ds.ca.keys():
            print(f"🔑 属性名: '{key}' | 预览: {ds.ca[key][:3]}")

if __name__ == "__main__":
    inspect_loom()