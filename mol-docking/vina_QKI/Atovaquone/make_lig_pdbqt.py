from rdkit import Chem
from rdkit.Chem import AllChem
from meeko import MoleculePreparation
from meeko import PDBQTWriterLegacy  # 兼容写出器

in_sdf = "Atovaquone.sdf"
out_pdbqt = "LIG.pdbqt"

# 读入分子
suppl = Chem.SDMolSupplier(in_sdf, removeHs=False)
mol = suppl[0] if suppl and len(suppl) > 0 else None
if mol is None:
    raise RuntimeError(f"RDKit 读取失败：{in_sdf} 无效/为空")

# 转为显式氢（Meeko需要）
mol = Chem.AddHs(mol, addCoords=True)

# 确保有3D构象
if mol.GetNumConformers() == 0:
    AllChem.EmbedMolecule(mol, AllChem.ETKDGv3())
    AllChem.UFFOptimizeMolecule(mol, maxIters=200)

# Meeko 准备
prep = MoleculePreparation()
setup = prep.prepare(mol)[0]

# 写出 PDBQT（兼容方式）
pdbqt_str, is_ok, err = PDBQTWriterLegacy.write_string(setup)
if not is_ok:
    raise RuntimeError(f"PDBQT 写出失败: {err}")

with open(out_pdbqt, "w") as f:
    f.write(pdbqt_str)

print("Wrote", out_pdbqt)
