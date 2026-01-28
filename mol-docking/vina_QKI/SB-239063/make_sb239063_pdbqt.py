from rdkit import Chem
from rdkit.Chem import AllChem
from meeko import MoleculePreparation, PDBQTWriterLegacy

# 直接用 PubChem 给的 SMILES（你文件里就有）
smiles = "COC1=NC=CC(=N1)C2=C(N=CN2C3CCC(CC3)O)C4=CC=C(C=C4)F"

mol = Chem.MolFromSmiles(smiles)
if mol is None:
    raise RuntimeError("SMILES 解析失败")

# 加显式氢（Meeko 必须）
mol = Chem.AddHs(mol)

# 生成 3D 构象
params = AllChem.ETKDGv3()
params.randomSeed = 0xF00D
ok = AllChem.EmbedMolecule(mol, params)
if ok != 0:
    raise RuntimeError("3D 构象生成失败（EmbedMolecule）")

# 简单几何优化（MMFF 优先，失败再 UFF）
try:
    AllChem.MMFFOptimizeMolecule(mol, maxIters=200)
except:
    AllChem.UFFOptimizeMolecule(mol, maxIters=200)

# （可选）先导出一个 PDB 让你在 PyMOL 看看结构是不是正常
Chem.MolToPDBFile(mol, "SB239063_rdkit3D.pdb")

# 生成 PDBQT
prep = MoleculePreparation()
setup = prep.prepare(mol)[0]

writer = PDBQTWriterLegacy()
pdbqt_str = writer.write_string(setup)[0]

with open("SB239063.pdbqt", "w") as f:
    f.write(pdbqt_str)

print("Wrote SB239063.pdbqt")
print("Also wrote SB239063_rdkit3D.pdb (for visual check)")

