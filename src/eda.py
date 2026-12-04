import pandas as pd, numpy as np
from rdkit import Chem
df=pd.read_csv("data/curated_GS_LF_merged_4983.csv")
labels=[c for c in df.columns if c not in("nonStereoSMILES","descriptors")]
Y=df[labels].values
print("molecules",len(df),"labels",len(labels))
print("labels per molecule: mean %.2f median %d max %d"%(Y.sum(1).mean(),np.median(Y.sum(1)),Y.sum(1).max()))
freq=pd.Series(Y.sum(0),index=labels).sort_values(ascending=False)
print("top10",freq.head(10).to_dict())
print("bottom10",freq.tail(10).to_dict())
print("labels with <30 positives",(freq<30).sum(), " <20:",(freq<20).sum())
mols=[Chem.MolFromSmiles(s) for s in df.nonStereoSMILES]
print("unparseable",sum(m is None for m in mols))
ha=np.array([m.GetNumHeavyAtoms() for m in mols]);print("heavy atoms median %d range %d-%d"%(np.median(ha),ha.min(),ha.max()))
print("contain S:",np.mean([m.HasSubstructMatch(Chem.MolFromSmarts('[#16]')) for m in mols]).round(3))
print("any '@' in smiles:",df.nonStereoSMILES.str.contains('@').sum())
freq.to_csv("data/label_freq.csv")
