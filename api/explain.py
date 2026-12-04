"""Atom attributions for the Chemprop ensemble (phase 6, step 21): which atoms push a label's prediction up or down.
Method: integrated gradients on the label's logit, from an all-zero graph (no atom or bond features) to the molecule,
with the RDKit descriptors held fixed, averaged over the ensemble. A directed bond's attribution is split between
its two atoms. By construction the atom scores sum to logit(molecule) - logit(zero graph): the part of the prediction
that comes from the graph. The rest comes from the whole-molecule descriptors and isn't assigned to atoms.
Checked in src/attribution.py (does the top atom sit on the group chemists would name; does deleting top atoms change
the prediction more than deleting random atoms)."""
import numpy as np, torch
from rdkit import Chem

def _logit(model, bmg, V_d, X_d, j):
    return model.predictor.ffn(model.fingerprint(bmg, V_d, X_d))[:, j]

def integrated_gradients(models, batch_fn, smiles, j, steps=32):
    """Returns (atom scores [n_atoms], logit of molecule, logit of zero graph), ensemble means."""
    bmg, V_d, X_d = batch_fn([smiles] * steps)
    n_atoms, n_edges = len(bmg.V) // steps, len(bmg.E) // steps
    alphas = (torch.arange(steps, dtype=torch.float32) + 0.5) / steps  # midpoint rule
    V0, E0 = bmg.V.clone(), bmg.E.clone()
    src = bmg.edge_index[0, :n_edges].numpy(); dst = bmg.edge_index[1, :n_edges].numpy()
    scores, full, empty = np.zeros(n_atoms), 0.0, 0.0
    for m in models:
        V = (V0 * alphas.repeat_interleave(n_atoms)[:, None]).requires_grad_(True)
        E = (E0 * alphas.repeat_interleave(n_edges)[:, None]).requires_grad_(True)
        bmg.V, bmg.E = V, E
        out = _logit(m, bmg, V_d, X_d, j)
        gV, gE = torch.autograd.grad(out.sum(), (V, E))
        a_v = (gV.reshape(steps, n_atoms, -1).mean(0) * V0[:n_atoms]).sum(1).numpy()
        a_e = (gE.reshape(steps, n_edges, -1).mean(0) * E0[:n_edges]).sum(1).numpy()
        np.add.at(a_v, src, a_e / 2); np.add.at(a_v, dst, a_e / 2)
        scores += a_v
        with torch.no_grad():
            one, _, Xd1 = batch_fn([smiles])
            full += float(_logit(m, one, None, Xd1, j)[0])
            one.V = torch.zeros_like(one.V); one.E = torch.zeros_like(one.E)
            empty += float(_logit(m, one, None, Xd1, j)[0])
    k = len(models)
    return scores / k, full / k, empty / k

def draw(smiles, scores, size=300, dark=False, png=False):
    """SVG with atoms shaded by attribution: blue = raises the label, orange = lowers it (diverging, grey-free midpoint
    is simply no highlight). Colour strength is relative to the largest |score| in this molecule."""
    from rdkit.Chem.Draw import rdMolDraw2D
    mol = Chem.MolFromSmiles(smiles)
    top = max(float(np.abs(scores).max()), 1e-9)
    pos, neg = ((0x25, 0x7d, 0xe0), (0xf4, 0x72, 0x30)) if not dark else ((0x33, 0x8c, 0xed), (0xe7, 0x66, 0x24))
    bg = (0x1f, 0x1f, 0x1f) if dark else (0xff, 0xff, 0xff)
    cols, radii = {}, {}
    for i, s in enumerate(scores):
        w = abs(float(s)) / top
        if w < 0.1: continue
        c = pos if s > 0 else neg
        cols[i] = tuple((bg[k] + (c[k] - bg[k]) * w) / 255 for k in range(3)); radii[i] = 0.3 + 0.2 * w
    d = rdMolDraw2D.MolDraw2DCairo(size, size) if png else rdMolDraw2D.MolDraw2DSVG(size, size)
    if dark: rdMolDraw2D.SetDarkMode(d.drawOptions())
    d.drawOptions().clearBackground = png
    d.DrawMolecule(mol, highlightAtoms=list(cols), highlightAtomColors=cols, highlightAtomRadii=radii, highlightBonds=[])
    d.FinishDrawing()
    return d.GetDrawingText()

def delete_atom(smiles, i):
    """The molecule with atom i removed (neighbours get hydrogens), as SMILES; None if RDKit can't make it valid.
    Aromatic rings are kekulised first, so removing a ring atom leaves a conjugated chain."""
    mol = Chem.MolFromSmiles(smiles); Chem.Kekulize(mol, clearAromaticFlags=True)
    rw = Chem.RWMol(mol)
    for a in rw.GetAtoms(): a.SetNoImplicit(False); a.SetNumExplicitHs(0)
    rw.RemoveAtom(i)
    if rw.GetNumAtoms() == 0: return None
    try:
        m = rw.GetMol(); Chem.SanitizeMol(m); return Chem.MolToSmiles(m)
    except Exception:
        return None

def occlusion(predict_logits, smiles, j):
    """Atom i's score = logit(molecule) - logit(molecule without atom i), with descriptors recomputed, so it covers
    everything the model uses. predict_logits(list of SMILES) -> (n, labels) ensemble-mean logits.
    Atoms whose deletion RDKit can't sanitise get 0 (reported in the second return value)."""
    n = Chem.MolFromSmiles(smiles).GetNumAtoms()
    variants = [delete_atom(smiles, i) for i in range(n)]
    ok = [i for i, v in enumerate(variants) if v]
    L = predict_logits([smiles] + [variants[i] for i in ok])[:, j]
    scores = np.zeros(n); scores[ok] = L[0] - L[1:]
    return scores, [i for i in range(n) if i not in ok]
