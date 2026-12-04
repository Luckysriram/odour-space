# Teaching a graph network to smell (and where it still can't)

*Draft. Numbers are from `results/results_table.md` and `PLAN.md`.*

Smell is the sense we understand least. Two molecules that look almost identical can smell completely different, and two that share nothing structural can both smell of musk. I wanted to see how far a small, honest model gets on that problem: SMILES string in, 138 odour descriptors out, with a demo anyone can try.

## The data

I used the GoodScents + Leffingwell merge curated by the OpenPOM project: 4,983 molecules, each tagged with words like *fruity*, *sulfurous*, *musk* or *green*. After stripping salts and merging duplicates, 4,919 remain. Three things stood out early:

- **"odorless" is one of the labels**, and a few molecules are tagged both odorless and with a smell.
- **Synonyms are separate labels** (lily and muguet), and flavour words are mixed in with smell words.
- **45% of molecules have no ring.** In a scaffold split they all share the same empty scaffold, so they always land in training. The scaffold test set is therefore ring-containing molecules only. I kept that split and say so wherever I report it.

## Baselines first

Before any neural network, logistic regression on Morgan count fingerprints gets **0.853 macro ROC-AUC** on a random split and **0.741** on the scaffold split. Adding about 200 RDKit descriptors (size, polarity and the like) lifts it to **0.871 / 0.772**. That became the bar any graph network had to clear, on both splits.

## The graph network

Chemprop's directed message-passing network with default settings scored **0.848 / 0.761**, below the baseline. My own GINE network scored 0.875 / 0.765: level on random, still behind on scaffold.

What worked was tuning on the validation set only (depth 5, hidden size 600, dropout 0.2) and giving the network the same RDKit descriptors the baseline had. That model reaches **0.876 / 0.790**. It beats the baseline on ROC-AUC on every seed of both splits: about +0.005 on random and +0.019 on scaffold, where generalising to new ring systems matters. Precision-recall on the random split is a tie.

Per label, the gains are broad rather than concentrated. Chemprop wins on 76 of 125 scaffold labels. The clearest single win is **musk (+0.14 ROC on 50 test molecules)**, and the clearest loss is **odorless (−0.11)**. Many of the dramatic-looking per-label swings rest on 1–4 test molecules and are noise.

## Does it learn an "odour space"?

I took the network's internal 300-number representation of each molecule and asked a fair question. For each test molecule, do its 10 nearest training molecules smell like it? They do, slightly more often than with fingerprints (label overlap 0.216 vs 0.191; Tanimoto similarity 0.187). For muscone, Tanimoto similarity's top match is a small minty ketone, while the learned space returns other macrocyclic musks.

The representation does *not* bridge structurally different musks. Macrocyclic musks find macrocyclic musks; the other musk classes stay apart. Its odour space still looks a lot like a chemical space.

## The blind spot: mirror images

(R)-carvone smells of spearmint and (S)-carvone of caraway. They are mirror images, and the training data stores neither's stereochemistry, so the model *must* give them identical predictions. I collected 14 such enantiomer pairs from Leffingwell's *Chirality & Odour Perception* pages, checking every structure's R/S labels per atom with RDKit.

Could a model learn stereo if the data had it? I trained Chemprop on Leffingwell's own stereo-specific SMILES, once with stereo and once without. Overall accuracy didn't change (0.829 vs 0.830 ROC). On 50 stereoisomer pairs that smell different, the stereo-aware model got the assignment right 26 times and wrong 24, which is chance. With only a few dozen such pairs to learn from, there isn't enough signal. That's a negative result, and worth reporting.

## Try it

The demo shows the predicted descriptors, the molecules that smell most alike, and where a molecule sits on a 2D map of 4,919 known odorants. It runs on CPU in a single Docker container (`docker run -p 8000:8000 smell-api`).

## What I'd do next

- More stereo-resolved odour data. The model can't learn what the data doesn't contain.
- Merge synonym labels and separate taste from smell words.
- A grouping for acyclic molecules, so a scaffold-style test covers them too.
