# Odour Space

[Quick start](#quick-start) · [Demo](#explore-the-demo) · [Command line](#command-line) · [API](#api) · [Evaluation](#evaluation) · [Reproduce the research](#reproduce-the-research)

**Predict how a molecule might smell from its structure.** Odour Space assigns probabilities to 138 odour descriptors, maps molecules by their predicted scent, and helps you find similar smells across different chemical structures.

For example, the model's three strongest predictions for **vanillin** are **vanilla (92%)**, **sweet (90%)**, and **phenolic (68%)**. A molecule can carry several descriptors, so the percentages can add up to more than 100%.

![Smell predictor demo showing a molecular structure, predicted odour descriptors, nearest neighbours and the interactive odour map](docs/demo.gif)

## Quick start

The repository includes the trained [model checkpoints](api/models/) and catalogue assets. You can run predictions on a CPU without training a model or downloading the research datasets.

### Docker

From the repository root, run

```bash
docker build -t odour-space .
docker run --rm -v odour-feedback:/var/lib/odour-space -p 127.0.0.1:8000:8000 odour-space
```

Open the [interactive demo](http://127.0.0.1:8000/) or the [API documentation](http://127.0.0.1:8000/docs).

### Python

Use Python 3.11 or 3.12 in an activated virtual environment. The editable install provides both the web app and the `smell` command.

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e .
smell predict "COc1cc(C=O)ccc1O" -k 3
python -m uvicorn api.app:app --port 8000
```

For standalone CPU inference without PyTorch, see the [ONNX guide](docs/onnx.md). It covers exporting the model, checking prediction parity and building a portable archive.

## Explore the demo

| Goal | How to try it |
| --- | --- |
| Identify a scent | Paste a SMILES string, search by name, or draw a molecule. Inspect the predicted descriptors, odour families and estimated intensity and pleasantness. |
| Explain a prediction | Click a descriptor to see how removing individual atoms changes its score. |
| Assess uncertainty | Expand **Training matches and model votes** to see each model’s first choice and inspect the three closest other training structures. |
| Find alternatives | Explore the map of 4,919 molecules. Compare nearest neighbours with structurally different candidates that share odour labels. |
| Search by smell | Include `woody, amber` and exclude `smoky`. Recorded matches appear before model suggestions. |
| Compare molecules | Add up to three structures to the comparison table. Download a PDF or PNG report for the selected molecule. |
| Explore edits | Select ethyl butyrate, choose **More** fruity and **Less** green, then click **Find edits**. Inspect the highlighted atom and the change in each probability. |
| Check ingredient references | Try vanillin or benzaldehyde. Follow the compound link under **Ingredient references** to see its ChEBI record. |
| Flag a wrong prediction | Choose a descriptor and indicate whether its predicted probability is too high or too low. All 138 descriptors are available. |

**Privacy.** Name searches send the entered name to [PubChem](https://pubchem.ncbi.nlm.nih.gov/) through the server. Check the returned structure and compound ID for ambiguous names. SMILES and drawing inputs work offline with a local installation.

**Feedback.** Selecting **Send for review** stores the structure and flag on the server. Avoid submitting confidential structures to a shared server. Operators can inspect pending flags with `python -m api.feedback list`. The model never learns from submissions automatically. See the [review and retraining guide](results/phase8/feedback.md).

<details>
<summary>Drawing, comparisons and edit controls</summary>

The sketcher supports neutral C, N, O, S, P, F, Cl, Br and I atoms with implicit hydrogens. Tap to extend a chain, select an atom to branch, or drag between atoms to close a ring. Use SMILES for charged structures.

Comparison rows combine the top five descriptors from each molecule. Every cell uses the corresponding score from the full 138-label profile. Reloading the page clears the comparison.

To compare a proposed edit with the original, add the original to the comparison before choosing **View prediction**. The search evaluates up to 32 unique edits and requires every requested direction to improve by at least 0.1 percentage point. Small changes may reflect model noise. See the [edit rules and evaluation](results/phase8/edits.md).

</details>

## Command line

The CLI loads the checkpoints directly. Single-molecule commands write JSON to standard output.

```bash
# Predict five descriptors for ethyl acetate
smell predict "CCOC(=O)C" -k 5

# Find three neighbours of propanethiol
smell similar "CCCS" -k 3

# Score a CSV and include all 138 probabilities
smell predict molecules.csv --probabilities -o predictions.csv
```

<details>
<summary>CSV format, limits and exit codes</summary>

Supply a UTF-8 CSV with a `smiles` column, or use `-` to read CSV from standard input. Each batch accepts up to 5,000 rows and 2 MB. Invalid molecules keep their row and receive an error message. The `-o` option refuses to overwrite an existing file.

```csv
smiles
COc1cc(C=O)ccc1O
CCOC(=O)C
CCCS
```

The output starts with these columns, in order. The optional `--probabilities` flag appends one column per descriptor.

```csv
input,smiles,error,in_dataset,known_labels,likely_labels,top_5,top_families,max_train_similarity,novelty
```

| Exit code | Meaning |
| --- | --- |
| 0 | Processing completed. Check individual rows for errors. |
| 1 | File or runtime failure |
| 2 | Invalid arguments, invalid single SMILES or rejected batch |

</details>

## API

With the server running, request the three highest-scoring descriptors for vanillin.

```bash
curl -s http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"smiles":"COc1cc(C=O)ccc1O","top_k":3}'
```

The response includes descriptor probabilities, ranked [odour families](data/label_taxonomy.csv), training-set similarity, panel estimates and any recorded catalogue labels. The `in_dataset` field indicates catalogue membership. The model trained on 3,935 of the 4,919 catalogue molecules.

<details>
<summary>Endpoint reference and request examples</summary>

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/` | Interactive demo |
| GET | `/health` | Active model, version, metrics, label vocabulary and available features |
| POST | `/predict` | Predict a single molecule from `smiles` and optional `top_k` |
| POST | `/feedback` | Submit `smiles`, `model`, `label` and `issue` (`too_high` or `too_low`) for manual review |
| GET | `/ingredients` | Look up ChEBI flavouring and fragrance roles for `smiles` without running a prediction |
| POST | `/predict_csv` | Score a CSV body, optionally with `?probabilities=true` |
| GET | `/resolve` | Resolve a name to a PubChem title, CID and SMILES |
| POST | `/sketch` | Validate a drawing and return canonical SMILES |
| GET | `/depict` | Render SVG with optional atom highlighting |
| GET | `/explain` | Show the effect of deleting each atom on one descriptor |
| GET | `/neighbours` | Retrieve neighbours in the learned embedding |
| GET | `/substitutes` | Rank odour matches below a structural similarity limit |
| GET | `/search` | Search by included and excluded descriptors |
| GET | `/map` | Retrieve 2D UMAP coordinates and recorded label memberships |
| POST | `/edits` | Rank single edits with the four-ensemble blend |
| GET | `/report/{fmt}` | Download a single prediction as `pdf` or `png` |

```bash
curl -s 'http://127.0.0.1:8000/search?include=woody,amber&exclude=smoky&k=5'

curl -s http://127.0.0.1:8000/edits \
  -H "Content-Type: application/json" \
  -d '{"smiles":"CCCC(=O)OCC","more":["fruity"],"less":["green"],"k":5}'

curl -s 'http://127.0.0.1:8000/predict_csv?probabilities=true' \
  -H "Content-Type: text/csv" --data-binary @molecules.csv -o predictions.csv
```

In `/predict`, read `confidence.summary` for a plain-language assessment. The `confidence.neighbours` list uses structural similarity to training examples. The separate `/neighbours` endpoint searches the full catalogue by predicted odour representation. On the 492-molecule test set, the leading descriptor matched a recorded label in 79% of unanimous cases and 63% of other cases. [How to interpret the votes](results/phase8/uncertainty.md)

The `ingredients` field in `/predict` uses the same offline lookup as `/ingredients`. Only a full Standard InChIKey match on the submitted structure returns roles. The [ChEBI snapshot](results/phase8/ingredients.md) is incomplete and does not establish safety or regulatory approval.

The edits endpoint accepts up to three descriptors per direction and returns up to ten candidates. A delta of `-0.05` means a decrease of five percentage points. Pass the returned zero-based `site` and product SMILES to `/depict` to highlight the change.

See the [interactive schemas](http://127.0.0.1:8000/docs) for all parameters and the [FastAPI implementation](api/app.py) for response details.

</details>

## Model and data

The [OpenPOM dataset](https://github.com/ARY2260/openpom/blob/main/openpom/data/curated_datasets/curated_GS_LF_merged_4983.csv) combines 4,983 GoodScents and Leffingwell records. [Preprocessing](src/splits.py) keeps the largest fragment, merges duplicate structures and combines their positive labels. This leaves **4,919 unique structures** with **138 descriptors** across **20 odour families** and a set of general terms.

The default predictor averages five networks within each model family, then combines their probabilities using [validation-selected weights](api/models/blend.json).

| Model family | Weight | Features |
| --- | ---: | --- |
| CheMeleon | 50% | Fine-tuned pretrained molecular graph model |
| Chemprop with 3D shape | 30% | Molecular graph, RDKit descriptors and 23 conformer-derived features |
| Chemprop | 10% | Molecular graph and RDKit descriptors clipped to ±5 standard deviations |
| OpenPOM | 10% | [PyTorch implementation](src/pom_torch.py) with atom and bond features |

A [Platt calibration](results/confidence_blend.md) fitted on validation data adjusts the probabilities while preserving their ranking. The odour map and nearest-neighbour search use a Chemprop embedding.

## Evaluation

The rows below answer different questions. The deployed model and the five-fold baseline use different test protocols and cannot be compared directly.

| Experiment | Macro ROC-AUC | Macro average precision | Test coverage |
| --- | ---: | ---: | --- |
| [Deployed blend, CPU rerun](results/phase8/onnx.json) | 0.8861 | 0.3942 | 492 molecules, random split, seed 0 |
| [Blend with weights selected per run](results/blend.md), random | 0.8903 | 0.3886 | Mean of three historical runs |
| [Blend with weights selected per run](results/blend.md), scaffold | 0.8053 | 0.2120 | Mean of three historical runs |
| [Morgan logistic regression](results/phase8/README.md), five-fold scaffold | 0.7726 | 0.1901 | 2,728 distinct ring-containing molecules |

**How to read the benchmarks.** The original scaffold test sets shared 480 of 492 molecules pairwise. The deployed blend also pooled validation across runs, so some test molecules influenced weight selection in other runs. The newer five-fold benchmark holds out each ring-containing molecule once and keeps whole scaffolds together. Neural ensemble retraining on these folds is pending.

### What the experiments show

- **Human perception.** On 40 Dravnieks molecules outside the training set, mean Spearman correlation across 87 mapped labels was 0.368. The 95% bootstrap interval was 0.306–0.413. [Panel evaluation](results/phase8/README.md)
- **Smell search.** For single-descriptor queries on held-out molecules, 44.9% of the top ten results carried the requested label, against a 3.6% base rate. [Search benchmark](results/smell_search.md)
- **Molecular edits.** Across 148 eligible catalogue cases, the top-ranked edit carried the requested label 66.2% of the time, compared with 46.8% for uniform selection. [Selection criteria](results/phase8/edits.md)
- **Mixtures.** Across 151,022 binary pairs, averaging component profiles gave higher macro average precision than pair regression (0.184 vs 0.142). Pair regression more often ranked a recorded descriptor first. [Offline mixture study](results/phase8/mixtures/README.md)
- **ONNX parity.** Across 67,896 outputs, the largest absolute probability difference between PyTorch and ONNX Runtime was 1.79 × 10⁻⁷. [Runtime benchmark](results/phase8/onnx.json)

### Limitations

- The model ignores stereochemistry. Mirror-image forms of carvone receive identical predictions even though they can smell different. [Stereo experiment](results/stereo_experiment.md)
- Catalogue annotations are incomplete. A missing label can mean the source never recorded that descriptor. [Missing-label analysis](results/masked_labels.md)
- Confidence falls for unfamiliar structures. Below a maximum training-set Tanimoto similarity of 0.5, predictions of at least 50% averaged 67.3% probability and matched recorded labels 52.4% of the time. [Calibration audit](results/confidence_blend.md)
- The live app predicts individual molecules. Intensity and pleasantness are approximate [panel estimates](results/keller_eval.md). Predictions and suggested edits do not establish experimental feasibility, safety or regulatory status.

## Reproduce the research

After the Python installation above, install the research dependencies and run the tests.

```bash
python -m pip install -r requirements.txt
python -m pytest tests -q
```

<details>
<summary>Prepare the original dataset and run the baselines</summary>

Run from the repository root. The split script writes the historical random and scaffold partitions under `data/splits/`.

```bash
curl -fL -o data/curated_GS_LF_merged_4983.csv \
  https://raw.githubusercontent.com/ARY2260/openpom/main/openpom/data/curated_datasets/curated_GS_LF_merged_4983.csv
python src/eda.py
python src/splits.py
python src/explore.py
python src/baseline.py --split random --seed 0
python src/baseline.py --split scaffold --seed 0
python src/results_table.py
```

For the newer benchmark, follow the [five-fold protocol](results/phase8/README.md). It uses the shipped catalogue and verifies external inputs against pinned checksums.

```bash
python src/phase8_inputs.py
python src/phase8.py
python src/phase8_reserve.py
python src/phase8_panel.py
```

</details>

<details>
<summary>Training, analysis and model packaging</summary>

The [experiment log](PLAN.md) records the training recipes and data requirements. Some experiments require external datasets, additional packages or saved checkpoints. Run training in a separate checkout if you want to preserve the bundled predictions and model files.

| Task | Entry points |
| --- | --- |
| Baselines and feature ablations | [Fingerprint models](src/baseline.py) · [Ablations](src/ablate.py) · [Per-label comparisons](src/per_label_compare.py) |
| Graph networks | [Chemprop ensemble](src/chemprop_members.sh) · [PyG MPNN](src/mpnn.py) · [OpenPOM](src/pom_torch.py) · [GPU notebooks](colab/) |
| Model selection | [Hyperparameter tuning](src/tune.py) · [Blend selection](src/blend.py) · [Historical results](results/results_table.md) |
| Interpretation | [Embeddings](src/embed.py) · [Atom attribution](src/attribution.py) · [Calibration](src/confidence.py) · [Label taxonomy](src/label_cleanup.py) |
| Evaluation | [Mixtures](src/mixtures.py) · [Directed edits](src/evaluate_edits.py) · [Independent panel](src/dravnieks_eval.py) |
| Packaging | [Chemprop](api/build_chemprop_assets.py) · [OpenPOM](api/build_openpom_models.py) · [Full blend](api/build_blend.py) · [Search index](api/build_search_assets.py) |

For a resumable Chemprop experiment on the original scaffold split, run in Bash

```bash
NAME=chemprop_example FEATURIZER=rdkit_2d bash src/chemprop_members.sh scaffold 0 \
  --depth 5 --message-hidden-dim 600 --dropout 0.2
```

The API defaults to `MODEL_KIND=auto`. Set `MODEL_KIND=blend` to require the full model. The alternatives are `combined`, `chemprop` and `logreg`. The logistic baseline requires `python api/train_and_save.py` after creating the original splits. Feature availability varies by backend. The bundled confidence statistics describe the full blend.

</details>

<details>
<summary>Optional public hosting with Cloudflare Tunnel</summary>

The [quick tunnel configuration](deploy/docker-compose.quick.yml) exposes the app at a temporary public HTTPS address. Use it only when you intend to share the service publicly.

```bash
docker compose -f deploy/docker-compose.quick.yml up -d --build
docker compose -f deploy/docker-compose.quick.yml logs tunnel
```

Look for the `trycloudflare.com` URL in the logs once the API is healthy. Stop the demo with `docker compose -f deploy/docker-compose.quick.yml down`.

For a stable hostname, create a named tunnel, copy [the environment template](deploy/.env.example) to `deploy/.env`, and set `TUNNEL_TOKEN` locally. Route your public hostname to `http://api:8000` and start the [named tunnel configuration](deploy/docker-compose.yml).

```bash
docker compose -f deploy/docker-compose.yml up -d --build
```

Keep the tunnel token out of version control.

</details>
