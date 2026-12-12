"""Phase 7, step 28: validation-only hyperparameter search for OpenPOM (src/pom_torch.py) and CheMeleon (Chemprop
fine-tuned from the CHEMELEON foundation model). Test data is not loaded until the final stage, after the choice is made.

Stages (each resumable: finished runs are skipped):
  search   config 0 (the recipe used so far) + N random configs from SPACE, one model each, on the validation sets of
           random_s0 and scaffold_s0.
  confirm  the top 3 configs by mean validation ROC-AUC, plus config 0, again on random_s1 and scaffold_s1
           (one-model validation scores move by a few thousandths between runs, so the choice uses 4 validation sets).
  final    the chosen config (best mean validation ROC-AUC over the 4 sets, PR-AUC breaks ties) as a 5-model ensemble
           on all 6 split/seeds, scored on test: results/<model>_tuned_<split>_s<seed>.json. Skipped if config 0 wins.
  summary  results/tuning/<model>.md and <model>_configs.csv (runs automatically after search and confirm too).

Usage: python src/tune.py {openpom,chemeleon} {search,confirm,final,summary} [--n 16] [--parallel 3]
Set CUDA_VISIBLE_DEVICES to pick the GPU."""
import argparse, glob, json, os, shutil, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
import threading
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from score_preds import macro

SPACE = {
    "openpom": {"lr": [3e-4, 5e-4, 1e-3, 2e-3], "p": [0.05, 0.12, 0.2, 0.3], "d": [64, 100, 150],
                "steps": [3, 5, 7], "ffn_hidden": [[256, 256], [392, 392], [512, 512], [768, 384]],
                "ffn_emb": [128, 256, 384], "weight_decay": [1e-6, 1e-5, 1e-4], "batch": [64, 128, 256]},
    "chemeleon": {"max_lr": [3e-4, 5e-4, 1e-3, 2e-3], "ffn_hidden_dim": [300, 600, 1200, 2048], "ffn_num_layers": [1, 2, 3],
                  "dropout": [0.0, 0.1, 0.2, 0.3], "batch_size": [32, 64, 128], "epochs": [30, 40, 60]},
    # no --freeze-encoder: Chemprop 2.3.1 allows it only with --checkpoint, not --from-foundation
}
DEFAULT = {"openpom": {},  # DEFAULT_HP in src/pom_torch.py
           "chemeleon": {"max_lr": 1e-3, "ffn_hidden_dim": 300, "ffn_num_layers": 1, "dropout": 0.0, "batch_size": 64,
                         "epochs": 40}}  # Chemprop's defaults, as run in phase 6 (40 epochs)
POM_EPOCHS = 62
# find the chemprop CLI next to this Python (a venv that is not activated, or a notebook kernel)
os.environ["PATH"] = os.path.dirname(sys.executable) + os.pathsep + os.environ.get("PATH", "")
ALONE = threading.Lock()  # a run that failed (usually out of memory beside others) is retried once with the GPU to itself
BUSY = threading.Semaphore(64)

def configs(model, n):
    rng = np.random.default_rng(28); out = [dict(DEFAULT[model])]; seen = {json.dumps(out[0], sort_keys=True)}
    while len(out) < n + 1:
        c = {k: v[rng.integers(len(v))] for k, v in SPACE[model].items()}
        c = {k: (v.item() if hasattr(v, "item") else v) for k, v in c.items()}
        if model == "openpom": c["edge_out"] = c["d"]  # readout width follows the message width
        key = json.dumps(c, sort_keys=True)
        if key not in seen: seen.add(key); out.append(c)
    return out

def chemprop_args(c):
    a = ["--epochs", str(c["epochs"]), "--init-lr", str(c["max_lr"] / 10), "--max-lr", str(c["max_lr"]),
         "--final-lr", str(c["max_lr"] / 10), "--ffn-hidden-dim", str(c["ffn_hidden_dim"]),
         "--ffn-num-layers", str(c["ffn_num_layers"]), "--dropout", str(c["dropout"]), "--batch-size", str(c["batch_size"]),
         "--from-foundation", "CHEMELEON", "--multi-hot-atom-featurizer-mode", "V2"]
    return a

def out_path(model, i, split, seed): return f"results/tuning/{model}_c{i}_{split}_s{seed}.json"

def run_one(model, i, c, split, seed, parallel=1):
    """One model trained on <split>_s<seed> train, scored on its validation set only; retried once alone if it fails."""
    dst = out_path(model, i, split, seed)
    if os.path.exists(dst): return
    with BUSY: _run_one(model, i, c, split, seed)
    if os.path.exists(dst): return
    print(f"{model} c{i} {split}_s{seed}: retrying alone", flush=True)
    with ALONE:
        for _ in range(parallel): BUSY.acquire()   # wait until the other runs have finished
        try: _run_one(model, i, c, split, seed)
        finally:
            for _ in range(parallel): BUSY.release()

def _run_one(model, i, c, split, seed):
    dst = out_path(model, i, split, seed)
    t0 = time.time(); os.makedirs("logs/tuning", exist_ok=True); log = open(f"logs/tuning/{model}_c{i}_{split}_s{seed}.log", "w")
    if model == "openpom":
        name = f"tune_openpom_c{i}"
        r = subprocess.run([sys.executable, "src/pom_torch.py", split, str(seed), "--models", "1", "--epochs", str(POM_EPOCHS),
                            "--name", name, "--val-only", "--hparams", json.dumps(c)], stdout=log, stderr=subprocess.STDOUT)
        src = f"results/tuning/{name}_{split}_s{seed}.json"
        if r.returncode or not os.path.exists(src): print(f"{model} c{i} {split}_s{seed} FAILED", flush=True); return
        res = json.load(open(src)); os.remove(src); shutil.rmtree(f"runs/{name}_{split}_s{seed}", ignore_errors=True)
        roc, pr, extra = res["val_macro_roc_auc"], res["val_macro_pr_auc"], {"best_epoch": res["best_epoch"]}
    else:
        P = f"data/splits/{split}_s{seed}"; out = f"runs/tuning/chemeleon_c{i}_{split}_s{seed}"; shutil.rmtree(out, ignore_errors=True)
        val = pd.read_csv(f"{P}_val.csv"); labels = [c_ for c_ in val.columns if c_ != "smiles"]
        # validation doubles as the "test" set Chemprop insists on, so test data is never read
        r = subprocess.run(["chemprop", "train", "--data-path", f"{P}_train.csv", f"{P}_val.csv", f"{P}_val.csv",
                            "--task-type", "classification", "--smiles-columns", "smiles", "--target-columns", *labels,
                            "--data-seed", str(seed), "--pytorch-seed", str(100 * seed), "--output-dir", out, *chemprop_args(c)],
                           stdout=log, stderr=subprocess.STDOUT)
        pv = f"{out}/val_preds.csv"
        if not r.returncode:
            r = subprocess.run(["chemprop", "predict", "--test-path", f"{P}_val.csv", "--smiles-columns", "smiles", "--model-paths", out,
                                "--preds-path", pv, "--multi-hot-atom-featurizer-mode", "V2"], stdout=log, stderr=subprocess.STDOUT)
        if r.returncode or not os.path.exists(pv): print(f"{model} c{i} {split}_s{seed} FAILED", flush=True); return
        p = pd.read_csv(pv); assert (p.smiles.values == val.smiles.values).all()
        roc, pr, _ = macro(val[labels].values, p[labels].values); shutil.rmtree(out, ignore_errors=True)
        extra = {}
    res = {"model": model, "config": i, "split": split, "seed": seed, "val_macro_roc_auc": roc, "val_macro_pr_auc": pr,
           "seconds": round(time.time() - t0), "hparams": c, **extra}
    json.dump(res, open(dst, "w"), indent=2)
    print(f"{model} c{i} {split}_s{seed}: val ROC {roc:.4f} PR {pr:.4f} ({res['seconds'] / 60:.0f} min)", flush=True)

def table(model):
    rows = [json.load(open(p)) for p in glob.glob(f"results/tuning/{model}_c*_s*.json")]
    if not rows: return None, None
    df = pd.DataFrame(rows); df["set"] = df.split + "_s" + df.seed.astype(str)
    roc = df.pivot_table(index="config", columns="set", values="val_macro_roc_auc")
    pr = df.pivot_table(index="config", columns="set", values="val_macro_pr_auc")
    s0 = [c for c in ("random_s0", "scaffold_s0") if c in roc]
    t = pd.DataFrame({"mean_roc_s0": roc[s0].mean(1), "mean_pr_s0": pr[s0].mean(1),
                      "n_sets": roc.notna().sum(1), "mean_roc_all": roc.mean(1), "mean_pr_all": pr.mean(1)})
    t = t.join(roc.add_prefix("roc_")).join(pr.add_prefix("pr_"))
    hp = df.drop_duplicates("config").set_index("config").hparams
    t["hparams"] = hp.map(lambda h: json.dumps(h, sort_keys=True))
    return t.sort_values("mean_roc_s0", ascending=False), hp

def chosen(model):
    t, hp = table(model)
    full = t[t.n_sets == t.n_sets.max()]
    best = full.sort_values(["mean_roc_all", "mean_pr_all"], ascending=False).index[0]
    return int(best), hp[best], t

def summary(model):
    t, _ = table(model)
    if t is None: return
    t.to_csv(f"results/tuning/{model}_configs.csv")
    i, c, _ = chosen(model); base = t.loc[0] if 0 in t.index else None
    md = [f"# Hyperparameter search: {model} (phase 7, step 28)", "",
          "One model per config, scored on validation sets only (test never loaded). `mean_roc_s0` = mean macro ROC-AUC over "
          "the random_s0 and scaffold_s0 validation sets; the top 3 and config 0 (the recipe used so far) were rerun on the "
          "seed-1 splits, and the choice is the best mean over all 4 (`mean_roc_all`).", "",
          f"Chosen: config {i} ({json.dumps(c, sort_keys=True)})."]
    if base is not None and i != 0 and t.loc[i, "n_sets"] == base.n_sets:
        md.append(f"Against config 0 on the same {int(base.n_sets)} validation sets: ROC {base.mean_roc_all:.4f} -> "
                  f"{t.loc[i, 'mean_roc_all']:.4f}, PR {base.mean_pr_all:.4f} -> {t.loc[i, 'mean_pr_all']:.4f}.")
    elif i == 0: md.append("Config 0 is still best: nothing to retrain.")
    md += ["", t.round(4).reset_index().to_markdown(index=False)]
    open(f"results/tuning/{model}.md", "w").write("\n".join(md) + "\n"); print("\n".join(md[:7]))

def final(model, parallel):
    i, c, _ = chosen(model)
    if i == 0: print(f"{model}: config 0 (current recipe) is best on validation; no final run"); return
    json.dump({"config": i, "hparams": c}, open(f"results/tuning/{model}_chosen.json", "w"), indent=2)
    name = f"{model}_tuned"
    for seed in (0, 1, 2):
        for split in ("scaffold", "random"):
            if os.path.exists(f"results/{name}_{split}_s{seed}.json"): continue
            t0 = time.time()
            if model == "openpom":
                cmd = [sys.executable, "src/pom_torch.py", split, str(seed), "--models", "5", "--epochs", str(POM_EPOCHS),
                       "--parallel", str(parallel), "--save-models", "--name", name, "--hparams", json.dumps(c)]
                r = subprocess.run(cmd, stdout=open(f"logs/tuning/{name}_{split}_s{seed}.log", "w"), stderr=subprocess.STDOUT)
            else:
                env = dict(os.environ, EPOCHS=str(c["epochs"]), ENSEMBLE="5", PARALLEL=str(parallel), VAL_PREDS="1", NAME=name,
                           PREDICT_EXTRA="--multi-hot-atom-featurizer-mode V2")
                extra = [a for a in chemprop_args(c)]; extra = extra[2:]  # drop --epochs (set by EPOCHS)
                r = subprocess.run(["bash", "src/chemprop_members.sh", split, str(seed), *extra], env=env,
                                   stdout=open(f"logs/tuning/{name}_{split}_s{seed}.log", "w"), stderr=subprocess.STDOUT)
            ok = os.path.exists(f"results/{name}_{split}_s{seed}.json")
            print(f"{name} {split}_s{seed}: {'done' if ok else 'FAILED'} in {(time.time() - t0) / 60:.0f} min", flush=True)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("model", choices=list(SPACE)); ap.add_argument("stage", choices=["search", "confirm", "final", "summary"])
    ap.add_argument("--n", type=int, default=16, help="random configs besides config 0"); ap.add_argument("--parallel", type=int, default=3)
    a = ap.parse_args(); os.makedirs("results/tuning", exist_ok=True); os.makedirs("logs/tuning", exist_ok=True)
    cfgs = configs(a.model, a.n)
    if a.stage == "search":
        jobs = [(i, c, split, 0) for i, c in enumerate(cfgs) for split in ("random", "scaffold")]
    elif a.stage == "confirm":
        t, hp = table(a.model)
        if t is None: sys.exit("no search results yet: run the search stage first")
        top = [i for i in t.index if i != 0][:3] + [0]
        jobs = [(i, hp[i], split, 1) for i in top for split in ("random", "scaffold")]
    elif a.stage == "final": return final(a.model, a.parallel)
    else: return summary(a.model)
    global BUSY; BUSY = threading.Semaphore(a.parallel)
    with ThreadPoolExecutor(a.parallel) as ex: list(ex.map(lambda j: run_one(a.model, *j, parallel=a.parallel), jobs))
    summary(a.model)

if __name__ == "__main__":
    main()
