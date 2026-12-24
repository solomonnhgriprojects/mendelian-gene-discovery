"""Refit the reduced ensembles for Figure 4 from derived P90 training bins."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from models.fit import BinnedGBM, combine, scalar_exp, order
from prepare_bins import ROOT, COLUMNS, predictors
from refit import validate


def fit(x, y, depth, seed):
    m = BinnedGBM(n_estimators=300 if depth == 4 else 400, max_depth=depth,
                  learning_rate=.05 if depth == 4 else .03, random_state=seed,
                  colsample=.5, neg_rate=.25, min_samples_leaf=20 if depth == 4 else 30)
    m.exp_function = scalar_exp
    return m.fit(x, y)


def metrics(y, scores):
    d = y[order(scores)].astype(int)
    return np.array([roc_auc_score(y, scores),
                     (d * d.cumsum() / np.arange(1, len(y)+1)).sum() / d.sum()])


def permute(data, targets):
    x, y, test, event = (data[k] for k in ("train", "outcome", "test", "event"))
    models = [fit(x, y, 4, 0), fit(x, y, 5, 2)]
    # Cache contributions of trees that cannot depend on the permuted columns.
    cached = [[(set(t[0]), m._tree_predict(t, test)) for t in m.trees] for m in models]

    def score(columns=(), permutation=None):
        b = test
        if columns:
            b = test.copy()
            b[:, columns] = test[permutation][:, columns]
        raw = []
        for model, cache in zip(models, cached):
            margin = np.full(len(test), model.base)
            for tree, (features, old) in zip(model.trees, cache):
                margin += old if features.isdisjoint(columns) else model._tree_predict(tree, b)
            raw.append(margin)
        return metrics(event, combine(raw))

    base = score()
    print("Permutation baseline AUROC", base[0], flush=True)
    rng = np.random.RandomState(0)
    for name, expected in targets["groups"].items():
        cols = [j for j, r in enumerate(predictors) if r["Group"] == name]
        drops = np.mean([base-score(cols, rng.permutation(len(test))) for _ in range(3)], axis=0)
        yield ["group", name, len(cols), *drops, *expected]
    counts = np.bincount(np.concatenate([tree[0][tree[0] >= 0] for m in models for tree in m.trees]),
                         minlength=len(COLUMNS))
    # Use the published selection at a possible split-count tie.
    for name, (splits, expected) in targets["singles"].items():
        j = COLUMNS.index(name)
        if counts[j] != splits or splits < np.sort(counts)[-40]:
            raise ArithmeticError(f"Split-count difference for {name}")
        rng = np.random.RandomState(1000+j)
        drop = np.mean([base[0]-score([j], rng.permutation(len(test)))[0] for _ in range(2)])
        yield ["individual", name, 1, drop, None, expected, None]


def ablate(data, targets, subset):
    for i, (design, group, width, auc, ap) in enumerate(targets["ablations"]):
        if subset and i not in subset:
            continue
        in_group = np.array([(r["Attention"] == "Yes" if group == "Research attention"
                              else r["Group"] == group) for r in predictors])
        mask = in_group if design == "Use alone" else ~in_group
        if mask.sum() != width:
            raise ValueError(f"Check the feature group {group}")
        tr, te = data["train"][:, mask], data["test"][:, mask]
        scores = [fit(tr, data["outcome"], 4, seed).decision_function(te) for seed in (0, 1)]
        yield [design, group, width, *metrics(data["event"], np.mean(scores, axis=0)), auc, ap]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bins", required=True, type=Path, help="Approved directory containing P90.npz")
    p.add_argument("--task", required=True, choices=["permute", "ablate"])
    p.add_argument("--rows", nargs="+", type=int, help="Zero-based ablation indices 0 through 37")
    p.add_argument("--out", required=True, type=Path, help="New TSV outside the repository")
    args = p.parse_args()
    if args.out.resolve().is_relative_to(ROOT):
        p.error("Choose a new file outside the repository")
    targets = json.loads((ROOT / "data/importance.json").read_text())
    if args.rows and (args.task != "ablate" or any(i not in range(len(targets["ablations"])) for i in args.rows)):
        p.error("Invalid selection. Use --rows only for ablations.")
    with np.load(args.bins / "P90.npz", allow_pickle=False) as pck:
        arrays = {key: pck[key] for key in pck.files}
    validate(arrays, json.loads((ROOT / "data/targets.json").read_text())["P90"])
    perm = args.task == "permute"
    rows = permute(arrays, targets) if perm else ablate(arrays, targets, args.rows)
    names = ("AUROC_drop", "AP_drop") if perm else ("AUROC", "AP")
    failed = 0
    with args.out.open("x", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, delimiter="\t", lineterminator="\n")
        writer.writerow(["design", "name", "columns", *names, *("expected_"+s for s in names), "matches"])
        for row in rows:
            ok = all(v is None or abs(v-w) <= 1e-10 for v, w in zip(row[3:5], row[5:]))
            failed += int(not ok)
            print("PASS" if ok else "DIFFERS", row[0], row[1], row[3], flush=True)
            writer.writerow([*row, ok])
            f.flush()
    raise SystemExit(int(failed > 0))
