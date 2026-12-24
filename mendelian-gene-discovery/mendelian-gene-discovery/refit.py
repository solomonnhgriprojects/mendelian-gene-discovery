"""Train the first-report models from scratch using synthetic or authorized data."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
from prepare_bins import ROOT, ORIGINS, MATCH, COLUMNS, assign_folds, build, prepare
from models.fit import refit, numeric_check, evaluate, digest, order


def demo():
    """Invent four aligned intervals and simulate missing values. No human data."""
    rng = np.random.default_rng(4621)
    base = rng.normal(size=(1450, 276)).astype(np.float32)
    base[rng.random(base.shape) < .05] = np.nan
    keys = np.arange(len(base))
    prior = rng.random(len(base)) < .18
    blocks = []
    for i in range(4):
        x = base.copy()
        x[:, COLUMNS.index("dis_known")] = prior
        x[:, -1] = rng.normal(size=len(keys))
        y = (rng.random(len(x)) < 1 / (1 + np.exp(3 - np.nan_to_num(x[:, 6])))).astype(int)
        block = x[~prior], y[~prior], keys[~prior]
        if i == 3:
            return build(blocks, block, (x, y, keys))
        blocks.append(block)
        prior |= y.astype(bool)


def validate(data, expected=None):
    n, m, a = (len(data[k]) for k in ("outcome", "event", "prior"))
    shapes = dict(train=(n, 276), outcome=(n,), test=(m, 276), event=(m,), prior=(a,))
    shapes.update({f"fold{k}": (a, 241) for k in range(4)})
    if set(data) != set(shapes) or m != a - int(data["prior"].sum()):
        raise ValueError("Invalid bin pack or candidate count")
    for name, shape in shapes.items():
        v = data[name]
        if v.dtype != np.uint8 or v.shape != shape or v.max() > (1 if len(shape) == 1 else 63):
            raise ValueError(f"Invalid shape, data type or values for {name}")
        if expected and digest(v, "u1") != expected["inputs"][name]:
            raise ValueError(f"Different input for {name}. Check the release and origin.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--demo", action="store_true", help="Small synthetic example with four trees per fit")
    src.add_argument("--bins", type=Path, help="Folder of approved study training arrays")
    src.add_argument("--source", type=Path, help="Private v2.6 ZIP or model_inputs_npz directory")
    p.add_argument("--origin", default="P90", choices=(*ORIGINS, "all"))
    p.add_argument("--model", default="all", choices=("all", "full", "matched", "temporal", "static"))
    p.add_argument("--native", action="store_true", help="Use local NumPy exp as a sensitivity run")
    p.add_argument("--out", type=Path, help="Write scores with row positions and outcomes to a new directory")
    p.add_argument("--new-cohort", action="store_true",
                   help="Use your own comparable study inputs without matching published fingerprints")
    args = p.parse_args()
    if args.new_cohort and args.demo:
        p.error("Choose the demo or a new cohort.")
    if args.new_cohort:
        print("Independent cohort. Study reference comparisons are disabled.")
    if args.demo and args.origin != "P90":
        p.error("The synthetic example has a single evaluation interval.")
    if args.out:
        if args.out.resolve().is_relative_to(ROOT):
            p.error("Choose a new output directory outside the repository")
        args.out.mkdir(parents=True, exist_ok=False)
    if not (args.native or args.demo) and args.model != "full":
        numeric_check()
    if args.demo:
        print("SYNTHETIC DEMONSTRATION. Four trees per fit. No study estimates.")
    if args.native:
        print("Sensitivity run. Native exponential results may differ across systems.")
    expected = json.loads((ROOT / "data/targets.json").read_text())
    different = False
    for origin in (ORIGINS if args.origin == "all" else [args.origin]):
        target = None if args.demo or args.new_cohort else expected[origin]
        if args.demo:
            arrays, origin = demo(), "synthetic"
        elif args.bins:
            with np.load(args.bins / f"{origin}.npz", allow_pickle=False) as pck:
                arrays = {key: pck[key] for key in pck.files}
        else:
            arrays = prepare(args.source, origin)
        validate(arrays, target)
        y = arrays["event"]
        print(f"{origin} | {len(y):,} candidate rows | {int(y.sum())} events", flush=True)
        for label, score in refit(arrays, MATCH, assign_folds, args.model, args.demo, args.native or args.demo):
            result = evaluate(y, score, label == "full")
            status = "unbenchmarked"
            if target:
                reference = target["models"][label]
                equal = all(abs(result[k]-reference[k]) < 1e-12 for k in ("auroc", "ap"))
                equal &= all(result[k] == reference[k] for k in ("scores", "ranks", "hits500"))
                different |= not equal
                status = "EXACT scores and ranks" if equal else "DIFFERS from archived results"
            print(f"  {label} | AUROC {result['auroc']:.9f} | AP {result['ap']:.9f} | "
                  f"hits at 500 {result['hits500']} | {status}", flush=True)
            if args.out:
                ranks = np.empty(len(y), int)
                ranks[order(score)] = np.arange(1, len(y) + 1)
                np.savetxt(args.out / f"{origin}_{label}.tsv", np.column_stack((y, score, ranks)),
                           fmt=["%d", "%.17g", "%d"], delimiter="\t", comments="", header="event\tscore\trank")
    return int(different)


if __name__ == "__main__":
    sys.exit(main())
