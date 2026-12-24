"""Prepare derived first-report training inputs locally. Never writes gene identifiers."""
import argparse
import csv
import io
from pathlib import Path
import zipfile

import numpy as np
from models.trees import HistGBM

ROOT = Path(__file__).resolve().parent
WINDOWS = ("P30", "P40", "P50", "P60", "P70", "P80", "P90")
ORIGINS = WINDOWS[3:]
with (ROOT / "data" / "predictors.tsv").open(encoding="utf-8", newline="") as f:
    predictors = list(csv.DictReader(f, delimiter="\t"))
COLUMNS = [r["Predictor ID"] for r in predictors]
MATCH = np.array([r["In 241"] == "Yes" for r in predictors])
if len(set(COLUMNS)) != 276 or MATCH.sum() != 241:
    raise ValueError("Invalid predictor dictionary")


def assign_folds(prior):
    """Reproduce the four candidate folds. All previously implicated rows have fold -1."""
    idx = np.flatnonzero(~prior.astype(bool))
    fold = np.full(len(prior), -1, dtype=np.int8)
    fold[np.random.RandomState(20261219).permutation(idx)] = np.arange(len(idx)) % 4
    return fold


def quantize(train, test):
    """Learn thresholds exclusively on training observations, in float64."""
    learner = HistGBM()
    train = np.asarray(train, dtype=np.float64)
    learner._fit_bins(train)
    return learner._bin(train), learner._bin(np.asarray(test, dtype=np.float64))


def build(blocks, candidates, all_genes):
    if len(blocks) != 3:
        raise ValueError("Expected three preceding intervals")
    for x, y, g in [*blocks, candidates, all_genes]:
        if x.shape != (len(g), 276) or len(np.unique(g)) != len(g) or np.isinf(x).any():
            raise ValueError("Invalid feature dimensions, duplicate keys or infinite values")
        if y.shape != (len(g),) or not np.isin(y, (0, 1)).all():
            raise ValueError("Expected binary outcomes aligned with rows")
    for (_, y, g), (_, _, nxt) in zip(blocks, [*blocks[1:], candidates]):
        if not np.array_equal(g[y == 0], nxt):
            raise ValueError("Inconsistent first-report eligibility or gene ordering across intervals")
    x, y, g = candidates
    a, _, ids = all_genes
    known = a[:, COLUMNS.index("dis_known")]
    if not np.isin(known, (0, 1)).all():
        raise ValueError("Missing prior status")
    prior = known.astype(bool)
    if not np.array_equal(g, ids[~prior]) or not np.array_equal(a[~prior], x, equal_nan=True):
        raise ValueError("Temporal candidates and static holdouts do not agree")
    tr, te = quantize(np.vstack([b[0] for b in blocks]), x)
    out = dict(train=tr, test=te, outcome=np.concatenate([b[1] for b in blocks]).astype('u1'),
               event=y.astype('u1'), prior=prior.astype('u1'))
    # The static task uses only 241 predictors. Each fold has different thresholds.
    folds = assign_folds(prior)
    ax = a[:, MATCH]
    for k in range(4):
        mask = folds == k
        s = np.empty(ax.shape, dtype=np.uint8)
        s[~mask], s[mask] = quantize(ax[~mask], ax[mask])
        out[f"fold{k}"] = s
    return out


def prepare(source, origin):
    """Read input arrays from a trusted private directory or archive without extracting code."""
    def assemble(read):
        if read("columns.txt").decode("utf-8-sig").splitlines() != COLUMNS:
            raise ValueError("The input predictor order differs from Data S5")
        def get(label):
            with np.load(io.BytesIO(read(label + ".npz")), allow_pickle=False) as bundle:
                return tuple(bundle[k] for k in ("X", "y", "g"))
        i = WINDOWS.index(origin)
        return build([get("new_" + p) for p in WINDOWS[i-3:i]],
                     get("new_" + origin), get("pair_" + origin))
    source = Path(source)
    if source.is_dir():
        folder = source if (source / "columns.txt").is_file() else source / "features/model_inputs_npz"
        return assemble(lambda name: (folder / name).read_bytes())
    with zipfile.ZipFile(source) as archive:
        members = [s for s in archive.namelist() if s.endswith("features/model_inputs_npz/columns.txt")
                   and "__MACOSX" not in s]
        if len(members) != 1:
            raise ValueError("Expected exactly one features/model_inputs_npz directory")
        return assemble(lambda name: archive.read(members[0][:-len("columns.txt")] + name))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path, help="Private v2.6 archive, its inner root or model_inputs_npz directory")
    p.add_argument("--origin", choices=(*ORIGINS, "all"), default="P90")
    p.add_argument("--out", type=Path, required=True, help="Private directory outside the repository")
    args = p.parse_args()
    if args.out.resolve().is_relative_to(ROOT):
        p.error("Keep derived training arrays outside the repository")
    args.out.mkdir(parents=True, exist_ok=True)
    for origin in ORIGINS if args.origin == "all" else [args.origin]:
        dest = args.out / f"{origin}.npz"
        print("Preparing", dest, flush=True)
        arrays = prepare(args.source, origin)
        with dest.open("xb") as f:
            np.savez_compressed(f, **arrays)
