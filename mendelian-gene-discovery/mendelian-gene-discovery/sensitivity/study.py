"""Path validation for optional analyses. Never import modules from private inputs."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT / "original" / "code"


def arguments(description, design=False):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("archive", type=Path, help="Authorized, unpacked v2.6 study root")
    parser.add_argument("--out", required=True, type=Path, help="New private output directory")
    if design:
        parser.add_argument("--matched", type=Path, help="Directory of P70/P90 refit.py results")
        parser.add_argument("--two-pass", type=Path, help="Directory of two_pass.py results")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Use Python without -O to keep archived consistency checks active.")
    args.archive = args.archive.expanduser().resolve()
    args.out = args.out.expanduser().resolve()
    if not (args.archive / "catalog/cutoffs.tsv").is_file():
        parser.error("Pass the unpacked study folder containing catalog/cutoffs.tsv")
    if args.out.is_relative_to(ROOT) or args.out.is_relative_to(args.archive):
        parser.error("Choose an output directory outside both the repository and input archive")
    if args.out.exists():
        parser.error("Choose a new output directory")
    args.out.mkdir(parents=True)
    return args
