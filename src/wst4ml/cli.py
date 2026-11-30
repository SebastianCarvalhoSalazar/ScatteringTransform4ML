"""Command line interface: ``wst4ml {train,evaluate,predict,experiment,datasets}``."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from .config import load_config


def _setup_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    logging.getLogger("matplotlib").setLevel(logging.WARNING)


def cmd_train(args) -> int:
    from .pipeline import train

    cfg = load_config(args.config)
    overrides = {}
    if args.output:
        overrides["output_dir"] = args.output
    if args.reports:
        overrides["reports_dir"] = args.reports
    if args.n_jobs:
        overrides["n_jobs"] = args.n_jobs
    if overrides:
        cfg = cfg.with_overrides(**overrides)
    res = train(cfg)
    m = res.metrics
    print(json.dumps({k: m[k] for k in ("n", "accuracy", "balanced_accuracy", "macro_f1", "accuracy_ci95_wilson")}))
    return 0


def cmd_evaluate(args) -> int:
    from .evaluation import text_report  # noqa: F401  (kept for parity with train output)
    from .pipeline import evaluate_model

    m = evaluate_model(args.model, zip_path=args.zip)
    print(json.dumps({k: m[k] for k in ("n", "accuracy", "balanced_accuracy", "macro_f1")}, indent=2))
    return 0


def cmd_predict(args) -> int:
    from .pipeline import Predictor
    from .preprocessing import ImageDecodeError

    predictor = Predictor(args.model)
    status = 0
    for path in args.images:
        try:
            preds, _, _ = predictor.predict([path], n_neighbours=args.neighbours)
            print(json.dumps({"image": str(path), **preds[0].to_dict()}, ensure_ascii=False))
        except (OSError, ImageDecodeError) as exc:
            print(json.dumps({"image": str(path), "error": str(exc)}), file=sys.stderr)
            status = 1
    return status


def cmd_experiment(args) -> int:
    from .experiments import run_all

    cfg = load_config(args.config)
    if args.n_jobs:
        cfg = cfg.with_overrides(n_jobs=args.n_jobs)
    run_all(cfg, Path(args.output), ood_dataset=args.ood_dataset, quick=args.quick)
    return 0


def cmd_datasets(args) -> int:
    from .data import list_datasets

    print(json.dumps(list_datasets(args.zip), indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="wst4ml", description="Wavelet Scattering Transform texture classifier")
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="command", required=True)

    t = sub.add_parser("train", help="train, evaluate on the held-out split and save a model")
    t.add_argument("--config", default="configs/kyberge.toml")
    t.add_argument("--output", help="override output_dir")
    t.add_argument("--reports", help="override reports_dir")
    t.add_argument("--n-jobs", type=int)
    t.set_defaults(func=cmd_train)

    e = sub.add_parser("evaluate", help="re-evaluate a saved model on its stored test split")
    e.add_argument("--model", default="models/kyberge")
    e.add_argument("--zip", help="override the dataset zip path")
    e.set_defaults(func=cmd_evaluate)

    pr = sub.add_parser("predict", help="classify image files (JSON lines on stdout)")
    pr.add_argument("images", nargs="+")
    pr.add_argument("--model", default="models/kyberge")
    pr.add_argument("--neighbours", type=int, default=3)
    pr.set_defaults(func=cmd_predict)

    x = sub.add_parser("experiment", help="CV model comparison, OOD and robustness studies")
    x.add_argument("--config", default="configs/kyberge.toml")
    x.add_argument("--output", default="reports/experiments")
    x.add_argument("--ood-dataset", default="kth_tips")
    x.add_argument("--n-jobs", type=int)
    x.add_argument("--quick", action="store_true", help="fewer repeats / configurations (smoke run)")
    x.set_defaults(func=cmd_experiment)

    d = sub.add_parser("datasets", help="list datasets and classes inside the zip")
    d.add_argument("--zip", default="data/raw/imagedatabase.zip")
    d.set_defaults(func=cmd_datasets)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    _setup_logging(args.verbose)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
