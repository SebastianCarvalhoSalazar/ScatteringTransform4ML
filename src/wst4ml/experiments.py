"""Reproducible experiment suite (``wst4ml experiment``).

Model-selection studies use cross-validation on the TRAINING split only; the
held-out test split is used by the final models only (OOD and robustness
studies). Every number written to ``results.json`` is computed by this module.

``v1`` is the original design (1-NN cosine, raw intensities); ``v2`` is the
configuration passed in (``configs/kyberge.toml``).

Studies
-------
1. ``model_comparison``   repeated stratified 5-fold CV of several heads on scattering features.
2. ``normalization``      CV of the production head with/without per-image normalisation.
3. ``scattering_configs`` CV of the production head over (J, L).
4. ``learning_curve``     CV accuracy vs. training images per class, v1 vs v2 head.
5. ``duplicates``         exact (SHA-1) and near-duplicate (pixel correlation) audit.
6. ``ood``                cosine-NN distance (v1) vs Mahalanobis (v2) as OOD scores on an unseen dataset.
7. ``robustness``         held-out accuracy under controlled perturbations, v1 vs v2.
8. ``latency``            per-image inference cost.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
import zlib
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.svm import SVC, LinearSVC

from .config import Config, ScatteringConfig
from .data import build_index, file_sha256, load_images, read_member_bytes, split_index
from .evaluation import ood_metrics, summarise
from .features import ScatteringExtractor, cache_key, cached_features, extract_features
from .pipeline import dataset_features, train
from .preprocessing import normalize

log = logging.getLogger(__name__)

# Reference palette (validated categorical slots 1-2) and text inks.
BLUE, ORANGE = "#257de0", "#f47230"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
V1_NAME = "PCA200 + 1-NN cosine (v1, original)"
V2_NAME = "PCA200 + logistic regression (v2, production)"


def _log1p(x):
    return np.log1p(np.maximum(x, 0.0) * 1e3)


def candidate_models(n_components: int, C: float = 1.0) -> dict[str, Any]:
    pca = PCA(n_components=n_components, svd_solver="full")

    def knn(k, metric="cosine"):
        return KNeighborsClassifier(n_neighbors=k, metric=metric, algorithm="brute")

    return {
        V1_NAME: make_pipeline(StandardScaler(), pca, knn(1)),
        V2_NAME: make_pipeline(StandardScaler(), pca, LogisticRegression(C=C, max_iter=5000)),
        "PCA200 + 3-NN cosine": make_pipeline(StandardScaler(), pca, knn(3)),
        "PCA200 + 5-NN cosine": make_pipeline(StandardScaler(), pca, knn(5)),
        "PCA200 + 1-NN euclidean": make_pipeline(StandardScaler(), pca, knn(1, "euclidean")),
        "no PCA + 1-NN cosine": make_pipeline(StandardScaler(), knn(1)),
        "log-scattering + PCA200 + 1-NN cosine": make_pipeline(FunctionTransformer(_log1p), StandardScaler(), pca, knn(1)),
        "no PCA + logistic regression": make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000)),
        "no PCA + linear SVM (C=0.01)": make_pipeline(StandardScaler(), LinearSVC(C=0.01, max_iter=20000)),
        "no PCA + RBF SVM (C=10)": make_pipeline(StandardScaler(), SVC(C=10.0, gamma="scale")),
    }


def cv_scores(estimator, x, y, n_splits=5, n_repeats=5, seed=0) -> dict[str, list[float]]:
    cv = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed)
    acc, ll = [], []
    for tr, va in cv.split(x, y):
        est = clone(estimator).fit(x[tr], y[tr])
        acc.append(float((est.predict(x[va]) == y[va]).mean()))
        if hasattr(est, "predict_proba") and not isinstance(est[-1], KNeighborsClassifier):
            ll.append(float(log_loss(y[va], est.predict_proba(x[va]), labels=est.classes_)))
    return {"accuracy": acc, "log_loss": ll}


def _summ(scores: dict[str, list[float]]) -> dict[str, Any]:
    out = summarise(scores["accuracy"])
    if scores["log_loss"]:
        out["log_loss"] = summarise(scores["log_loss"])["mean"]
    return out


# --------------------------------------------------------------------- studies
def study_model_comparison(x, y, n_components, C, n_repeats, seed):
    out = {}
    for name, est in candidate_models(n_components, C).items():
        t = time.perf_counter()
        out[name] = _summ(cv_scores(est, x, y, n_repeats=n_repeats, seed=seed)) | {
            "seconds": round(time.perf_counter() - t, 2)
        }
        log.info("CV %-48s %.4f ± %.4f", name, out[name]["mean"], out[name]["std"])
    return out


def study_scattering_configs(cfg: Config, index, data_sha, configs, n_repeats, seed):
    tr = index[index["split"] == "train"].reset_index(drop=True)
    y = tr["label"].to_numpy()
    images = normalize(load_images(cfg.data.zip_path, tr["member"], cfg.data.image_size), cfg.data.normalize)
    out = {}
    for J, L in configs:
        sc = ScatteringConfig(J=J, L=L, max_order=cfg.scattering.max_order)
        tag = f"train-only norm={cfg.data.normalize}"
        key = cache_key(data_sha, tr["member"].tolist(), sc, cfg.data.image_size, tag=tag)
        t = time.perf_counter()
        x = cached_features(
            cfg.cache_dir, key, lambda sc=sc: extract_features(images, sc, cfg.data.image_size, n_jobs=cfg.n_jobs)
        )
        est = candidate_models(cfg.model.n_components, cfg.model.C)[V2_NAME]
        res = _summ(cv_scores(est, x, y, n_repeats=n_repeats, seed=seed))
        out[f"J={J}, L={L}"] = res | {"n_features": int(x.shape[1]), "seconds": round(time.perf_counter() - t, 1)}
        log.info("CV J=%d L=%d (%d feats) acc=%.4f", J, L, x.shape[1], res["mean"])
    return out


def study_learning_curve(x, y, n_components, C, sizes, n_repeats, seed):
    rng = np.random.default_rng(seed)
    classes = np.unique(y)
    models = candidate_models(n_components, C)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    out: dict[str, dict] = {V1_NAME: {}, V2_NAME: {}}
    for n in sizes:
        scores: dict[str, list[float]] = {V1_NAME: [], V2_NAME: []}
        for _ in range(n_repeats):
            for tr, va in skf.split(x, y):
                sub = np.concatenate(
                    [rng.choice(tr[y[tr] == c], size=min(n, int((y[tr] == c).sum())), replace=False) for c in classes]
                )
                for name in scores:
                    e = clone(models[name]).set_params(pca__n_components=min(n_components, len(sub)))
                    e.fit(x[sub], y[sub])
                    scores[name].append(float((e.predict(x[va]) == y[va]).mean()))
        for name in scores:
            out[name][str(n)] = summarise(scores[name])
    return out


def study_duplicates(zip_path, index, size=64):
    hashes: dict[str, list[str]] = {}
    for m in index["member"]:
        hashes.setdefault(hashlib.sha1(read_member_bytes(zip_path, m)).hexdigest(), []).append(m)
    exact = [v for v in hashes.values() if len(v) > 1]
    imgs = load_images(zip_path, index["member"], size).reshape(len(index), -1)
    z = imgs - imgs.mean(1, keepdims=True)
    z /= np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-12)
    tr = (index["split"] == "train").to_numpy()
    best = (z[~tr] @ z[tr].T).max(axis=1)
    return {
        "n_exact_duplicate_groups": len(exact),
        "exact_duplicate_groups": exact,
        "test_to_train_max_pixel_corr": {"mean": float(best.mean()), "max": float(best.max())},
        "n_test_with_corr_above_0.90": int((best > 0.90).sum()),
    }


def _perturb(img: np.ndarray, kind: str) -> np.ndarray:
    rng = np.random.default_rng(zlib.crc32(kind.encode()))  # stable across runs
    h, w = img.shape
    if kind == "none":
        return img
    if kind == "horizontal flip":
        return img[:, ::-1].copy()
    if kind == "rotate 90°":
        return np.rot90(img).copy()
    if kind == "rotate 30°":
        m = cv2.getRotationMatrix2D((w / 2, h / 2), 30, 1.0)
        return cv2.warpAffine(img, m, (w, h), borderMode=cv2.BORDER_REFLECT)
    if kind == "brightness ×0.7":
        return np.clip(img * 0.7, 0, 1)
    if kind == "brightness +0.1":
        return np.clip(img + 0.1, 0, 1)
    if kind == "contrast ×0.5":
        return np.clip((img - img.mean()) * 0.5 + img.mean(), 0, 1)
    if kind == "gaussian noise σ=0.05":
        return np.clip(img + rng.normal(0, 0.05, img.shape), 0, 1).astype(np.float32)
    if kind == "gaussian blur σ=1.5":
        return cv2.GaussianBlur(img, (0, 0), 1.5)
    if kind == "JPEG quality 20":
        _, buf = cv2.imencode(".jpg", np.round(img * 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 20])
        return cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0
    if kind == "zoom ×1.25 (centre crop)":
        ch, cw = int(h / 1.25), int(w / 1.25)
        y0, x0 = (h - ch) // 2, (w - cw) // 2
        return cv2.resize(img[y0 : y0 + ch, x0 : x0 + cw], (w, h))
    raise ValueError(kind)


PERTURBATIONS = [
    "none",
    "horizontal flip",
    "rotate 90°",
    "rotate 30°",
    "brightness ×0.7",
    "brightness +0.1",
    "contrast ×0.5",
    "gaussian noise σ=0.05",
    "gaussian blur σ=1.5",
    "JPEG quality 20",
    "zoom ×1.25 (centre crop)",
]


def study_robustness(models: dict[str, tuple], images, labels, kinds, scat: ScatteringConfig, size: int, n_jobs: int):
    """``models``: name -> (fitted WSTClassifier, normalisation mode)."""
    out: dict[str, dict] = {name: {} for name in models}
    for kind in kinds:
        pert = np.stack([_perturb(im, kind).astype(np.float32) for im in images])
        feats_by_norm: dict[str, np.ndarray] = {}
        for name, (model, norm) in models.items():
            if norm not in feats_by_norm:
                feats_by_norm[norm] = extract_features(normalize(pert, norm), scat, size, n_jobs=n_jobs)
            preds = model.predict_detailed(feats_by_norm[norm], n_neighbours=1)
            out[name][kind] = {
                "accuracy": float(np.mean([p.label == t for p, t in zip(preds, labels, strict=True)])),
                "flagged_ood_rate": float(np.mean([p.is_out_of_distribution for p in preds])),
            }
        log.info("robustness %-26s %s", kind, {n: round(v[kind]["accuracy"], 3) for n, v in out.items()})
    return out


def study_latency(model, extractor, images, norm, repeats=10):
    extractor.transform(normalize(images[:1], norm))  # warm up
    t = time.perf_counter()
    for i in range(repeats):
        feats = extractor.transform(normalize(images[i % len(images)][None], norm))
    t_scat = (time.perf_counter() - t) / repeats
    t = time.perf_counter()
    for _ in range(repeats * 10):
        model.predict_detailed(feats)
    t_head = (time.perf_counter() - t) / (repeats * 10)
    t = time.perf_counter()
    ScatteringExtractor(extractor.cfg, extractor.image_size).transform(images[:1])
    return {
        "scattering_ms_per_image": round(t_scat * 1e3, 1),
        "head_retrieval_ood_ms_per_image": round(t_head * 1e3, 3),
        "cold_start_seconds_incl_filter_bank": round(time.perf_counter() - t, 2),
    }


# ----------------------------------------------------------------------- plots
def _style(ax, xlabel="", ylabel=""):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bdbdbd")
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_xlabel(xlabel, color=INK2)
    ax.set_ylabel(ylabel, color=INK2)


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def _dot_ci_plot(results: dict, title: str, path: Path, highlight: dict[str, str] | None = None):
    plt = _plt()
    highlight = highlight or {}
    items = sorted(results.items(), key=lambda kv: kv[1]["mean"])
    fig, ax = plt.subplots(figsize=(8.4, 0.42 * len(items) + 1.3))
    for i, (name, r) in enumerate(items):
        c = highlight.get(name, "#9c9c9c")
        lo, hi = max(r["ci95_low"], 0.0), min(r["ci95_high"], 1.0)
        ax.plot([lo, hi], [i, i], color=c, linewidth=2, solid_capstyle="round")
        ax.plot(r["mean"], i, "o", color=c, markersize=8, markeredgecolor="white", markeredgewidth=2)
        ax.text(hi + 0.004, i, f"{r['mean']:.3f}", va="center", fontsize=9, color=INK)
    ax.set_yticks(range(len(items)), [n for n, _ in items], fontsize=9, color=INK)
    _style(ax, xlabel="CV accuracy (mean and 95% CI over folds)")
    ax.grid(axis="y", visible=False)
    ax.set_xlim(max(0.0, min(max(r["ci95_low"], 0) for _, r in items) - 0.03), 1.035)
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=130, facecolor="white")
    plt.close(fig)


def plot_all(results: dict, out: Path):
    plt = _plt()
    hl = {V1_NAME: ORANGE, V2_NAME: BLUE}
    _dot_ci_plot(results["model_comparison"], "Head comparison — repeated 5-fold CV on the training split",
                 out / "model_comparison.png", hl)
    _dot_ci_plot(results["scattering_configs"], "Scattering (J, L) — production head, CV on training split",
                 out / "scattering_configs.png")

    # learning curve: two series, legend + direct labels
    fig, ax = plt.subplots(figsize=(6.6, 3.9))
    for name, color, short in ((V2_NAME, BLUE, "v2 logistic regression"), (V1_NAME, ORANGE, "v1 1-NN cosine")):
        lc = results["learning_curve"][name]
        n = [int(k) for k in lc]
        m = np.array([v["mean"] for v in lc.values()])
        ax.fill_between(n, [v["ci95_low"] for v in lc.values()], np.minimum([v["ci95_high"] for v in lc.values()], 1),
                        color=color, alpha=0.15, linewidth=0)
        ax.plot(n, m, color=color, linewidth=2, marker="o", markersize=8, markeredgecolor="white",
                markeredgewidth=2, label=short)
        ax.annotate(f"{m[-1]:.3f}", (n[-1], m[-1]), textcoords="offset points", xytext=(8, 0), va="center", fontsize=9)
    ax.set_xscale("log", base=2)
    ax.set_xticks(n, [str(v) for v in n])
    _style(ax, "training images per class", "CV accuracy")
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    ax.set_title("Learning curve", loc="left", fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(out / "learning_curve.png", dpi=130, facecolor="white")
    plt.close(fig)

    # OOD: small multiples, one per score (different units -> no shared axis)
    ood = results["ood"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, key, xlabel in (
        (axes[0], "cosine_nn_v1", "cosine distance to nearest reference (v1)"),
        (axes[1], "mahalanobis_v2", "Mahalanobis distance in PCA space (v2)"),
    ):
        r = ood[key]
        hi = max(max(r["_in"]), max(r["_out"])) * 1.05
        bins = np.linspace(0, hi, 40)
        ax.hist(r["_in"], bins=bins, density=True, color=BLUE, alpha=0.8, edgecolor="white", linewidth=1,
                label=f"in-domain test (n={len(r['_in'])})")
        ax.hist(r["_out"], bins=bins, density=True, color=ORANGE, alpha=0.7, edgecolor="white", linewidth=1,
                label=f"unseen dataset (n={len(r['_out'])})")
        ax.axvline(r["threshold"], color=INK, linestyle="--", linewidth=1.2)
        ax.text(r["threshold"], ax.get_ylim()[1] * 0.97, " threshold", color=INK, fontsize=9, va="top")
        _style(ax, xlabel, "density")
        ax.set_title(f"AUROC {r['auroc']:.3f}", loc="left", fontsize=11, color=INK)
    axes[0].legend(frameon=False, fontsize=9)
    fig.suptitle("Out-of-distribution detection: kyberge test vs. unseen kth_tips textures", x=0.01, ha="left",
                 fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(out / "ood_distances.png", dpi=130, facecolor="white")
    plt.close(fig)

    # robustness: grouped horizontal bars, v1 vs v2
    rb = results["robustness"]
    names = [V1_NAME, V2_NAME]
    kinds = list(rb[V2_NAME])[::-1]
    fig, ax = plt.subplots(figsize=(7.6, 0.55 * len(kinds) + 1.3))
    h = 0.36
    for j, (name, color, short) in enumerate(((V1_NAME, ORANGE, "v1"), (V2_NAME, BLUE, "v2"))):
        vals = [rb[name][k]["accuracy"] for k in kinds]
        ys = np.arange(len(kinds)) + (j - 0.5) * (h + 0.04)
        ax.barh(ys, vals, height=h, color=color, label=short)
        for yv, v in zip(ys, vals, strict=True):
            ax.text(v + 0.01, yv, f"{v:.2f}", va="center", fontsize=8, color=INK)
    ax.set_yticks(range(len(kinds)), kinds, fontsize=9, color=INK)
    ax.set_xlim(0, 1.12)
    _style(ax, "accuracy on held-out test images (n=80)")
    ax.grid(axis="y", visible=False)
    ax.legend([names[0].split(" (")[1].rstrip(")"), names[1].split(" (")[1].rstrip(")")], frameon=False, fontsize=9,
              loc="lower right")
    ax.set_title("Robustness to image perturbations", loc="left", fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(out / "robustness.png", dpi=130, facecolor="white")
    plt.close(fig)


# ------------------------------------------------------------------- run all
def run_all(cfg: Config, out: Path, ood_dataset: str = "kth_tips", quick: bool = False) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    seed = cfg.data.seed
    n_repeats = 2 if quick else 5
    t0 = time.perf_counter()
    data_sha = file_sha256(cfg.data.zip_path)
    index = split_index(build_index(cfg.data.zip_path, cfg.data.dataset, cfg.data.classes), cfg.data.test_size, seed)
    tr = (index["split"] == "train").to_numpy()
    te = ~tr
    y_tr = index.loc[tr, "label"].to_numpy()
    cfg_v1 = cfg.with_overrides(data={"normalize": "none", "augment": "none"}, model={"head": "knn", "k": 1})

    images, feats = dataset_features(cfg, index, data_sha)
    _, feats_raw = dataset_features(cfg_v1, index, data_sha)
    x_tr = feats[tr].astype(np.float64)

    results: dict[str, Any] = {
        "config": cfg.to_dict(),
        "protocol": {
            "dataset": cfg.data.dataset,
            "n_train": int(tr.sum()),
            "n_test": int(te.sum()),
            "cv": f"RepeatedStratifiedKFold(n_splits=5, n_repeats={n_repeats}, random_state={seed}) on the train split",
            "features_for_model_comparison": f"normalize={cfg.data.normalize}",
        },
    }
    results["model_comparison"] = study_model_comparison(x_tr, y_tr, cfg.model.n_components, cfg.model.C, n_repeats, seed)
    v2_head = candidate_models(cfg.model.n_components, cfg.model.C)[V2_NAME]
    results["normalization"] = {
        f"{mode} — {head}": _summ(cv_scores(est, f[tr].astype(np.float64), y_tr, n_repeats=n_repeats, seed=seed))
        for mode, f in (("none", feats_raw), (cfg.data.normalize, feats))
        for head, est in (("v2 head", v2_head), ("v1 head", candidate_models(cfg.model.n_components)[V1_NAME]))
    }
    configs = [(6, 6)] if quick else [(6, 6), (6, 8), (5, 6), (5, 8), (4, 8)]
    results["scattering_configs"] = study_scattering_configs(cfg, index, data_sha, configs, n_repeats, seed)
    results["learning_curve"] = study_learning_curve(
        x_tr, y_tr, cfg.model.n_components, cfg.model.C, [4, 8, 16, 32, 64], n_repeats, seed
    )
    results["duplicates"] = study_duplicates(cfg.data.zip_path, index)

    # final models (identical to `wst4ml train` with each config; not saved here)
    v2 = train(cfg, save=False)
    v1 = train(cfg_v1, save=False)
    results["held_out_test"] = {
        name: {k: r.metrics[k] for k in ("accuracy", "balanced_accuracy", "macro_f1", "accuracy_ci95_wilson")}
        | {"calibration": r.metrics["calibration"]}
        for name, r in (("v1", v1), ("v2", v2))
    }

    ood_index = build_index(cfg.data.zip_path, ood_dataset)
    ood_imgs = load_images(cfg.data.zip_path, ood_index["member"], cfg.data.image_size)
    ood_feats = {}
    for c in (cfg, cfg_v1):
        tag = "" if c.data.normalize == "none" else f"norm={c.data.normalize}"
        key = cache_key(data_sha, ood_index["member"].tolist(), c.scattering, c.data.image_size, tag=tag)
        ood_feats[c.data.normalize] = cached_features(
            c.cache_dir, key,
            lambda c=c: extract_features(normalize(ood_imgs, c.data.normalize), c.scattering, c.data.image_size, n_jobs=c.n_jobs),
        )
    m1, m2 = v1.model, v2.model
    in1 = np.array([p.distance for p in m1.predict_detailed(feats_raw[te], n_neighbours=1)])
    out1 = np.array([p.distance for p in m1.predict_detailed(ood_feats["none"], n_neighbours=1)])
    # v1 threshold: same out-of-fold quantile rule applied to cosine NN distances
    thr1 = _oof_cosine_threshold(feats_raw[tr], y_tr, cfg, seed)
    in2 = np.array([p.ood_score for p in m2.predict_detailed(feats[te], n_neighbours=1)])
    out2 = np.array([p.ood_score for p in m2.predict_detailed(ood_feats[cfg.data.normalize], n_neighbours=1)])
    results["ood"] = {
        "ood_dataset": ood_dataset,
        "cosine_nn_v1": ood_metrics(in1, out1, thr1) | {"_in": in1.tolist(), "_out": out1.tolist()},
        "mahalanobis_v2": ood_metrics(in2, out2, m2.ood_threshold_) | {"_in": in2.tolist(), "_out": out2.tolist()},
    }

    kinds = PERTURBATIONS[:4] if quick else PERTURBATIONS
    results["robustness"] = study_robustness(
        {V1_NAME: (m1, "none"), V2_NAME: (m2, cfg.data.normalize)},
        images[te], index.loc[te, "label"].tolist(), kinds, cfg.scattering, cfg.data.image_size, cfg.n_jobs,
    )
    results["latency"] = study_latency(m2, ScatteringExtractor(cfg.scattering, cfg.data.image_size), images[te],
                                       cfg.data.normalize)
    results["total_seconds"] = round(time.perf_counter() - t0, 1)

    plot_all(results, out)
    (out / "results.json").write_text(json.dumps(_strip_private(results), indent=2, ensure_ascii=False) + "\n")
    log.info("Experiments finished in %.1fs -> %s", results["total_seconds"], out)
    return results


def _oof_cosine_threshold(x, y, cfg: Config, seed: int) -> float:
    from .model import WSTClassifier

    d = np.empty(len(x))
    for tr, va in StratifiedKFold(n_splits=cfg.model.calibration_folds, shuffle=True, random_state=seed).split(x, y):
        m = WSTClassifier(head="knn", n_components=cfg.model.n_components, calibration_folds=0).fit(x[tr], y[tr])
        d[va] = np.array([p.distance for p in m.predict_detailed(x[va], n_neighbours=1)])
    return float(np.quantile(d, cfg.model.ood_quantile))


def _strip_private(obj):
    if isinstance(obj, dict):
        return {k: _strip_private(v) for k, v in obj.items() if not str(k).startswith("_")}
    return obj
