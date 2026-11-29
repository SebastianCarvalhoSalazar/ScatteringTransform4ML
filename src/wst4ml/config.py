"""Typed, file-based configuration (TOML, parsed with the stdlib ``tomllib``)."""

from __future__ import annotations

import tomllib
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class DataConfig:
    """Where the images live and how they are split."""

    zip_path: str = "data/raw/imagedatabase.zip"
    dataset: str = "kyberge"  # top-level folder inside the zip
    classes: tuple[str, ...] = ()  # empty -> every class folder found in ``dataset``
    image_size: int = 200  # images are resized to image_size x image_size
    test_size: float = 0.2
    seed: int = 42
    normalize: str = "none"  # "none" | "per_image" (zero mean / unit variance per image before scattering)
    augment: str = "none"  # "none" | "dihedral" (7 extra rotated/flipped views per training image)


@dataclass(frozen=True)
class ScatteringConfig:
    """Hyper-parameters of the 2-D wavelet scattering transform (kymatio)."""

    J: int = 6  # number of dyadic scales; invariance scale is 2**J pixels
    L: int = 6  # number of orientations per scale
    max_order: int = 2


@dataclass(frozen=True)
class ModelConfig:
    """Hyper-parameters of the classifier head, retrieval and OOD detector."""

    head: str = "logreg"  # "logreg" (multinomial logistic regression) | "knn" (original cosine k-NN rule)
    n_components: int = 200  # PCA dimensions (clamped to what the data allows)
    C: float = 1.0  # inverse L2 regularisation of the logistic-regression head
    k: int = 1  # neighbours used by the knn head (1 == original behaviour)
    ood_quantile: float = 0.95  # quantile of out-of-fold in-domain OOD scores used as threshold
    calibration_folds: int = 5  # folds used to obtain out-of-fold OOD scores


@dataclass(frozen=True)
class Config:
    data: DataConfig = field(default_factory=DataConfig)
    scattering: ScatteringConfig = field(default_factory=ScatteringConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    output_dir: str = "models/kyberge"
    reports_dir: str = "reports/kyberge"
    cache_dir: str = "data/processed"
    n_jobs: int = 1

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["data"]["classes"] = list(self.data.classes)
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Config:
        def build(dc_type, values):
            values = dict(values or {})
            known = {f.name for f in fields(dc_type)}
            unknown = set(values) - known
            if unknown:
                raise ValueError(f"Unknown keys for {dc_type.__name__}: {sorted(unknown)}")
            if "classes" in values:
                values["classes"] = tuple(values["classes"])
            return dc_type(**values)

        top = {k: v for k, v in d.items() if k not in {"data", "scattering", "model"}}
        unknown = set(top) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"Unknown top-level config keys: {sorted(unknown)}")
        return cls(
            data=build(DataConfig, d.get("data")),
            scattering=build(ScatteringConfig, d.get("scattering")),
            model=build(ModelConfig, d.get("model")),
            **top,
        )

    def validate(self) -> Config:
        if not 0.0 < self.data.test_size < 1.0:
            raise ValueError("data.test_size must be in (0, 1)")
        if self.data.image_size < 2**self.scattering.J:
            raise ValueError("data.image_size must be >= 2**scattering.J")
        if self.scattering.max_order not in (1, 2):
            raise ValueError("scattering.max_order must be 1 or 2")
        if self.model.head not in ("logreg", "knn"):
            raise ValueError("model.head must be 'logreg' or 'knn'")
        if self.data.normalize not in ("none", "per_image"):
            raise ValueError("data.normalize must be 'none' or 'per_image'")
        if self.data.augment not in ("none", "dihedral"):
            raise ValueError("data.augment must be 'none' or 'dihedral'")
        if self.model.k < 1:
            raise ValueError("model.k must be >= 1")
        if not 0.5 <= self.model.ood_quantile < 1.0:
            raise ValueError("model.ood_quantile must be in [0.5, 1)")
        return self

    def with_overrides(self, **sections: dict[str, Any]) -> Config:
        """Return a copy with some fields replaced, e.g. ``with_overrides(data={"seed": 1})``."""
        cfg = self
        for name, values in sections.items():
            if name in {"data", "scattering", "model"}:
                cfg = replace(cfg, **{name: replace(getattr(cfg, name), **values)})
            else:
                cfg = replace(cfg, **{name: values})
        return cfg


def load_config(path: str | Path) -> Config:
    with open(path, "rb") as fh:
        return Config.from_dict(tomllib.load(fh)).validate()
