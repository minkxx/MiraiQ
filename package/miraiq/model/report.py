"""Shared benchmark results for the CLI and library."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from importlib.metadata import version
from platform import python_version

import numpy as np
import sklearn

from .metrics import HIT_AT, FoldScore, summarize
from .regressors import OPTIONAL


@dataclass
class EvaluationReport:
    username: str
    n_rated: int
    n_dropped: int
    n_catalog: int
    split: str
    missing: int = 0
    undated: int = 0
    fold_scores: list[FoldScore] = field(default_factory=list)
    baselines: list[FoldScore] = field(default_factory=list)
    protocol: dict = field(default_factory=dict)
    personalized: bool = False
    semantic: str | None = None
    diversity: float = 0.0
    variety: dict[str, list[float]] = field(default_factory=dict)
    selections: list[dict] = field(default_factory=list)
    calibration: dict = field(
        default_factory=lambda: dict.fromkeys(("count", "covered", "width", "expected", "hits"), 0)
    )

    @property
    def features(self) -> str:
        mode = "personalized" if self.personalized else "classic"
        return f"{mode} + {self.semantic}" if self.semantic else mode

    def snapshot(self) -> dict:
        """Export scores and protocol without saving raw history or fitted estimators."""
        candidates = {score.model for score in self.fold_scores}
        for choice in self.selections:
            candidates.update(choice["rmse"])
        return {
            "protocol": self.protocol,
            "selections": self.selections,
            "calibration": self.calibration,
            "features": self.features,
            "diversity": self.diversity,
            "variety": self.variety,
            "environment": {
                "python": python_version(),
                "numpy": np.__version__,
                "sklearn": sklearn.__version__,
                **{name: version(name) for name in OPTIONAL if name in candidates},
            },
            "counts": {
                "ratings": self.n_rated,
                "candidates": self.n_catalog,
                "missing": self.missing,
                "undated": self.undated,
            },
            "results": self.baseline_summary | self.summary,
            "folds": [
                asdict(s) | {"hits": {str(k): v for k, v in s.hits.items()}}
                for s in self.baselines + self.fold_scores
            ],
        }

    @property
    def summary(self) -> dict[str, dict[str, float | int]]:
        return {
            name: summarize([s for s in self.fold_scores if s.model == name])
            for name in sorted({s.model for s in self.fold_scores})
        }

    @property
    def baseline_summary(self) -> dict[str, dict[str, float | int]]:
        return {
            name: summarize([s for s in self.baselines if s.model == name])
            for name in sorted({s.model for s in self.baselines})
        }

    @property
    def baseline_rmse(self) -> float:
        return self.baseline_summary["mean"]["rmse"]

    @property
    def baseline_mae(self) -> float:
        return self.baseline_summary["mean"]["mae"]

    @property
    def best_model(self) -> str | None:
        stats = self.summary
        return min(stats, key=lambda name: stats[name]["rmse"], default=None)

    def recall(self, name: str) -> dict[int, float]:
        stats = self.summary.get(name, {})
        return {k: stats[f"recall@{k}"] for k in HIT_AT if f"recall@{k}" in stats}

    @property
    def hit_rate_at_n(self) -> dict[int, float]:
        return self.recall(self.best_model) if self.best_model else {}


COLUMNS = (
    "rmse",
    "mae",
    "spearman",
    "ndcg@10",
    "precision@10",
    "recall@10",
    "recall@20",
    "recall@50",
)


def table(rows: dict, *, delta: bool = False) -> list[str]:
    lines = ["Method            RMSE    MAE    rho   N@10   P@10   R@10   R@20   R@50"]
    for name, stats in rows.items():
        values = []
        for metric in COLUMNS:
            if metric not in stats:
                values.append("—".rjust(6))
            elif delta:
                value = round(stats[metric], 3) or 0.0
                values.append(f"{value:+6.3f}")
            else:
                values.append(f"{stats[metric]:6.3f}")
        lines.append(f"{name:<15} " + " ".join(values))
    return lines


def format_report(report: EvaluationReport) -> str:
    best = report.best_model
    folds = [s for s in report.fold_scores if s.model == best]
    unit = "fold" if len(folds) == 1 else "folds"
    results = report.baseline_summary | report.summary
    lines = [
        f"{report.username} · {report.split} · {len(folds)} {unit} · {report.n_catalog} candidates",
        f"{report.features.capitalize()} · "
        f"{report.n_rated} ratings · {report.missing} unmatched · {report.undated} undated",
        *table(results),
        "rho = Spearman · N = NDCG · P = precision · R = recall",
        f"{sum(s.relevant for s in folds)} eligible liked titles among "
        f"{sum(s.n_test for s in folds)} held-out ratings",
    ]
    if report.variety:
        lines.append(
            f"Diversity {report.diversity:g} · top-10 dissimilarity · "
            + ", ".join(f"{name} {np.mean(scores):.3f}" for name, scores in report.variety.items())
        )
    if report.selections:
        lines.append("Auto by fold · " + ", ".join(s["winner"] for s in report.selections))
    stats = report.calibration
    if n := stats["count"]:
        lines.append(
            f"Auto · 80% range covered {stats['covered'] / n:.1%} of {n} ratings · "
            f"mean width {stats['width'] / n:.2f} · within ±1 {stats['hits'] / n:.1%} "
            f"(estimated {stats['expected'] / n:.1%})"
        )
    for key, label, select in (("rmse", "Lowest RMSE", min), ("ndcg@10", "Highest NDCG@10", max)):
        values = {name: stats[key] for name, stats in results.items() if key in stats}
        if values:
            extreme = select(values.values())
            winners = ", ".join(name for name, value in values.items() if value == extreme)
            lines.append(f"{label} · {winners} ({extreme:.3f})")
    return "\n".join(lines)


def format_comparison(report: EvaluationReport, previous: dict) -> str:
    """Compare only matching metrics on the same evaluation inputs."""
    if not isinstance(previous, dict) or previous.get("protocol") != report.protocol:
        raise ValueError("Cannot compare runs with different data, splits or evaluation protocols.")
    current = report.snapshot()
    old = previous.get("results", {})
    changes = {}
    for name, stats in current["results"].items():
        if name in old:
            changes[name] = {
                metric: stats[metric] - old[name][metric]
                for metric in COLUMNS
                if metric in stats and metric in old[name]
            }
    if not changes.keys() & report.summary.keys():
        raise ValueError("The runs have no models in common.")
    lines = [
        f"Current minus saved · {current['features']} vs {previous.get('features', 'classic')}",
        "Lower errors and higher ranking scores are better",
    ]
    if current["environment"] != previous.get("environment"):
        lines.append("Python or library versions differ between runs.")
    return "\n".join([*lines, *table(changes, delta=True)])
