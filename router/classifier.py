"""ML confidence router: a classical classifier that predicts "will the small model solve this?".

It trains in well under a second from the labelled JSON, so the repository ships data instead of a
pickled model. The 40 benchmark tasks are never used for training.
"""

import json
import re
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold, cross_val_predict
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import StandardScaler

from evals.dataset import TRAIN_TASKS, load_tasks
from evals.runner import LABELS_FILE
from router.heuristic import complexity


class PromptStatistics(TransformerMixin, BaseEstimator):
    """Shape features that word counts miss: length, numbers and rule-like language."""

    def fit(self, prompts: list[str], labels: object = None) -> "PromptStatistics":
        return self

    def transform(self, prompts: list[str]) -> np.ndarray:
        return np.array(
            [
                [
                    np.log1p(len(prompt.split())),
                    len(re.findall(r"\d+(?:[.,]\d+)*", prompt)),
                    prompt.count("\n"),
                    complexity(prompt)[0],
                ]
                for prompt in prompts
            ],
            dtype=float,
        )


def _features() -> FeatureUnion:
    return FeatureUnion(
        [
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
            ("shape", Pipeline([("stats", PromptStatistics()), ("scale", StandardScaler())])),
        ]
    )


def candidates() -> dict[str, Pipeline]:
    return {
        "Logistic Regression": Pipeline(
            [("features", _features()), ("model", LogisticRegression(max_iter=2_000))]
        ),
        "Gradient Boosting": Pipeline(
            [
                ("features", _features()),
                ("model", GradientBoostingClassifier(n_estimators=80, max_depth=2, random_state=0)),
            ]
        ),
    }


@dataclass(frozen=True)
class Router:
    name: str
    pipeline: Pipeline
    training_size: int
    training_pass_rate: float
    scores: dict[str, dict[str, float]]  # cross-validated metrics for every candidate

    def confidence(self, prompts: list[str]) -> list[float]:
        """Probability that the small model answers each prompt correctly."""
        return [float(value) for value in self.pipeline.predict_proba(prompts)[:, 1]]


@lru_cache(maxsize=1)
def train_router() -> Router:
    labels: dict[str, bool] = json.loads(LABELS_FILE.read_text(encoding="utf-8"))["labels"]
    tasks = load_tasks(TRAIN_TASKS)
    prompts = [task.prompt for task in tasks]
    target = np.array([labels[task.id] for task in tasks], dtype=int)

    # Two estimates. Familiar templates: only near-duplicates share a fold. Unseen templates: whole
    # templates are held out, which is what production traffic looks like to the router.
    familiar = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)
    schemes = {
        "familiar": (familiar, [task.group for task in tasks]),
        "unseen": (GroupKFold(n_splits=5), [task.title for task in tasks]),
    }
    scores: dict[str, dict[str, float]] = {}
    for name, pipeline in candidates().items():
        scores[name] = {}
        for scheme, (folds, groups) in schemes.items():
            predicted = cross_val_predict(
                pipeline, prompts, target, groups=groups, cv=folds, method="predict_proba"
            )[:, 1]
            scores[name][f"{scheme}_roc_auc"] = round(float(roc_auc_score(target, predicted)), 3)
            scores[name][f"{scheme}_brier"] = round(float(brier_score_loss(target, predicted)), 3)
    # Brier score, not accuracy: the threshold slider only makes sense on honest probabilities.
    best = min(scores, key=lambda name: scores[name]["unseen_brier"])
    pipeline = candidates()[best].fit(prompts, target)
    return Router(best, pipeline, len(tasks), round(float(target.mean()), 3), scores)
