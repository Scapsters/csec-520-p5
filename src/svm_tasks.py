"""YOUR CODE GOES HERE: preprocessing and the three SVM tasks of Project 5.

Fill in the four functions marked TODO. Each returns a plain dictionary; src/p5.py
collects them into results/metrics.json (format: grading/P5_METRICS.md) and draws the
figures. Read the handout for the full task description.

Rules that the grader and rubric check:
  * Fit every preprocessing step on TRAINING data only: put the preprocessor and the
    SVM in one sklearn Pipeline, e.g. make_pipeline(make_preprocessor(), LinearSVC(...)).
  * Never tune on the testing set. Choose C, gamma and nu with cross-validation (or
    other training-only evidence); use the testing set only to report final numbers.
  * Compute every metric with the provided helpers in src/metrics.py.
  * Record training time with time.perf_counter() around the final .fit(...).

Useful imports (already available):
  from sklearn.pipeline import make_pipeline
  from sklearn.compose import ColumnTransformer, make_column_selector
  from sklearn.preprocessing import OneHotEncoder, StandardScaler
  from sklearn.svm import LinearSVC, SVC, OneClassSVM
  from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score
"""
from __future__ import annotations

import time  # noqa: F401  (for time.perf_counter)

import numpy as np  # noqa: F401
import pandas as pd  # noqa: F401

from sklearn.compose import ColumnTransformer
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import LinearSVC, OneClassSVM, SVC

from .data import CATEGORICAL  # noqa: F401  ["proto", "service", "state"]
from .metrics import binary_metrics, per_category_detection  # noqa: F401


def _numeric_columns(X):
    return [c for c in X.columns if c not in CATEGORICAL]


def build_preprocessor(cfg: dict):
    """Return an UNFITTED transformer that turns the raw UNSW-NB15 columns into features.

    It must:
      * one-hot encode the CATEGORICAL columns, grouping values seen fewer than
        cfg["data"]["min_category_count"] times in the training data into one "other"
        column (hint: OneHotEncoder's min_frequency and handle_unknown options);
      * standardize all numeric columns (and may standardize the one-hot columns too);
      * keep feature names available, so Task 1 can report which features carry weight
        (a fitted ColumnTransformer has get_feature_names_out()).
    """
    return ColumnTransformer(
        transformers=[
            ("cat",
             OneHotEncoder(min_frequency=int(cfg["data"]["min_category_count"]),
                           handle_unknown="ignore",
                           sparse_output=False),
             CATEGORICAL),
            ("num", StandardScaler(), _numeric_columns),
        ],
        sparse_threshold=0.0,
    )


def task1_linear(X_train, y_train, X_test, y_test, cfg: dict, make_preprocessor) -> dict:
    """Task 1: linear SVM on the FULL training set.

    For every C in cfg["linear"]["C"], train make_pipeline(make_preprocessor(), LinearSVC(...))
    and record training and test metrics. Choose the best C using training-only evidence
    (for example 5-fold cross-validation F1), refit it, and report its weights.

    Return:
      {"C": chosen C,
       "precision", "recall", "f1", "fpr": test metrics at the chosen C,
       "train_seconds": seconds for the final fit at the chosen C,
       "sweep": [{"C": C, "train": binary_metrics(...), "test": binary_metrics(...),
                  "cv_f1": optional}, ...one per C...],
       "top_features": [{"feature": name, "weight": w}, ...the 10 largest |w|, largest first]}
    """
    seed = int(cfg["seed"])
    max_iter = int(cfg["linear"]["max_iter"])
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)

    sweep = []
    cv_f1 = {}
    for C in (float(c) for c in cfg["linear"]["C"]):
        model = make_pipeline(make_preprocessor(),
                              LinearSVC(C=C, max_iter=max_iter, random_state=seed))
        model.fit(X_train, y_train)
        score = float(np.mean(cross_val_score(model, X_train, y_train,
                                              scoring="f1", cv=cv)))
        cv_f1[C] = score
        sweep.append({
            "C": C,
            "train": binary_metrics(y_train, model.predict(X_train)),
            "test": binary_metrics(y_test, model.predict(X_test)),
            "cv_f1": score,
        })

    best_c = max(cv_f1, key=cv_f1.get)
    final = make_pipeline(make_preprocessor(),
                          LinearSVC(C=best_c, max_iter=max_iter, random_state=seed))
    t0 = time.perf_counter()
    final.fit(X_train, y_train)
    train_seconds = time.perf_counter() - t0

    metrics = binary_metrics(y_test, final.predict(X_test))
    coef = final.steps[-1][1].coef_.ravel()
    names = final.steps[0][1].get_feature_names_out()
    order = np.argsort(-np.abs(coef), kind="stable")[:10]
    top_features = [{"feature": str(names[i]), "weight": float(coef[i])} for i in order]

    return {"C": best_c, **metrics, "train_seconds": train_seconds,
            "sweep": sweep, "top_features": top_features}


def task2_rbf(X_sub, y_sub, X_test, y_test, cfg: dict, make_preprocessor) -> dict:
    """Task 2: RBF-kernel SVM on the 20,000-row training subsample.

    Grid-search SVC(kernel="rbf") over cfg["rbf"]["C"] x cfg["rbf"]["gamma"] with
    cfg["rbf"]["cv_folds"]-fold stratified CV, scoring "f1", with return_train_score=True
    and n_jobs=cfg["n_jobs"]. Refit the best setting on the whole subsample (time it) and
    evaluate on the testing set.

    Return:
      {"C": best C, "gamma": best gamma,
       "precision", "recall", "f1", "fpr": test metrics of the refit model,
       "n_support_vectors": total support vectors of the refit model,
       "train_seconds": seconds for the refit,
       "grid": [{"C": C, "gamma": g, "train_f1": mean train F1, "cv_f1": mean CV F1},
                ...all 16 settings...]}
    """
    seed = int(cfg["seed"])
    grid = GridSearchCV(
        make_pipeline(make_preprocessor(), SVC(kernel="rbf")),
        param_grid={"svc__C": [float(c) for c in cfg["rbf"]["C"]],
                    "svc__gamma": [float(g) for g in cfg["rbf"]["gamma"]]},
        scoring="f1",
        cv=StratifiedKFold(n_splits=int(cfg["rbf"]["cv_folds"]), shuffle=True,
                           random_state=seed),
        return_train_score=True,
        n_jobs=int(cfg["n_jobs"]),
    )
    grid.fit(X_sub, y_sub)

    r = grid.cv_results_
    rows = [{"C": float(r["param_svc__C"][i]),
             "gamma": float(r["param_svc__gamma"][i]),
             "train_f1": float(r["mean_train_score"][i]),
             "cv_f1": float(r["mean_test_score"][i])}
            for i in range(len(r["mean_train_score"]))]

    best_c = float(grid.best_params_["svc__C"])
    best_g = float(grid.best_params_["svc__gamma"])
    model = make_pipeline(make_preprocessor(),
                          SVC(kernel="rbf", C=best_c, gamma=best_g))
    t0 = time.perf_counter()
    model.fit(X_sub, y_sub)
    train_seconds = time.perf_counter() - t0

    return {"C": best_c, "gamma": best_g,
            **binary_metrics(y_test, model.predict(X_test)),
            "n_support_vectors": int(model.steps[-1][1].support_vectors_.shape[0]),
            "train_seconds": train_seconds, "grid": rows}


def task3_one_class(X_sub, y_sub, X_test, y_test, cat_test, cfg: dict, make_preprocessor) -> dict:
    """Task 3: one-class SVM trained on the NORMAL rows of the subsample only.

    For every nu in cfg["one_class"]["nu"], fit make_pipeline(make_preprocessor(),
    OneClassSVM(kernel="rbf", nu=nu)) on the rows with y_sub == 0. OneClassSVM.predict
    returns +1 for "inside" (normal) and -1 for "outside": convert -1 to 1 (attack) and
    +1 to 0 (normal) before computing metrics.

    Return:
      {"nu": cfg["one_class"]["chosen_nu"],
       "precision", "recall", "f1", "fpr": test metrics of the chosen run,
       "n_support_vectors": support vectors of the chosen run,
       "runs": [{"nu": nu, "detection_rate": recall on the testing set, "fpr": ...,
                 "per_category": per_category_detection(pred, cat_test)}, ...one per nu...]}
    """
    seed = int(cfg["seed"])
    nus = [float(nu) for nu in cfg["one_class"]["nu"]]
    X_normal = X_sub[y_sub == 0]

    models, runs = {}, []
    for nu in nus:
        model = make_pipeline(make_preprocessor(), OneClassSVM(kernel="rbf", nu=nu))
        model.fit(X_normal)
        models[nu] = model
        pred = (model.predict(X_test) == -1).astype(int)
        m = binary_metrics(y_test, pred)
        runs.append({"nu": nu, "detection_rate": m["recall"], "fpr": m["fpr"],
                     "precision": m["precision"], "f1": m["f1"],
                     "per_category": per_category_detection(pred, cat_test)})

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    fold_f1 = {nu: [] for nu in nus}
    for tr, va in cv.split(X_sub, y_sub):
        X_fit = X_sub.iloc[tr][y_sub[tr] == 0]
        for nu in nus:
            m = make_pipeline(make_preprocessor(), OneClassSVM(kernel="rbf", nu=nu))
            m.fit(X_fit)
            pred = (m.predict(X_sub.iloc[va]) == -1).astype(int)
            fold_f1[nu].append(binary_metrics(y_sub[va], pred)["f1"])
    cv_f1 = {nu: float(np.mean(v)) for nu, v in fold_f1.items()}
    selected_nu = max(nus, key=cv_f1.get)

    chosen = float(cfg["one_class"]["chosen_nu"])
    run = next(r for r in runs if r["nu"] == chosen)
    return {"nu": chosen,
            "precision": run["precision"], "recall": run["detection_rate"],
            "f1": run["f1"], "fpr": run["fpr"],
            "n_support_vectors": int(models[chosen].steps[-1][1].support_vectors_.shape[0]),
            "runs": runs,
            "cv_selection_f1": cv_f1, "selected_nu_cv": selected_nu}