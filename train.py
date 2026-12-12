"""Обучение модели риска отчисления.

Этапы:
1. 10x5 повторяемая стратифицированная кросс-валидация (50 фолдов) для сравнения:
   - logreg_baseline: исходная сбалансированная логистическая регрессия с инженерными признаками;
   - hgb: настроенный градиентный бустинг с early stopping без искажения весов;
   - logreg_l1: калиброванная логистическая регрессия с L1-отбором на всех сырых признаках;
   - logreg_selected: калиброванная логистическая регрессия на 11 значимых признаках;
   - survival_logreg: двухсеместровая логистическая модель выживаемости (p = 1 - (1 - sig(z))^2).
2. Строгий вложенный подбор гибридного порога (сглаженный эмпирический + байесовский plug-in) под macro-F1.
3. Финальное обучение лучшего варианта на всём train, прогноз на test, сабмит.
4. Сохранение модели и метрик.

Запуск из папки проекта:  python train.py --data ./data --out ./artifacts
"""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score, log_loss, recall_score, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from features import (
    ALL_FEATURES,
    BASELINE_ENGINEERED,
    BINARY,
    CATEGORICAL,
    NUMERIC,
    SELECTED_FEATURES,
    SurvivalLogisticClassifier,
    add_features,
)

SEED = 42
N_FOLDS = 5
N_REPEATS = 10


def build_models():
    """Словарь моделей. Все они принимают один и тот же DataFrame с ALL_FEATURES."""
    num_all = NUMERIC + BINARY + BASELINE_ENGINEERED
    raw_num = NUMERIC + BINARY

    logreg_baseline = make_pipeline(
        ColumnTransformer(
            [
                ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
                ("num", StandardScaler(), num_all),
            ],
            remainder="drop",
        ),
        LogisticRegression(max_iter=3000, class_weight="balanced", C=1.0),
    )

    hgb = make_pipeline(
        ColumnTransformer(
            [
                ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
                ("num", "passthrough", raw_num),
            ],
            remainder="drop",
        ),
        HistGradientBoostingClassifier(
            learning_rate=0.04,
            max_iter=200,
            max_depth=4,
            max_leaf_nodes=15,
            min_samples_leaf=40,
            l2_regularization=5.0,
            early_stopping=True,
            random_state=SEED,
        ),
    )

    logreg_l1 = make_pipeline(
        ColumnTransformer(
            [
                ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
                ("num", StandardScaler(), raw_num),
            ],
            remainder="drop",
        ),
        LogisticRegression(l1_ratio=1.0, solver="saga", C=0.08, max_iter=3000, random_state=SEED),
    )

    logreg_selected = make_pipeline(
        ColumnTransformer(
            [
                ("num", StandardScaler(), SELECTED_FEATURES),
            ],
            remainder="drop",
        ),
        LogisticRegression(max_iter=3000, C=0.5),
    )

    survival_logreg = make_pipeline(
        ColumnTransformer(
            [
                ("num", StandardScaler(), SELECTED_FEATURES),
            ],
            remainder="drop",
        ),
        SurvivalLogisticClassifier(l2=1.0),
    )

    return {
        "logreg_baseline": logreg_baseline,
        "hgb": hgb,
        "logreg_l1": logreg_l1,
        "logreg_selected": logreg_selected,
        "survival_logreg": survival_logreg,
    }


def best_smooth_threshold(y, proba):
    """Порог, максимизирующий гауссово-сглаженную кривую macro-F1 (снижает дисперсию порога)."""
    grid = np.linspace(0.25, 0.85, 241)
    scores = np.array([f1_score(y, (proba >= t).astype(int), average="macro") for t in grid])
    idx = np.arange(len(grid))
    kernel = np.exp(-0.5 * ((idx[:, None] - idx[None, :]) / 6.0) ** 2)
    kernel /= kernel.sum(axis=1, keepdims=True)
    smooth = kernel @ scores
    best_i = int(np.argmax(smooth))
    return float(grid[best_i]), float(scores[best_i])


def best_plugin_threshold(proba):
    """Точный байесовский plug-in порог, максимизирующий ожидаемый macro-F1 за O(n log n)."""
    order = np.argsort(-proba)
    ps = proba[order]
    n = len(ps)
    p_tot = ps.sum()
    n_tot = n - p_tot
    tp = np.cumsum(ps)
    k = np.arange(1, n + 1)
    fp = k - tp
    fn = p_tot - tp
    tn = n_tot - fp
    mf1 = 0.5 * (2.0 * tp / np.maximum(2.0 * tp + fp + fn, 1e-12) + 2.0 * tn / np.maximum(2.0 * tn + fn + fp, 1e-12))
    best_i = int(np.argmax(mf1))
    return float(0.5 * (ps[best_i] + ps[min(best_i + 1, n - 1)]))


def best_hybrid_threshold(y, proba):
    """Гибридный порог: среднее между сглаженным эмпирическим и байесовским plug-in порогом."""
    t_smooth, _ = best_smooth_threshold(y, proba)
    t_plugin = best_plugin_threshold(proba)
    return float(0.5 * (t_smooth + t_plugin))


def _select_threshold(name, y_sub, p_sub):
    if name == "logreg_baseline":
        return best_smooth_threshold(y_sub, p_sub)[0]
    return best_hybrid_threshold(y_sub, p_sub)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=None, help="папка с train.csv (по умолчанию: data, иначе текущая папка)")
    ap.add_argument("--out", default="artifacts", help="куда сохранить модель, метрики и сабмит")
    args = ap.parse_args()

    if args.data is None:
        args.data = "data" if (Path("data") / "train.csv").exists() else "."
    data_dir, out_dir = Path(args.data), Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    train = pd.read_csv(data_dir / "train.csv")
    test = pd.read_csv(data_dir / "test.csv")
    sample = pd.read_csv(data_dir / "sample_submission.csv")

    X = add_features(train)[ALL_FEATURES]
    y = train["dropout"].to_numpy()
    X_test = add_features(test)[ALL_FEATURES]

    rskf = RepeatedStratifiedKFold(n_splits=N_FOLDS, n_repeats=N_REPEATS, random_state=SEED)
    models = build_models()
    n_samples = len(y)

    # 1. Повторяемая кросс-валидация каждой модели: N_REPEATS полных OOF-векторов
    oofs = {name: np.zeros((N_REPEATS, n_samples), dtype=float) for name in models}
    splits_by_repeat = [[] for _ in range(N_REPEATS)]

    for fold_idx, (tr_idx, va_idx) in enumerate(rskf.split(X, y)):
        rep = fold_idx // N_FOLDS
        splits_by_repeat[rep].append((tr_idx, va_idx))
        X_tr, y_tr = X.iloc[tr_idx], y[tr_idx]
        X_va = X.iloc[va_idx]
        for name, model in models.items():
            fitted_fold = clone(model).fit(X_tr, y_tr)
            oofs[name][rep, va_idx] = fitted_fold.predict_proba(X_va)[:, 1]

    # 2. Оценка всех моделей-кандидатов
    candidates = {name: [name] for name in models}

    report = {}
    cand_mean_oofs = {}
    best_name, best_thr, best_score = None, None, (-1.0, -1.0)

    for cand, parts in candidates.items():
        cand_oofs = np.mean([oofs[p] for p in parts], axis=0)
        cand_mean_oof = cand_oofs.mean(axis=0)
        cand_mean_oofs[cand] = cand_mean_oof

        nested_f1s = []
        rep_aucs = []
        rep_lls = []
        rep_thrs = []

        for rep in range(N_REPEATS):
            oof_r = cand_oofs[rep]
            rep_aucs.append(roc_auc_score(y, oof_r))
            rep_lls.append(log_loss(y, np.clip(oof_r, 1e-6, 1.0 - 1e-6)))
            rep_thrs.append(_select_threshold(cand, y, oof_r))

            nested_pred_r = np.zeros(n_samples, dtype=int)
            for tr_idx, va_idx in splits_by_repeat[rep]:
                t_fold = _select_threshold(cand, y[tr_idx], oof_r[tr_idx])
                nested_pred_r[va_idx] = (oof_r[va_idx] >= t_fold).astype(int)
            nested_f1s.append(f1_score(y, nested_pred_r, average="macro"))

        nested_macro_f1 = float(np.mean(nested_f1s))
        mean_auc = float(np.mean(rep_aucs))
        mean_ll = float(np.mean(rep_lls))
        mean_thr = float(np.mean(rep_thrs))
        oof_macro_f1 = float(f1_score(y, (cand_mean_oof >= mean_thr).astype(int), average="macro"))

        report[cand] = {
            "nested_macro_f1": round(nested_macro_f1, 4),
            "oof_macro_f1": round(oof_macro_f1, 4),
            "roc_auc": round(mean_auc, 5),
            "log_loss": round(mean_ll, 5),
            "best_threshold": round(mean_thr, 4),
        }
        print(
            f"{cand:16s} nested_F1={nested_macro_f1:.4f} oof_F1={oof_macro_f1:.4f} "
            f"AUC={mean_auc:.5f} LL={mean_ll:.5f} thr={mean_thr:.4f}"
        )

        score_key = (nested_macro_f1, mean_auc)
        if score_key > best_score:
            best_name, best_thr, best_score = cand, mean_thr, score_key

    chosen_parts = candidates[best_name]
    chosen_oof = cand_mean_oofs[best_name]
    pred_oof = (chosen_oof >= best_thr).astype(int)
    recall_risk = float(recall_score(y, pred_oof))

    print(
        f"\nВыбран вариант: {best_name} "
        f"(nested_macro_f1={report[best_name]['nested_macro_f1']:.4f}, "
        f"AUC={report[best_name]['roc_auc']:.5f}, порог={best_thr:.4f})"
    )
    report["chosen"] = {
        "name": best_name,
        "parts": chosen_parts,
        "threshold": round(best_thr, 4),
        "recall_risk_class_oof": round(recall_risk, 4),
    }

    print("\nOOF classification report (выбранный вариант):")
    print(classification_report(y, pred_oof, target_names=["stay (0)", "dropout (1)"], digits=3))

    # 3. Финальное обучение на всём train и прогноз на test
    fitted = {}
    for name in chosen_parts:
        fitted[name] = clone(models[name]).fit(X, y)
    test_proba = np.mean([fitted[p].predict_proba(X_test)[:, 1] for p in chosen_parts], axis=0)

    test_pred = (test_proba >= best_thr).astype(int)
    submission = pd.DataFrame({"id": test["id"], "dropout": test_pred})

    # Проверка формата перед сохранением
    assert list(submission.columns) == list(sample.columns), "колонки не совпадают с шаблоном"
    assert (submission["id"].values == sample["id"].values).all(), "порядок id не совпадает с шаблоном"
    assert len(submission) == len(sample), "число строк не совпадает с шаблоном"
    assert set(submission["dropout"].unique()) <= {0, 1}

    submission.to_csv(out_dir / "submission.csv", index=False, encoding="utf-8")
    print(f"\nПрогноз на test: доля класса 1 = {test_pred.mean():.3f} (в train {y.mean():.3f})")

    # 4. Сохранение артефактов для сервиса
    bundle = {"models": fitted, "parts": chosen_parts, "threshold": best_thr, "features": ALL_FEATURES}
    joblib.dump(bundle, out_dir / "model.joblib")
    (out_dir / "metrics.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"Сохранено в {out_dir}: submission.csv, model.joblib, metrics.json")


if __name__ == "__main__":
    main()
