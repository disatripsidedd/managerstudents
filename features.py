"""Единая подготовка признаков для обучения и для сервиса.

Один и тот же код используется и при обучении, и при инференсе,
чтобы не было расхождений между тем, что видела модель, и тем, что получает сервис.
"""
import numpy as np
import pandas as pd
from scipy import optimize
from scipy.special import expit
from sklearn.base import BaseEstimator, ClassifierMixin

CATEGORICAL = ["gender", "program"]
BINARY = ["international", "first_generation", "scholarship", "tuition_debt"]
NUMERIC = [
    "age_at_enrollment", "high_school_gpa", "admission_score", "attendance_pct",
    "study_hours_week", "part_time_job_hours", "lms_logins_week", "ai_tool_hours_week",
    "stress_index", "commute_km", "financial_aid_usd_k", "sem1_gpa", "sem1_credits_passed_pct",
]
RAW_FEATURES = CATEGORICAL + BINARY + NUMERIC

# Ожидаемые диапазоны по data_dictionary.txt — для валидации входа в сервисе
RANGES = {
    "age_at_enrollment": (15, 60),
    "high_school_gpa": (2, 5),  # русская шкала 2–5, переводится в 0–4 в service.py
    "admission_score": (0, 100),
    "attendance_pct": (0, 100),
    "study_hours_week": (0, 80),
    "part_time_job_hours": (0, 80),
    "lms_logins_week": (0, 100),
    "ai_tool_hours_week": (0, 80),
    "stress_index": (1, 10),
    "commute_km": (0, 500),
    "financial_aid_usd_k": (0, 100),
    "sem1_gpa": (2, 5),  # русская шкала 2–5, переводится в 0–4 в service.py
    "sem1_credits_passed_pct": (0, 100),
}


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Добавляет производные признаки. Не меняет исходные колонки."""
    out = df.copy()
    # Доля учебы в общей нагрузке: сколько времени уходит на учебу относительно работы
    out["study_to_work"] = out["study_hours_week"] / (out["part_time_job_hours"] + 1)
    # Учебная активность: сочетание посещаемости и входов в LMS
    out["engagement"] = out["attendance_pct"] / 100 * out["lms_logins_week"]
    # Академический сигнал первого семестра: GPA, нормированный на кредиты
    out["academic_score"] = out["sem1_gpa"] / 4 * out["sem1_credits_passed_pct"] / 100
    # Совокупная нагрузка, способная подтолкнуть к отчислению
    out["load_index"] = out["stress_index"] + out["part_time_job_hours"] / 10
    # Логарифмирование правосторонне скошенной частоты входов в LMS
    out["log_lms_logins_week"] = np.log1p(out["lms_logins_week"])
    return out


BASELINE_ENGINEERED = ["study_to_work", "engagement", "academic_score", "load_index"]
ENGINEERED = BASELINE_ENGINEERED + ["log_lms_logins_week"]
ALL_FEATURES = RAW_FEATURES + ENGINEERED

# 11 статистически значимых признаков, отобранных по Wald z-тестам и LRT
# (остальные 8 исходных признаков и 4 коллинеарных производных несут нулевой добавочный сигнал)
SELECTED_FEATURES = [
    "sem1_gpa",
    "attendance_pct",
    "part_time_job_hours",
    "stress_index",
    "study_hours_week",
    "tuition_debt",
    "admission_score",
    "scholarship",
    "first_generation",
    "commute_km",
    "log_lms_logins_week",
]


class SurvivalLogisticClassifier(BaseEstimator, ClassifierMixin):
    """Двухсеместровая логистическая модель выживаемости: p = 1 - (1 - sig(z))^2 = sig(z)(2 - sig(z))."""

    def __init__(self, l2: float = 1.0):
        self.l2 = l2

    def fit(self, X, y):
        X_arr = np.asarray(X, dtype=float)
        y_arr = np.asarray(y, dtype=float)
        self.classes_ = np.array([0, 1])
        Xd = np.column_stack([np.ones(len(y_arr)), X_arr])

        def obj_and_grad(w):
            z = Xd @ w
            s = expit(z)
            log_q = 2.0 * (-np.logaddexp(0.0, z))
            log_p = -np.logaddexp(0.0, -z) + np.log(2.0 - s)
            loss = -np.sum(y_arr * log_p + (1.0 - y_arr) * log_q) + 0.5 * self.l2 * np.sum(w[1:] ** 2)
            dz = 2.0 * (s - y_arr / (2.0 - s))
            grad = Xd.T @ dz
            grad[1:] += self.l2 * w[1:]
            return loss, grad

        res = optimize.minimize(obj_and_grad, np.zeros(Xd.shape[1]), jac=True, method="BFGS")
        self.intercept_ = float(res.x[0])
        self.coef_ = res.x[1:].copy()
        return self

    def predict_proba(self, X):
        X_arr = np.asarray(X, dtype=float)
        z = X_arr @ self.coef_ + self.intercept_
        s = expit(z)
        p1 = np.clip(s * (2.0 - s), 1e-12, 1.0 - 1e-12)
        return np.column_stack([1.0 - p1, p1])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)
