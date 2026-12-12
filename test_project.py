"""Минимальные тесты: формат сабмита, валидация входа, согласованность признаков."""
import pandas as pd
from pathlib import Path

from features import add_features, ALL_FEATURES
from service import RiskService, validate, ValidationError, DEMO_STUDENTS

ROOT = Path(__file__).parent


def _data(name):
    """Файлы данных ищем в папке data, если её нет — рядом с проектом."""
    for folder in (ROOT / "data", ROOT):
        if (folder / name).exists():
            return folder / name
    raise FileNotFoundError(name)


def _expect_validation_error(fn):
    try:
        fn()
    except ValidationError:
        return
    raise AssertionError("ожидалась ValidationError")


def test_submission_matches_template():
    sub = pd.read_csv(ROOT / "artifacts" / "submission.csv")
    sample = pd.read_csv(_data("sample_submission.csv"))
    assert list(sub.columns) == ["id", "dropout"]
    assert len(sub) == len(sample)
    assert (sub["id"].values == sample["id"].values).all()
    assert set(sub["dropout"].unique()) <= {0, 1}


def test_features_have_no_nans_on_train():
    tr = pd.read_csv(_data("train.csv"))
    feats = add_features(tr)[ALL_FEATURES]
    assert not feats.isna().any().any()


def test_validate_rejects_out_of_range():
    bad = dict(DEMO_STUDENTS[0], attendance_pct=150)
    _expect_validation_error(lambda: validate(bad))


def test_validate_rejects_missing_field():
    bad = {k: v for k, v in DEMO_STUDENTS[0].items() if k != "sem1_gpa"}
    _expect_validation_error(lambda: validate(bad))


def test_service_orders_risk_correctly():
    svc = RiskService()
    high = svc.predict(DEMO_STUDENTS[0])["risk_probability"]
    low = svc.predict(DEMO_STUDENTS[1])["risk_probability"]
    assert high > low
    assert svc.predict(DEMO_STUDENTS[0])["at_risk"] is True
    assert svc.predict(DEMO_STUDENTS[1])["at_risk"] is False
