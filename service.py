"""Прототип сервиса раннего предупреждения о риске отчисления.

Что делает:
- принимает данные студента на конец первого семестра;
- проверяет их по диапазонам из словаря данных;
- возвращает вероятность риска, уровень, понятные причины и меры поддержки.

Важно: данные синтетические. Сервис демонстрирует подход, но не предназначен
для решений о реальных студентах (см. README, раздел об ограничениях).

Запуск демо:      python service.py --demo
Веб-интерфейс:    python service.py --serve --port 8000  (затем открыть http://127.0.0.1:8000)
Пример запроса:   curl -X POST localhost:8000/predict -H 'Content-Type: application/json' -d @student.json
"""
import argparse
import json
import re
import threading
import uuid
from datetime import datetime
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import joblib
import pandas as pd

from features import ALL_FEATURES, RANGES, RAW_FEATURES, BINARY, CATEGORICAL, add_features

ARTIFACT_PATH = Path(__file__).parent / "artifacts" / "model.joblib"

VALID_GENDERS = {"Female", "Male", "Non-binary"}
VALID_PROGRAMS = {
    "Computer Science", "Business", "Health Sciences", "Engineering",
    "Arts & Humanities", "Natural Sciences", "Education", "Law",
}

# Пороги для объяснимых причин. Это не модель, а понятные ориентиры для куратора.
REASON_RULES = [
    ("sem1_credits_passed_pct", lambda v: v < 50,
     "Сдано менее половины кредитов первого семестра",
     "academic"),
    ("sem1_gpa", lambda v: v < 2.0,
     "Низкий средний балл первого семестра",
     "academic"),
    ("attendance_pct", lambda v: v < 70,
     "Низкая посещаемость",
     "engagement"),
    ("study_hours_week", lambda v: v < 7,
     "Мало самостоятельной учёбы",
     "engagement"),
    ("lms_logins_week", lambda v: v < 2,
     "Редко заходит в систему обучения",
     "engagement"),
    ("stress_index", lambda v: v >= 7,
     "Высокий уровень стресса",
     "wellbeing"),
    ("part_time_job_hours", lambda v: v >= 20,
     "Много часов оплачиваемой работы рядом с учёбой",
     "finance"),
    ("tuition_debt", lambda v: v == 1,
     "Есть просрочка оплаты обучения",
     "finance"),
    ("financial_aid_usd_k", lambda v: v < 1,
     "Почти нет финансовой поддержки",
     "finance"),
]

# Три меры поддержки, которые предлагает вуз. Текст каждой собирается из факторов, которые
# действительно сработали у конкретного студента.
ACADEMIC_TEXT = ("Академическая поддержка: назначить наставника, провести консультацию по сдаче "
                 "пересдач и составить план ликвидации академических задолженностей.")
ENGAGEMENT_FIELDS = {"attendance_pct", "study_hours_week", "lms_logins_week"}
FINANCE_FIELDS = {"tuition_debt", "financial_aid_usd_k", "part_time_job_hours"}
ALL_TRIGGER_FIELDS = ENGAGEMENT_FIELDS | FINANCE_FIELDS | {"stress_index", "sem1_gpa", "sem1_credits_passed_pct"}


def _engagement_text(fields):
    program = bool(fields - {"attendance_pct"})
    monitor = "attendance_pct" in fields
    if program and monitor:
        return ("Вовлечённость в учёбу: подключить студента к дополнительной образовательной программе "
                "вуза и еженедельно отслеживать посещаемость, чтобы вовремя заметить выпадение из учебного процесса.")
    if monitor:
        return ("Вовлечённость в учёбу: еженедельно отслеживать посещаемость, чтобы вовремя заметить "
                "выпадение из учебного процесса.")
    return "Вовлечённость в учёбу: подключить студента к дополнительной образовательной программе вуза."


def _life_text(fields, far_commute):
    items = []
    if fields & FINANCE_FIELDS:
        items.append("проверить право на стипендию и помощь, согласовать рассрочку оплаты "
                     "и при необходимости снизить нагрузку от работы")
    if "stress_index" in fields:
        items.append("предложить консультацию психолога")
    if far_commute:
        items.append("предложить место в общежитии рядом с вузом, чтобы долгая дорога не мешала учёбе")
    prefix = "Финансы, быт и благополучие: " if (fields & (FINANCE_FIELDS | {"stress_index"})) else "Быт: "
    return prefix + "; ".join(items) + "."


# Какая мера закрывает какую категорию причин
MEASURE_OF_CATEGORY = {
    "academic": "academic",
    "engagement": "engagement",
    "finance": "life",
    "wellbeing": "life",
}


# Студент живёт дальше этого расстояния (км) — вузу стоит предложить общежитие.
# Это не фактор риска: в данных расстояние почти не связано с отчислением.
LONG_COMMUTE_KM = 40


class ValidationError(ValueError):
    pass


def validate(student: dict) -> dict:
    """Проверяет наличие полей, типы и диапазоны. Возвращает очищенный словарь."""
    missing = [f for f in RAW_FEATURES if f not in student]
    if missing:
        raise ValidationError(f"Не хватает полей: {', '.join(missing)}")

    clean = {}
    if student["gender"] not in VALID_GENDERS:
        raise ValidationError(f"gender должен быть одним из {sorted(VALID_GENDERS)}")
    if student["program"] not in VALID_PROGRAMS:
        raise ValidationError(f"program должен быть одним из {sorted(VALID_PROGRAMS)}")
    clean["gender"], clean["program"] = student["gender"], student["program"]

    for f in BINARY:
        v = student[f]
        if v not in (0, 1):
            raise ValidationError(f"{f} должен быть 0 или 1")
        clean[f] = int(v)

    for f, (lo, hi) in RANGES.items():
        try:
            v = float(student[f])
        except (TypeError, ValueError):
            raise ValidationError(f"{f} должен быть числом")
        if not lo <= v <= hi:
            raise ValidationError(f"{f}={v} вне допустимого диапазона [{lo}, {hi}]")
        clean[f] = v
    # Школьный балл вводится по русской шкале 2–5. Модель обучена на шкале GPA 0–4,
    # поэтому переводим линейно: (балл − 2) × 4 / 3. Соответствие условное.
    clean["high_school_gpa"] = round((clean["high_school_gpa"] - 2) * 4 / 3, 4)
    clean["sem1_gpa"] = round((clean["sem1_gpa"] - 2) * 4 / 3, 4)
    return clean


class RiskService:
    def __init__(self, artifact_path: Path = ARTIFACT_PATH):
        bundle = joblib.load(artifact_path)
        # Ровно те модели, которые выбрало обучение (одна или среднее нескольких)
        self.models = [bundle["models"][p] for p in bundle["parts"]]
        self.threshold = bundle["threshold"]

    def predict(self, student: dict) -> dict:
        clean = validate(student)
        frame = add_features(pd.DataFrame([clean]))[ALL_FEATURES]
        proba = float(sum(m.predict_proba(frame)[0, 1] for m in self.models) / len(self.models))
        at_risk = proba >= self.threshold

        reasons = self._reasons(clean)
        far = clean["commute_km"] >= LONG_COMMUTE_KM
        recommendations = self._recommendations(reasons, far)
        # Если в риске, но ни одна группа причин не сработала, предлагаем все три меры
        if not recommendations and at_risk:
            recommendations = self._recommendations(reasons, far, all_measures=True)
        return {
            "risk_probability": round(proba, 3),
            "risk_percent": round(proba * 100, 1),
            "threshold": round(self.threshold, 2),
            "at_risk": bool(at_risk),
            "level": self._level(proba),
            "reasons": reasons,
            "recommendations": recommendations,
            "disclaimer": "Синтетические данные. Не использовать для решений о реальных студентах.",
        }

    @staticmethod
    def _level(p: float) -> str:
        if p >= 0.8:
            return "высокий"
        if p >= 0.5:
            return "повышенный"
        return "низкий"

    @staticmethod
    def _reasons(clean: dict) -> list:
        found = []
        for field, rule, text, category in REASON_RULES:
            if rule(clean[field]):
                found.append({"text": text, "category": category, "field": field})
        return found

    @staticmethod
    def _recommendations(reasons: list, far_commute: bool, all_measures: bool = False) -> list:
        """Меры поддержки: только по сработавшим факторам. Фразы строятся из этих же факторов."""
        fields = {r["field"] for r in reasons}
        cats = {MEASURE_OF_CATEGORY[r["category"]] for r in reasons}
        if all_measures:
            fields = set(ALL_TRIGGER_FIELDS)
            cats = {"academic", "engagement", "life"}
        if far_commute:
            cats.add("life")
        result = []
        if "academic" in cats:
            result.append(ACADEMIC_TEXT)
        if "engagement" in cats:
            result.append(_engagement_text(fields & ENGAGEMENT_FIELDS))
        if "life" in cats:
            result.append(_life_text(fields, far_commute))
        return result


DEMO_STUDENTS = [
    {  # Высокий риск: слабый первый семестр, низкая посещаемость, долг по оплате
        "gender": "Male", "program": "Business", "age_at_enrollment": 19, "international": 0,
        "first_generation": 1, "scholarship": 0, "high_school_gpa": 3.95, "admission_score": 58,
        "attendance_pct": 61.0, "study_hours_week": 4.5, "part_time_job_hours": 24,
        "lms_logins_week": 1.2, "ai_tool_hours_week": 0.6, "stress_index": 8.1,
        "commute_km": 22.0, "financial_aid_usd_k": 0.5, "tuition_debt": 1,
        "sem1_gpa": 3.05, "sem1_credits_passed_pct": 42.0,
    },
    {  # Низкий риск: сильные показатели
        "gender": "Female", "program": "Computer Science", "age_at_enrollment": 18,
        "international": 0, "first_generation": 0, "scholarship": 1, "high_school_gpa": 4.85,
        "admission_score": 92, "attendance_pct": 91.0, "study_hours_week": 16.0,
        "part_time_job_hours": 0, "lms_logins_week": 7.5, "ai_tool_hours_week": 3.0,
        "stress_index": 3.2, "commute_km": 6.0, "financial_aid_usd_k": 5.0, "tuition_debt": 0,
        "sem1_gpa": 4.63, "sem1_credits_passed_pct": 96.0,
    },
]


DATA_FILE = Path(__file__).parent / "students.json"
PHONE_MIN_DIGITS, PHONE_MAX_DIGITS = 10, 15


class StudentStore:
    """Хранит заявки студентов в JSON-файле, чтобы они сохранялись после перезапуска."""

    def __init__(self, path=DATA_FILE):
        self.path = Path(path)
        self.lock = threading.Lock()
        self.records = []
        if self.path.exists():
            try:
                self.records = json.loads(self.path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                self.records = []

    def _save(self):
        self.path.write_text(json.dumps(self.records, ensure_ascii=False, indent=2), encoding="utf-8")

    def add(self, record):
        with self.lock:
            self.records.append(record)
            self._save()

    def find(self, record_id):
        return next((r for r in self.records if r["id"] == record_id), None)

    def update(self, record_id, **fields):
        with self.lock:
            record = self.find(record_id)
            if record is None:
                return None
            record.update(fields)
            self._save()
            return record

    def remove(self, record_id):
        with self.lock:
            before = len(self.records)
            self.records = [r for r in self.records if r["id"] != record_id]
            if len(self.records) == before:
                return False
            self._save()
            return True

    def clear(self):
        with self.lock:
            self.records = []
            self._save()

    def visible(self):
        """Заявки, которые видит администратор: низкий риск сразу, высокий после запроса помощи."""
        with self.lock:
            rows = [r for r in self.records if r["visible"]]
        rows.sort(key=lambda r: r["risk_percent"], reverse=True)
        return rows


def submit_survey(service, store, payload):
    """Опрос студента: считаем риск и сохраняем заявку."""
    name = str(payload.get("full_name", "")).strip()
    if not name:
        raise ValidationError("Введите ФИО студента")
    result = service.predict(payload)
    record = {
        "id": uuid.uuid4().hex,
        "full_name": name,
        "program": payload.get("program", ""),
        "risk_percent": round(result["risk_probability"] * 100),
        "level": result["level"],
        "at_risk": result["at_risk"],
        "phone": None,
        # Низкий риск видно администратору сразу. Высокий риск — только после запроса помощи.
        "visible": not result["at_risk"],
        "submitted_at": datetime.now().isoformat(timespec="minutes"),
    }
    store.add(record)
    return {**result, "id": record["id"]}


def request_help(store, payload):
    """Студент с высоким риском оставляет телефон и запрашивает помощь."""
    record_id = payload.get("id")
    phone = str(payload.get("phone", "")).strip()
    digits = re.sub(r"\D", "", phone)
    if not PHONE_MIN_DIGITS <= len(digits) <= PHONE_MAX_DIGITS:
        raise ValidationError("Введите номер телефона, например +79179675252")
    record = store.find(record_id)
    if record is None:
        raise ValidationError("Заявка не найдена. Пройдите опрос заново.")
    if not record["at_risk"]:
        raise ValidationError("Запрос помощи доступен только при высоком риске.")
    store.update(record_id, phone=phone, visible=True)
    return {"ok": True}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true", help="показать оценку двух примеров")
    ap.add_argument("--serve", action="store_true", help="запустить сайт и API")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--host", default="127.0.0.1", help="0.0.0.0 — открыть для телефона в той же Wi-Fi сети")
    args = ap.parse_args()

    service = RiskService()
    store = StudentStore()

    if args.demo or not args.serve:
        for i, s in enumerate(DEMO_STUDENTS, 1):
            print(f"\n=== Пример {i} ===")
            print(json.dumps(service.predict(s), ensure_ascii=False, indent=2))

    if args.serve:
        handler = _make_handler(service, store)
        server = HTTPServer((args.host, args.port), handler)
        shown = "127.0.0.1" if args.host == "0.0.0.0" else args.host
        print(f"Откройте в браузере: http://{shown}:{args.port}")
        if args.host == "0.0.0.0":
            print("С телефона откройте адрес компьютера в локальной сети (см. инструкцию)")
        print("Остановить сервер: Ctrl+C")
        server.serve_forever()


def _make_handler(service: RiskService, store: StudentStore):
    class Handler(BaseHTTPRequestHandler):
        def _send(self, code, payload):
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _read_json(self):
            length = int(self.headers.get("Content-Length", 0))
            return json.loads(self.rfile.read(length) or b"{}")

        def _send_file(self, name, content_type):
            path = Path(__file__).parent / name
            if not path.exists():
                return self._send(404, {"error": "not found"})
            data = path.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _send_page(self):
            page = (Path(__file__).parent / "index.html").read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(page)))
            self.end_headers()
            self.wfile.write(page)

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                self._send_page()
            elif self.path == "/assets/sgtu-campus.webp":
                self._send_file("assets/sgtu-campus.webp", "image/webp")
            elif self.path == "/students":
                self._send(200, store.visible())
            else:
                self._send(404, {"error": "not found"})

        def do_POST(self):
            try:
                payload = self._read_json()
                if self.path == "/predict":
                    self._send(200, service.predict(payload))
                elif self.path == "/survey":
                    self._send(200, submit_survey(service, store, payload))
                elif self.path == "/help":
                    self._send(200, request_help(store, payload))
                elif self.path == "/students/delete":
                    if not store.remove(payload.get("id")):
                        raise ValidationError("Студент не найден")
                    self._send(200, {"ok": True})
                elif self.path == "/students/clear":
                    store.clear()
                    self._send(200, {"ok": True})
                else:
                    self._send(404, {"error": "not found"})
            except ValidationError as e:
                self._send(400, {"error": str(e)})
            except json.JSONDecodeError:
                self._send(400, {"error": "тело запроса должно быть JSON"})

        def log_message(self, fmt, *args):
            pass  # тихий режим, чтобы не засорять вывод

    return Handler


if __name__ == "__main__":
    main()
