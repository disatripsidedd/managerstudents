"""Запуск тестов без pytest: python run_tests.py"""
import test_project as t
tests = [v for k, v in vars(t).items() if k.startswith("test_")]
ok = 0
for fn in tests:
    try:
        fn(); ok += 1; print("PASS", fn.__name__)
    except Exception as e:
        print("FAIL", fn.__name__, type(e).__name__, e)
print(f"\n{ok}/{len(tests)} passed")
