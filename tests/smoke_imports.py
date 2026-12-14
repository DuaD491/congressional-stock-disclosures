"""Import every ml/ script to verify the refactor did not break imports."""
import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ML = ROOT / "ml"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ML))
# Direct execution puts the script's own directory on sys.path; mirror that
# for the interpretability sibling imports.
sys.path.insert(0, str(ML / "interpretability"))

failures = []
files = sorted(
    list(ML.glob("*.py"))
    + list((ML / "feature_experiments").glob("*.py"))
    + list((ML / "interpretability").glob("*.py"))
    + list((ML / "ml_core").glob("*.py"))
    + list((ML / "archive_experiments").glob("*.py"))
)
for path in files:
    if path.name == "__init__.py":
        continue
    name = f"smoke_{path.stem}"
    try:
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        print(f"ok   {path.relative_to(ML)}")
    except BaseException as exc:  # noqa: BLE001
        failures.append((path, exc))
        print(f"FAIL {path.relative_to(ML)}: {type(exc).__name__}: {exc}")

print(f"\n{len(files)} files, {len(failures)} failures")
sys.exit(1 if failures else 0)
