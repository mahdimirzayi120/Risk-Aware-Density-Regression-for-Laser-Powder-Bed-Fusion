"""Risk-aware regression of LPBF relative density."""
import json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
CFG = json.loads((ROOT / "configs" / "default.json").read_text())
TAU, TAU_C = CFG["tau"], CFG["tau_critical"]
TAB, FIG, PRED = (ROOT / "results" / d for d in ("tables", "figures", "predictions"))
for _p in (TAB, FIG, PRED):
    _p.mkdir(parents=True, exist_ok=True)
