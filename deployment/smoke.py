"""Run actual inference on one bundled painting without any training dataset."""
import json
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))
import inference as inf
engine = inf.load_engine(device="cpu")
example = inf.load_examples()[0]
for mode in inf.MODES:
    result = inf.predict_path(engine, example["path"], mode=mode)
    assert result["probs"].shape == (9,) and abs(result["probs"].sum() - 1) < 1e-8
    print(json.dumps({"mode": mode, "top": result["top"], "seconds": result["seconds"]}))
