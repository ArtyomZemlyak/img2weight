"""Package the numeric PNGs and a few test inputs for offline inference."""
import base64
import json
import sys
from pathlib import Path

root = Path(__file__).resolve().parent
sys.path.insert(0, str(root.parent))
from experiment import test_data

results = json.loads((root / "results.json").read_text())
models = {key: [result["correct"], base64.b64encode((root/(key+".png")).read_bytes()).decode()]
          for key,result in results.items()}
images, labels = test_data(root.parent.parent / "cache/mnist-test")
samples = [[int(y),base64.b64encode(x.tobytes()).decode()] for x,y in zip(images[:100],labels)]
template = (root / "viewer.template").read_text(encoding="utf-8")
(root / "models.html").write_text(template.replace("MODEL_DATA",json.dumps(models))
                                  .replace("SAMPLE_DATA",json.dumps(samples)),encoding="utf-8")
