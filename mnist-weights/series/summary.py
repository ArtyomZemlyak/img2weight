"""Export per-group accuracies and paired changes against the first ImageGen run."""
from pathlib import Path
import csv
import json
import numpy as np

root = Path(__file__).resolve().parent
results = json.loads((root / "results.json").read_text())
with (root/"summary.csv").open("w",newline="",encoding="utf-8-sig") as file:
    writer=csv.writer(file)
    writer.writerow(["split","sources","method","n","correct","accuracy_pct",
                     "fixed_vs_imagegen_center","lost_vs_imagegen_center"])
    for split, groups in results.items():
        with np.load(root/(split+"-predictions.npz")) as archive:
            labels = archive["labels"]
            original = labels==archive["imagegen-center_max"]
            for group, methods in groups.items():
                for method, stats in methods.items():
                    hits = labels==archive[group+"_"+method]
                    fixed = int((hits & ~original).sum())
                    lost = int((~hits & original).sum())
                    assert original.sum()+fixed-lost==stats["correct"]
                    writer.writerow([split,group,method,len(labels),stats["correct"],
                                     f"{100*hits.mean():.2f}",fixed,lost])
