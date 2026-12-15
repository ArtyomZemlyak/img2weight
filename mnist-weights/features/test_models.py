"""Evaluate the frozen tensors and retain all candidates, including controls."""
from build import HERE, OUT, CACHE, json, np, torch, test_data, evaluate, digest, PROVIDERS, oriented, integrate
import csv


def main():
    selected = json.loads((HERE / "catalog.json").read_text(encoding="utf-8-sig"))
    frozen = json.loads((HERE / "validation.json").read_text())
    models = {}
    with np.load(OUT / "models.npz") as data:
        assert set(data.files) == set(frozen)
        for key, meta in frozen.items():
            p = torch.tensor(data[key])
            if digest(p) != meta["sha256"]:
                raise ValueError(f"{key} differs from the frozen build")
            models[key] = (p, meta["pool"])
    assert set(selected).issubset(models)
    vectors = []
    for provider in PROVIDERS:
        g = oriented(provider)
        vectors.append(torch.cat([g, integrate(g)], dim=1))
    np.save(HERE / "vectors.npy", torch.stack(vectors).numpy().astype("<f4"))
    x, y = test_data(CACHE)
    predictions = {}
    scores = evaluate(models, (x, y), predictions)
    with (HERE / "scores.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["model", "validation_correct", "test_correct", "total"])
        for key, meta in frozen.items():
            writer.writerow([key,meta["validation"],scores[key],len(y)])
    results = {}
    for key,(slug,title) in selected.items():
        p,size = models[key]
        pr = predictions[key]
        confusion = np.bincount(y * 10 + pr, minlength=100).reshape(10,10)
        results[slug] = dict(key=key, correct=scores[key], pool=size,
                             confusion=confusion.tolist(), validation=frozen[key]["validation"])
        print(slug, frozen[key]["validation"], scores[key])
        np.save(HERE / (slug + "-predictions.npy"), pr)
        np.save(HERE / (slug + "-weights.npy"), p.numpy().astype("<f4"))
    (HERE / "results.json").write_text(json.dumps(results,indent=2)+"\n", newline="\n")


if __name__ == "__main__":
    main()
