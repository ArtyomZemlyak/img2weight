"""Second, explicitly exploratory run. Vary only the kernel bank."""
from build import (torch, np, json, HERE, CACHE, PROVIDERS, kernels, register, oriented,
                   integrate, variants, pack, pool, readout, evaluate, test_data, digest)

g = torch.cat([oriented(p) for p in PROVIDERS])
height = integrate(variants(register(g, integrate(g)[:,0]), vector=True))
height = (height / height.flatten(1).amax(1)[:,None,None,None].clamp_min(.001)*1.5).clamp_max(1)
rng = np.random.default_rng(20261215)
banks = {"free-ig":kernels("imagegen","free"),"free-nb":kernels("nano","free")}
for i in range(20):
    banks[f"random-{i:02}"] = torch.tensor(rng.uniform(-1,1,(4,1,3,3)),dtype=torch.float32)


def model(k):
    return pack(k,*readout(pool(height,k,4),"mean"))


np.testing.assert_array_equal(model(kernels("imagegen")).numpy(),np.load(HERE/"relief-weights.npy"))
models = {key:(model(k),4) for key,k in banks.items()}
pred = {}
result = evaluate(models,test_data(CACHE),pred)
stats = {}
for key,(p,_) in models.items():
    stats[key] = dict(correct=result[key],sha256=digest(p))
    if key.startswith("free"):
        np.save(HERE/(key+"-predictions.npy"),pred[key])
        np.save(HERE/(key+"-weights.npy"),p.numpy().astype("<f4"))
        print(key, result[key], p[:36].reshape(4,9).numpy().round(1))
(HERE/"free-results.json").write_text(json.dumps(stats,indent=2)+"\n",newline="\n")
random = [n for k,n in result.items() if k.startswith("random")]
print("random: min, mean, max", min(random),np.mean(random),max(random))
