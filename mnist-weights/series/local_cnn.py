"""Two generative passes per provider, local convolution then dense readout."""
import json
from itertools import permutations
from evaluate import ROOT, CACHE, test_data, extra_data, serialize, signed, read_rgb, report
from parameters import extract
import torch
import torch.nn.functional as F
import numpy as np


class SmallCNN(torch.nn.Module):
    def __init__(self, q):
        super().__init__()
        data = torch.tensor(q, dtype=torch.float32).flatten()/255
        conv = data[:40].reshape(4,10)
        self.register_buffer("kernel",conv[:,:9].reshape(4,1,3,3).contiguous())
        self.register_buffer("b1",conv[:,9].contiguous())
        self.register_buffer("W2",data[50:].reshape(10,784))
        self.register_buffer("b2",data[40:50])

    def forward(self, x):
        h = F.conv2d(x,self.kernel,self.b1,padding=1)
        z = F.avg_pool2d(F.relu(h),2)
        return F.linear(z.flatten(1),self.W2,self.b2)


def build(provider):
    ext = "jpg" if provider=="nano" else "png"
    first = extract(ROOT/f"{provider}-small-source.{ext}",5,10)
    prompt = (ROOT/f"{provider}out.txt").read_text()
    assert json.dumps(first.tolist(),separators=(",",":")) in prompt
    output = extract(ROOT/f"{provider}-{provider}out-source.{ext}",112,70)
    # 4 channels × 10 class blocks, 14×14 scalar connections per block
    w2 = output.reshape(4,2,14,5,14).transpose(1,3,0,2,4).reshape(10,784)
    data = np.concatenate((first.flatten(),w2.flatten())).reshape(30,263)
    name = ROOT/(provider+"-local")
    serialize(name.with_suffix(".png"),data)
    recovered = signed(read_rgb(name.with_suffix(".png")))
    np.testing.assert_array_equal(recovered,data)
    model = SmallCNN(recovered).eval()
    torch.jit.trace(model,torch.zeros(1,1,28,28)).save(str(name.with_suffix(".pt")))
    return torch.jit.load(str(name.with_suffix(".pt"))).eval(), first/255, w2/255


@torch.inference_mode()
def main():
    models = {k:build(k) for k in ("imagegen","nano")}
    stats={}
    for split, dataset in [("test",test_data(CACHE)),("extra",extra_data())]:
        images, labels = dataset
        stats[split]={}
        x = torch.from_numpy(images.astype(np.float32)/255)[:,None]
        for k,(model,first,w2) in models.items():
            out = torch.cat([model(b) for b in x.split(160)])
            # Independently calculate a batch using NumPy windows.
            patches = np.lib.stride_tricks.sliding_window_view(
                np.pad(images[:100]/255,((0,0),(1,1),(1,1))), (3,3), axis=(1,2))
            y = patches.reshape(-1,9) @ first[:4,:9].T + first[:4,9]
            avg = y.clip(0).reshape(100,14,2,14,2,4).mean((2,4))
            logits = avg.transpose(0,3,1,2).reshape(100,-1) @ w2.T + first[4]
            np.testing.assert_allclose(logits,out.numpy()[:100],atol=0.0002,rtol=0.0001)
            pred=out.argmax(1).numpy()
            stats[split][k]=report(pred,labels)
            # Negative control only. Keep the generated channel order in the exported model.
            with torch.no_grad():
                pooled = torch.cat([F.avg_pool2d(F.relu(F.conv2d(batch, model.kernel, model.b1,
                                                                  padding=1)),2)
                                    for batch in x.split(160)])
                trials = {}
                for order in permutations(range(4)):
                    z = F.linear(pooled[:,order].flatten(1),model.W2,model.b2)
                    trials["".join(map(str,order))] = int((z.argmax(1).numpy()==labels).sum())
            score=stats[split][k]["correct"]
            assert trials["0123"] == score
            stats[split][k]["permutations"] = trials
            rank=1+sum(v>score for v in trials.values())
            print(split,k,score,"rank",rank,"median",np.median(list(trials.values())),
                  "predicted",np.bincount(pred,minlength=10))
    (ROOT/"local-results.json").write_text(json.dumps(stats,indent=2)+"\n")


if __name__=="__main__":
    main()
