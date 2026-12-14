"""Verify deployed networks using only exported PNGs and the IDX files."""
from evaluate import ROOT, CACHE, GROUPS, signed, read_rgb, extra_data, test_data
import json
import numpy as np
import torch


@torch.inference_mode()
def main():
    results = json.loads((ROOT/"results.json").read_text())
    models = {}
    for group in ("all", "imagegen-3", "nano-3"):
        codes = signed(read_rgb(ROOT / (group+"-cnn.png"))).reshape(-1,4,10,785)
        linear = signed(read_rgb(ROOT / (group+"-linear.png"))).reshape(10,785)
        np.testing.assert_array_equal(linear, np.rint(codes.mean((0,1))))
        for mode in ("linear","max","mean","max9","mean9"):
            net = torch.jit.load(str(ROOT/(group+"-"+mode+".pt"))).eval()
            np.testing.assert_array_equal(np.rint(net.parameters_png.numpy()*255),
                                          linear if mode=="linear" else codes)
            models[group,mode] = net
    for split, dataset in [("test",test_data(CACHE)),("extra",extra_data())]:
        images, labels = dataset
        x = torch.from_numpy(images.astype(np.float32)/255)[:,None]
        with np.load(ROOT/(split+"-predictions.npz")) as z:
            np.testing.assert_array_equal(z["labels"],labels)
            for name in GROUPS:
                for mode, stats in results[split][name].items():
                    pred = z[name+"_"+mode]
                    cm = np.bincount(labels*10+pred,minlength=100).reshape(10,10)
                    np.testing.assert_array_equal(stats["confusion"],cm)
                    assert stats["correct"]==cm.trace()
                    if (name,mode) not in models:
                        continue
                    model = models[name,mode]
                    length = len(x) if name=="all" else 350
                    direct = torch.cat([model(b).argmax(1) for b in x[:length].split(100)]).numpy()
                    np.testing.assert_array_equal(direct,pred[:length])
        print(split,"verified",len(models),"exports and",5*len(GROUPS),"comparisons")


if __name__=="__main__":
    main()
