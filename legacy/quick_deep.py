"""DeepConvNet learning-rate check on 2a (single model, full session T -> session E)."""
import numpy as np, torch
from safebci.data import datasets
from safebci.models.train import DEV, fit_decoder
for lr in (1e-3, 5e-4, 2e-4):
    accs = []
    for s in range(1, 10):
        d = datasets.load_bciiv2a(s, tmin=0.5, tmax=4.0)
        net = fit_decoder("deep", d["X_T"], d["y_T"], 4, 0, 600, lr=lr)
        with torch.no_grad():
            p = net(torch.as_tensor(d["X_E"], device=DEV)).argmax(1).cpu().numpy()
        accs.append((p == d["y_E"]).mean())
    print(lr, np.round(np.array(accs) * 100, 1), round(100 * np.mean(accs), 1), flush=True)
