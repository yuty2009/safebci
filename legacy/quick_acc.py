"""Quick check of 2a cross-session accuracy for a few training configurations (single model, full session T)."""
import numpy as np, torch
from safebci.data import datasets
from safebci.models.train import DEV, fit_decoder
cfgs = [dict(epochs=500, lr=1e-3), dict(epochs=300, lr=3e-3), dict(epochs=600, lr=2e-3)]
for win in [(0.5, 4.0)]:
    for cfg in cfgs:
        accs = []
        for s in range(1, 10):
            d = datasets.load_bciiv2a(s, tmin=win[0], tmax=win[1])
            net = fit_decoder("eegnet", d["X_T"], d["y_T"], 4, 0, **cfg)
            with torch.no_grad():
                p = net(torch.as_tensor(d["X_E"], device=DEV)).argmax(1).cpu().numpy()
            accs.append((p == d["y_E"]).mean())
        print(win, cfg, np.round(np.array(accs) * 100, 1), round(100 * np.mean(accs), 1), flush=True)
