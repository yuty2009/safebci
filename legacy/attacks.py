"""White-box attacks in microvolt l_inf balls, with EOT for stochastic predictors.

pgd_eot      : untargeted, maximises CE of the posterior-averaged prediction (the standard attack).
pgd_adaptive : aware of the abstention rule. Maximises the averaged probability of the best wrong class
               (i.e. pushes for a *confident* error that clears the confidence threshold) and, optionally,
               penalises mutual information so that epistemic-uncertainty detectors are also evaded.
"""
import torch
import torch.nn.functional as F


def _mean_probs(model, x, S):
    return model.sample_probs(x, S).mean(0)


def _loss_ce(model, x, y, S):
    p = _mean_probs(model, x, S)
    return F.nll_loss(torch.log(p + 1e-12), y)


def _loss_adaptive(model, x, y, S, beta_mi=0.0):
    ps = model.sample_probs(x, S)                      # (S, B, K)
    p = ps.mean(0)
    wrong = p.clone()
    wrong[torch.arange(len(y)), y] = -1
    loss = torch.log(wrong.max(1).values + 1e-12)     # maximise confident wrong prediction
    if beta_mi > 0 and ps.shape[0] > 1:
        H = -(p * torch.log(p + 1e-12)).sum(1)
        EH = -(ps * torch.log(ps + 1e-12)).sum(2).mean(0)
        loss = loss - beta_mi * (H - EH)
    return loss.mean()


def _pgd(model, x, y, eps, steps, S, loss_fn, restarts=1):
    alpha = 2.5 * eps / steps  # Madry et al. step-size heuristic
    best = x.clone()
    best_loss = torch.full((len(x),), -1e9, device=x.device)
    for _ in range(restarts):
        delta = (torch.rand_like(x) * 2 - 1) * eps
        for _ in range(steps):
            delta.requires_grad_(True)
            loss = loss_fn(model, x + delta, y, S)
            g, = torch.autograd.grad(loss, delta)
            delta = (delta.detach() + alpha * g.sign()).clamp(-eps, eps)
        with torch.no_grad():  # keep the restart with the highest per-sample loss (fresh MC samples)
            p = _mean_probs(model, x + delta, 2 * S)
            per = -torch.log(p[torch.arange(len(y)), y] + 1e-12)
            better = per > best_loss
            best[better] = (x + delta)[better]
            best_loss = torch.maximum(best_loss, per)
    return best.detach()


def pgd_eot(model, x, y, eps, steps=50, S=16, restarts=1):
    return _pgd(model, x, y, eps, steps, S, _loss_ce, restarts)


def pgd_adaptive(model, x, y, eps, steps=50, S=16, restarts=1, beta_mi=1.0):
    return _pgd(model, x, y, eps, steps, S, lambda m, xx, yy, s: _loss_adaptive(m, xx, yy, s, beta_mi), restarts)


def batched(fn, model, X, Y, bs=128, **kw):
    out = [fn(model, X[i:i + bs], Y[i:i + bs], **kw) for i in range(0, len(X), bs)]
    return torch.cat(out)
