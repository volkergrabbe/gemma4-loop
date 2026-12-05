"""Closed-form orthogonal (Procrustes) bridge for recurrent-depth loop-back.

Gemma 4 is *not* loop-friendly out of the box. Two properties measured on the
31B variant (xmattwest, "Rotating the Bottleneck") hold structurally for the
12B Unified as well:

  1. Loop exit and loop entry live in nearly orthogonal subspaces
     (cos ~ +0.05, i.e. ~87 deg apart). A naive `h + g*(core(h) - h)` therefore
     injects the returned state sideways.
  2. Every decoder block multiplies its output by a learned `layer_scalar < 1`,
     so an unanchored skip state decays across passes.

The bridge below is the 0-gradient-step fix for (1): the orthogonal R that maps
the exit frame onto the entry frame in the least-squares sense.

    M = X_out^T @ X_in           (d x d)
    U, S, Vt = svd(M)
    R = U @ Vt                   (orthogonal, R^T R = I)
    x_in_hat = x_out @ R

Solve (2) by keeping the *pre-loop* state as the anchor of the gated residual,
which is what `Gemma4LoopAdapter` does.
"""

from __future__ import annotations

import torch


@torch.no_grad()
def fit_orthogonal_bridge(
    x_in: torch.Tensor,
    x_out: torch.Tensor,
    *,
    center: bool = True,
    eps: float = 1e-6,
) -> dict[str, torch.Tensor | float]:
    """Least-squares orthogonal map from the loop-exit frame to the loop-entry frame.

    Args:
        x_in:  (N, d) activations entering the loop core (the residual anchor).
        x_out: (N, d) activations leaving the loop core, same rows.
        center: subtract the mean of both point clouds before solving. Gemma 4
            residual streams carry a large shared mean; without centering the
            rotation is dominated by it and the bridge does almost nothing.

    Returns:
        dict with `R` (d, d) orthogonal matrix, `cos_before`, `cos_after`
        (mean cosine between paired entry/exit states, averaged over rows) and
        `n` (number of rows used).
    """
    if x_in.shape != x_out.shape:
        raise ValueError(f"shape mismatch: {tuple(x_in.shape)} vs {tuple(x_out.shape)}")
    d = x_in.shape[-1]
    a = x_in.reshape(-1, d).float()
    b = x_out.reshape(-1, d).float()
    n = a.shape[0]

    mu_a = a.mean(0, keepdim=True) if center else torch.zeros(1, d, device=a.device)
    mu_b = b.mean(0, keepdim=True) if center else torch.zeros(1, d, device=a.device)
    ac = a - mu_a
    bc = b - mu_b

    def _mean_cos(p: torch.Tensor, q: torch.Tensor) -> float:
        num = (p * q).sum(-1)
        den = p.norm(dim=-1) * q.norm(dim=-1) + eps
        return float((num / den).mean())

    cos_before = _mean_cos(ac, bc)

    # Orthogonal Procrustes: maximise tr(R^T M) with M = X_out^T X_in.
    m = bc.T @ ac
    u, s, vt = torch.linalg.svd(m, full_matrices=False)
    r = u @ vt
    if r.shape != (d, d):  # rank-deficient calibration batch: pad to a full basis
        q, _ = torch.linalg.qr(torch.eye(d, device=a.device, dtype=r.dtype))
        r = q
    cos_after = _mean_cos(ac, bc @ r)

    return {
        "R": r.to(x_in.dtype),
        "mu_in": mu_a.squeeze(0).to(x_in.dtype),
        "mu_out": mu_b.squeeze(0).to(x_in.dtype),
        "cos_before": cos_before,
        "cos_after": cos_after,
        "n": n,
        "sigma": (s / (n - 1 if n > 1 else 1)).tolist(),
    }


def apply_bridge(x_out: torch.Tensor, bridge: dict[str, torch.Tensor]) -> torch.Tensor:
    """Map loop-core output back into the loop-entry frame."""
    r = bridge["R"].to(device=x_out.device, dtype=x_out.dtype)
    mu_out = bridge.get("mu_out")
    mu_in = bridge.get("mu_in")
    y = x_out
    if mu_out is not None:
        y = y - mu_out.to(device=x_out.device, dtype=x_out.dtype)
    y = y @ r
    if mu_in is not None:
        y = y + mu_in.to(device=x_out.device, dtype=x_out.dtype)
    return y


def orthogonality_error(r: torch.Tensor) -> float:
    """||R^T R - I||_inf, i.e. how far the bridge is from a true rotation."""
    rr = r.float().T @ r.float()
    eye = torch.eye(rr.shape[0], device=r.device)
    return float((rr - eye).abs().max())
