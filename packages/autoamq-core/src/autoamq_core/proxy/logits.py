"""Top-K compressed reference logits cache and Jensen-Shannon Divergence computation."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass
class TopKReferenceCache:
    """Compressed Top-K reference probability cache extracted from the unquantized model.

    Stores `(top_indices [B, S, K], top_probs [B, S, K], tail_prob [B, S, 1])` instead of
    materializing full vocabulary logits across calibration batches.
    """

    top_indices: torch.Tensor
    top_probs: torch.Tensor
    tail_prob: torch.Tensor
    top_k: int = 256
    batches: list[TopKReferenceCache] | None = None

    @classmethod
    def from_logits(cls, logits: torch.Tensor, top_k: int = 256) -> TopKReferenceCache:
        """Compress full-vocab logits `[B, ..., V]` into a `TopKReferenceCache`."""
        probs = F.softmax(logits.detach().to(torch.float32), dim=-1)
        k = min(max(1, top_k), probs.shape[-1])
        top_probs, top_indices = torch.topk(probs, k=k, dim=-1)
        tail_prob = (1.0 - top_probs.sum(dim=-1, keepdim=True)).clamp(min=0.0)
        return cls(
            top_indices=top_indices,
            top_probs=top_probs,
            tail_prob=tail_prob,
            top_k=k,
        )

    @classmethod
    def from_batches(cls, caches: list[TopKReferenceCache]) -> TopKReferenceCache:
        """Wrap a non-empty list of per-batch caches into a unified reference cache."""
        if not caches:
            raise ValueError("Cannot create TopKReferenceCache from an empty batch list.")
        if len(caches) == 1:
            return caches[0]
        first = caches[0]
        return cls(
            top_indices=first.top_indices,
            top_probs=first.top_probs,
            tail_prob=first.tail_prob,
            top_k=first.top_k,
            batches=caches,
        )

    def get_batch(self, idx: int) -> TopKReferenceCache:
        """Return the reference cache corresponding to calibration batch `idx`."""
        if self.batches is None:
            if idx != 0:
                raise IndexError(f"Batch index {idx} out of range for single-batch TopKReferenceCache.")
            return self
        return self.batches[idx]


def compute_topk_jsd(
    ref_cache: TopKReferenceCache,
    cand_logits: torch.Tensor,
    eps: float = 1e-9,
) -> float:
    """Compute mean Top-K + tail Jensen-Shannon Divergence `0.5 * (KL(P||M) + KL(Q||M))`."""
    cand_probs = F.softmax(cand_logits.detach().to(torch.float32), dim=-1)
    device = cand_probs.device

    indices = ref_cache.top_indices.to(device=device)
    ref_top = ref_cache.top_probs.to(device=device, dtype=torch.float32)
    ref_tail = ref_cache.tail_prob.to(device=device, dtype=torch.float32)

    cand_top = torch.gather(cand_probs, dim=-1, index=indices)
    cand_tail = (1.0 - cand_top.sum(dim=-1, keepdim=True)).clamp(min=0.0)

    p = torch.cat([ref_top, ref_tail], dim=-1).clamp(min=eps)
    q = torch.cat([cand_top, cand_tail], dim=-1).clamp(min=eps)
    m = (0.5 * (p + q)).clamp(min=eps)

    log_m = torch.log(m)
    kl_pm = (p * (torch.log(p) - log_m)).sum(dim=-1)
    kl_qm = (q * (torch.log(q) - log_m)).sum(dim=-1)
    jsd = 0.5 * (kl_pm + kl_qm)
    return max(0.0, float(jsd.mean().item()))
