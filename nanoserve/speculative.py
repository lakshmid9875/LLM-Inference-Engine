"""Speculative decoding: draft-then-verify with exact rejection sampling.

A small draft model proposes k tokens autoregressively; the target model scores
all of them (plus one bonus position) in a single forward pass. Token d_i drawn
from the draft distribution q_i is accepted with probability min(1, p_i(d_i)/q_i(d_i)).
At the first rejection we sample from the residual norm(max(0, p_i - q_i)); if
all k are accepted we sample a bonus token from p_{k+1}. This provably leaves the
output distribution identical to sampling from the target alone
(Leviathan et al. 2023, Chen et al. 2023). With greedy decoding both
distributions are one-hot, so it reduces to "accept while the argmaxes agree".
"""
from __future__ import annotations

from typing import Tuple

import torch
import torch.nn.functional as F


def rejection_sample(target_probs: torch.Tensor, draft_probs: torch.Tensor,
                     draft_tokens: torch.Tensor,
                     generator: torch.Generator | None = None) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    target_probs: [B, k+1, V]   p_1 .. p_{k+1}
    draft_probs:  [B, k,   V]   q_1 .. q_k
    draft_tokens: [B, k]        d_i ~ q_i
    returns (num_accepted [B] in 0..k, final_token [B]); the tokens emitted for a row are
            draft_tokens[b, :num_accepted[b]] followed by final_token[b].
    """
    B, k1, V = target_probs.shape
    k = k1 - 1
    arange = torch.arange(B, device=target_probs.device)

    idx = draft_tokens.unsqueeze(-1)
    p_d = target_probs[:, :k].gather(-1, idx).squeeze(-1)    # [B, k]
    q_d = draft_probs.gather(-1, idx).squeeze(-1)
    u = torch.rand(B, k, device=target_probs.device, generator=generator)
    accept = (u * q_d) < p_d                                 # strict: P(accept) = min(1, p/q), and
                                                             # a one-hot mismatch (p_d = 0) never passes
    num_accepted = accept.long().cumprod(dim=1).sum(dim=1)   # leading run of accepts

    p_row = target_probs[arange, num_accepted]               # [B, V]
    q_pad = F.pad(draft_probs, (0, 0, 0, 1))                 # zero distribution at the bonus position
    q_row = q_pad[arange, num_accepted]
    resid = (p_row - q_row).clamp_(min=0)
    total = resid.sum(-1, keepdim=True)
    resid = torch.where(total > 0, resid / total.clamp(min=1e-20), p_row)
    final = torch.multinomial(resid, 1, generator=generator).squeeze(-1)
    return num_accepted, final
