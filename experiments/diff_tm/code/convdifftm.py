"""Convolutional differentiable Tsetlin machine with the straight-through clause (phases cv / cv2).

An experiment prototype, not library code. :class:`ConvDiffTM` is :class:`difftm.DiffTM` with the
input structure of ``torchtsetlin.ConvTsetlinMachine``: every ``kh x kw`` window of a Boolean image
``(Z, H, W)`` is a patch whose features are its ``Z*kh*kw`` pixels followed by the thermometer bits
of its position (``P_y - 1`` bits ``[y > k]``, then ``P_x - 1`` bits ``[x > k]``), literals
``[x | NOT x]``. A clause is True for an image iff it matches at least one patch.

Forward pass (exact): ``viol[b, p, c]`` = included literals of clause ``c`` that are False in patch
``p``, on the hard mask ``[w > 0]``; the clause is ``min_p viol == 0``. An empty clause outputs 0 while
training too (``train_empty_value=False``, the library's prediction rule), so the trained forward pass
*is* the exported model. The flat model's learning rule (empty = 1) cost the conv model ~55 pp after
thresholding on Fashion-MNIST: 4-10 % of the clauses stay empty, and their constant votes, which the
export drops, differ by class (DECISIONS D8). The straight-through gradient still reaches an empty
clause through ``exp(-min_p viol) * (1 - exp(-(n_included - min_p viol)))``, the second factor (the
included literals that are True in the best patch) passing only gradients that raise it. Without it an
empty clause, whose output is 0 while its AND surrogate already reads 1, was only pushed to exclude more
literals, left the clipped identity's window and died (the positive half of 4 of 10 classes after one
epoch). Its gradient raises the literals that are True in the best patches (Type I feedback); one-sided,
because otherwise "become empty" is a cheap way to output 0 (70 % empty clauses after 5 epochs, mostly
negative ones). For a matching clause of 3 or more literals the factor is ~1. Backward pass (straight-through, ``clause="ste"`` only):

    threshold   the clipped identity (``ste_backward="identity"``) or a sigmoid's derivative
    AND         exp(-viol), as the flat ``ste`` with ``and_backward="exp"``
    OR          ``or_backward="max"``: exp(-min_p viol); the gradient of the minimum is shared
                evenly by the patches that attain it (the expectation of the Tsetlin machine's
                random choice among the best patches). ``"lse"``: exp(+tau * logsumexp_p(-viol /
                tau)), a soft minimum whose gradient reaches every patch, weighted by
                softmax(-viol / tau)

The thresholded model is exported to ``tt.ConvTsetlinMachine`` (:meth:`to_tsetlin`) and evaluated by
the library. Gate noise (``gate_noise``) works as in the flat model while training; the stochastic
machine's exact firing probability is not defined here (the patches of one firing share the gates,
so they are not independent): only the frozen model is evaluated.
"""
from typing import Tuple, Union

import torch
from difftm import DiffTM

import torchtsetlin as tt

OR_BACKWARD = ("max", "lse")


class _RaiseOnly(torch.autograd.Function):
    """Identity forward; backward passes only gradients that ask for a larger value (descent raises it)."""

    @staticmethod
    def forward(ctx, x):
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return g.clamp(max=0)


def _pair(v: Union[int, Tuple[int, int]]) -> Tuple[int, int]:
    return (int(v), int(v)) if isinstance(v, int) else (int(v[0]), int(v[1]))


class ConvDiffTM(DiffTM):
    def __init__(self, input_shape: Tuple[int, int, int], n_classes: int, n_clauses: int, *,
                 patch_size: Union[int, Tuple[int, int]] = 10, stride: Union[int, Tuple[int, int]] = 1,
                 position_encoding: bool = True, or_backward: str = "max", or_tau: float = 1.0,
                 eval_elements: float = 4e8, train_empty_value: bool = False, clause: str = "ste", **kw) -> None:
        if clause != "ste":
            raise ValueError("ConvDiffTM implements the straight-through clause only")
        if or_backward not in OR_BACKWARD or or_tau <= 0:
            raise ValueError(f"or_backward must be one of {OR_BACKWARD}, or_tau > 0")
        Z, H, W = (int(v) for v in input_shape)
        self_ps, self_st = _pair(patch_size), _pair(stride)
        if H < self_ps[0] or W < self_ps[1]:
            raise ValueError(f"input {H}x{W} smaller than the patch {self_ps}")
        Py, Px = (H - self_ps[0]) // self_st[0] + 1, (W - self_ps[1]) // self_st[1] + 1
        F = Z * self_ps[0] * self_ps[1] + ((Py - 1) + (Px - 1) if position_encoding else 0)
        super().__init__(F, n_classes, n_clauses, clause="ste", **kw)
        self.input_shape, self.patch_size, self.stride = (Z, H, W), self_ps, self_st
        self.position_encoding, self.grid = bool(position_encoding), (Py, Px)
        self.or_backward, self.or_tau = or_backward, float(or_tau)
        self.train_empty_value = bool(train_empty_value)
        self.stochastic_eval = False                        # run.evaluate: no per-firing machine for conv
        P, C = Py * Px, self.w.shape[0]
        self.eval_batch = max(8, int(eval_elements // (P * C)))     # (B, P, C) stays near eval_elements
        ys = torch.arange(Py).repeat_interleave(Px)
        xs = torch.arange(Px).repeat(Py)
        pos = torch.cat([ys.unsqueeze(1) > torch.arange(Py - 1).unsqueeze(0),
                         xs.unsqueeze(1) > torch.arange(Px - 1).unsqueeze(0)], dim=1)
        self.register_buffer("pos", pos, persistent=False)  # (P, (Py-1)+(Px-1)), the library's bits

    # ------------------------------------------------------------------ pieces
    def image(self, x: torch.Tensor) -> torch.Tensor:
        """``(B, Z*H*W)`` or ``(B, H, W)`` or ``(B, Z, H, W)`` -> ``(B, Z, H, W)``."""
        return x.reshape(x.shape[0], *self.input_shape)

    def literals(self, x: torch.Tensor) -> torch.Tensor:
        """Literals ``(B, P, 2F)`` in the layout of ``ConvTsetlinMachine._encode``."""
        xb = self.image(x)
        xb = (xb if xb.dtype == torch.bool else xb != 0).to(self.w.dtype)
        p = torch.nn.functional.unfold(xb, kernel_size=self.patch_size, stride=self.stride).transpose(1, 2)
        if self.position_encoding:
            p = torch.cat([p, self.pos.to(p.dtype).unsqueeze(0).expand(p.shape[0], -1, -1)], dim=2)
        return torch.cat([p, 1.0 - p], dim=2)

    def clause_outputs(self, lit: torch.Tensor) -> torch.Tensor:
        """Clause outputs (B, C) of the training forward pass: exactly 0 / 1."""
        neg = 1.0 - lit                                                 # (B, P, 2F): 1 where the literal is False
        wg = self.gate_weights()
        mask = self._ste_mask(wg)                                       # (C, 2F): 0 / 1, straight-through gradient
        viol = neg @ mask.t()                                           # (B, P, C), integer values
        vmin = viol.amin(dim=1)                                         # the best patch
        hard = vmin.detach() == 0
        if self.or_backward == "max":
            soft = torch.exp(-vmin)
        else:
            soft = torch.exp(self.or_tau * torch.logsumexp(-viol / self.or_tau, dim=1))
        if not self.train_empty_value:
            hard = hard & (wg.detach() > 0).any(dim=1)                  # empty clauses do not vote
            # soft "not empty", one-sided (DECISIONS D8): included literals that are True in the best patch
            true_in_best = mask.sum(dim=1) - vmin                       # (B, C); 0 for an empty clause
            soft = soft * _RaiseOnly.apply(1.0 - torch.exp(-true_in_best))
        return hard.to(viol.dtype) + (soft - soft.detach())

    def fire_probability(self, x, scale=None):
        raise NotImplementedError("the per-firing machine is not defined for the convolutional model")

    # ------------------------------------------------------------------ the thresholded model
    @torch.no_grad()
    def hard_clause_outputs(self, x: torch.Tensor, empty_value: bool = False) -> torch.Tensor:
        m = self.hard_include()
        out = torch.cat([((1.0 - self.literals(x[i:i + self.eval_batch])) @ m.t() == 0).any(dim=1)
                         for i in range(0, x.shape[0], self.eval_batch)])
        return out if empty_value else out & (m.sum(dim=1) > 0)

    @torch.no_grad()
    def to_tsetlin(self, n_states: int = 128) -> tt.ConvTsetlinMachine:
        """The thresholded model as a ``ConvTsetlinMachine`` (automata at ``n_states`` where ``w > 0``,
        ``n_states - 1`` elsewhere; clause weights rounded to integers >= 1)."""
        m = tt.ConvTsetlinMachine(self.n_classes, self.n_clauses, T=self.T, patch_size=self.patch_size, stride=self.stride,
                                  position_encoding=self.position_encoding, input_shape=self.input_shape,
                                  weighted=self.clause_weights, n_states=n_states).to(self.w.device)
        if m.n_features != self.n_features:
            raise RuntimeError(f"feature layout differs from the library: {m.n_features} != {self.n_features}")
        m.ta_state.copy_(torch.where(self.w > 0, n_states, n_states - 1).to(m.ta_state.dtype))
        m.weights.copy_(self.export_weights())
        m._refresh_include()
        return m.eval()

    @torch.no_grad()
    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """Soft-model predictions in eval chunks (no (B, P, C) tensor beyond ``eval_elements``)."""
        return torch.cat([self(x[i:i + self.eval_batch]).argmax(1) for i in range(0, x.shape[0], self.eval_batch)])

    def extra_repr(self) -> str:
        return (f"input_shape={self.input_shape}, patch_size={self.patch_size}, stride={self.stride}, "
                f"position_encoding={self.position_encoding}, or_backward={self.or_backward!r}, "
                f"train_empty_value={self.train_empty_value}, " + super().extra_repr())
