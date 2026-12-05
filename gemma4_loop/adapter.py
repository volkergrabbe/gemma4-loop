"""Depth-loop (recurrent-depth) adapter for Gemma 4 12B Unified.

The base model is frozen; only a tiny adapter is trained. At `num_loops=1` the
forward is bit-identical to the unmodified base model (all new parameters are
zero-initialised and the extra passes are skipped entirely).

Design notes -- every one of these was verified against
`transformers/models/gemma4_unified/modeling_gemma4_unified.py`:

* `position_embeddings` is a *dict* keyed by layer type
  (`sliding_attention` / `full_attention`), because the global layers use
  proportional RoPE with a different head dim. Passing one shared tuple is wrong.
* `attention_mask` is likewise a dict built by `create_causal_mask` and
  `create_sliding_window_causal_mask`.
* `Gemma4UnifiedTextDecoderLayer.forward` returns a *Tensor*, not a tuple.
* `shared_kv_states` must always be a `KVSharingDict` instance: even with
  `num_kv_shared_layers=0` the last layer of each type is a "store" producer and
  writes into it (`shared_kv_states[type] = k, v`).
* `final_logit_softcapping` (30.0) must be applied to the logits.
"""

from __future__ import annotations

import contextlib
import math
from dataclasses import dataclass, field

import torch
import torch.nn as nn
from transformers.cache_utils import KVSharingDict
from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask
from transformers.models.gemma4_unified.modeling_gemma4_unified import Gemma4UnifiedRMSNorm

from .procrustes import apply_bridge, fit_orthogonal_bridge


class LoRALinear(nn.Module):
    """Frozen linear + low-rank delta, scaled by a per-pass gate.

    `lora_B` is zero-initialised, so the delta is exactly 0 until trained.
    `pass_gate[0]` is never used (pass 0 is the unmodified path).
    """

    def __init__(self, base: nn.Module, r: int, alpha: float, max_loops: int):
        super().__init__()
        if not hasattr(base, "in_features") or not hasattr(base, "out_features"):
            raise TypeError(f"unsupported base layer for LoRA: {type(base)}")
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.in_features = base.in_features
        self.out_features = base.out_features
        self.scaling = alpha / r
        dev = base.weight.device
        dt = base.weight.dtype if base.weight.dtype.is_floating_point else torch.bfloat16
        self.lora_A = nn.Parameter(torch.zeros(r, self.in_features, device=dev, dtype=dt))
        self.lora_B = nn.Parameter(torch.zeros(self.out_features, r, device=dev, dtype=dt))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        # Raw per-pass multiplier, initialised at 1.0. The delta is still exactly
        # zero at init because `lora_B` is zero -- but unlike tanh(0)=0 this keeps
        # the gradient flowing into `lora_B` on the very first step.
        self.pass_gate = nn.Parameter(torch.ones(max_loops, device=dev, dtype=torch.float32))
        self._pass_idx = 0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        t = self._pass_idx
        if t == 0:
            return out
        g = self.pass_gate[t].to(x.dtype)
        delta = ((x.to(self.lora_A.dtype) @ self.lora_A.T) @ self.lora_B.T) * self.scaling
        return out + g * delta.to(out.dtype)


@dataclass
class LoopOutput:
    loss: torch.Tensor | None = None
    logits: torch.Tensor | None = None
    hidden_states: torch.Tensor | None = None
    h_in: torch.Tensor | None = None
    h_out: torch.Tensor | None = None
    gates: dict[str, list[float]] = field(default_factory=dict)


class Gemma4LoopAdapter(nn.Module):
    """Recurrent-depth wrapper around a frozen Gemma 4 Unified checkpoint.

    Args:
        base: `Gemma4UnifiedForConditionalGeneration` (or `...ForCausalLM`).
        loop_start/loop_end: half-open layer range that is iterated. Must sit on
            macro-block boundaries (Gemma 4 repeats `5x sliding + 1x full`), i.e.
            be multiples of 6, so the repeated stack keeps a valid attention mix.
        max_loops: maximum number of core passes `T` (1 = stock model).
        lora_r/alpha: pass-conditioned LoRA inside the core layers.
        use_bridge: orthogonal Procrustes bridge between loop exit and entry.
    """

    def __init__(
        self,
        base: nn.Module,
        loop_start: int = 24,
        loop_end: int = 36,
        max_loops: int = 3,
        lora_r: int = 16,
        lora_alpha: float = 32.0,
        use_bridge: bool = True,
        lora_targets: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj"),
    ):
        super().__init__()
        self.base = base
        self.lm = base.model.language_model if hasattr(base.model, "language_model") else base.model
        self.lm_head = base.lm_head
        cfg = self.lm.config
        self.n_layers = cfg.num_hidden_layers
        self.max_loops = max_loops
        self.use_bridge = use_bridge

        if not (0 < loop_start < loop_end <= self.n_layers):
            raise ValueError(f"bad loop range {loop_start}..{loop_end} for {self.n_layers} layers")
        if loop_start % 6 or loop_end % 6:
            raise ValueError(
                f"loop range must sit on Gemma 4 macro-block boundaries (multiples of 6), "
                f"got {loop_start}..{loop_end}"
            )
        self.loop_start, self.loop_end = loop_start, loop_end
        self.n_core = loop_end - loop_start

        for p in self.base.parameters():
            p.requires_grad_(False)

        hidden = cfg.hidden_size
        dev = next(self.base.parameters()).device
        dt = next(self.base.parameters()).dtype

        # per-pass step embedding (pass 0 unused -> zero-init keeps T=1 exact)
        self.step_embeddings = nn.Parameter(torch.zeros(max_loops, hidden, device=dev, dtype=torch.float32))
        # gated residual strength, one scalar per extra pass, starts at 0
        self.loop_gates = nn.Parameter(torch.zeros(max_loops, device=dev, dtype=torch.float32))
        self.loop_norm = Gemma4UnifiedRMSNorm(hidden, eps=cfg.rms_norm_eps).to(device=dev, dtype=dt)
        self.input_norm = Gemma4UnifiedRMSNorm(hidden, eps=cfg.rms_norm_eps).to(device=dev, dtype=dt)

        # pass-conditioned LoRA on the core attention projections
        self.lora_modules: list[LoRALinear] = []
        for il in range(loop_start, loop_end):
            attn = self.lm.layers[il].self_attn
            for name in lora_targets:
                cur = getattr(attn, name, None)
                if cur is None or isinstance(cur, LoRALinear):
                    continue
                wrapped = LoRALinear(cur, lora_r, lora_alpha, max_loops).to(device=dev)
                setattr(attn, name, wrapped)
                self.lora_modules.append(wrapped)

        self.register_buffer("_bridge_R", None, persistent=True)
        self.register_buffer("_bridge_mu_in", None, persistent=True)
        self.register_buffer("_bridge_mu_out", None, persistent=True)

    # ---------------------------------------------------------------- helpers
    @contextlib.contextmanager
    def _pass_ctx(self, t: int):
        for m in self.lora_modules:
            m._pass_idx = t
        try:
            yield
        finally:
            for m in self.lora_modules:
                m._pass_idx = 0

    @property
    def bridge(self) -> dict[str, torch.Tensor] | None:
        if self._bridge_R is None:
            return None
        out = {"R": self._bridge_R}
        if self._bridge_mu_in is not None:
            out["mu_in"] = self._bridge_mu_in
        if self._bridge_mu_out is not None:
            out["mu_out"] = self._bridge_mu_out
        return out

    def set_bridge(self, bridge: dict[str, torch.Tensor] | None):
        if bridge is None:
            self._bridge_R = None
            self._bridge_mu_in = None
            self._bridge_mu_out = None
            return
        self._bridge_R = bridge["R"].detach().clone()
        self._bridge_mu_in = bridge["mu_in"].detach().clone() if "mu_in" in bridge else None
        self._bridge_mu_out = bridge["mu_out"].detach().clone() if "mu_out" in bridge else None

    def trainable_parameters(self):
        return [p for p in self.parameters() if p.requires_grad]

    def num_trainable(self) -> tuple[int, int]:
        tr = sum(p.numel() for p in self.trainable_parameters())
        tot = sum(p.numel() for p in self.parameters())
        return tr, tot

    # ---------------------------------------------------------------- forward
    def _embed(self, input_ids: torch.Tensor, inputs_embeds: torch.Tensor | None):
        if inputs_embeds is not None:
            return inputs_embeds
        return self.lm.embed_tokens(input_ids)

    def _prep(self, inputs_embeds, attention_mask):
        lm = self.lm
        seq = inputs_embeds.shape[1]
        position_ids = torch.arange(seq, device=inputs_embeds.device).unsqueeze(0)
        mask_kwargs = {
            "config": lm.config,
            "inputs_embeds": inputs_embeds,
            "attention_mask": attention_mask,
            "cache": None,
            "position_ids": position_ids,
        }
        masks = {
            "full_attention": create_causal_mask(**mask_kwargs),
            "sliding_attention": create_sliding_window_causal_mask(**mask_kwargs),
        }
        pos = {lt: lm.rotary_emb(inputs_embeds, position_ids, lt) for lt in lm.unique_layer_types}
        return position_ids, masks, pos

    def _run_layer(self, i: int, h: torch.Tensor, ctx) -> torch.Tensor:
        position_ids, masks, pos, skv = ctx
        lt = self.lm.config.layer_types[i]
        return self.lm.layers[i](
            h,
            shared_kv_states=skv,
            position_embeddings=pos[lt],
            attention_mask=masks[lt],
            position_ids=position_ids,
            cache=None,
        )

    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        num_loops: int = 1,
        return_logits: bool = True,
        return_hidden: bool = False,
    ) -> LoopOutput:
        if num_loops < 1 or num_loops > self.max_loops:
            raise ValueError(f"num_loops must be 1..{self.max_loops}, got {num_loops}")
        emb = self._embed(input_ids, inputs_embeds)
        position_ids, masks, pos = self._prep(emb, attention_mask)
        skv = KVSharingDict()
        ctx = (position_ids, masks, pos, skv)

        h = emb
        for i in range(self.loop_start):
            h = self._run_layer(i, h, ctx)

        # ---- pass 0: the unmodified core ----
        anchor = h
        for i in range(self.loop_start, self.loop_end):
            h = self._run_layer(i, h, ctx)
        h_in0, h_out0 = anchor, h

        # ---- extra passes ----
        gates: dict[str, list[float]] = {}
        for t in range(1, num_loops):
            residual = h
            step = self.step_embeddings[t].to(h.dtype).view(1, 1, -1)
            x = self.input_norm(h + step)
            with self._pass_ctx(t):
                for i in range(self.loop_start, self.loop_end):
                    x = self._run_layer(i, x, ctx)
            if self.use_bridge and self._bridge_R is not None:
                x = apply_bridge(x, self.bridge)
            g = torch.tanh(self.loop_gates[t]).to(h.dtype)
            gates[f"loop_gate_{t}"] = float(torch.tanh(self.loop_gates[t]).item())
            h = residual + g * (x - residual)
            h = self.loop_norm(h)

        for i in range(self.loop_end, self.n_layers):
            h = self._run_layer(i, h, ctx)

        h = self.lm.norm(h)
        out = LoopOutput(hidden_states=h if return_hidden else None, gates=gates)
        if return_hidden or self._bridge_R is None:
            out.h_in, out.h_out = h_in0, h_out0

        if not return_logits:
            return out

        logits = self.lm_head(h)
        cap = getattr(self.lm.config, "final_logit_softcapping", None)
        if cap:
            logits = torch.tanh(logits / cap) * cap
        out.logits = logits

        if labels is not None:
            out.loss = self._loss(logits, labels)
        return out

    def _loss(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous()
        return nn.functional.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)).float(),
            shift_labels.view(-1),
            ignore_index=-100,
        )

    # ------------------------------------------------------- bridge fitting
    @torch.no_grad()
    def calibrate_bridge(self, batches, max_rows: int = 8192) -> dict[str, float]:
        """Fit the Procrustes bridge from `(input_ids, attention_mask)` batches."""
        self.eval()
        ins, outs = [], []
        seen = 0
        for input_ids, attention_mask in batches:
            res = self.forward(
                input_ids=input_ids,
                attention_mask=attention_mask,
                num_loops=1,
                return_logits=False,
                return_hidden=True,
            )
            mask = attention_mask.bool().unsqueeze(-1) if attention_mask is not None else None
            hi, ho = res.h_in, res.h_out
            if mask is not None:
                hi = hi[mask.expand_as(hi)].view(-1, hi.shape[-1])
                ho = ho[mask.expand_as(ho)].view(-1, ho.shape[-1])
            else:
                hi = hi.reshape(-1, hi.shape[-1])
                ho = ho.reshape(-1, ho.shape[-1])
            ins.append(hi.float())
            outs.append(ho.float())
            seen += hi.shape[0]
            if seen >= max_rows:
                break
        x_in = torch.cat(ins)[:max_rows]
        x_out = torch.cat(outs)[:max_rows]
        bridge = fit_orthogonal_bridge(x_in, x_out)
        self.set_bridge({k: v for k, v in bridge.items() if isinstance(v, torch.Tensor)})
        return {k: v for k, v in bridge.items() if not isinstance(v, torch.Tensor)}
