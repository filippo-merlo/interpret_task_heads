"""Llama-3.1-8B-Instruct in bfloat16: batched passes, greedy replies, head patching, and the per-head lens.

The model loader, the ``o_proj`` hooks and the readouts are head_level_jlens's, used unchanged. Notation:
``z`` is a layer's ``o_proj`` input at a position, ``[n_heads * head_dim]``; head ``h`` owns
``z[h * head_dim:(h + 1) * head_dim]``. Batches are padded on the left with an attention mask and
positions counted from each row's first token, so every prompt is computed as if run alone.
"""

from __future__ import annotations

import contextlib
import functools

import torch
from transformers import StoppingCriteria

from ith import LENS_KEY

# Rows per generation batch, and padded prompt-plus-reply tokens per batch (bounds the KV cache).
MAX_ROWS = 256
TOKEN_BUDGET = 300_000
STOP_EVERY = 8  # generated tokens between checks of the stopping rule


class _ReplyStop(StoppingCriteria):
    """A row ends once ``stop`` holds for its reply so far, checked every ``STOP_EVERY`` tokens."""

    def __init__(self, tokenizer, width: int, stop):
        self.tokenizer, self.width, self.stop = tokenizer, width, stop
        self.calls = 0
        self.finished = None

    def __call__(self, input_ids, scores, **kwargs):
        if self.finished is None:
            self.finished = torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)
        self.calls += 1
        if self.calls % STOP_EVERY == 0:
            for row in range(input_ids.shape[0]):
                if not self.finished[row]:
                    text = self.tokenizer.decode(input_ids[row, self.width:], skip_special_tokens=True)
                    self.finished[row] = bool(self.stop(text))
        return self.finished.clone()


@contextlib.contextmanager
def eager(hf_model):
    """Eager attention for the block (attention weights exist only there); the previous one after."""
    before = hf_model.config._attn_implementation
    hf_model.set_attn_implementation("eager")
    try:
        yield
    finally:
        hf_model.set_attn_implementation(before)


class LM:
    def __init__(self, model, spec, eos: frozenset[int]):
        self.model, self.spec, self.eos = model, spec, eos

    @classmethod
    def load(cls) -> LM:
        from transformers import GenerationConfig

        from src.config import LENSES
        from src.model import load_model

        spec = LENSES[LENS_KEY]
        eos = GenerationConfig.from_pretrained(spec.hf_model_id).eos_token_id
        return cls(load_model(spec), spec, frozenset(eos if isinstance(eos, list) else [eos]))

    @property
    def tokenizer(self):
        return self.model.tokenizer

    @property
    def device(self):
        return self.model.input_device

    @property
    def hf(self):
        return self.model.hf_model

    # ---- the per-head lens, loaded on first use ----------------------------------------------

    @functools.cached_property
    def jz(self) -> dict[int, torch.Tensor]:
        """Head-JLens's ``J^z`` of every layer (J-head reads head ``h`` through its columns)."""
        from src.config import jz_path
        from src.model import load_jz

        lens = load_jz(self.spec, jz_path(self.spec, n_prompts=self.spec.jz_n_prompts))
        return {l: lens.jacobians[l].to(self.device) for l in range(self.spec.n_layers)}

    @functools.cached_property
    def w_o(self) -> dict[int, torch.Tensor]:
        """Every layer's ``W_O`` (Logit-head reads head ``h`` through its columns)."""
        from src.heads import o_proj_weight

        return {l: o_proj_weight(self.model, l) for l in range(self.spec.n_layers)}

    # ---- passes ------------------------------------------------------------------------------

    def first_token(self, text: str) -> int:
        """First token of an answer string (``" " + output``)."""
        return self.tokenizer(text, add_special_tokens=False).input_ids[0]

    @torch.no_grad()
    def last_z(self, rows: list[list[int]]) -> torch.Tensor:
        """``z`` at the last token of each row, ``[rows, n_layers, d_source]``."""
        from src.hooks import AnchorRecorder

        width = max(len(r) for r in rows)
        pad = min(self.eos)
        input_ids = torch.tensor([[pad] * (width - len(r)) + r for r in rows], device=self.device)
        mask = torch.tensor([[0] * (width - len(r)) + [1] * len(r) for r in rows], device=self.device)
        positions = (mask.cumsum(-1) - 1).clamp(min=0)
        layers = range(self.spec.n_layers)
        with AnchorRecorder(self.model.layers, zin_at=layers) as recorder:
            self.hf(input_ids=input_ids, attention_mask=mask, position_ids=positions, use_cache=False,
                    logits_to_keep=1)
        return torch.stack([recorder.activations[("zin", l)][:, -1] for l in layers], dim=1)

    @torch.no_grad()
    def states(self, ids: list[int], positions: list[int]) -> list[torch.Tensor]:
        """``z`` at each of ``positions``, ``[n_layers, d_source]`` each, from one pass over ``ids``."""
        from src.hooks import AnchorRecorder

        layers = range(self.spec.n_layers)
        with AnchorRecorder(self.model.layers, zin_at=layers) as recorder:
            self.model.forward(torch.tensor([ids], device=self.device))
        return [torch.stack([recorder.activations[("zin", l)][0, p] for l in layers]) for p in positions]

    @torch.no_grad()
    def generate_batch(self, prompts: list[list[int]], max_new_tokens: int, *, edits: dict | None = None,
                       stop=None) -> list[list[int]]:
        """Greedy replies to several prompts at once, as token ids up to the first EOS.

        ``edits`` (``{layer: fn(z) -> z}``) rewrite ``o_proj``'s input during the passes; a row also ends
        once ``stop(reply text)`` holds.
        """
        from transformers import StoppingCriteriaList

        from src.hooks import ZinPatcher

        pad = self.tokenizer.pad_token_id
        pad = min(self.eos) if pad is None else pad
        width = max(len(p) for p in prompts)
        input_ids = torch.full((len(prompts), width), pad, device=self.device)
        mask = torch.zeros_like(input_ids)
        for row, ids in enumerate(prompts):
            input_ids[row, width - len(ids):] = torch.tensor(ids, device=self.device)
            mask[row, width - len(ids):] = 1
        patcher = ZinPatcher(self.model.layers, edits) if edits else contextlib.nullcontext()
        with patcher:
            out = self.hf.generate(
                input_ids=input_ids, attention_mask=mask, max_new_tokens=max_new_tokens,
                do_sample=False, temperature=None, top_p=None, top_k=None,
                pad_token_id=pad, eos_token_id=sorted(self.eos),
                stopping_criteria=StoppingCriteriaList([_ReplyStop(self.tokenizer, width, stop)]) if stop else None)
        replies = []
        for row in out[:, width:].tolist():
            cut = next((i for i, t in enumerate(row) if t in self.eos), len(row))
            replies.append(row[:cut])
        return replies

    @torch.no_grad()
    def answer_ranks(self, rows: list[list[int]], targets: list[int], *, edits: dict | None = None
                     ) -> tuple[list[int], list[int]]:
        """For each row, the rank of its target token among the next-token logits at the last position
        (1 = top, ties counted in the target's favour, as Pham et al.'s ``rank_of_token``) and the top token;
        ``edits`` as for ``generate_batch``."""
        from src.hooks import ZinPatcher

        width = max(len(r) for r in rows)
        pad = min(self.eos)
        input_ids = torch.tensor([[pad] * (width - len(r)) + r for r in rows], device=self.device)
        mask = torch.tensor([[0] * (width - len(r)) + [1] * len(r) for r in rows], device=self.device)
        positions = (mask.cumsum(-1) - 1).clamp(min=0)
        patcher = ZinPatcher(self.model.layers, edits) if edits else contextlib.nullcontext()
        with patcher:
            logits = self.hf(input_ids=input_ids, attention_mask=mask, position_ids=positions, use_cache=False,
                             logits_to_keep=1).logits[:, -1].float()
        target = torch.tensor(targets, device=self.device)
        rank = 1 + (logits > logits.gather(1, target[:, None])).sum(1)
        return rank.tolist(), logits.argmax(1).tolist()

    @staticmethod
    def token_batches(lengths: list[int], max_new_tokens: int, max_rows: int = MAX_ROWS) -> list[range]:
        """Consecutive batches of at most ``max_rows`` rows whose padded prompts plus replies fit
        ``TOKEN_BUDGET`` tokens."""
        batches, start = [], 0
        while start < len(lengths):
            end = start + 1
            while (end < len(lengths) and end - start < max_rows
                   and (end + 1 - start) * (max(lengths[start:end + 1]) + max_new_tokens) <= TOKEN_BUDGET):
                end += 1
            batches.append(range(start, end))
            start = end
        return batches

    # ---- patching ----------------------------------------------------------------------------

    def replace(self, heads: list[tuple[int, int]], mean_z: torch.Tensor, alpha: float) -> dict:
        """Edits that set each head in ``heads`` to ``alpha * mean_z`` at the last prompt token.

        ``alpha * mean_z`` is formed in float32 and rounded to the model's dtype when written. The edits
        leave single-token passes alone, so that during generation only the prompt is patched.
        """
        by_layer: dict[int, list[int]] = {}
        for layer, head in heads:
            by_layer.setdefault(layer, []).append(head)
        edits = {}
        for layer, layer_heads in by_layer.items():
            cols = torch.cat([torch.arange(h * self.spec.head_dim, (h + 1) * self.spec.head_dim)
                              for h in layer_heads]).to(self.device)
            target = alpha * mean_z[layer].to(self.device, torch.float32)[cols]

            def edit(z, cols=cols, target=target):
                if z.shape[1] == 1:
                    return z
                z = z.clone()
                z[:, -1, cols] = target.to(z.dtype)
                return z

            edits[layer] = edit
        return edits

    def add(self, heads: list[tuple[int, int]], mean_z: torch.Tensor, scale: float) -> dict:
        """Edits that add ``scale * mean_z`` to each head in ``heads`` at the last prompt token, as Pham et al.
        steer: the sum is formed in float32 and rounded to the model's dtype."""
        by_layer: dict[int, list[int]] = {}
        for layer, head in heads:
            by_layer.setdefault(layer, []).append(head)
        edits = {}
        for layer, layer_heads in by_layer.items():
            cols = torch.cat([torch.arange(h * self.spec.head_dim, (h + 1) * self.spec.head_dim)
                              for h in layer_heads]).to(self.device)
            shift = scale * mean_z[layer].to(self.device, torch.float32)[cols]

            def edit(z, cols=cols, shift=shift):
                if z.shape[1] == 1:
                    return z
                z = z.clone()
                z[:, -1, cols] = (z[:, -1, cols].float() + shift).to(z.dtype)
                return z

            edits[layer] = edit
        return edits
