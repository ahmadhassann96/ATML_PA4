"""Minimal LoRA (Hu et al., 2022) for the frozen FP16 student: r=8, alpha=16, dropout 0 on q/k/v/o_proj.

W x + (alpha/r) * B A x, A in R^{r x d_in} (Kaiming-uniform, a=sqrt(5), seeded), B in R^{d_out x r} (zeros), so
the adapted model starts identical to the original. A and B are FP32 parameters (FP32 optimizer states); the
frozen base weight stays FP16. Under FP16 autocast the adapter matmuls run in FP16.
Merging computes W + (alpha/r) B A in FP32 and casts once to FP16, replacing the wrapper by a plain nn.Linear.
Re-implementation; no PEFT code is used.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import torch
import torch.nn as nn

TARGET_MODULES = ("q_proj", "k_proj", "v_proj", "o_proj")
R, ALPHA, DROPOUT = 8, 16, 0.0


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int = R, alpha: float = ALPHA, generator: Optional[torch.Generator] = None):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.r, self.alpha, self.scaling = r, alpha, alpha / r
        dev = base.weight.device
        a = torch.empty(r, base.in_features, dtype=torch.float32)
        bound = 1.0 / math.sqrt(base.in_features)        # kaiming_uniform_(a=sqrt(5)) bound for fan_in
        a.uniform_(-bound, bound, generator=generator)
        self.lora_A = nn.Parameter(a.to(dev))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r, dtype=torch.float32, device=dev))
        self.enabled = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.base(x)
        if not self.enabled:
            return y
        if torch.is_autocast_enabled():
            delta = (x @ self.lora_A.t()) @ self.lora_B.t()
        else:  # inference without autocast: compute the update in the activation dtype
            delta = (x @ self.lora_A.to(x.dtype).t()) @ self.lora_B.to(x.dtype).t()
        return y + delta.to(y.dtype) * self.scaling

    @torch.no_grad()
    def merged_linear(self) -> nn.Linear:
        W = self.base.weight.float() + self.scaling * (self.lora_B.float() @ self.lora_A.float())
        lin = nn.Linear(self.base.in_features, self.base.out_features, bias=self.base.bias is not None,
                        device=W.device, dtype=self.base.weight.dtype)
        lin.weight.copy_(W.to(self.base.weight.dtype))
        if self.base.bias is not None:
            lin.bias.copy_(self.base.bias)
        lin.requires_grad_(False)
        return lin


def _named_targets(model: nn.Module, targets: Iterable[str]):
    targets = tuple(targets)
    for name, mod in model.named_modules():
        for child_name, child in mod.named_children():
            if child_name in targets and isinstance(child, (nn.Linear, LoRALinear)):
                yield f"{name}.{child_name}" if name else child_name, mod, child_name, child


def apply_lora(model: nn.Module, seed: int, r: int = R, alpha: float = ALPHA,
               targets: Iterable[str] = TARGET_MODULES) -> List[str]:
    """Wrap target projections in place (deterministic order + seeded A init). Freezes everything else."""
    for p in model.parameters():
        p.requires_grad_(False)
    gen = torch.Generator().manual_seed(seed)
    wrapped = []
    for full, parent, child_name, child in list(_named_targets(model, targets)):
        assert isinstance(child, nn.Linear), f"{full} already wrapped"
        setattr(parent, child_name, LoRALinear(child, r, alpha, gen))
        wrapped.append(full)
    assert wrapped, "no target modules found"
    return wrapped


def lora_modules(model: nn.Module) -> Dict[str, LoRALinear]:
    return {n: m for n, m in model.named_modules() if isinstance(m, LoRALinear)}


def lora_parameters(model: nn.Module) -> List[nn.Parameter]:
    return [p for m in lora_modules(model).values() for p in (m.lora_A, m.lora_B)]


def adapter_state(model: nn.Module) -> Dict[str, torch.Tensor]:
    return {f"{n}.{k}": getattr(m, k).detach().cpu().clone() for n, m in lora_modules(model).items()
            for k in ("lora_A", "lora_B")}


@torch.no_grad()
def load_adapter_state(model: nn.Module, state: Dict[str, torch.Tensor]) -> None:
    mods = lora_modules(model)
    assert len(state) == 2 * len(mods), "adapter/module count mismatch"
    for n, m in mods.items():
        m.lora_A.copy_(state[f"{n}.lora_A"])
        m.lora_B.copy_(state[f"{n}.lora_B"])


def set_lora_enabled(model: nn.Module, enabled: bool) -> None:
    for m in lora_modules(model).values():
        m.enabled = enabled


@torch.no_grad()
def merge_lora(model: nn.Module) -> int:
    """Replace every LoRALinear by its merged FP16 nn.Linear. Returns the number of merged modules."""
    n = 0
    for full, parent, child_name, child in list(_named_targets(model, TARGET_MODULES)):
        if isinstance(child, LoRALinear):
            setattr(parent, child_name, child.merged_linear())
            n += 1
    return n


def save_adapter(model: nn.Module, path, meta: Optional[Dict] = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state": adapter_state(model), "meta": dict(meta or {}, r=R, alpha=ALPHA, dropout=DROPOUT,
                                                              targets=list(TARGET_MODULES))}, path)


def load_adapter_file(path) -> Dict:
    return torch.load(path, map_location="cpu", weights_only=True)
