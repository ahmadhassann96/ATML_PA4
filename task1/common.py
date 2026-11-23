"""Shared utilities: config, seeding, model loading, eligible-weight enumeration,
environment recording and the layer-by-layer (sequential) calibration runner.

The sequential runner is the backbone of every compression method in Task 1.
It feeds the 128 calibration sequences through the network one decoder block at a
time. For each block it accumulates, per distinct projection input, the Gram matrix
G = X^T X (fp32) and the mean absolute activation per input channel. These two
statistics are sufficient for

  * Wanda scores          |W_ij| * ||X_:,j||_2 = |W_ij| * sqrt(G_jj)
  * AWQ scale candidates  s = mean|x|^alpha
  * exact calibration output error of any weight perturbation dW:
        ||X dW^T||_F^2 = tr(dW G dW^T)
so no activation tensor larger than one micro-batch is ever stored.
"""
from __future__ import annotations

import json
import os
import platform
import random
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Callable, Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn

SEED = 6304
MODEL_ID = "Qwen/Qwen2.5-1.5B"
ELIGIBLE = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
# Which calibration input feeds which projection (q/k/v share one input, gate/up share one).
INPUT_KEY = {
    "q_proj": "attn_in", "k_proj": "attn_in", "v_proj": "attn_in",
    "o_proj": "o_in",
    "gate_proj": "mlp_in", "up_proj": "mlp_in",
    "down_proj": "down_in",
}
INPUT_SOURCE = {"attn_in": "self_attn.q_proj", "o_in": "self_attn.o_proj",
                "mlp_in": "mlp.gate_proj", "down_in": "mlp.down_proj"}
PROJ_PARENT = {"q_proj": "self_attn", "k_proj": "self_attn", "v_proj": "self_attn",
               "o_proj": "self_attn", "gate_proj": "mlp", "up_proj": "mlp", "down_proj": "mlp"}

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = ROOT / "atml-pa4-datasets" / "data" / "public_locked"
DEFAULT_RESULTS_DIR = ROOT / "results" / "task1"


# ----------------------------------------------------------------------------- misc
def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def enable_tf32() -> None:
    # TF32 is only used for the Gram-matrix quadratic forms (error/AWQ search);
    # model forward passes run in FP16 regardless.
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True


def save_json(obj, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, default=_json_default)


def load_json(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, torch.Tensor):
        return o.detach().cpu().tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"not JSON serializable: {type(o)}")


class Timer:
    def __init__(self, cuda: bool = True):
        self.cuda = cuda and torch.cuda.is_available()

    def __enter__(self):
        if self.cuda:
            torch.cuda.synchronize()
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        if self.cuda:
            torch.cuda.synchronize()
        self.seconds = time.perf_counter() - self.t0


# ----------------------------------------------------------------------------- model
def load_model(model_id: str = MODEL_ID, revision: Optional[str] = None,
               device: str = "cuda", attn_impl: str = "sdpa"):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_id, revision=revision)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, revision=revision, dtype=torch.float16, attn_implementation=attn_impl)
    model.to(device).eval()
    model.config.use_cache = False
    for p in model.parameters():
        p.requires_grad_(False)
    return model, tok


def snapshot_state(model) -> Dict[str, torch.Tensor]:
    """CPU copy of every parameter/buffer, used to restore the unchanged FP16
    checkpoint before each compression condition."""
    return {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}


def restore_state(model, state: Dict[str, torch.Tensor]) -> None:
    model.load_state_dict(state, strict=True)


def get_layers(model):
    return model.model.layers


def get_proj(layer, proj: str) -> nn.Linear:
    return getattr(getattr(layer, PROJ_PARENT[proj]), proj)


def eligible_modules(model) -> Dict[str, nn.Linear]:
    """Ordered map 'layers.{i}.{proj}' -> nn.Linear for every eligible projection."""
    out = {}
    for i, layer in enumerate(get_layers(model)):
        for p in ELIGIBLE:
            out[f"layers.{i}.{p}"] = get_proj(layer, p)
    return out


def parameter_inventory(model) -> Dict[str, object]:
    """Enumerate parameters once (tied/shared tensors counted once) and split them
    into eligible projection weights and everything that stays FP16."""
    elig_ptrs = {m.weight.data_ptr(): n for n, m in eligible_modules(model).items()}
    seen = set()
    eligible, other = [], []
    for name, p in model.named_parameters(remove_duplicate=False):
        ptr = p.data_ptr()
        if ptr in seen:
            continue
        seen.add(ptr)
        rec = {"name": name, "shape": list(p.shape), "numel": p.numel(), "dtype": str(p.dtype)}
        (eligible if ptr in elig_ptrs else other).append(rec)
    tied = bool(getattr(model.config, "tie_word_embeddings", False)) and \
        model.get_output_embeddings().weight.data_ptr() == model.get_input_embeddings().weight.data_ptr()
    return {
        "eligible": eligible, "other": other,
        "n_eligible": sum(r["numel"] for r in eligible),
        "n_other": sum(r["numel"] for r in other),
        "n_total_unique": sum(r["numel"] for r in eligible + other),
        "tied_embeddings": tied,
    }


def check_inventory(model) -> Dict[str, object]:
    """Sanity tests requested by the assignment: eligible matrices are exactly the 7
    projections per block, biases / norms / embeddings / lm_head are excluded and tied
    weights are counted once."""
    inv = parameter_inventory(model)
    n_layers = len(get_layers(model))
    assert len(inv["eligible"]) == 7 * n_layers, "eligible count mismatch"
    for r in inv["eligible"]:
        assert r["name"].endswith(".weight") and any(f".{p}." in r["name"] for p in ELIGIBLE)
        assert "embed" not in r["name"] and "lm_head" not in r["name"] and "norm" not in r["name"]
    for r in inv["other"]:
        assert not (r["name"].endswith(".weight") and any(f".{p}.weight" in r["name"] for p in ELIGIBLE))
    if inv["tied_embeddings"]:
        names = [r["name"] for r in inv["eligible"] + inv["other"]]
        assert not ("lm_head.weight" in names and "model.embed_tokens.weight" in names)
    return {k: v for k, v in inv.items() if k not in ("eligible", "other")}


def environment_info(model=None, tok=None) -> Dict[str, object]:
    import transformers
    info = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "cuda_available": torch.cuda.is_available(),
        "platform": platform.platform(),
        "seed": SEED,
    }
    try:
        import huggingface_hub
        info["huggingface_hub"] = huggingface_hub.__version__
    except Exception:
        pass
    if torch.cuda.is_available():
        info["cuda_device"] = torch.cuda.get_device_name(0)
        info["cuda_capability"] = ".".join(map(str, torch.cuda.get_device_capability(0)))
        info["cuda_runtime"] = torch.version.cuda
    if model is not None:
        info["model_id"] = getattr(model.config, "_name_or_path", MODEL_ID)
        info["model_revision"] = getattr(model.config, "_commit_hash", None)
        info["dtype"] = str(next(model.parameters()).dtype)
        info["attn_implementation"] = getattr(model.config, "_attn_implementation", None)
    if tok is not None:
        info["tokenizer"] = tok.name_or_path
        info["tokenizer_class"] = type(tok).__name__
    return info


# ----------------------------------------------------------------------------- calibration stats
class _StopForward(Exception):
    pass


@torch.no_grad()
def capture_layer0_inputs(model, input_ids: torch.Tensor, micro_bs: int):
    """Run the embedding stage only and return a list of hidden-state micro-batches
    entering block 0 together with the keyword arguments (rotary embeddings, mask,
    positions) that the decoder blocks expect."""
    assert input_ids.shape[0] % micro_bs == 0, "number of sequences must divide micro batch"
    dev = next(model.parameters()).device
    layers = get_layers(model)
    inps, store = [], {}

    def hook(mod, args, kwargs):
        hs = args[0] if args else kwargs["hidden_states"]
        inps.append(hs.detach())
        if "kw" not in store:
            store["kw"] = {k: v for k, v in kwargs.items() if k != "hidden_states"}
        raise _StopForward

    h = layers[0].register_forward_pre_hook(hook, with_kwargs=True)
    try:
        for i in range(0, input_ids.shape[0], micro_bs):
            try:
                model(input_ids[i:i + micro_bs].to(dev), use_cache=False)
            except _StopForward:
                pass
    finally:
        h.remove()
    kw = store["kw"]
    for k in ("past_key_values", "past_key_value"):
        kw.pop(k, None)
    kw["use_cache"] = False
    return inps, kw


def run_layer(layer, x: torch.Tensor, kw: dict) -> torch.Tensor:
    out = layer(x, **kw)
    return out[0] if isinstance(out, (tuple, list)) else out


@dataclass
class InputStats:
    gram: torch.Tensor          # [d_in, d_in] fp32, sum over calibration tokens of x x^T
    abs_sum: torch.Tensor       # [d_in] fp32, sum |x|
    count: int = 0              # number of tokens

    @property
    def abs_mean(self) -> torch.Tensor:
        return self.abs_sum / max(self.count, 1)

    @property
    def col_norm(self) -> torch.Tensor:  # ||X_:,j||_2
        return torch.diagonal(self.gram).clamp(min=0).sqrt()


@torch.no_grad()
def collect_layer_stats(layer, inps: List[torch.Tensor], kw: dict) -> Dict[str, InputStats]:
    stats: Dict[str, InputStats] = {}
    handles = []

    def make_hook(key):
        def hook(mod, args):
            x = args[0].detach().reshape(-1, args[0].shape[-1]).float()
            if key not in stats:
                d = x.shape[1]
                stats[key] = InputStats(torch.zeros(d, d, device=x.device), torch.zeros(d, device=x.device), 0)
            s = stats[key]
            s.gram.addmm_(x.t(), x)
            s.abs_sum += x.abs().sum(0)
            s.count += x.shape[0]
        return hook

    for key, path in INPUT_SOURCE.items():
        mod = layer.get_submodule(path)
        handles.append(mod.register_forward_pre_hook(make_hook(key)))
    try:
        for x in inps:
            run_layer(layer, x, kw)
    finally:
        for h in handles:
            h.remove()
    return stats


def quad_error(dW: torch.Tensor, gram: torch.Tensor) -> float:
    """||X dW^T||_F^2 = tr(dW G dW^T), computed in fp32/TF32."""
    dW = dW.float()
    return float(((dW @ gram) * dW).sum())


def rel_output_error(W: torch.Tensor, W_hat: torch.Tensor, gram: torch.Tensor) -> float:
    W = W.float()
    num = quad_error(W - W_hat.float(), gram)
    den = quad_error(W, gram)
    return num / max(den, 1e-30)


# layer_fn(block index, block, calibration input stats, probe) -> diagnostics dict.
# probe() runs the block (with its current weights) on the first calibration micro-batch.
LayerFn = Callable[[int, nn.Module, Dict[str, InputStats], Callable[[], torch.Tensor]], dict]


@torch.no_grad()
def sequential_pass(model, calib_ids: torch.Tensor, layer_fn: LayerFn, micro_bs: int = 8,
                    propagate: str = "compressed", measure_block_error: bool = True,
                    verbose: bool = True) -> List[dict]:
    """Process the network block by block on the calibration set.

    layer_fn(i, layer, stats, probe) may modify the block's weights in place and returns a
    dict of per-block diagnostics. ``propagate`` selects which activations feed the
    next block: 'compressed' (outputs of the modified block, as in the reference
    Wanda code) or 'dense' (outputs of the unmodified / FP-rescaled block, as in the
    reference AWQ code, where layer_fn is expected to leave a FP-equivalent block)."""
    assert propagate in ("compressed", "dense")
    layers = get_layers(model)
    inps, kw = capture_layer0_inputs(model, calib_ids, micro_bs)
    infos = []
    t_start = time.perf_counter()
    for i, layer in enumerate(layers):
        dense_out = [run_layer(layer, x, kw) for x in inps] if (measure_block_error or propagate == "dense") else None
        stats = collect_layer_stats(layer, inps, kw)
        probe = (lambda _l=layer, _x=inps[0]: run_layer(_l, _x, kw))
        info = layer_fn(i, layer, stats, probe) or {}
        del stats
        comp_out = [run_layer(layer, x, kw) for x in inps]
        if measure_block_error:
            num = sum(float((c.float() - d.float()).pow(2).sum()) for c, d in zip(comp_out, dense_out))
            den = sum(float(d.float().pow(2).sum()) for d in dense_out)
            info["block_rel_error"] = num / max(den, 1e-30)
        info["layer"] = i
        infos.append(info)
        inps = comp_out if propagate == "compressed" else dense_out
        del dense_out
        torch.cuda.empty_cache()
        if verbose:
            be = info.get("block_rel_error")
            print(f"  block {i:2d} done ({time.perf_counter() - t_start:6.1f}s)"
                  + (f"  block_rel_err={be:.3e}" if be is not None else ""), flush=True)
    return infos


@dataclass
class RunConfig:
    model_id: str = MODEL_ID
    revision: Optional[str] = None
    data_dir: str = str(DEFAULT_DATA_DIR)
    results_dir: str = str(DEFAULT_RESULTS_DIR)
    micro_bs: int = 8
    eval_bs: int = 4
    group_size: int = 128
    awq_grid: List[float] = field(default_factory=lambda: [round(0.05 * i, 2) for i in range(21)])
    p3_bounds: List[float] = field(default_factory=lambda: [0.10, 0.85])
    latency_reps: int = 5
    latency_warmup: int = 2
    bootstrap_samples: int = 10000

    def to_dict(self):
        return asdict(self)
