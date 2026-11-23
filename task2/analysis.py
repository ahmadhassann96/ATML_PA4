"""Aggregate saved Task 2 results into tables, paired bootstrap intervals and figures.

  python -m task2.analysis [--parts A B C]

Outputs (results/task2/analysis/):
  A_correctness.md, A_backends.md, A_bench.csv, fig_A_latency.png, fig_A_memory.png
  B_accuracy.csv/.md, B_mask_controls.md, B_resources.md, B_b3.json, fig_B_curves.png,
  fig_B_heatmap.png, fig_B_sweep.png
  C_main.md/.csv, C_breakdown.md, C_bootstrap.json/.md, C_systems.md, C_qualitative.md, fig_C_masks.png
Every number is read from a saved result file; nothing is recomputed from models.
"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import numpy as np

from .common import RESULTS_DIR, SEEDS, bootstrap_diff, load_json, read_jsonl, save_json

OUT = RESULTS_DIR / "analysis"


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def md_table(header: List[str], rows: List[List]) -> str:
    def f(x):
        if isinstance(x, float):
            return f"{x:.4g}"
        return str(x)
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(f(x) for x in r) + " |" for r in rows]
    return "\n".join(lines) + "\n"


def write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


# ============================================================================ Part A
def part_a(res: Path):
    d = res / "part_a"
    if (d / "correctness.json").exists():
        rows = []
        for r in load_json(d / "correctness.json"):
            if "out" in r:
                rows.append([r["L"], r["dtype"], r["method"], r["out"]["max_abs"], r["out"]["rel_fro"],
                             max(r[g]["rel_fro"] for g in ("grad_q", "grad_k", "grad_v")),
                             max(r[g]["max_abs"] for g in ("grad_q", "grad_k", "grad_v"))])
            else:
                rows.append([r["L"], r.get("dtype", "-"), r.get("method", "-"), r.get("skipped", r.get("error")), "", "", ""])
        write(OUT / "A_correctness.md", "Errors vs dense FP32 reference (B=2,H=4,d=64)\n\n" + md_table(
            ["L", "dtype", "method", "out max|err|", "out rel-Fro", "grad rel-Fro (max q/k/v)", "grad max|err|"], rows))
    if (d / "backends.json").exists():
        rows = [[r["dtype"], r["mode"], r.get("requested"), r.get("ok"), r.get("dispatched", r.get("error"))]
                for r in load_json(d / "backends.json")]
        write(OUT / "A_backends.md", md_table(["dtype", "mode", "requested", "ok", "dispatched / error"], rows))
    if (d / "bench.json").exists():
        bench = load_json(d / "bench.json")
        keys = ["dtype", "L", "method", "mode", "status", "median_ms", "peak_allocated_above_baseline",
                "peak_reserved", "dispatched"]
        with open(OUT / "A_bench.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(keys)
            for r in bench:
                w.writerow([r.get(k) for k in keys])
        plt = _plt()
        for metric, fname, ylab in (("median_ms", "fig_A_latency.png", "median latency (ms)"),
                                    ("peak_allocated_above_baseline", "fig_A_memory.png", "peak allocated above inputs (MiB)")):
            fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharex=True)
            for i, dt in enumerate(("fp32", "fp16")):
                for j, mode in enumerate(("forward", "forward_backward")):
                    ax = axes[i, j]
                    for m in ("dense", "tiled_autograd", "tiled_recompute", "sdpa"):
                        pts = [(r["L"], r[metric]) for r in bench if r["dtype"] == dt and r["mode"] == mode
                               and r["method"] == m and r.get("status") == "ok" and r.get(metric) is not None]
                        if pts:
                            x, y = zip(*pts)
                            y = np.array(y) / (2 ** 20 if "peak" in metric else 1)
                            ax.plot(x, y, marker="o", label=m)
                    ax.set_xscale("log", base=2)
                    ax.set_yscale("log")
                    ax.set_title(f"{dt} {mode.replace('_', '+')}")
                    ax.set_xlabel("sequence length L")
                    ax.set_ylabel(ylab)
                    ax.grid(alpha=0.3)
            axes[0, 0].legend()
            fig.suptitle("Exact attention, B=2 H=4 d=64 (missing points = OOM/unsupported)")
            fig.tight_layout()
            fig.savefig(OUT / fname, dpi=150)
            plt.close(fig)


# ============================================================================ Part B
def _load_runs(d: Path) -> Dict[str, Dict[int, Dict]]:
    runs: Dict[str, Dict[int, Dict]] = defaultdict(dict)
    for p in sorted((d / "runs").glob("*/seed*/eval_trained.json")):
        run, seed = p.parent.parent.name, int(p.parent.name[4:])
        runs[run][seed] = {"dir": p.parent}
    return runs


def part_b(res: Path):
    from .part_b import RUNS
    d = res / "part_b"
    if not (d / "runs").exists():
        return
    runs = _load_runs(d)
    order = [r for r in RUNS if r in runs]
    cells = [f"K{k}_{g}" for k in (4, 8, 16) for g in ("near", "far", "mixed")]
    # accuracy table (mean +- sd over seeds)
    rows, csv_rows = [], []
    for run in order:
        for variant in ("trained", "testmask_window64", "testtopk64"):
            accs = []
            for s, info in runs[run].items():
                p = info["dir"] / f"eval_{variant}.json"
                if p.exists():
                    accs.append([load_json(p)["cells"][c]["acc"] for c in cells])
            if not accs:
                continue
            a = np.array(accs)
            rows.append([run, variant, len(a)] + [f"{m:.3f}±{s:.3f}" for m, s in zip(a.mean(0), a.std(0))])
            csv_rows.append([run, variant, len(a)] + list(a.mean(0)) + list(a.std(0)))
    write(OUT / "B_accuracy.md", "Test accuracy (mean±sd over seeds); chance 1/64 = 0.0156, 1/K present values\n\n"
          + md_table(["run", "variant", "seeds"] + cells, rows))
    with open(OUT / "B_accuracy.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["run", "variant", "seeds"] + [c + "_mean" for c in cells] + [c + "_sd" for c in cells])
        w.writerows(csv_rows)
    # failure-to-learn report
    fails = []
    for run in order:
        for s, info in runs[run].items():
            lf = load_json(info["dir"] / "eval_trained.json")["learned"]
            if not lf["above_2x_present_value_chance"]:
                fails.append(f"- {run} seed {s}: train-cell accuracy {lf['train_cell_acc']:.3f}")
    # mask controls
    mc = []
    for k in (4, 8, 16):
        dense = f"dense_mixed_K{k}"
        for g in ("near", "far", "mixed"):
            row = [k, g]
            # each window column names its own training regime (near-only vs mixed); a missing run shows "-"
            for run, var in ((dense, "trained"), (dense, "testmask_window64"), (dense, "testtopk64"),
                             (f"window_near_K{k}", "trained"), (f"window_mixed_K{k}", "trained")):
                vals = [load_json(i["dir"] / f"eval_{var}.json")["cells"][f"K{k}_{g}"]["acc"]
                        for i in runs.get(run, {}).values() if (i["dir"] / f"eval_{var}.json").exists()] if run else []
                row.append(f"{np.mean(vals):.3f}" if vals else "-")
            mc.append(row)
    write(OUT / "B_mask_controls.md",
          "Train-vs-test mask controls (test accuracy, mean over seeds)\n\n" + md_table(
              ["K", "regime", "dense", "dense + W64 mask at test", "dense + top-64 at test", "window (near-trained)",
               "window (mixed-trained)"], mc) + "\nFailures to learn (training cell <= 2/K):\n" + ("\n".join(fails) or "none") + "\n")
    plt = _plt()
    # learning curves
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for run in order:
        curves = [load_json(i["dir"] / "curve.json") for i in runs[run].values()]
        x = curves[0]["step"]
        n = min(len(c["loss"]) for c in curves)
        y = np.array([c["loss"][:n] for c in curves])
        axes[0].plot(x[:n], y.mean(0), label=run)
        axes[0].fill_between(x[:n], y.min(0), y.max(0), alpha=0.15)
        k, reg = RUNS[run][2], RUNS[run][1]
        # checkpoints reached by every seed (a diverged run stops early and has fewer dev evaluations)
        ck = sorted(set.intersection(*[set(c["dev"]) for c in curves]), key=int)
        if ck:
            dev = np.array([[c["dev"][s][f"K{k}_{reg}"]["acc"] for s in ck] for c in curves])
            axes[1].plot([int(s) for s in ck], dev.mean(0), marker="o", label=run)
    axes[0].set_xlabel("update")
    axes[0].set_ylabel("train CE (query positions)")
    axes[0].set_yscale("log")
    axes[1].set_xlabel("update")
    axes[1].set_ylabel("dev accuracy on training (K, regime)")
    axes[1].axhline(1 / 64, ls=":", c="k")
    axes[1].legend(fontsize=7, ncol=2)
    for a in axes:
        a.grid(alpha=0.3)
    fig.suptitle("MQAR learning curves (mean over seeds, band = min/max)")
    fig.tight_layout()
    fig.savefig(OUT / "fig_B_curves.png", dpi=150)
    plt.close(fig)
    # distance-by-load heatmap on the mixed test sets
    bins = ["[0,32)", "[32,64)", "[64,128)", "[128,256)"]
    cols = [(k, b) for k in (4, 8, 16) for b in bins]
    H = np.full((len(order), len(cols)), np.nan)
    for i, run in enumerate(order):
        for j, (k, b) in enumerate(cols):
            vals = [load_json(inf["dir"] / "eval_trained.json")["cells"][f"K{k}_mixed"]["by_bin"][b]["acc"]
                    for inf in runs[run].values()]
            vals = [v for v in vals if v is not None]
            if vals:
                H[i, j] = np.mean(vals)
    fig, ax = plt.subplots(figsize=(14, 0.45 * len(order) + 2))
    im = ax.imshow(H, vmin=0, vmax=1, cmap="viridis", aspect="auto")
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels([f"K{k}\n{b}" for k, b in cols], fontsize=7)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([f"{r} (trained K={RUNS[r][2]}, {RUNS[r][1]})" for r in order], fontsize=7)
    for i in range(H.shape[0]):
        for j in range(H.shape[1]):
            if np.isfinite(H[i, j]):
                ax.text(j, i, f"{H[i, j]:.2f}", ha="center", va="center", fontsize=6,
                        color="w" if H[i, j] < 0.5 else "k")
    fig.colorbar(im, ax=ax, label="accuracy")
    ax.set_title("Mixed-regime test accuracy by evaluation load K and source-query distance")
    fig.tight_layout()
    fig.savefig(OUT / "fig_B_heatmap.png", dpi=150)
    plt.close(fig)
    # B3: intervention vs comparator (paired over test queries, seed-averaged)
    b3 = {}
    if "hybrid_mixed_K16" in runs and "linear_mixed_K16" in runs:
        for comp in ("linear_mixed_K16", "dense_mixed_K16"):
            if comp not in runs:
                continue
            for g in ("near", "far", "mixed"):
                key = f"K16_{g}__correct"
                a = np.mean([np.load(i["dir"] / "eval_trained.npz")[key] for i in runs["hybrid_mixed_K16"].values()], 0)
                b = np.mean([np.load(i["dir"] / "eval_trained.npz")[key] for i in runs[comp].values()], 0)
                b3[f"hybrid_minus_{comp}_K16_{g}"] = bootstrap_diff(a.mean(1), b.mean(1))
        save_json(b3, OUT / "B_b3.json")
    # resources
    if (d / "resources.json").exists():
        r = load_json(d / "resources.json")
        rows = []
        for kind, v in r.items():
            if kind == "b3_matching":
                continue
            t = v["theoretical_T256"]
            rows.append([kind, v["n_params"], t.get("pairs_per_head"), t.get("kv_positions_per_query_max"),
                         t.get("state_bytes_per_layer"), t.get("state_note", t.get("state_breakdown")),
                         v["receptive_field_2layer"]])
        write(OUT / "B_resources.md", "Theoretical costs at T=256 (per layer)\n\n" + md_table(
            ["attention", "params", "pairs/head", "positions/query", "state bytes/layer", "state", "2-layer reach"], rows)
              + f"\nB3 matching: {r.get('b3_matching')}\n")
    if (d / "inference_sweep.json").exists():
        sw = load_json(d / "inference_sweep.json")
        fig, axes = plt.subplots(1, 2, figsize=(13, 5))
        for impl in dict.fromkeys(r["impl"] for r in sw):
            pts = [(r["T"], r["median_ms"], r.get("peak_allocated_above_baseline") or 0) for r in sw
                   if r["impl"] == impl and r["status"] == "ok"]
            if pts:
                x, y, m = zip(*pts)
                axes[0].plot(x, y, marker="o", label=impl)
                axes[1].plot(x, np.array(m) / 2 ** 20, marker="o", label=impl)
        for a, yl in zip(axes, ("median forward latency (ms)", "peak allocated above baseline (MiB)")):
            a.set_xscale("log", base=2)
            a.set_yscale("log")
            a.set_xlabel("T")
            a.set_ylabel(yl)
            a.grid(alpha=0.3)
        axes[0].legend(fontsize=7)
        fig.suptitle("Forward-only inference sweep (random weights/embeddings, B=1, H=4, d=32, 2 layers)")
        fig.tight_layout()
        fig.savefig(OUT / "fig_B_sweep.png", dpi=150)
        plt.close(fig)


# ============================================================================ Part C
POL = ["fp16", "evict_sink_recent", "evict_question", "int4_tt", "int4_cktv", "hybrid_int2_cktv"]
PAIRS_C = [("evict_sink_recent", "fp16"), ("evict_question", "fp16"), ("int4_tt", "fp16"), ("int4_cktv", "fp16"),
           ("hybrid_int2_cktv", "fp16"), ("evict_question", "evict_sink_recent"), ("int4_cktv", "int4_tt"),
           ("hybrid_int2_cktv", "evict_question"), ("hybrid_int2_cktv", "int4_cktv"),
           ("int4_cktv", "evict_question")]


def part_c(res: Path):
    d = res / "part_c"
    if not (d / "per_prompt.jsonl").exists():
        return
    rows = read_jsonl(d / "per_prompt.jsonl")
    by = defaultdict(dict)
    for r in rows:
        by[r["policy"]][r["id"]] = r
    ids = sorted(set.intersection(*[set(by[p]) for p in POL if p in by]))
    pols = [p for p in POL if p in by]

    def col(p, k, default=np.nan):
        return np.array([by[p][i].get(k, default) if by[p][i].get(k) is not None else default for i in ids], dtype=float)

    ref_ok = col("fp16", "exact_match").astype(bool)
    main = []
    for p in pols:
        em = col(p, "exact_match")
        main.append([p, len(ids), em.mean(), em[ref_ok].mean() if ref_ok.any() else np.nan,
                     np.nanmean(col(p, "ref_answer_nll")), np.nanmean(col(p, "kl_post_prefill")),
                     np.nanmean(col(p, "kl_teacher_forced_mean")), np.nanmean(col(p, "evidence_retained_mean")),
                     np.nanmean(col(p, "code_tokens_retained_mean")), np.mean(col(p, "frac_fp16_bytes")),
                     np.max(col(p, "frac_fp16_bytes")), np.mean(col(p, "realized_bytes")) / 2 ** 20,
                     np.mean(col(p, "compress_ms")), np.mean(col(p, "scoring_ms")), np.mean(col(p, "suffix_ms")),
                     np.mean(col(p, "decode_ms") / col(p, "n_generated")),
                     np.mean(col(p, "peak_allocated")) / 2 ** 20])
    hdr = ["policy", "n", "EM", "EM given ref correct", "ref-answer NLL", "KL post-prefill", "KL teacher-forced",
           "evidence kept", "code tokens kept", "bytes/FP16 (mean)", "bytes/FP16 (max)", "context MiB",
           "compress ms", "scoring ms", "suffix ms", "decode ms/token", "peak alloc MiB"]
    write(OUT / "C_main.md", "Matched INT4 budget (case-specific; actual packed bytes of uniform INT4 cktv)\n\n"
          + md_table(hdr, main) + f"\nFP16 reference correct on {ref_ok.sum()}/{len(ids)} prompts.\n"
          + f"Mean prefill {np.mean(col('fp16', 'prefill_ms')):.1f} ms, prefill peak "
            f"{np.mean(col('fp16', 'prefill_peak_allocated')) / 2 ** 20:.0f} MiB (shared by all policies).\n")
    with open(OUT / "C_main.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(hdr)
        w.writerows(main)
    # breakdowns
    txt = []
    for factor in ("target_tokens", "position", "distractors"):
        levels = sorted({by["fp16"][i][factor] for i in ids}, key=str)
        t_rows = []
        for p in pols:
            row = [p]
            for lv in levels:
                sel = [i for i in ids if by["fp16"][i][factor] == lv]
                row.append(f"{np.mean([by[p][i]['exact_match'] for i in sel]):.3f} "
                           f"(NLL {np.mean([by[p][i]['ref_answer_nll'] for i in sel]):.2f})")
            t_rows.append(row)
        txt.append(f"### EM by {factor} (n per level = {len(ids) // len(levels)})\n\n" + md_table([ "policy"] + [str(l) for l in levels], t_rows))
    cell_rows = []
    for n in (2048, 4096):
        for pos in ("start", "middle", "end"):
            for dd in (0, 2, 8):
                sel = [i for i in ids if by["fp16"][i]["target_tokens"] == n and by["fp16"][i]["position"] == pos
                       and by["fp16"][i]["distractors"] == dd]
                if sel:
                    cell_rows.append([n, pos, dd, len(sel)] + [f"{np.mean([by[p][i]['exact_match'] for i in sel]):.1f}" for p in pols])
    txt.append("### Per-cell EM (descriptive; 10 prompts per cell)\n\n" + md_table(["ctx", "pos", "distr", "n"] + pols, cell_rows))
    write(OUT / "C_breakdown.md", "\n".join(txt))
    # paired bootstrap
    boot = {}
    lines = []
    for a, b in PAIRS_C:
        if a in by and b in by:
            for metric in ("exact_match", "ref_answer_nll"):
                r = bootstrap_diff(col(a, metric), col(b, metric), n_resamples=2000)
                boot[f"{a}-{b}:{metric}"] = r
                lines.append([f"{a} − {b}", metric, r["diff"], r["ci_low"], r["ci_high"], r["p_two_sided"]])
    save_json(boot, OUT / "C_bootstrap.json")
    write(OUT / "C_bootstrap.md", "Paired bootstrap over prompts (2,000 resamples, 95% CI). EM differences are "
          "in accuracy points (x100 = percentage points).\n\n" + md_table(["pair", "metric", "diff", "lo", "hi", "p"], lines))
    # systems benchmark
    if (d / "bench.json").exists():
        b_rows = []
        for r in load_json(d / "bench.json"):
            b_rows.append([r["B"], r["L"], r.get("method"), r.get("status"), (r.get("serialized_bytes") or 0) / 2 ** 20,
                           r.get("pack", {}).get("median_ms"), r.get("unpack_dequant", {}).get("median_ms"),
                           r.get("decode_step", r.get("decode_step_with_unpack", {})).get("median_ms"),
                           (r.get("peak_allocated") or 0) / 2 ** 20])
        write(OUT / "C_systems.md", "Packed-cache encode/decode (28 layers, random K/V at Qwen2.5-1.5B shapes; "
              "10 warmed CUDA-synchronised reps, median)\n\n" + md_table(
                  ["B", "L", "method", "status", "serialized MiB", "pack ms", "unpack+dequant ms",
                   "decode step ms (incl. unpack)", "peak alloc MiB"], b_rows))
    # qualitative
    sel_dir = d / "selections"
    if sel_dir.exists():
        q = ["Fixed a-priori set: case 00 of each (length, position) cell with 2 distractors.\n"]
        files = sorted(sel_dir.glob("*.json"))
        plt = _plt()
        fig, axes = plt.subplots(len(files), 1, figsize=(14, 1.6 * len(files) + 1), squeeze=False)
        for ax, fp in zip(axes[:, 0], files):
            s = load_json(fp)
            ev = s["evidence_tokens"]
            q.append(f"#### {s['id']} (context {s['context_len']} tokens, evidence tokens {ev[0]}-{ev[-1]})\n")
            for p, g in s["generations"].items():
                r = by.get(p, {}).get(s["id"], {})
                q.append(f"- **{p}**: `{g!r}` EM={r.get('exact_match')} evidence kept={r.get('evidence_retained_mean')}")
            q.append("")
            L = s["context_len"]
            lo, hi = max(0, ev[0] - 150), min(L, ev[-1] + 150)
            img = []
            labels = []
            for p in ("evict_sink_recent", "evict_question", "hybrid_int2_cktv"):
                if p in s["selections"]:
                    m = np.zeros((len(s["selections"][p]), L))
                    for li, ix in enumerate(s["selections"][p]):
                        m[li, ix] = 1
                    img.append(m.mean(0)[lo:hi])
                    labels.append(p)
            evrow = np.zeros(L)
            evrow[ev] = 1
            img.append(evrow[lo:hi])
            labels.append("gold evidence")
            ax.imshow(np.array(img), aspect="auto", cmap="magma", vmin=0, vmax=1,
                      extent=[lo, hi, len(img) - 0.5, -0.5])
            ax.set_yticks(range(len(labels)))
            ax.set_yticklabels(labels, fontsize=7)
            ax.set_title(f"{s['id']}: fraction of layers keeping each position in FP16", fontsize=8)
        axes[-1, 0].set_xlabel("context token position")
        fig.tight_layout()
        fig.savefig(OUT / "fig_C_masks.png", dpi=150)
        plt.close(fig)
        write(OUT / "C_qualitative.md", "\n".join(q))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--parts", nargs="+", default=["A", "B", "C"])
    ap.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    args = ap.parse_args()
    global OUT
    OUT = args.results_dir / "analysis"
    OUT.mkdir(parents=True, exist_ok=True)
    if "A" in args.parts:
        part_a(args.results_dir)
    if "B" in args.parts:
        part_b(args.results_dir)
    if "C" in args.parts:
        part_c(args.results_dir)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
