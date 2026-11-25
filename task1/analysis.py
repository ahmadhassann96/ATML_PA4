"""Aggregate saved Task 1 results into tables, bootstrap intervals and figures.

  python -m task1.analysis [--results-dir results/task1]

Outputs (results/task1/analysis/):
  summary.csv, summary.md          one row per condition, paired deltas vs. baseline
  bootstrap.json, bootstrap.md     paired 95% bootstrap CIs for P3-P2 and Q3-Q2
  calib_vs_heldout.csv             calibration criteria vs held-out quality
  qualitative_hellaswag.md         fixed HellaSwag cases across configurations
  qualitative_continuations.md     fixed greedy continuations across configurations
  fig_*.png                        trade-off, sensitivity and allocation figures
"""
from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from typing import Dict, List

import numpy as np

from .common import DEFAULT_RESULTS_DIR, ELIGIBLE, SEED, load_json, save_json

ORDER = ["baseline", "P1_s25", "P1_s50", "P1_s75", "P2_s25", "P2_s50", "P2_s75", "P2_24", "P3_s50", "P3_s75",
         "Q1_b8", "Q1_b4", "Q1_b3", "Q2_b8", "Q2_b4", "Q2_b3", "Q3_int4budget", "Q3_int3budget"]
PAIRS = [("P3_s50", "P2_s50"), ("P3_s75", "P2_s75"), ("Q3_int4budget", "Q2_b4"), ("Q3_int3budget", "Q2_b3"),
         ("P2_s50", "P1_s50"), ("P2_24", "P2_s50"), ("Q2_b4", "Q1_b4"), ("Q2_b3", "Q1_b3")]
QUAL_N = 10          # first 10 manifest IDs: fixed a priori, not chosen after inspection
QUAL_CONDS = ["baseline", "P1_s50", "P2_s50", "P3_s50", "P2_24", "Q1_b3", "Q2_b3", "Q3_int3budget"]


def load_all(res: Path) -> Dict[str, Dict]:
    out = {}
    for name in ORDER:
        d = res / "conditions" / name
        if not (d / "summary.json").exists():
            continue
        out[name] = {"summary": load_json(d / "summary.json"),
                     "wt2": load_json(d / "ppl_wikitext2.json"),
                     "c4": load_json(d / "ppl_c4.json"),
                     "hs": load_json(d / "hellaswag.json"),
                     "comp": load_json(d / "compression.json")}
        cont = d / "continuations.json"
        out[name]["cont"] = load_json(cont) if cont.exists() else None
    return out


# ----------------------------------------------------------------------------- bootstrap
def _ppl_arrays(r):
    return np.array([w["nll_sum"] for w in r["per_window"]]), np.array([w["n"] for w in r["per_window"]])


def boot_ppl(a, b, B, rng):
    """Paired bootstrap over whole evaluation windows; pooled token NLL is recomputed
    for each resample before exponentiating. Returns stats for ppl(a) - ppl(b)."""
    na, ca = _ppl_arrays(a)
    nb, cb = _ppl_arrays(b)
    assert [w["id"] for w in a["per_window"]] == [w["id"] for w in b["per_window"]]
    n = len(na)
    idx = rng.integers(0, n, size=(B, n))
    pa = np.exp(na[idx].sum(1) / ca[idx].sum(1))
    pb = np.exp(nb[idx].sum(1) / cb[idx].sum(1))
    d = pa - pb
    point = math.exp(na.sum() / ca.sum()) - math.exp(nb.sum() / cb.sum())
    return {"diff": point, "ci95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
            "n_windows": n, "B": B}


def _hs_common(a, b):
    ma = {p["id"]: p for p in a["per_example"]}
    mb = {p["id"]: p for p in b["per_example"]}
    ids = [p["id"] for p in b["per_example"] if p["id"] in ma] if len(ma) >= len(mb) else \
        [p["id"] for p in a["per_example"] if p["id"] in mb]
    return ids, ma, mb


def boot_hs(a, b, key, B, rng):
    ids, ma, mb = _hs_common(a, b)
    xa = np.array([ma[i][key] for i in ids], dtype=float)
    xb = np.array([mb[i][key] for i in ids], dtype=float)
    d = xa - xb
    idx = rng.integers(0, len(d), size=(B, len(d)))
    bs = d[idx].mean(1)
    return {"diff_pp": 100 * d.mean(), "ci95_pp": [100 * float(np.percentile(bs, 2.5)), 100 * float(np.percentile(bs, 97.5))],
            "n": len(d), "B": B}


def bootstrap_all(R, B=10000):
    out = {}
    for a, b in PAIRS:
        if a not in R or b not in R:
            continue
        rng = np.random.default_rng(SEED)
        out[f"{a} - {b}"] = {
            "wikitext2_ppl": boot_ppl(R[a]["wt2"], R[b]["wt2"], B, rng),
            "c4_ppl": boot_ppl(R[a]["c4"], R[b]["c4"], B, rng),
            "hellaswag_acc": boot_hs(R[a]["hs"], R[b]["hs"], "correct", B, rng),
            "hellaswag_acc_norm": boot_hs(R[a]["hs"], R[b]["hs"], "correct_norm", B, rng),
        }
    return out


# ----------------------------------------------------------------------------- tables
def _hs_paired_vs_base(R, name, key):
    ids, ma, mb = _hs_common(R[name]["hs"], R["baseline"]["hs"])
    return 100 * (np.mean([ma[i][key] for i in ids]) - np.mean([mb[i][key] for i in ids])), len(ids)


def summary_rows(R) -> List[Dict]:
    rows = []
    base = R.get("baseline")
    for name, r in R.items():
        s = r["summary"]
        st = s["storage"]
        lat = s.get("latency") or {}
        row = {
            "condition": name,
            "wt2_ppl": s["ppl"]["wikitext2"]["ppl"], "wt2_nll": s["ppl"]["wikitext2"]["mean_nll"],
            "wt2_N": s["ppl"]["wikitext2"]["n_scored_tokens"],
            "c4_ppl": s["ppl"]["c4"]["ppl"], "c4_nll": s["ppl"]["c4"]["mean_nll"],
            "c4_N": s["ppl"]["c4"]["n_scored_tokens"],
            "hs_n": s["hellaswag"]["n"], "hs_acc": 100 * s["hellaswag"]["acc"],
            "hs_acc_norm": 100 * s["hellaswag"]["acc_norm"],
            "dev_ppl": s["dev_c4_train"]["ppl"],
            "eligible_sparsity": st["eligible_sparsity"],
            "eligible_bytes": st["eligible_bytes"], "total_bytes": st["total_bytes"],
            "bits_per_weight": st.get("quant_detail", {}).get("nominal_bits_per_weight",
                                                              16.0 if name == "baseline" else None),
            "eff_bits_per_weight": st.get("quant_detail", {}).get("effective_bits_per_weight",
                                                                  st.get("sparse_detail", {}).get("sparse_bits_per_weight", 16.0)),
            "compress_s": s.get("compression_seconds"),
            "calib_block_err_sum": sum(l.get("block_rel_error", 0) for l in r["comp"].get("layers", [])),
            "prefill512_ms": lat.get("prefill_512", {}).get("mean"),
            "prefill2048_ms": lat.get("prefill_2048", {}).get("mean"),
            "decode64_ms": lat.get("decode_64", {}).get("mean"),
            "peak_mem_prefill2048_MiB": (lat.get("prefill_2048", {}).get("peak_allocated_bytes") or 0) / 2 ** 20 or None,
            "peak_mem_decode_MiB": (lat.get("decode_64", {}).get("peak_allocated_bytes") or 0) / 2 ** 20 or None,
        }
        if base is not None:
            row["d_wt2_ppl"] = row["wt2_ppl"] - base["summary"]["ppl"]["wikitext2"]["ppl"]
            row["d_c4_ppl"] = row["c4_ppl"] - base["summary"]["ppl"]["c4"]["ppl"]
            row["d_hs_acc_pp"], _ = _hs_paired_vs_base(R, name, "correct")
            row["d_hs_acc_norm_pp"], _ = _hs_paired_vs_base(R, name, "correct_norm")
        rows.append(row)
    return rows


def write_csv(rows, path):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)


def _f(x, nd=3):
    if x is None:
        return "-"
    if isinstance(x, float):
        return f"{x:.{nd}f}"
    return str(x)


def write_summary_md(rows, path):
    cols = [("condition", None), ("eligible_sparsity", 3), ("eff_bits_per_weight", 2), ("total_bytes", None),
            ("wt2_ppl", 3), ("d_wt2_ppl", 3), ("c4_ppl", 3), ("d_c4_ppl", 3), ("hs_n", None), ("hs_acc", 2),
            ("d_hs_acc_pp", 2), ("hs_acc_norm", 2), ("d_hs_acc_norm_pp", 2)]
    lines = ["| " + " | ".join(c for c, _ in cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        lines.append("| " + " | ".join(_f(r.get(c), nd) if nd else _f(r.get(c)) for c, nd in cols) + " |")
    lines.append("")
    lines.append("HellaSwag deltas are paired against the baseline on the same IDs (n=2000 or the first 512). "
                 "Bytes are calculated serialized sizes; all models execute as dense FP16.")
    Path(path).write_text("\n".join(lines), encoding="utf-8")


def write_bootstrap_md(bs, path):
    lines = ["| comparison | WT2 dPPL [95% CI] | C4 dPPL [95% CI] | HS acc dpp [95% CI] (n) | HS acc_norm dpp [95% CI] |",
             "|---|---|---|---|---|"]
    for k, v in bs.items():
        w, c, a, an = v["wikitext2_ppl"], v["c4_ppl"], v["hellaswag_acc"], v["hellaswag_acc_norm"]
        lines.append(f"| {k} | {w['diff']:+.3f} [{w['ci95'][0]:+.3f}, {w['ci95'][1]:+.3f}] | "
                     f"{c['diff']:+.3f} [{c['ci95'][0]:+.3f}, {c['ci95'][1]:+.3f}] | "
                     f"{a['diff_pp']:+.2f} [{a['ci95_pp'][0]:+.2f}, {a['ci95_pp'][1]:+.2f}] ({a['n']}) | "
                     f"{an['diff_pp']:+.2f} [{an['ci95_pp'][0]:+.2f}, {an['ci95_pp'][1]:+.2f}] |")
    Path(path).write_text("\n".join(lines), encoding="utf-8")


def qualitative(R, out_dir: Path):
    conds = [c for c in QUAL_CONDS if c in R]
    if "baseline" not in R:
        return
    base_ex = R["baseline"]["hs"]["per_example"][:QUAL_N]
    lines = [f"Fixed selection: the first {QUAL_N} IDs of the HellaSwag manifest (chosen before inspecting outcomes).", ""]
    for ex in base_ex:
        lines.append(f"### HellaSwag id {ex['id']} (gold = {ex['gold']})")
        lines.append("| condition | loglik per ending | pred | pred_norm |")
        lines.append("|---|---|---|---|")
        for c in conds:
            m = {p["id"]: p for p in R[c]["hs"]["per_example"]}
            p = m.get(ex["id"])
            if p is None:
                continue
            ll = ", ".join(f"{x:.2f}" for x in p["loglik"])
            flag = lambda q: f"**{q}**" if q == p["gold"] else str(q)
            lines.append(f"| {c} | {ll} | {flag(p['pred'])} | {flag(p['pred_norm'])} |")
        lines.append("")
    (out_dir / "qualitative_hellaswag.md").write_text("\n".join(lines), encoding="utf-8")
    lines = ["Greedy 32-token continuations of fixed prompts.", ""]
    prompts = [c["prompt"] for c in (R["baseline"]["cont"] or [])]
    for i, pr in enumerate(prompts):
        lines.append(f"### Prompt: {pr!r}")
        for c in conds:
            if R[c]["cont"]:
                lines.append(f"- **{c}**: {R[c]['cont'][i]['continuation']!r}")
        lines.append("")
    (out_dir / "qualitative_continuations.md").write_text("\n".join(lines), encoding="utf-8")


# ----------------------------------------------------------------------------- figures
def figures(R, rows, res: Path, out: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    byname = {r["condition"]: r for r in rows}
    base = byname.get("baseline")
    # pruning: quality vs sparsity
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    for tag, label, mk in (("P1", "P1 magnitude", "o"), ("P2", "P2 Wanda", "s"), ("P3", "P3 non-uniform Wanda", "^")):
        pts = sorted(((r["eligible_sparsity"], r) for n, r in byname.items() if n.startswith(tag + "_s")),
                     key=lambda t: t[0])
        if not pts:
            continue
        xs = [p[0] for p in pts]
        for ax, key in zip(axes, ("wt2_ppl", "c4_ppl", "d_hs_acc_norm_pp")):
            ax.plot(xs, [p[1][key] for p in pts], marker=mk, label=label)
    if "P2_24" in byname:
        r = byname["P2_24"]
        for ax, key in zip(axes, ("wt2_ppl", "c4_ppl", "d_hs_acc_norm_pp")):
            ax.scatter([r["eligible_sparsity"]], [r[key]], marker="x", color="k", zorder=5, label="Wanda 2:4")
    for ax, key, yl in zip(axes, ("wt2_ppl", "c4_ppl", "d_hs_acc_norm_pp"),
                           ("WikiText-2 PPL (log)", "C4-val PPL (log)", "HellaSwag acc_norm vs FP16 (pp, paired)")):
        if base:
            ax.axhline(base[key], color="gray", ls="--", lw=1, label="FP16")
        ax.set_xlabel("eligible-weight sparsity")
        ax.set_ylabel(yl)
        if "ppl" in key:
            ax.set_yscale("log")
    axes[2].text(0.02, 0.02, "paired on the same IDs: n=2000 at 50%, n=512 otherwise",
                 transform=axes[2].transAxes, fontsize=7)
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "fig_pruning_tradeoff.png", dpi=160)
    plt.close(fig)

    # quantization: quality vs total packed bytes
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    for tag, label, mk in (("Q1", "Q1 RTN", "o"), ("Q2", "Q2 AWQ-style", "s"), ("Q3", "Q3 mixed", "^")):
        pts = sorted(((r["total_bytes"], r) for n, r in byname.items() if n.startswith(tag + "_")),
                     key=lambda t: t[0])
        if not pts:
            continue
        for ax, key in zip(axes, ("wt2_ppl", "c4_ppl", "d_hs_acc_norm_pp")):
            ax.plot([p[0] / 2 ** 20 for p in pts], [p[1][key] for p in pts], marker=mk, label=label)
    for ax, key, yl in zip(axes, ("wt2_ppl", "c4_ppl", "d_hs_acc_norm_pp"),
                           ("WikiText-2 PPL (log)", "C4-val PPL (log)", "HellaSwag acc_norm vs FP16 (pp, paired)")):
        if base:
            ax.scatter([base["total_bytes"] / 2 ** 20], [base[key]], color="gray", marker="*", s=80, label="FP16")
        ax.set_xlabel("total serialized size (MiB)")
        ax.set_ylabel(yl)
        if "ppl" in key:
            ax.set_yscale("log")
    axes[0].legend(fontsize=7)
    axes[2].text(0.02, 0.02, "paired on the same IDs: n=2000 at INT4/INT3, n=512 at INT8;\n"
                 "size includes metadata and FP16 non-eligible params", transform=axes[2].transAxes, fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "fig_quant_tradeoff.png", dpi=160)
    plt.close(fig)

    # calibration criterion vs held-out quality
    fig, ax = plt.subplots(figsize=(5, 3.8))
    for r in rows:
        if r["condition"] == "baseline" or not r["calib_block_err_sum"]:
            continue
        ax.scatter(r["calib_block_err_sum"], r["wt2_ppl"], s=14)
        ax.annotate(r["condition"], (r["calib_block_err_sum"], r["wt2_ppl"]), fontsize=6)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("sum of per-block relative output error (calibration)")
    ax.set_ylabel("WikiText-2 PPL")
    fig.tight_layout()
    fig.savefig(out / "fig_calib_vs_heldout.png", dpi=160)
    plt.close(fig)

    # sensitivity heatmaps + allocation maps
    probe_p = res / "sensitivity" / "probe.json"
    if probe_p.exists():
        from .sensitivity import load_probe
        probe = load_probe(probe_p)
        L = len(probe["block"])

        def mat(fn):
            return np.array([[fn(probe["proj"][f"layers.{i}.{p}"]) for p in ELIGIBLE] for i in range(L)])

        panels = [("Wanda rel. output error @50% (isolated)", mat(lambda r: r["wanda_curve"][0.5]), True),
                  ("AWQ rel. output error @3 bit (isolated)", mat(lambda r: r["awq_err"][3]), True),
                  ("Jaccard(magnitude, Wanda pruned sets) @50%", mat(lambda r: r["mask_jaccard"][0.5]), False),
                  ("Spearman(|W|, Wanda score)", mat(lambda r: r["spearman_mag_vs_wanda"]), False)]
        fig, axes = plt.subplots(1, 4, figsize=(16, 5))
        for ax, (t, m, log) in zip(axes, panels):
            im = ax.imshow(np.log10(m) if log else m, aspect="auto", cmap="viridis")
            ax.set_title(t + (" [log10]" if log else ""), fontsize=8)
            ax.set_xticks(range(7))
            ax.set_xticklabels([p.replace("_proj", "") for p in ELIGIBLE], rotation=45, fontsize=7)
            ax.set_ylabel("block")
            fig.colorbar(im, ax=ax, fraction=0.046)
        fig.tight_layout()
        fig.savefig(out / "fig_sensitivity.png", dpi=160)
        plt.close(fig)
        owl = [probe["block"][i]["owl_outlier_ratio"][5.0] for i in range(L)]
        fig, ax = plt.subplots(figsize=(5, 3))
        ax.plot(range(L), owl, marker="o")
        ax.set_xlabel("block")
        ax.set_ylabel("OWL outlier ratio (M=5)")
        fig.tight_layout()
        fig.savefig(out / "fig_owl_ratio.png", dpi=160)
        plt.close(fig)

    allocs = []
    for n in ("P3_s50", "P3_s75"):
        if n in R and "allocation" in R[n]["comp"]:
            a = R[n]["comp"]["allocation"]
            allocs.append((f"{n} sparsity ({R[n]['comp']['selected_candidate']})", a["sparsity"], "magma"))
    for n in ("Q3_int4budget", "Q3_int3budget"):
        if n in R and "allocation" in R[n]["comp"]:
            a = R[n]["comp"]["allocation"]
            allocs.append((f"{n} bits ({R[n]['comp']['selected_candidate']})", a["bits"], "cividis"))
    if allocs:
        L = 1 + max(int(k.split(".")[1]) for k in allocs[0][1])
        fig, axes = plt.subplots(1, len(allocs), figsize=(4 * len(allocs), 5))
        axes = np.atleast_1d(axes)
        for ax, (t, m, cmap) in zip(axes, allocs):
            M = np.array([[float(m[f"layers.{i}.{p}"]) for p in ELIGIBLE] for i in range(L)])
            im = ax.imshow(M, aspect="auto", cmap=cmap)
            ax.set_title(t, fontsize=8)
            ax.set_xticks(range(7))
            ax.set_xticklabels([p.replace("_proj", "") for p in ELIGIBLE], rotation=45, fontsize=7)
            ax.set_ylabel("block")
            fig.colorbar(im, ax=ax, fraction=0.046)
        fig.tight_layout()
        fig.savefig(out / "fig_allocations.png", dpi=160)
        plt.close(fig)


def selection_tables(res: Path, out: Path):
    lines = []
    for fname, key in (("p3_selection.json", "targets"), ("q3_selection.json", "budgets")):
        p = res / "selection" / fname
        if not p.exists():
            continue
        sel = load_json(p)
        lines.append(f"## {fname}  (criterion: {sel['criterion']}; selection time {sel['selection_seconds']:.0f}s)")
        lines.append("| budget | candidate | dev PPL | calib block-error sum | selected |")
        lines.append("|---|---|---|---|---|")
        for b, v in sel[key].items():
            for c, row in v["rows"].items():
                lines.append(f"| {b} | {c} | {row['dev']['ppl']:.3f} | {row['calib_block_err_sum']:.4f} | "
                             f"{'yes' if c == v['selected'] else ''} |")
        lines.append("")
    if lines:
        (out / "selection.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default=str(DEFAULT_RESULTS_DIR))
    ap.add_argument("--bootstrap", type=int, default=10000)
    ap.add_argument("--no-figures", action="store_true")
    a = ap.parse_args()
    res = Path(a.results_dir)
    out = res / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    R = load_all(res)
    rows = summary_rows(R)
    write_csv(rows, out / "summary.csv")
    write_summary_md(rows, out / "summary.md")
    bs = bootstrap_all(R, a.bootstrap)
    save_json(bs, out / "bootstrap.json")
    write_bootstrap_md(bs, out / "bootstrap.md")
    write_csv([{k: r.get(k) for k in ("condition", "calib_block_err_sum", "dev_ppl", "wt2_ppl", "c4_ppl", "hs_acc_norm")}
               for r in rows], out / "calib_vs_heldout.csv")
    selection_tables(res, out)
    qualitative(R, out)
    if not a.no_figures:
        figures(R, rows, res, out)
    print(f"analysis written to {out}")


if __name__ == "__main__":
    main()
