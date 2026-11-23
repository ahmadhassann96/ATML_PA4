"""Task 3 tables, paired bootstrap intervals and figures (results/task3/analysis/).

  python -m task3.analysis

Every section is skipped (with a message) when its input files are missing, so this can run at any stage.
Conventions: per-prompt quantities are first averaged over the two paired repetitions, then compared across
drafts with paired bootstrap over prompts (2,000 resamples, seed 6304); training seeds are reported separately
and, where pooled, as the mean of the two seed-specific per-prompt values.
"""
from __future__ import annotations

import json
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from .common import GAMMAS, RESULTS_DIR, SEED, TRAIN_SEEDS, all_runs, bootstrap_diff, load_json, read_jsonl, save_json
from .data import BANK_DIR
from .distill import MERGED

OUT = RESULTS_DIR / "analysis"
FIG = OUT / "figures"
BENCH = RESULTS_DIR / "bench"
DIST = RESULTS_DIR / "distill"
ALIGN = RESULTS_DIR / "alignment"
NB = 2000


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"figure.dpi": 130, "font.size": 9, "axes.grid": True, "grid.alpha": 0.3})
    return plt


def _csv(df: pd.DataFrame, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / f"{name}.csv", index=False, float_format="%.6g")


def _jsonl(path) -> Optional[pd.DataFrame]:
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(l) for l in f if l.strip()]
    return pd.DataFrame(rows) if rows else None


def boot(a, b) -> Dict:
    return bootstrap_diff(np.asarray(a, float), np.asarray(b, float), n_resamples=NB, seed=SEED)


def ci_mean(x) -> Dict:
    x = np.asarray(x, float)
    return boot(x, np.zeros_like(x))


def speedup_model(alpha: float, gamma: int, c: float, v: float) -> float:
    """S_hat = (1 + sum_{j=1}^{gamma} alpha^j) / (gamma c + v)."""
    return (1 + sum(alpha ** j for j in range(1, gamma + 1))) / (gamma * c + v)


def break_even(gamma: int, c: float, v: float) -> Optional[float]:
    """Smallest alpha in [0,1] with S_hat > 1 (None if none exists). The numerator is increasing in alpha."""
    cost = gamma * c + v
    if 1 > cost:
        return 0.0
    if gamma + 1 <= cost:
        return None
    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if 1 + sum(mid ** j for j in range(1, gamma + 1)) > cost:
            hi = mid
        else:
            lo = mid
    return hi


# ----------------------------------------------------------------------------- sampler
def sampler_section(summary: Dict) -> None:
    p = BENCH / "toy_check.json"
    if not p.exists():
        print("sampler: toy_check.json missing")
        return
    r = load_json(p)
    rows = [{k: x[k] for k in ("residual", "gamma", "chi2", "df", "p_value", "min_expected", "max_abs_freq_error",
                               "rejected_at_0.01", "passes", "seconds")} for x in r["runs"]]
    _csv(pd.DataFrame(rows), "sampler_chi2")
    cells = pd.DataFrame([dict(c, residual=x["residual"], gamma=x["gamma"]) for x in r["runs"] for c in x["cells"]])
    _csv(cells, "sampler_joint_probs")
    summary["sampler"] = {"all_pass": r["all_pass"], "runs": rows}
    plt = _plt()
    fig, ax = plt.subplots(figsize=(10, 3))
    seqs = cells[(cells.residual == "positive") & (cells.gamma == cells.gamma.min())]["seq"].tolist()
    xs = np.arange(len(seqs))
    tgt = cells[(cells.residual == "positive") & (cells.gamma == cells.gamma.min())]["target_prob"].to_numpy()
    ax.bar(xs - 0.3, tgt, 0.3, label="target joint p(x1x2x3)")
    for k, (res, g) in enumerate([("positive", 2), ("target", 2)]):
        sub = cells[(cells.residual == res) & (cells.gamma == g)]
        if len(sub):
            ax.bar(xs + 0.3 * k, sub["empirical_freq"].to_numpy(), 0.3,
                   label=f"empirical, {'correct' if res == 'positive' else 'residual:=p (wrong)'} gamma={g}")
    ax.set_xticks(xs, seqs, rotation=90)
    ax.set_ylabel("probability")
    ax.set_title(f"Markov toy, length-3 joint law, n={r['n']:,}")
    ax.legend(fontsize=7)
    fig.tight_layout()
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "sampler_joint.png")
    plt.close(fig)


# ----------------------------------------------------------------------------- distillation
def distill_section(summary: Dict) -> None:
    rows, curves = [], {}
    for run in all_runs():
        d = DIST / run
        if not (d / "summary.json").exists():
            continue
        s, cfg = load_json(d / "summary.json"), load_json(d / "config.json")
        merge = MERGED / run / "merge.json"
        m = load_json(merge) if merge.exists() else {}
        c = s["costs_s"]
        rows.append(dict(run=run, method=s["method"], seed=s["seed"], updates=s["updates"],
                         skipped=s["skipped_updates"], scored_math=s["teacher_scored_tokens"]["math"],
                         scored_short=s["teacher_scored_tokens"]["short"], presentations=s["presentations"],
                         unique_prompts=s["unique_prompts"], teacher_samples=s["teacher_samples"],
                         mean_len_math=s["mean_response_len"]["math"], mean_len_short=s["mean_response_len"]["short"],
                         eos_frac_math=s["eos_fraction"]["math"], eos_frac_short=s["eos_fraction"]["short"],
                         quota_truncated=s["quota_truncated_presentations"], first_kl=s["first_kl"],
                         final_kl=s["final_kl"], **{k: v for k, v in c.items()},
                         merge_s=m.get("merge_s"), merge_max_abs_logit_diff=m.get("merged_vs_unmerged", {}).get("max_abs_logit_diff"),
                         wall_s=s["wall_s"], total_cost_s=sum(c.values()) + (m.get("merge_s") or 0.0),
                         train_loop_s=s["wall_s"] - c["teacher_generation_s"],
                         peak_alloc_gb=(s["peak_memory"]["peak_allocated"] or 0) / 2 ** 30,
                         adapter_params=cfg["adapter_params"], student_params=cfg["student_params_total"]))
        curves[run] = pd.read_json(d / "updates.jsonl", lines=True)
    if not rows:
        print("distill: no finished runs")
        return
    df = pd.DataFrame(rows)
    _csv(df, "distill_costs")
    summary["distill"] = df.to_dict("records")
    plt = _plt()
    fig, ax = plt.subplots(figsize=(6, 3.5))
    for run, cv in curves.items():
        sm = cv["kl"].rolling(5, min_periods=1).mean()
        ax.plot(cv["cum_tokens"], sm, label=run, ls="-" if run.startswith("on") else "--")
    ax.set_xlabel("teacher-scored response tokens")
    ax.set_ylabel("forward KL per token (rolling mean of 5 updates)")
    ax.set_yscale("log")
    ax.legend()
    ax.set_title("Distillation loss on each method's own training prefixes")
    fig.tight_layout()
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "distill_curves.png")
    plt.close(fig)


# ----------------------------------------------------------------------------- alignment
def _draft_label(d: str) -> str:
    return d if d == "original" else d.split("_")[0] + "-policy"


def alignment_section(summary: Dict) -> None:
    p = ALIGN / "per_prefix.jsonl.gz"
    if not p.exists():
        print("alignment: per_prefix missing")
        return
    df = pd.DataFrame(read_jsonl(p))
    df["span"] = np.where(df.position <= 64, "short(1-64)", "long(65-192)")
    metrics = ["fkl", "rkl", "tv", "exp_accept", "greedy_agree"]
    tab = df.groupby(["bank", "draft", "workload", "span"])[metrics].mean().reset_index()
    tab["n_prefixes"] = df.groupby(["bank", "draft", "workload", "span"]).size().values
    _csv(tab, "alignment_by_bank_workload_span")
    _csv(df.groupby(["bank", "draft", "pos_bin"])[metrics].mean().reset_index(), "alignment_by_position_bin")
    overall = df[df.span == "short(1-64)"].groupby(["bank", "draft"])[metrics].mean().reset_index()
    _csv(overall, "alignment_overall_pos1_64")
    # seed dispersion (mean and half-range over the two training seeds)
    df["method"] = df.draft.map(lambda d: "original" if d == "original" else d.split("_")[0])
    seedtab = (df[df.span == "short(1-64)"].groupby(["bank", "method", "draft", "workload"])[metrics].mean()
               .reset_index().groupby(["bank", "method", "workload"])[metrics].agg(["mean", "std"]).reset_index())
    seedtab.columns = ["_".join(c).strip("_") for c in seedtab.columns]
    _csv(seedtab, "alignment_seed_dispersion")
    # paired bootstrap over prompts (positions 1-64): trained - original, on - off (seed-matched)
    pp = df[df.span == "short(1-64)"].groupby(["bank", "draft", "prompt_id"])[metrics].mean().reset_index()
    comps = []
    for bank in pp.bank.unique():
        b = pp[pp.bank == bank].pivot(index="prompt_id", columns="draft", values="exp_accept").dropna()
        for d in [c for c in b.columns if c != "original"]:
            comps.append(dict(bank=bank, comparison=f"{d} - original", metric="exp_accept", **boot(b[d], b["original"])))
        for s in TRAIN_SEEDS:
            if f"on_s{s}" in b and f"off_s{s}" in b:
                comps.append(dict(bank=bank, comparison=f"on_s{s} - off_s{s}", metric="exp_accept",
                                  **boot(b[f"on_s{s}"], b[f"off_s{s}"])))
        ons = [c for c in b.columns if c.startswith("on_")]
        offs = [c for c in b.columns if c.startswith("off_")]
        if ons and offs:
            comps.append(dict(bank=bank, comparison="on(mean seeds) - off(mean seeds)", metric="exp_accept",
                              **boot(b[ons].mean(1), b[offs].mean(1))))
    _csv(pd.DataFrame(comps), "alignment_bootstrap")
    summary["alignment_overall_pos1_64"] = overall.to_dict("records")

    # distributional consistency: teacher bank vs exact-speculative bank (same target-prefix law)
    cons = []
    t, s = df[df.bank == "teacher"], df[df.bank == "exact_spec_original_gamma4"]
    if len(t) and len(s):
        for metric in ["target_entropy", "exp_accept", "fkl"]:
            for span in ["short(1-64)", "long(65-192)"]:
                a = t[(t.draft == "original") & (t.span == span)].groupby("prompt_id")[metric].mean()
                b = s[(s.draft == "original") & (s.span == span)].groupby("prompt_id")[metric].mean()
                j = a.index.intersection(b.index)
                cons.append(dict(metric=f"{metric} (original draft)", span=span, teacher=a[j].mean(), spec=b[j].mean(),
                                 **boot(b[j], a[j])))
        lens = {}
        for w in ("teacher", "exact_spec_original_gamma4"):
            g = BANK_DIR / f"{w}_generation.jsonl"
            if g.exists():
                lens[w] = pd.read_json(g, lines=True).set_index("prompt_id")
        if len(lens) == 2:
            a, b = lens["teacher"], lens["exact_spec_original_gamma4"]
            j = a.index.intersection(b.index)
            for col in ("n_tokens", "hit_eos"):
                cons.append(dict(metric=f"response {col}", span="1-192", teacher=a.loc[j, col].mean(),
                                 spec=b.loc[j, col].mean(), **boot(b.loc[j, col].astype(float), a.loc[j, col].astype(float))))
        _csv(pd.DataFrame(cons), "consistency_teacher_vs_spec")
        summary["consistency_teacher_vs_spec"] = cons

    plt = _plt()
    banks = [b for b in ["teacher", "exact_spec_original_gamma4", "original_draft"] + sorted(
        x for x in df.bank.unique() if x.startswith("student_")) if b in df.bank.unique()]
    drafts = [d for d in ["original"] + all_runs() if d in df.draft.unique()]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    w = 0.8 / len(drafts)
    for k, d in enumerate(drafts):
        vals = [overall[(overall.bank == b) & (overall.draft == d)]["exp_accept"].mean() for b in banks]
        axes[0].bar(np.arange(len(banks)) + k * w, vals, w, label=d)
    axes[0].set_xticks(np.arange(len(banks)) + 0.4 - w / 2, [b.replace("exact_spec_original_gamma4", "spec_g4") for b in banks],
                       rotation=30, ha="right")
    axes[0].set_ylabel("expected acceptance 1-TV (positions 1-64)")
    axes[0].set_ylim(0.4, 1.0)
    axes[0].legend(fontsize=7)
    tb = df[df.bank == "teacher"].groupby(["draft", "pos_bin"])["exp_accept"].mean().reset_index()
    order = ["1-16", "17-32", "33-64", "65-192"]
    for d in drafts:
        sub = tb[tb.draft == d].set_index("pos_bin").reindex(order)
        axes[1].plot(order, sub["exp_accept"], marker="o", label=d)
    axes[1].set_xlabel("response position bin (teacher bank)")
    axes[1].set_ylabel("expected acceptance")
    fig.tight_layout()
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "alignment.png")
    plt.close(fig)


# ----------------------------------------------------------------------------- speculative execution
def _per_prompt(runs: pd.DataFrame) -> pd.DataFrame:
    """Join every spec run with its adjacent target-only run; average over reps per (draft, gamma, prompt)."""
    key = ["suite", "draft", "gamma", "rep", "prompt_id"]
    spec = runs[runs["mode"] == "spec"].set_index(key)
    tgt = runs[runs["mode"] == "target"].set_index(key)
    j = spec.join(tgt[["total_s", "n_tokens", "tokens_per_s", "times", "rounds", "peak_allocated"]], rsuffix="_t",
                  how="inner").reset_index()
    j["tps_ratio"] = j["tokens_per_s"] / j["tokens_per_s_t"]
    j["latency_ratio"] = j["total_s_t"] / j["total_s"]
    return j


def _timing_cols(j: pd.DataFrame) -> pd.DataFrame:
    for ph in ("prefill_target", "prefill_draft", "draft", "verify", "accept", "cache"):
        j[f"t_{ph}"] = j["times"].map(lambda t: t.get(ph, 0.0))
    j["t_target_step"] = j["times_t"].map(lambda t: t.get("target_forward", 0.0)) / j["rounds_t"].clip(lower=1)
    j["t_draft_pass"] = j["t_draft"] / j["draft_passes"].clip(lower=1)
    j["t_verify_round"] = j["t_verify"] / j["rounds"].clip(lower=1)
    return j


def spec_section(summary: Dict) -> None:
    runs = _jsonl(BENCH / "runs_primary.jsonl")
    if runs is None:
        print("spec: runs_primary.jsonl missing")
        return
    j = _timing_cols(_per_prompt(runs))
    costs = load_json(BENCH / "costs.json") if (BENCH / "costs.json").exists() else None
    agg = []
    for (d, g), x in j.groupby(["draft", "gamma"]):
        alpha = x.accepted.sum() / max(1, x.examined.sum())
        c_run = x.t_draft_pass.mean() / x.t_target_step.mean()
        v_run = x.t_verify_round.mean() / x.t_target_step.mean()
        pp = x.groupby("prompt_id")["tps_ratio"].mean()
        rounds = x.rounds.sum()
        agg.append(dict(
            draft=d, gamma=g, n_runs=len(x),
            accepted_over_examined=alpha, accepted_over_proposed=x.accepted.sum() / max(1, x.proposed.sum()),
            mean_accepted_prefix=x.accepted.sum() / rounds, tokens_per_round=x.n_tokens.sum() / rounds,
            target_passes_per_token=rounds / x.n_tokens.sum(),
            target_passes_per_token_target_only=x.rounds_t.sum() / x.n_tokens_t.sum(),
            draft_passes_per_token=x.draft_passes.sum() / x.n_tokens.sum(),
            out_tokens_mean=x.n_tokens.mean(), eos_frac=x.hit_eos.mean(), truncated_frac=x.truncated.mean(),
            tps_spec=x.tokens_per_s.mean(), tps_target=x.tokens_per_s_t.mean(),
            latency_spec_s=x.total_s.mean(), latency_target_s=x.total_s_t.mean(),
            measured_S_tokens_per_s=x.tokens_per_s.sum() / x.tokens_per_s_t.sum(),
            measured_S_per_token_time=(x.total_s_t.sum() / x.n_tokens_t.sum()) / (x.total_s.sum() / x.n_tokens.sum()),
            per_prompt_tps_ratio=pp.mean(), per_prompt_tps_ratio_ci=ci_mean(pp.to_numpy() - 1.0),
            c_inrun=c_run, v_inrun=v_run, S_hat_inrun=speedup_model(alpha, g, c_run, v_run),
            break_even_alpha_inrun=break_even(g, c_run, v_run),
            peak_alloc_gb_spec=x.peak_allocated.max() / 2 ** 30, peak_alloc_gb_target=x.peak_allocated_t.max() / 2 ** 30,
            **{f"per_round_ms_{ph}": 1e3 * x[f"t_{ph}"].sum() / rounds for ph in ("draft", "verify", "accept", "cache")},
            prefill_ms_target=1e3 * x.t_prefill_target.mean(), prefill_ms_draft=1e3 * x.t_prefill_draft.mean(),
            host_other_ms_per_run=1e3 * x.host_other_s.mean()))
        if costs:
            r = costs["ratios_original_draft"]
            mid = r[min(1, len(r) - 1)]
            agg[-1].update(c_isolated=mid["c"], v_isolated=mid[f"v_gamma{g}"], context_isolated=mid["context"],
                           S_hat_isolated=speedup_model(alpha, g, mid["c"], mid[f"v_gamma{g}"]),
                           break_even_alpha_isolated=break_even(g, mid["c"], mid[f"v_gamma{g}"]))
    A = pd.DataFrame(agg)
    flat = A.drop(columns=["per_prompt_tps_ratio_ci"]).copy()
    flat["tps_ratio_ci_low"] = A.per_prompt_tps_ratio_ci.map(lambda c: 1 + c["ci_low"])
    flat["tps_ratio_ci_high"] = A.per_prompt_tps_ratio_ci.map(lambda c: 1 + c["ci_high"])
    _csv(flat, "spec_primary_summary")
    summary["spec_primary"] = flat.to_dict("records")

    # paired comparisons over prompts (rep-averaged): trained vs original, on vs off
    pp = j.groupby(["draft", "gamma", "prompt_id"]).agg(tps_ratio=("tps_ratio", "mean"), accepted=("accepted", "sum"),
                                                        examined=("examined", "sum"),
                                                        tpt=("rounds", "sum"), ntok=("n_tokens", "sum")).reset_index()
    pp["acc_rate"] = pp.accepted / pp.examined.clip(lower=1)
    pp["passes_per_token"] = pp.tpt / pp.ntok
    comps = []
    for g in GAMMAS:
        sub = pp[pp.gamma == g]
        for metric in ("tps_ratio", "acc_rate", "passes_per_token"):
            w = sub.pivot(index="prompt_id", columns="draft", values=metric).dropna()
            if "original" not in w:
                continue
            for d in [c for c in w.columns if c != "original"]:
                comps.append(dict(gamma=g, metric=metric, comparison=f"{d} - original", **boot(w[d], w["original"])))
            ons, offs = [c for c in w if c.startswith("on_")], [c for c in w if c.startswith("off_")]
            for s in TRAIN_SEEDS:
                if f"on_s{s}" in w and f"off_s{s}" in w:
                    comps.append(dict(gamma=g, metric=metric, comparison=f"on_s{s} - off_s{s}",
                                      **boot(w[f"on_s{s}"], w[f"off_s{s}"])))
            if ons and offs:
                comps.append(dict(gamma=g, metric=metric, comparison="on(mean seeds) - off(mean seeds)",
                                  **boot(w[ons].mean(1), w[offs].mean(1))))
        w = sub.pivot(index="prompt_id", columns="draft", values="tps_ratio").dropna()
    _csv(pd.DataFrame(comps), "spec_bootstrap")

    # workload and output-length breakdowns
    j["len_bin"] = pd.cut(j.n_tokens, [0, 8, 16, 32, 63, 64], labels=["1-8", "9-16", "17-32", "33-63", "64(cap)"])
    for by, name in (("workload", "spec_by_workload"), ("len_bin", "spec_by_length")):
        t = j.groupby(["draft", "gamma", by], observed=True).agg(
            n=("n_tokens", "size"), accepted=("accepted", "sum"), examined=("examined", "sum"),
            rounds=("rounds", "sum"), ntok=("n_tokens", "sum"), tps_ratio=("tps_ratio", "mean"),
            eos=("hit_eos", "mean")).reset_index()
        t["accepted_over_examined"] = t.accepted / t.examined.clip(lower=1)
        t["target_passes_per_token"] = t.rounds / t.ntok
        _csv(t, name)

    # predicted (common-prefix bank) vs measured acceptance
    pa = ALIGN / "per_prefix.jsonl.gz"
    if pa.exists():
        al = pd.DataFrame(read_jsonl(pa))
        exp = al[(al.bank == "teacher") & (al.position <= 64)].groupby(["draft", "workload"])["exp_accept"].mean()
        wl = pd.read_csv(OUT / "spec_by_workload.csv")
        wl["bank_expected_accept"] = [exp.get((d, w), np.nan) for d, w in zip(wl.draft, wl.workload)]
        _csv(wl, "spec_by_workload")
        plt = _plt()
        fig, ax = plt.subplots(figsize=(4.5, 4))
        for g, mk in zip(GAMMAS, "os"):
            s = wl[wl.gamma == g]
            ax.scatter(s.bank_expected_accept, s.accepted_over_examined, marker=mk, label=f"gamma={g}")
        ax.plot([0.4, 1], [0.4, 1], "k--", lw=0.8)
        ax.set_xlabel("expected acceptance on teacher bank (pos 1-64)")
        ax.set_ylabel("measured accepted / examined")
        ax.legend()
        ax.set_title("draft x workload")
        fig.tight_layout()
        FIG.mkdir(parents=True, exist_ok=True)
        fig.savefig(FIG / "expected_vs_measured_acceptance.png")
        plt.close(fig)

    # per-round time decomposition figure
    plt = _plt()
    fig, axes = plt.subplots(1, len(GAMMAS), figsize=(11, 3.4), sharey=True)
    for ax, g in zip(np.atleast_1d(axes), GAMMAS):
        s = flat[flat.gamma == g].set_index("draft")
        bottom = np.zeros(len(s))
        for ph in ("draft", "verify", "accept", "cache"):
            ax.bar(s.index, s[f"per_round_ms_{ph}"], bottom=bottom, label=ph)
            bottom += s[f"per_round_ms_{ph}"].to_numpy()
        ax.set_title(f"gamma={g}: ms per speculative round")
        ax.tick_params(axis="x", rotation=30)
    np.atleast_1d(axes)[0].legend()
    fig.tight_layout()
    fig.savefig(FIG / "round_time_decomposition.png")
    plt.close(fig)

    # secondary suites
    for suite in ("fixed64", "unmerged"):
        r = _jsonl(BENCH / f"runs_{suite}.jsonl")
        if r is None:
            continue
        x = _timing_cols(_per_prompt(r))
        t = x.groupby(["draft", "gamma"]).agg(n=("n_tokens", "size"), tps_spec=("tokens_per_s", "mean"),
                                              tps_target=("tokens_per_s_t", "mean"), tps_ratio=("tps_ratio", "mean"),
                                              accepted=("accepted", "sum"), examined=("examined", "sum"),
                                              draft_pass_ms=("t_draft_pass", "mean"),
                                              verify_round_ms=("t_verify_round", "mean")).reset_index()
        t["accepted_over_examined"] = t.accepted / t.examined.clip(lower=1)
        t["draft_pass_ms"] *= 1e3
        t["verify_round_ms"] *= 1e3
        _csv(t, f"spec_{suite}_summary")


# ----------------------------------------------------------------------------- quality and deployment cost
def quality_section(summary: Dict) -> None:
    q = _jsonl(BENCH / "quality.jsonl")
    if q is None:
        print("quality: quality.jsonl missing")
        return
    for c in ("format_compliant", "contains_answer"):
        if c not in q:
            q[c] = np.nan
    t = q.groupby(["model", "workload"]).agg(n=("correct", "size"), accuracy=("correct", "mean"),
                                             unextractable=("unextractable", "mean"), truncated=("truncated", "mean"),
                                             format_compliant=("format_compliant", "mean"),
                                             mean_tokens=("n_tokens", "mean")).reset_index()
    _csv(t, "standalone_quality")
    pp = q.groupby(["model", "prompt_id"])["correct"].mean().unstack(0)
    comps = [dict(comparison=f"{m} - original", **boot(pp[m], pp["original"])) for m in pp.columns
             if m not in ("original", "target") and "original" in pp]
    _csv(pd.DataFrame(comps), "standalone_quality_bootstrap")
    summary["standalone_quality"] = t.to_dict("records")


def deployment_section(summary: Dict) -> None:
    p, d = OUT / "spec_primary_summary.csv", OUT / "distill_costs.csv"
    if not (p.exists() and d.exists()):
        return
    s, c = pd.read_csv(p), pd.read_csv(d).set_index("run")
    rows = []
    for _, r in s[s.draft != "original"].iterrows():
        if r.draft not in c.index:
            continue
        orig = s[(s.draft == "original") & (s.gamma == r.gamma)].iloc[0]
        save_vs_target = r.latency_target_s - r.latency_spec_s
        save_vs_orig = orig.latency_spec_s - r.latency_spec_s
        cost = c.loc[r.draft, "total_cost_s"]
        rows.append(dict(draft=r.draft, gamma=r.gamma, training_cost_s=cost,
                         saving_per_request_vs_target_s=save_vs_target, saving_per_request_vs_original_draft_s=save_vs_orig,
                         requests_to_amortize_vs_target=cost / save_vs_target if save_vs_target > 0 else None,
                         requests_to_amortize_vs_original_draft=cost / save_vs_orig if save_vs_orig > 0 else None,
                         note="64-token EOS-aware primary benchmark; per-request = per prompt-run average"))
    _csv(pd.DataFrame(rows), "deployment_break_even")
    summary["deployment_break_even"] = rows


def main():
    summary: Dict = {}
    for f in (sampler_section, distill_section, alignment_section, spec_section, quality_section, deployment_section):
        try:
            f(summary)
        except Exception as e:  # keep going; report which section failed
            print(f"{f.__name__} failed: {type(e).__name__}: {e}")
            summary.setdefault("errors", []).append(f"{f.__name__}: {e}")
    save_json(summary, OUT / "summary.json")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
