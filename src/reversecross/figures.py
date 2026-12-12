"""The figures of GAI-003, from the analysis result only. File names: GAI-003_figNN_<slug>.png."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from .reporting import GRID, INK, MUTED, PALETTE, POLICY_COLOR, POLICY_LABEL


def _setup():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
                         "mathtext.fontset": "stix", "axes.labelsize": 8.5, "axes.titlesize": 8.5, "legend.fontsize": 7,
                         "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "axes.linewidth": 0.6, "lines.linewidth": 1.1,
                         "font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                         "ytick.color": MUTED, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                         "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                         "savefig.dpi": 200, "savefig.bbox": "tight", "figure.dpi": 100})
    return plt


def _save(plt, fig, out: Path, n: int, slug: str, note: str) -> None:
    # the evidence label of each figure (MEASURED, PREDICTED, ...) is stated in its caption and in figures/README.md
    fig.savefig(out / f"GAI-003_fig{n:02d}_{slug}.png")
    plt.close(fig)


def make_figures(res: dict[str, Any], cfg: dict[str, Any], folder: Path, out: Path) -> None:
    plt = _setup()
    out.mkdir(parents=True, exist_ok=True)
    cells, comps, meas = res["cells"], res["comparisons"], res["measured"]
    preds, costs, untimed = res["predictions"], res["costs"], res["untimed"]
    shapes = [s["id"] for s in cfg["mlp_shapes"]]
    rshapes = [s["id"] for s in cfg["reversible_shapes"]]
    mlp_pol = ["store"] + list(cfg["recompute_policies"])
    rev_pol = ["store", "block", "reconstruct"]
    conf = [c for c in comps if c["role"] == "confirmatory"]
    blocks = sorted(next(iter(cells.values())).keys())

    def mean_ci(cell: str, key: str, scale: float = 1.0):
        v = np.array([cells[cell][b][key] for b in blocks]) * scale
        from .analysis import t_interval
        m, lo, hi = t_interval(v)
        return m, m - lo, hi - m

    def grouped(ax, groups, policies, key, scale, ylabel):
        w = 0.8 / len(policies)
        for j, p in enumerate(policies):
            vals = [mean_ci(f"{g}-{p}", key, scale) for g in groups]
            x = np.arange(len(groups)) + (j - (len(policies) - 1) / 2) * w
            ax.bar(x, [v[0] for v in vals], w * 0.92, yerr=np.array([[v[1] for v in vals], [v[2] for v in vals]]),
                   color=POLICY_COLOR[p], label=POLICY_LABEL[p], error_kw={"lw": 0.8, "capsize": 1.5})
        ax.set_xticks(np.arange(len(groups)), groups)
        ax.set_ylabel(ylabel)
        ax.set_yscale("log")

    # 1 energy per step by strategy
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.6), gridspec_kw={"width_ratios": [2, 1]})
    grouped(axes[0], shapes, mlp_pol, "net_j", 1e3, "net energy per step (mJ)")
    axes[0].set_title("Residual MLP", fontsize=9)
    grouped(axes[1], rshapes, rev_pol, "net_j", 1e3, "")
    axes[1].set_title("Reversible coupling network", fontsize=9)
    handles = {**dict(zip(*axes[0].get_legend_handles_labels()[::-1])), **dict(zip(*axes[1].get_legend_handles_labels()[::-1]))}
    fig.legend(list(handles.values()), list(handles.keys()), loc="upper center", ncol=6, bbox_to_anchor=(0.5, 1.08), fontsize=8)
    _save(plt, fig, out, 1, "energy-by-strategy", "MEASURED: net CPU package energy per training step, mean of blocks; bars are 95% t intervals.")

    # 2 peak memory by strategy
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.6), sharey=False)
    for ax, groups, pols, title in ((axes[0], shapes, mlp_pol, "Residual MLP"), (axes[1], rshapes, rev_pol, "Reversible network")):
        w = 0.8 / len(pols)
        for j, p in enumerate(pols):
            x = np.arange(len(groups)) + (j - (len(pols) - 1) / 2) * w
            ana = [costs[f"{g}-{p}"]["saved_activation_bytes"] / 2 ** 20 for g in groups]
            osp = [untimed.get("os_peak", {}).get(f"{g}-{p}", {}).get("step_peak_increase", np.nan) / 2 ** 20 for g in groups]
            ax.bar(x, osp, w * 0.92, color=POLICY_COLOR[p], label=POLICY_LABEL[p], alpha=0.85)
            ax.scatter(x, ana, s=10, color=INK, zorder=3, label="saved activations (analytic)" if j == 0 else None)
        ax.set_xticks(np.arange(len(groups)), groups)
        ax.set_yscale("log")
        ax.set_title(title, fontsize=9)
    axes[0].set_ylabel("MiB")
    h0, l0 = axes[0].get_legend_handles_labels()
    h1, l1 = axes[1].get_legend_handles_labels()
    lab = dict(zip(l0 + l1, h0 + h1))
    fig.legend(lab.values(), lab.keys(), loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.13), fontsize=7)
    _save(plt, fig, out, 2, "peak-memory", "Bars: MEASURED operating-system peak increase during one step in a fresh process. Dots: THEORETICAL saved-activation bytes.")

    # 3 runtime
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.4), gridspec_kw={"width_ratios": [2, 1]})
    grouped(axes[0], shapes, mlp_pol, "s", 1e3, "time per step (ms)")
    grouped(axes[1], rshapes, rev_pol, "s", 1e3, "")
    axes[0].legend(fontsize=7, ncol=3)
    axes[1].legend(fontsize=7)
    _save(plt, fig, out, 3, "runtime-by-strategy", "MEASURED: wall time per training step, mean of blocks, 95% t intervals.")

    # 4 extra FLOPs vs avoided bytes with the crossover line
    rho = preds["crossover_rho_star"]
    fig, ax = plt.subplots(figsize=(3.5, 2.8))
    for p in cfg["recompute_policies"]:
        cs = [c for c in conf if c["policy"] == p]
        x = [preds["deltas"][c["id"]]["flops"] for c in cs]
        y = [preds["deltas"][c["id"]]["saved_traffic_bytes"] for c in cs]
        ax.scatter(x, y, color=POLICY_COLOR[p], label=POLICY_LABEL[p], s=28, edgecolor="white", linewidth=0.6, zorder=3)
        for c, xi, yi in zip(cs, x, y):
            ax.annotate(c["shape"], (xi, yi), fontsize=6, color=MUTED, xytext=(3, 2), textcoords="offset points")
    xs = np.logspace(np.log10(ax.get_xlim()[0] if ax.get_xlim()[0] > 0 else 1e5), 12, 50)
    ax.set_xscale("log")
    ax.set_yscale("log")
    xl = ax.get_xlim()
    xs = np.logspace(np.log10(xl[0]), np.log10(xl[1]), 50)
    ax.fill_between(xs, rho[1] * xs, rho[2] * xs, color=MUTED, alpha=0.15, lw=0)
    ax.plot(xs, rho[0] * xs, color=INK, lw=1, label=r"$S=\rho^*\Delta F$ (nominal crossover)")
    ax.set_xlim(xl)
    ax.set_xlabel("extra FLOPs per step, $\\Delta F$")
    ax.set_ylabel("storage traffic avoided per step, $S$ (bytes)")
    ax.legend(fontsize=7)
    _save(plt, fig, out, 4, "flops-vs-bytes", "THEORETICAL counts; line and band: PREDICTED crossover rho* = a/b with its 95% interval. Above the line the nominal model predicts recomputation is cheaper.")

    # 5 predicted vs measured
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 3.0), sharex=True, sharey=True)
    for ax, model in zip(axes, ("nominal", "cache_aware")):
        for p in cfg["recompute_policies"]:
            cs = [c for c in conf if c["policy"] == p]
            mx = np.array([meas[c["id"]]["de_j"]["value"] for c in cs]) * 1e3
            me = np.array([[meas[c["id"]]["de_j"]["value"] - meas[c["id"]]["de_j"]["ci_low"] for c in cs],
                           [meas[c["id"]]["de_j"]["ci_high"] - meas[c["id"]]["de_j"]["value"] for c in cs]]) * 1e3
            pe = [preds["models"][model][c["id"]]["energy_difference"] for c in cs]
            py = np.array([e["value"] for e in pe]) * 1e3
            pyerr = np.array([[e["value"] - e["ci_low"] for e in pe], [e["ci_high"] - e["value"] for e in pe]]) * 1e3
            ax.errorbar(mx, py, xerr=me, yerr=np.abs(pyerr), fmt="o", ms=4, color=POLICY_COLOR[p], label=POLICY_LABEL[p],
                        elinewidth=0.7, capsize=1.2)
        lim = np.array(ax.get_xlim() + ax.get_ylim())
        lo, hi = lim.min(), lim.max()
        ax.plot([lo, hi], [lo, hi], color=MUTED, lw=0.8, ls="--")
        ax.axhline(0, color=INK, lw=0.6)
        ax.axvline(0, color=INK, lw=0.6)
        ax.set_xscale("symlog", linthresh=10)
        ax.set_yscale("symlog", linthresh=10)
        ax.set_xticks([-1e3, -1e1, 0, 1e1, 1e3, 1e5])
        ax.set_yticks([-1e2, 0, 1e1, 1e3, 1e5])
        ax.set_title({"nominal": "FLOPs + bytes (H3)", "cache_aware": "cache-aware (H5)"}[model], fontsize=9)
        ax.set_xlabel("measured $\\Delta E$ per step (mJ)")
    axes[0].set_ylabel("predicted $\\Delta E$ per step (mJ)")
    axes[0].legend(fontsize=7)
    _save(plt, fig, out, 5, "predicted-vs-measured", "PREDICTED (before measurement) against MEASURED. Symmetric log axes; dashed line y = x. Upper-right and lower-left quadrants are sign agreements.")

    # 6 crossover boundary: workload ratio vs measured relative dE (the paper's opening figure)
    fig, ax = plt.subplots(figsize=(3.5, 2.7))
    ax.set_xscale("log")
    ax.set_yscale("symlog", linthresh=10)
    xmin, xmax = 3e-4, 40
    ax.axvspan(rho[0], xmax, color=PALETTE[0], alpha=0.07, lw=0)
    ax.axvspan(rho[1], rho[2], color=MUTED, alpha=0.25, lw=0)
    ax.axvline(rho[0], color=INK, lw=0.9)
    ax.axhline(0, color=INK, lw=0.6)
    for p in cfg["recompute_policies"]:
        cs = [c for c in conf if c["policy"] == p]
        x = [res["crossover"]["workload_ratio"][c["id"]] for c in cs]
        y = np.array([meas[c["id"]]["rel"]["value"] for c in cs]) * 100
        yerr = np.array([[meas[c["id"]]["rel"]["value"] - meas[c["id"]]["rel"]["ci_low"] for c in cs],
                         [meas[c["id"]]["rel"]["ci_high"] - meas[c["id"]]["rel"]["value"] for c in cs]]) * 100
        ax.errorbar(x, y, yerr=np.clip(yerr, 0, None), fmt="o", ms=3.5, color=POLICY_COLOR[p], label=POLICY_LABEL[p],
                    elinewidth=0.7, capsize=1.2, markeredgecolor="white", markeredgewidth=0.4)
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(-12, 400)
    ax.set_yticks([-10, 0, 10, 50, 100, 300])
    ax.set_yticklabels(["−10", "0", "10", "50", "100", "300"])
    ax.text(rho[0] * 1.25, 250, "rule predicts:\nrecompute cheaper", fontsize=6.5, color=PALETTE[0], va="center")
    ax.text(rho[0] / 1.25, 250, "rule predicts:\nstore cheaper", fontsize=6.5, color=MUTED, va="center", ha="right")
    ax.text(rho[0], -11, r" $\rho^*$", va="bottom", fontsize=8)
    ax.set_xlabel(r"storage traffic avoided per extra FLOP, $S/\Delta F$ (B/FLOP)")
    ax.set_ylabel(r"measured $\Delta E/E_{\mathrm{store}}$ (%)")
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 0.08), frameon=True, framealpha=0.9, edgecolor=GRID)
    _save(plt, fig, out, 6, "crossover-boundary", "")

    # 7 crossover uncertainty band
    led = json.loads((Path(folder) / "ledger.json").read_text(encoding="utf-8"))
    s = np.asarray(led["models"]["nominal"]["samples"])
    ratio = s[:, 0] / np.where(s[:, 1] > 0, s[:, 1], np.nan)
    fig, ax = plt.subplots(figsize=(3.5, 2.1))
    ax.hist(ratio[np.isfinite(ratio)], bins=50, color=PALETTE[0], alpha=0.85)
    for v, ls in ((rho[0], "-"), (rho[1], "--"), (rho[2], "--")):
        ax.axvline(v, color=INK, lw=0.9, ls=ls)
    ax.set_xlabel(r"$\rho^* = a/b$ (bytes per FLOP)")
    ax.set_ylabel("bootstrap draws")
    _save(plt, fig, out, 7, "crossover-uncertainty", "PREDICTED: block-bootstrap distribution of rho* from the calibration fit (a and b refitted jointly, so their covariance is kept); solid line point estimate, dashed 95% interval.")

    # 8 confusion matrices
    fig, axes = plt.subplots(1, 2, figsize=(3.5, 1.95))
    for ax, model in zip(axes, ("nominal", "cache_aware")):
        rows = res["evaluations"][model]["rows"]
        M = np.zeros((3, 3), dtype=int)
        idx = {1: 0, 0: 1, -1: 2}
        for r in rows:
            if r["predicted"] is None or r["measured"] is None:
                continue
            M[idx[r["predicted"]], idx[r["measured"]]] += 1
        ax.imshow(M, cmap="Blues", vmin=0)
        for i in range(3):
            for j in range(3):
                ax.text(j, i, str(M[i, j]), ha="center", va="center", color=INK if M[i, j] < M.max() * 0.6 else "white")
        labels = ["store\ncheaper", "unde-\ncided", "recomp.\ncheaper"]
        ax.set_xticks(range(3), labels, fontsize=6.5)
        ax.set_yticks(range(3), labels, fontsize=6.5)
        ax.set_xlabel("measured")
        ax.set_ylabel("predicted")
        ax.grid(False)
        ax.set_title({"nominal": "FLOPs + bytes (H3)", "cache_aware": "cache-aware (H5)"}[model], fontsize=9)
    fig.tight_layout(w_pad=3)
    _save(plt, fig, out, 8, "confusion", "Sign classes of the 24 confirmatory configurations: PREDICTED before measurement against MEASURED (95% t interval).")

    # 9 energy-memory Pareto per shape
    fams = [(g, "mlp", mlp_pol) for g in shapes] + [(g, "rev", rev_pol) for g in rshapes]
    fig, axes = plt.subplots(3, 3, figsize=(7.16, 5.4))
    for ax, (g, fam, pols) in zip(axes.flat, fams):
        pts = []
        for p in pols:
            e = mean_ci(f"{g}-{p}", "net_j", 1e3)[0]
            mem = costs[f"{g}-{p}"]["saved_activation_bytes"] / 2 ** 20
            pts.append((mem, e, p))
            ax.scatter(mem, e, color=POLICY_COLOR[p], s=30, zorder=3, label=POLICY_LABEL[p])
        pts.sort()
        front, best = [], np.inf
        for mem, e, p in pts:
            if e < best:
                front.append((mem, e))
                best = e
        ax.plot(*zip(*front), color=MUTED, lw=0.8, zorder=2)
        ax.set_xscale("log")
        ax.set_title(g, fontsize=8)
    for ax in axes[:, 0]:
        ax.set_ylabel("mJ per step")
    for ax in axes[-1, :]:
        ax.set_xlabel("saved activations (MiB)")
    h1, l1 = axes.flat[0].get_legend_handles_labels()
    h2, l2 = axes.flat[-1].get_legend_handles_labels()
    lab = dict(zip(l1 + l2, h1 + h2))
    fig.legend(lab.values(), lab.keys(), loc="upper center", ncol=6, bbox_to_anchor=(0.5, 1.02), fontsize=8)
    fig.tight_layout()
    _save(plt, fig, out, 9, "pareto", "MEASURED energy against THEORETICAL saved-activation memory, per shape; the line joins the energy-memory Pareto front.")

    # 10, 11 accuracy by width and by batch
    shape_cfg = {s["id"]: s for s in cfg["mlp_shapes"]}
    for n, key, slug in ((10, "width", "accuracy-by-width"), (11, "batch", "accuracy-by-batch")):
        fig, ax = plt.subplots(figsize=(3.5, 2.3))
        values = sorted({shape_cfg[c["shape"]][key] for c in conf})
        models = [("nominal", PALETTE[0]), ("cache_aware", PALETTE[1]), ("energy_roofline", PALETTE[2]),
                  ("hardware_time_power", PALETTE[3])]
        w = 0.8 / len(models)
        for j, (m, col) in enumerate(models):
            if m not in res["evaluations"]:
                continue
            rows = {r["id"]: r for r in res["evaluations"][m]["rows"]}
            acc = []
            for v in values:
                ids = [c["id"] for c in conf if shape_cfg[c["shape"]][key] == v]
                dec = [rows[i] for i in ids if rows[i]["measured"] in (1, -1)]
                acc.append(np.mean([r["status"] == "AGREE" for r in dec]) if dec else np.nan)
            ax.bar(np.arange(len(values)) + (j - (len(models) - 1) / 2) * w, acc, w * 0.92, color=col,
                   label=m.replace("_", " "))
        ax.set_xticks(np.arange(len(values)), [str(v) for v in values])
        ax.set_xlabel(key)
        ax.set_ylabel("sign agreement")
        ax.set_ylim(0, 1.05)
        ax.legend(fontsize=7, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.22))
        _save(plt, fig, out, n, slug, f"Sign agreement of PREDICTED against MEASURED signs among decisive configurations, by {key}.")

    # 12 reconstruction error vs depth
    rec = untimed["reconstruction"]
    fig, ax = plt.subplots(figsize=(3.5, 2.3))
    depths = sorted({r["depth"] for r in rec})
    for k, dt in enumerate(("float32", "float64")):
        hi = [max(r["rel_l2"] for r in rec if r["dtype"] == dt and r["depth"] == d) for d in depths]
        lo = [min(r["rel_l2"] for r in rec if r["dtype"] == dt and r["depth"] == d) for d in depths]
        ax.fill_between(depths, np.maximum(lo, 1e-18), np.maximum(hi, 1e-18), color=PALETTE[k], alpha=0.18, lw=0)
        ax.plot(depths, np.maximum(hi, 1e-18), "o-", ms=3, color=PALETTE[k], label=f"{dt} (max)")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("coupling blocks")
    ax.set_ylabel(r"$\|x-\hat x\|_2/\|x\|_2$")
    ax.legend()
    _save(plt, fig, out, 12, "reconstruction-error", "")

    # 13 energy per byte by footprint (estimated cache levels)
    cr = res["calibration_rows"]
    fig, ax = plt.subplots(figsize=(3.5, 2.3))
    names = [k for k in ("copy_l1_32k", "copy_l2_1m", "copy_llc_16m", "copy_dram_512m", "gelu_llc_16m", "gelu_dram_512m")]
    vals = []
    for k in names:
        v = [r["net_j_per_call"] / r["features"]["b_logical"] for r in cr if r["kernel"] == k]
        vals.append((np.mean(v) * 1e12, np.std(v, ddof=1) * 1e12 if len(v) > 1 else 0))
    ax.bar(range(len(names)), [v[0] for v in vals], yerr=[v[1] for v in vals], color=[PALETTE[0]] * 4 + [PALETTE[1]] * 2,
           error_kw={"lw": 0.8, "capsize": 2})
    ax.set_xticks(range(len(names)), [n.replace("_", "\n", 1) for n in names], fontsize=7)
    ax.set_ylabel("net pJ per logical byte")
    ax.set_yscale("log")
    _save(plt, fig, out, 13, "energy-per-byte-by-level", "MEASURED calibration energy divided by THEORETICAL logical bytes; levels are ESTIMATED from footprint (no hardware cache counters). Small kernels include dispatch cost.")

    # 14 model comparison including the GAI-001 ledger
    order = ["nominal", "flops_only", "bytes_only", "cache_aware", "cache_aware_no_dispatch", "cache_aware_no_dram",
             "energy_roofline", "hardware_time_power", "gai001_ledger", "runtime_only", "oracle_loso", "oracle_in_sample"]
    order = [o for o in order if o in res["evaluations"]]
    from .analysis import MODEL_LABELS
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 3.0), sharey=True)
    y = np.arange(len(order))
    agree = [res["evaluations"][o]["agreement"] or 0 for o in order]
    wil = np.array([res["evaluations"][o]["wilson95"] for o in order], dtype=float)
    axes[0].barh(y, agree, color=[PALETTE[2] if o.startswith("oracle") or o == "runtime_only" else PALETTE[0] for o in order])
    axes[0].errorbar(agree, y, xerr=np.clip(np.array([np.array(agree) - wil[:, 0], wil[:, 1] - np.array(agree)]), 0, None), fmt="none",
                     color=INK, lw=0.8, capsize=1.5)
    axes[0].axvline(cfg["statistics"]["sign_threshold"], color=PALETTE[5], lw=1, ls="--")
    axes[0].set_xlim(0, 1.05)
    axes[0].set_xlabel("sign agreement (Wilson 95%)")
    axes[0].set_yticks(y, [MODEL_LABELS.get(o, o) for o in order], fontsize=7)
    axes[0].invert_yaxis()
    mae = [res["evaluations"][o]["mae_j"] * 1e3 for o in order]
    axes[1].barh(y, mae, color=PALETTE[1])
    axes[1].set_xscale("log")
    axes[1].set_xlabel("mean absolute error of $\\Delta E$ (mJ per step)")
    _save(plt, fig, out, 14, "model-comparison", "Pre-measurement predictors in blue; post hoc references (measured runtime, fitted oracles) in green. Dashed line: the H3 threshold 0.8.")

    # 15 calibration fit
    led_models = led["models"]
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.8))
    for ax, model in zip(axes, ("nominal", "cache_aware")):
        mdl = led_models[model]
        for k, r in enumerate(sorted({r["kernel"] for r in cr})):
            rows = [x for x in cr if x["kernel"] == r]
            pred = [sum(c * x["features"][f] for c, f in zip(mdl["coef"], mdl["features"])) for x in rows]
            meas_ = [x["net_j_per_call"] for x in rows]
            ax.scatter(meas_, pred, s=14, color=PALETTE[k % len(PALETTE)], label=r)
        lim = [min(ax.get_xlim()[0], ax.get_ylim()[0]), max(ax.get_xlim()[1], ax.get_ylim()[1])]
        ax.plot(lim, lim, color=MUTED, lw=0.8, ls="--")
        ax.set_xscale("log")
        ax.set_yscale("symlog", linthresh=1e-4)
        ax.set_xlabel("measured net J per call")
        ax.set_title(model.replace("_", " "), fontsize=9)
    axes[0].set_ylabel("fitted J per call")
    axes[1].legend(fontsize=6, ncol=2)
    _save(plt, fig, out, 15, "calibration-fit", "Calibration kernels, one point per block: MEASURED against the ledger fit. The nominal model is fitted only on GEMMs and the DRAM copy.")

    # 16 reference stability
    ref = res["reference"]
    fig, ax = plt.subplots(figsize=(3.5, 2.1))
    for k, phase in enumerate(("calibration", "confirmatory")):
        pts = [r for r in ref if r["phase"] == phase]
        x = np.arange(len(pts)) + (0 if phase == "calibration" else len([r for r in ref if r["phase"] == "calibration"]))
        ax.plot(x, [r["j_per_call"] for r in pts], "o-", ms=3, lw=0.8, color=PALETTE[k], label=phase)
    allv = np.array([r["j_per_call"] for r in ref])
    ax.axhspan(allv.mean() * 0.9, allv.mean() * 1.1, color=MUTED, alpha=0.12, lw=0)
    ax.set_xlabel("reference window, in session order")
    ax.set_ylabel("J per 1024 GEMM")
    ax.legend(fontsize=7)
    _save(plt, fig, out, 16, "reference-stability", "MEASURED gross energy of the fixed reference GEMM in every reference window; band: mean +/- 10%. The session is valid only if the coefficient of variation is at most 0.10 in each phase.")
