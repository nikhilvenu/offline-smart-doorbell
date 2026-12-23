"""Make the figures in the report from the measurements in logs/.

Needs matplotlib and numpy (pip install matplotlib numpy). Runs on any computer:
    python3 make_figures.py            # writes PDFs to figures/
"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "logs"
OUT = ROOT / "figures"
OUT.mkdir(exist_ok=True)

# Match the report's typeface when it is installed, otherwise use matplotlib's own serif font.
FONTS = Path("/usr/share/texlive/texmf-dist/fonts/opentype/public/libertinus-fonts")
for f in FONTS.glob("LibertinusSerif-*.otf"):
    font_manager.fontManager.addfont(str(f))
have_font = any(f.name == "Libertinus Serif" for f in font_manager.fontManager.ttflist)
plt.rcParams.update({
    "font.family": "Libertinus Serif" if have_font else "DejaVu Serif", "font.size": 8, "axes.titlesize": 8,
    "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "pdf.fonttype": 3, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})
BLUE, ORANGE, GRAY, GREEN = "#2B6CB0", "#DD8452", "#9AA5B1", "#2F855A"
W = 3.35  # one ACM TOG column, inches


def load(name):
    rows = list(csv.DictReader(open(DATA / f"timing_{name}.csv")))
    col = lambda k, t=float: np.array([t(r[k]) for r in rows])
    t = col("t")
    return dict(t=t - t[0], loop=col("loop_ms"), det=col("det_ms"), rec=col("rec_ms"),
                faces=col("faces", int), skipped=col("skipped", int))


base, opt = load("baseline"), load("optimized")

# 1. Per-frame loop time over each run
fig, axes = plt.subplots(2, 1, figsize=(W, 2.95), sharey=True)
for ax, run, title in ((axes[0], base, "Baseline (fp32 YuNet at 640×480, no idle gating)"),
                       (axes[1], opt, "Optimized (int8 YuNet at 320×240, idle gating)")):
    face = run["faces"] > 0
    # shade the stretch where a visitor was in view
    idx = np.where(face)[0]
    if len(idx):
        ax.axvspan(run["t"][idx[0]], run["t"][idx[-1]], color="#E8F1EA", lw=0, zorder=0)
    act = run["skipped"] == 0
    ax.scatter(run["t"][act], np.minimum(run["loop"][act], 244), s=3, color=BLUE if run is base else GREEN,
               lw=0, label="detection ran", zorder=2)
    if (~act).any():
        ax.scatter(run["t"][~act], run["loop"][~act], s=3, color=GRAY, lw=0, label="idle frame skipped", zorder=2)
    rec = run["rec"] > 0
    ax.scatter(run["t"][rec], np.minimum(run["loop"][rec], 244), s=14, marker="x", color=ORANGE, lw=0.8,
               label="SFace ran", zorder=3)
    ax.set_ylim(0, 250)
    ax.set_xlim(0, 19)
    ax.set_title(title, loc="left", pad=2)
    ax.set_ylabel("loop time (ms)")
    ax.text(0.99, 0.97, f"mean {run['loop'].mean():.1f} ms", transform=ax.transAxes, ha="right", va="top")
axes[1].set_xlabel("time since start of run (s); shaded = visitor in view")
h1, l1 = axes[1].get_legend_handles_labels()
h0, l0 = axes[0].get_legend_handles_labels()
fig.tight_layout(h_pad=0.6, rect=(0, 0.1, 1, 1))
fig.legend([h0[0], h1[0], h1[1], h1[2]], ["detection ran (baseline)", "detection ran (optimized)", "idle frame skipped", "SFace ran"],
           loc="lower center", ncol=2, frameon=False, handletextpad=0.1, columnspacing=0.7, markerscale=1.6, fontsize=6.5)
fig.savefig(OUT / "timeline.pdf")
plt.close(fig)

# 2. CDF of loop time
fig, ax = plt.subplots(figsize=(W, 1.9))
def cdf(x, **kw):
    x = np.sort(x)
    ax.step(x, np.arange(1, len(x) + 1) / len(x), where="post", lw=1.1, **kw)
cdf(base["loop"], color=BLUE, label="Baseline, all frames")
cdf(opt["loop"], color=GREEN, label="Optimized, all frames")
cdf(opt["loop"][opt["skipped"] == 0], color=GREEN, ls="--", label="Optimized, detection frames only")
ax.axvline(1000 / 30, color=GRAY, lw=0.6, ls=":")
ax.text(1000 / 30 * 1.05, 0.04, "33.3 ms (camera\nframe period)", color="#5A6670", fontsize=6.5)
ax.set_xscale("log")
ax.set_xlim(5, 300)
ax.set_xticks([5, 10, 20, 50, 100, 200])
ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
ax.set_xlabel("per-frame loop time (ms, log scale)")
ax.set_ylabel("fraction of frames")
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False, fontsize=6.5, columnspacing=1.0)
fig.savefig(OUT / "cdf.pdf")
plt.close(fig)

# 3. YuNet microbenchmark (each config measured twice by bench.py, once per recognizer pairing)
bench = {}
for line in open(DATA / "bench_results.txt"):
    parts = line.split()
    if len(parts) > 3 and parts[0] in ("fp32", "int8") and "x" in parts[1]:
        bench.setdefault((parts[0], parts[1]), []).append((float(parts[3]), float(parts[4])))
cfgs = [("fp32", "640x480"), ("int8", "640x480"), ("fp32", "320x240"), ("int8", "320x240")]
fig, ax = plt.subplots(figsize=(W, 1.85))
xs = np.arange(len(cfgs))
means = [np.mean([m for m, _ in bench[c]]) for c in cfgs]
cols = [BLUE, "#7FA7D6", GREEN, "#82C09A"]
ax.bar(xs, means, width=0.6, color=cols, zorder=2)
for x, c in zip(xs, cfgs):
    for m, p95 in bench[c]:
        ax.plot(x, m, "o", ms=2.5, color="#1A202C", zorder=3)
ax.set_xticks(xs, [f"{q}\n{s.replace('x', '×')}" for q, s in cfgs])
for x, m, c in zip(xs, means, cfgs):
    ax.text(x, max(v for v, _ in bench[c]) + 4, f"{m:.1f}", ha="center", va="bottom", fontsize=7)
ax.set_ylabel("YuNet latency (ms)")
ax.set_ylim(0, 175)
ax.text(0.99, 0.97, "bar = mean of two runs; dots = each run", transform=ax.transAxes, ha="right", va="top",
        fontsize=6.5, color="#5A6670")
fig.savefig(OUT / "bench.pdf")
plt.close(fig)

# 4. Recognition scores: genuine logged events vs impostor scores
scores = list(csv.DictReader(open(DATA / "similarity_scores.csv")))
genuine = [float(r["similarity"]) for r in scores if r["type"] == "genuine"]
impostor = [float(r["similarity"]) for r in scores if r["type"] == "impostor"]
fig, ax = plt.subplots(figsize=(W, 1.35))
rng = np.random.default_rng(3)
gy = 1 + rng.uniform(-0.12, 0.12, len(genuine))
iy = 0 + rng.uniform(-0.12, 0.12, len(impostor))
ax.scatter(genuine, gy, s=16, color=GREEN, zorder=3, label="genuine (enrolled person)")
ax.scatter(impostor, iy, s=16, color=ORANGE, marker="s", zorder=3, label="impostor (not enrolled)")
ax.axvline(0.45, color="#1A202C", lw=0.8, ls="--")
ax.text(0.455, 0.5, "match threshold 0.45", fontsize=6.5, va="center")
ax.set_yticks([0, 1], ["impostor", "genuine"])
ax.set_ylim(-0.5, 1.5)
ax.set_xlim(0, 1)
ax.set_xlabel("cosine similarity to best-matching enrolled template")
fig.savefig(OUT / "scores.pdf")
plt.close(fig)

# summary numbers used in the text, printed for cross-checking
for name, r in (("baseline", base), ("optimized", opt)):
    act = r["skipped"] == 0
    d = r["det"][r["det"] > 0]
    gaps = np.diff(r["t"]) * 1000
    print(f"{name}: frames {len(r['t'])}, dur {r['t'][-1]:.1f}s, fps {(len(r['t'])-1)/r['t'][-1]:.1f}, "
          f"loop mean {r['loop'].mean():.1f} p50 {np.median(r['loop']):.1f} p95 {np.percentile(r['loop'],95):.1f}, "
          f"active-loop mean {r['loop'][act].mean():.1f} p50 {np.median(r['loop'][act]):.1f}, "
          f"det mean {d.mean():.1f} p50 {np.median(d):.1f} p95 {np.percentile(d,95):.1f} n {len(d)}, "
          f"interval mean {gaps.mean():.1f} p50 {np.median(gaps):.1f}, skipped {int((~act).sum())}, "
          f"skipped-loop {r['loop'][~act].mean() if (~act).any() else 0:.1f}, rec {np.round(r['rec'][r['rec']>0],1)}")
