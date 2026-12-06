"""Tables and figures for research/RESULTS.md, from artifacts/results/preds_test.csv and rows.csv."""
import sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = sys.argv[1]  # results dir
OUT = sys.argv[2]  # figures dir
d = pd.read_csv(f"{R}/preds_test.csv")
d["pos"] = d.label.eq("interruption")
d["hit"] = d.pred.eq("interruption")
rows = pd.read_csv(f"{R}/rows.csv")
rng = np.random.default_rng(0)

def per_clip(x):
    """Mean prediction over seeds per clip."""
    g = x.groupby("clip_id").agg(pos=("pos", "first"), hit=("hit", "mean"), spk=("speaker", "first"),
                                 rule=("source_rule", "first"), src=("source", "first"), snr=("snr_db", "first"))
    return g

def rates(g):
    return g.hit[~g.pos].mean(), 1 - g.hit[g.pos].mean()

def sysdf(s, w):
    return per_clip(d[(d.system == s) & (d.window_ms == w)])

def boot_diff(a, b, n=1000):
    """Paired speaker-level bootstrap of (a - b) for FSR and MIR."""
    j = a.join(b, lsuffix="_a", rsuffix="_b")  # noqa
    spk = j.spk_a.unique()
    by = {s: j[j.spk_a == s] for s in spk}
    out = []
    for _ in range(n):
        pick = rng.choice(spk, len(spk))
        t = pd.concat([by[s] for s in pick])
        fa = t.hit_a[~t.pos_a].mean() - t.hit_b[~t.pos_b].mean()
        ma = (1 - t.hit_a[t.pos_a].mean()) - (1 - t.hit_b[t.pos_b].mean())
        out.append((fa, ma))
    o = np.array(out)
    return [(np.mean(o[:, i]), *np.percentile(o[:, i], [2.5, 97.5])) for i in range(2)]

pairs = [(("bargesense", 600), ("duration_only", 600)), (("bargesense", 800), ("duration_only", 800)),
         (("bargesense", 1000), ("duration_only", 1000)), (("bargesense", 800), ("silero_mindur_tuned", 700)),
         (("bargesense", 600), ("silero_mindur", 500)), (("bargesense", 500), ("silero_mindur", 500))]
print("## paired (a-b): FSR diff, MIR diff, mean [2.5,97.5]")
for (sa, wa), (sb, wb) in pairs:
    (f, m) = boot_diff(sysdf(sa, wa), sysdf(sb, wb))
    print(f"{sa}@{wa} - {sb}@{wb}: FSR {f[0]:+.3f} [{f[1]:+.3f},{f[2]:+.3f}]  MIR {m[0]:+.3f} [{m[1]:+.3f},{m[2]:+.3f}]")

print("\n## by source_rule (error rate = share mis-decided), bargesense@600 / duration_only@600 / silero_mindur_tuned@700")
for s, w in [("bargesense", 600), ("duration_only", 600), ("silero_mindur_tuned", 700)]:
    g = sysdf(s, w)
    e = g.assign(err=np.where(g.pos, 1 - g.hit, g.hit)).groupby("rule").err.agg(["mean", "size"])
    print(s, w, e.round(3).to_dict("index"))

print("\n## bargesense@600 by SNR band (err rate by class)")
g = sysdf("bargesense", 600)
g["band"] = pd.cut(g.snr, [-1, 5, 10, 15, 21])
for b, x in g.groupby("band", observed=True):
    f, m = rates(x)
    print(b, f"n_bc={int((~x.pos).sum())} n_int={int(x.pos.sum())} FSR={f:.3f} MIR={m:.3f}")

print("\n## no_speech decisions by system (share of all clips)")
for (s, w), x in d.groupby(["system", "window_ms"]):
    print(s, w, round(x.pred.eq("no_speech").mean(), 4))

# figure 1: FSR vs MIR operating points
sim = rows[rows.test_set == "sim_test"]
fig, ax = plt.subplots(figsize=(5.4, 4.2))
style = {"bargesense": ("o-", "#1f77b4"), "duration_only": ("s--", "#d62728"), "silero_mindur": ("^:", "#2ca02c")}
for s, (fmt, c) in style.items():
    x = sim[sim.system == s].sort_values("window_ms")
    ax.plot(x.false_stop, x.missed_interrupt, fmt, color=c, label=s, ms=5)
    if s != "silero_mindur":
        for _, r in x.iterrows():
            ax.annotate(int(r.window_ms), (r.false_stop, r.missed_interrupt), fontsize=7, xytext=(3, 3), textcoords="offset points")
for s, mk in [("silero", "x"), ("silero_mindur_tuned", "D"), ("energy", "P")]:
    x = sim[sim.system == s]
    ax.plot(x.false_stop, x.missed_interrupt, mk, color="k", label=s, ms=6)
ax.set_xlabel("false-stop rate"); ax.set_ylabel("missed-interruption rate"); ax.set_xlim(0, 1.02); ax.set_ylim(0, 0.6)
ax.legend(fontsize=7); ax.set_title("sim_test operating points (labels: window ms)", fontsize=9)
fig.tight_layout(); fig.savefig(f"{OUT}/fsr_mir.png", dpi=150)

# figure 2: bargesense window sweep with CIs
b = sim[sim.system == "bargesense"].sort_values("window_ms")
fig, ax = plt.subplots(figsize=(5.4, 3.6))
for col, ci, c in [("false_stop", "ci_fsr", "#d62728"), ("missed_interrupt", "ci_mir", "#1f77b4")]:
    lo = b.notes.str.extract(ci + r"=([\d.]+)-")[0].astype(float); hi = b.notes.str.extract(ci + r"=[\d.]+-([\d.]+)")[0].astype(float)
    ax.errorbar(b.window_ms, b[col], yerr=[b[col] - lo, hi - b[col]], fmt="o-", color=c, capsize=3, label=col)
ax.set_xlabel("decision window (ms)"); ax.set_ylabel("rate"); ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig(f"{OUT}/window_sweep.png", dpi=150)
