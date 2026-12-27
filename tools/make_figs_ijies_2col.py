"""Figure panels for the IJIES version: one image per panel, drawn at the width of one text column of the two-column template, all lettering 10-point Times New
Roman, no panel labels inside the images. Same data and bootstrap as make_figs_v4.py (10,000 resamples, seed 0)."""
import sys
import pandas as pd, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

R, OUT = sys.argv[1], sys.argv[2]
D = pd.read_csv(R + '/detection_per_seed.csv'); E = pd.read_csv(R + '/e2_per_episode.csv')
plt.rcParams.update({'font.family': 'Times New Roman', 'font.size': 10, 'axes.titlesize': 10, 'axes.labelsize': 10,
                     'xtick.labelsize': 10, 'ytick.labelsize': 10, 'legend.fontsize': 10,
                     'axes.spines.top': False, 'axes.spines.right': False})
col = {'D1': '#0072B2', 'D2': '#E69F00', 'D3': '#009E73', 'D4': '#D55E00'}
nm = {'D1': 'D1 Robust Z', 'D2': 'D2 Isolation Forest', 'D3': 'D3 Random Forest', 'D4': 'D4 Autoencoder'}
boot = np.random.default_rng(0)
W, HA, HB = 3.2, 2.45, 2.0                                  # inches, as placed on the page


def mci(v):
    v = np.asarray(pd.Series(v).dropna(), float)
    m = v[boot.integers(0, len(v), size=(10000, len(v)))].mean(axis=1)
    lo, hi = np.percentile(m, [2.5, 97.5])
    return v.mean(), v.mean() - lo, hi - v.mean()


def top_legend(fig, a):
    fig.legend(*a.get_legend_handles_labels(), ncol=2, frameon=False, loc='upper center', columnspacing=1, handlelength=1.4,
               borderaxespad=0.1, labelspacing=0.3)


def save(fig, name):
    fig.tight_layout(pad=0.3, rect=(0, 0, 1, 0.84 if fig.legends else 1)); fig.savefig(f'{OUT}/{name}.png', dpi=400); plt.close(fig)


types = ['syn', 'udp', 'http', 'pulse']; w = 0.2
fig, a = plt.subplots(figsize=(W, HA))
for i, d in enumerate(col):
    st = [mci(D[D.det == d]['rec_' + t]) for t in types]
    a.bar(np.arange(4) + (i - 1.5) * w, [s[0] for s in st], w, yerr=[[s[1] for s in st], [s[2] for s in st]],
          capsize=2, color=col[d], label=nm[d], error_kw={'lw': 1})
a.set_xticks(range(4)); a.set_xticklabels(['syn', 'udp', 'http', 'pulse\n(unseen)'])
a.set_ylim(0, 1.05); a.set_yticks(np.arange(0, 1.01, .2)); a.set_ylabel('Window recall')
top_legend(fig, a)
save(fig, 'ij_fig1a')

fig, b = plt.subplots(figsize=(W, HB)); rng = np.random.default_rng(0)
for i, d in enumerate(col):
    v = D[D.det == d].fpr_flash.dropna()
    b.bar(i, v.mean(), 0.7, color=col[d], alpha=0.45)
    b.scatter(i + rng.uniform(-.18, .18, len(v)), v, s=11, color=col[d], edgecolor='k', linewidth=.4, zorder=3)
b.set_xticks(range(4)); b.set_xticklabels(list(col)); b.set_ylim(0, 1.0)
b.set_ylabel('FPR on flash crowds'); save(fig, 'ij_fig1b')

e = E.groupby(['seed', 'kind', 'policy', 'd'])[['attack_pass', 'legit_loss']].mean().reset_index(); e = e[e.d == 3]
pc = {'global_cap': '#999999', 'per_source': '#E69F00', 'history': '#0072B2', 'history+per_source': '#CC79A7'}
fig, a = plt.subplots(figsize=(W, HA))
for i, p in enumerate(pc):
    x = e[e.policy == p]
    st = [mci(x[x.kind == t].attack_pass) for t in types]
    a.bar(np.arange(4) + (i - 1.5) * w, [s[0] for s in st], w, yerr=[[s[1] for s in st], [s[2] for s in st]],
          capsize=2, color=pc[p], label=p, error_kw={'lw': 1})
a.axhline(1, color='k', lw=.8, ls=':')
a.set_xticks(range(4)); a.set_xticklabels(types); a.set_ylim(0, 1.05); a.set_yticks(np.arange(0, 1.01, .2))
a.set_ylabel('attack_pass'); top_legend(fig, a)
save(fig, 'ij_fig2a')

fig, b = plt.subplots(figsize=(W, HB))
for i, p in enumerate(pc):
    m, lo, hi = mci(e[(e.policy == p) & (e.kind == 'flash')].legit_loss)
    b.bar(i, m, 0.7, yerr=[[lo], [hi]], capsize=2, color=pc[p], error_kw={'lw': 1})
    b.text(i, m + hi + 0.012, f'{m:.2f}', ha='center')
b.set_xticks(range(4)); b.set_xticklabels(['global_\ncap', 'per_\nsource', 'history', 'history+\nper_source']); b.set_ylim(0, 0.6)
b.set_ylabel('legit_loss on flash'); save(fig, 'ij_fig2b')
print('ok')
