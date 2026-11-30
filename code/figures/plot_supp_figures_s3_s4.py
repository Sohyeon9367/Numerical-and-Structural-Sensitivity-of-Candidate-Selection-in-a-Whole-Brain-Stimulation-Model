"""Generate Supplementary Figures S3 and S4 from archived numerical outputs in this repository.

Usage (from repository root):
    python code/figures/plot_supp_figures_s3_s4.py
    python code/figures/plot_supp_figures_s3_s4.py --out figures/supplementary
"""
from pathlib import Path
import argparse, io, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import ticker
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR  = REPO_ROOT / 'data'

ap = argparse.ArgumentParser(description='Generate Supplementary Figures S3 and S4 (600 DPI).')
ap.add_argument('--out', type=Path, default=REPO_ROOT / 'figures' / 'supplementary')
ARGS = ap.parse_args()
OUT_DIR = ARGS.out
OUT_DIR.mkdir(parents=True, exist_ok=True)

BLACK  = '#111111'
DARK   = '#333333'
GRAY   = '#666666'
BORDER = '#B5B5B5'
GRID   = '#E6E6E6'

BLUE   = '#356D9E'
ORANGE = '#D97B29'
GREEN  = '#3D8E70'
PURPLE = '#7E5AA2'

GROUPS  = ['HC', 'MCI', 'mild_AD', 'moderate_AD']
GCOLORS = [BLUE, ORANGE, GREEN, PURPLE]
GMARKER = ['o', 's', '^', 'D']
FIG_W_IN = 6.60

plt.rcParams.update({
    'font.family': 'Arial', 'font.size': 10.5, 'axes.labelsize': 11.0, 'axes.titlesize': 10.8,
    'axes.titleweight': 'normal', 'xtick.labelsize': 10.0, 'ytick.labelsize': 10.0,
    'axes.edgecolor': BORDER, 'axes.linewidth': 0.85, 'axes.facecolor': 'white',
    'figure.facecolor': 'white', 'savefig.facecolor': 'white', 'text.color': BLACK,
    'axes.labelcolor': BLACK, 'xtick.color': DARK, 'ytick.color': DARK,
    'xtick.direction': 'out', 'ytick.direction': 'out', 'xtick.major.size': 3.5,
    'ytick.major.size': 3.5, 'xtick.major.width': 0.8, 'ytick.major.width': 0.8,
    'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none',
})


def theme_bw(ax, grid_axis='y'):
    for sp in ax.spines.values():
        sp.set_visible(True); sp.set_edgecolor(BORDER); sp.set_linewidth(0.85)
    ax.set_facecolor('white')
    if grid_axis:
        ax.grid(axis=grid_axis, color=GRID, linewidth=0.65, linestyle='-')
        ax.set_axisbelow(True)


def save_figure(fig, name):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    inactive = set()
    for ax in fig.axes:
        if not ax.axison: continue
        for axis in (ax.xaxis, ax.yaxis):
            all_lbl = {t.label1 for t in axis.get_major_ticks() + axis.get_minor_ticks()} | \
                      {t.label2 for t in axis.get_major_ticks() + axis.get_minor_ticks()}
            active = {t.label1 for t in axis._update_ticks()} | {t.label2 for t in axis._update_ticks()}
            inactive.update(all_lbl - active)
    outside = []
    for t in fig.findobj(matplotlib.text.Text):
        if not t.get_visible() or not t.get_text() or t in inactive: continue
        bb = t.get_window_extent(renderer)
        if bb.width and bb.height and (bb.x0 < -0.5 or bb.y0 < -0.5 or bb.x1 > fig.bbox.width + 0.5 or bb.y1 > fig.bbox.height + 0.5):
            outside.append(t.get_text())
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=600)
    im = Image.open(buf).convert('RGB')
    fig.savefig(OUT_DIR / f'{name}.pdf')
    fig.savefig(OUT_DIR / f'{name}.svg')
    im.save(OUT_DIR / f'{name}.png', dpi=(600, 600))
    im.save(OUT_DIR / f'{name}.tiff', compression='tiff_lzw', dpi=(600, 600))
    meta = {'figure': name, 'outside_text': outside, 'width_in': round(fig.get_figwidth(), 2), 'height_in': round(fig.get_figheight(), 2), 'dpi': 600}
    plt.close(fig)
    return meta


D6 = DATA_DIR / 'D6_auxiliary_and_signals'
D7 = DATA_DIR / 'D7_benchmark_evaluation'
agreement = pd.read_csv(D7 / 'measurement_choice_sensitivity.csv')
rank_df   = pd.read_csv(D7 / 'measurement_rank_scale_sensitivity.csv')
branches  = pd.read_csv(D7 / 'measurement_baseline_branches_by_realization.csv')
t_paths   = pd.read_csv(D6 / 'targeted_125us_paired_paths.csv')
t_summary = pd.read_csv(D6 / 'targeted_125us_case_summary.csv')


def build_figure_s3():
    methods = ['common50_normalized_mean', 'common50_mean_log']
    short   = ['Normalized\nmean powers', 'Mean\nlog ratio']

    fig = plt.figure(figsize=(FIG_W_IN, 5.45))

    ax_a = fig.add_axes([0.125, 0.595, 0.345, 0.310])
    ax_b = fig.add_axes([0.620, 0.595, 0.345, 0.310])
    ax_c = fig.add_axes([0.125, 0.145, 0.345, 0.310])
    ax_d = fig.add_axes([0.620, 0.145, 0.345, 0.310])

    # Panel A: Choice agreement (aligned labels: Fast2, Top2Ref2, Fast4)
    theme_bw(ax_a, 'y')
    ax_a.text(-0.22, 1.04, 'A', transform=ax_a.transAxes, fontweight='bold', fontsize=14.5, va='bottom')
    ax_a.set_title('Choice agreement with pooled ratio', loc='left', pad=6, fontsize=10.5)
    for offset, method, col in [(-0.18, methods[0], BLUE), (0.18, methods[1], ORANGE)]:
        vals = []
        for pol in ['Fast2', 'Top2Ref2', 'Fast4']:
            sub = agreement[(agreement.policy == pol) & (agreement.method == method)]
            assert len(sub) == 24
            vals.append(int(sub.same_choice_as_common50_global.sum()))
        ax_a.bar(np.arange(3) + offset, vals, width=0.33, color=col, alpha=0.86,
                 edgecolor=DARK, linewidth=0.55, zorder=3)
        for i, v in enumerate(vals):
            ax_a.text(i + offset, v + 0.55, str(v), ha='center', va='bottom', fontsize=9.5, color=BLACK)
    ax_a.set_xticks(range(3), ['Fast2', 'Top2Ref2', 'Fast4'])
    ax_a.set_ylim(0, 27.5)
    ax_a.set_yticks([0, 6, 12, 18, 24])
    ax_a.set_ylabel('Matching choices (n/24)')

    # Panel B & C: Ranks and dispersion (exact Figure 2 colors/markers!)
    fmt_dec = ticker.FuncFormatter(lambda x, _: f'−{abs(x):.2f}' if x < -1e-9 else f'{x:.2f}')
    for ax, letter, title, col_name, ylabel in [
        (ax_b, 'B', 'Held-out candidate ranks', 'heldout_candidate_rank_rho', 'Spearman rank correlation'),
        (ax_c, 'C', 'Held-out score dispersion', 'heldout_candidate_SD_ratio_to_global', 'Score SD / pooled-ratio SD'),
    ]:
        theme_bw(ax, 'y')
        ax.text(-0.22, 1.04, letter, transform=ax.transAxes, fontweight='bold', fontsize=14.5, va='bottom')
        ax.set_title(title, loc='left', pad=6, fontsize=10.5)
        ax.axhline(1.0, color=GRAY, lw=0.9, ls='--', zorder=1)
        for j, method in enumerate(methods):
            a = rank_df[rank_df.method == method]
            for g, c, m in zip(GROUPS, GCOLORS, GMARKER):
                sub = a[a.group == g]
                ax.scatter(j + np.linspace(-0.13, 0.13, len(sub)), sub[col_name],
                           marker=m, color=c, s=30, alpha=0.85, edgecolor=DARK, linewidth=0.4, zorder=3)
        ax.set_xticks(range(2), short)
        ax.set_xlim(-0.45, 1.45)
        ax.set_ylabel(ylabel)
        ax.yaxis.set_major_formatter(fmt_dec)
    ax_b.set_ylim(-0.25, 1.08)
    ax_c.set_ylim(0.47, 1.25)

    # Panel D: Baseline reference branches
    theme_bw(ax_d, 'y')
    ax_d.text(-0.22, 1.04, 'D', transform=ax_d.transAxes, fontweight='bold', fontsize=14.5, va='bottom')
    ax_d.set_title('Baseline reference branches', loc='left', pad=6, fontsize=10.5)
    order = ['spectral', 'common50_global'] + methods
    above, below = [], []
    for method in order:
        sub = branches[branches.method == method]
        assert len(sub) == 24
        above.append(int(sub.above_reference.sum()))
        below.append(int((~sub.above_reference).sum()))
    ax_d.bar(range(4), above, color=BLUE, alpha=0.88, edgecolor=DARK, linewidth=0.55, label='Above ref.', zorder=3)
    ax_d.bar(range(4), below, bottom=above, color='#CFD8DF', edgecolor=DARK, linewidth=0.55, hatch='//', label='Below ref.', zorder=3)
    ax_d.set_xticks(range(4), ['Original', 'Pooled', 'Normalized', 'Mean log'], rotation=18, ha='right')
    ax_d.set_ylabel('Virtual realizations (n)')
    ax_d.set_ylim(0, 32.5)
    ax_d.set_yticks([0, 6, 12, 18, 24])
    ax_d.legend(frameon=False, fontsize=8.8, ncol=2, loc='upper center', columnspacing=0.8, handlelength=1.1, handletextpad=0.35)

    leg_bot = [
        Patch(facecolor=BLUE,   edgecolor=DARK, lw=0.55, alpha=0.86, label='Normalized mean powers'),
        Patch(facecolor=ORANGE, edgecolor=DARK, lw=0.55, alpha=0.86, label='Mean log ratio'),
    ]
    fig.legend(handles=leg_bot, loc='lower center', bbox_to_anchor=(0.52, 0.008),
               ncol=2, frameon=False, fontsize=9.8, handlelength=1.4, columnspacing=1.5)

    return save_figure(fig, 'Figure_S3')


def build_figure_s4():
    fig = plt.figure(figsize=(FIG_W_IN, 3.45))

    leg_top = [
        Line2D([], [], color='#8F99A0', marker='o', lw=1.0, ms=4.2, label='Paired evaluation paths (n = 8)'),
        Line2D([], [], color=BLUE, marker='D', lw=1.9, ms=5.8, markeredgecolor=BLACK, markeredgewidth=0.5, label='Mean ± MCSE'),
    ]
    fig.legend(handles=leg_top, loc='upper center', bbox_to_anchor=(0.54, 0.985),
               ncol=2, frameon=False, fontsize=9.8, handletextpad=0.45, columnspacing=1.5)

    axes = [
        fig.add_axes([0.130, 0.195, 0.240, 0.595]),
        fig.add_axes([0.430, 0.195, 0.240, 0.595]),
        fig.add_axes([0.730, 0.195, 0.240, 0.595]),
    ]

    for i, (ax, row) in enumerate(zip(axes, t_summary.to_dict('records'))):
        theme_bw(ax, 'y')
        p = t_paths[t_paths.person == row['person']]
        for _, v in p.iterrows():
            ax.plot([0, 1], 1000 * np.array([v.quarter_difference, v.fine_difference]),
                    '-o', color='#949EA6', lw=0.9, ms=3.5, alpha=0.75, zorder=2)
        means = 1000 * np.array([row['quarter_mean_difference'], row['fine_mean_difference']])
        ses   = 1000 * np.array([row['quarter_MCSE'], row['fine_MCSE']])
        ax.errorbar([0, 1], means, yerr=ses, fmt='D-', color=BLUE, lw=1.9, ms=6.0,
                    markeredgecolor=BLACK, markeredgewidth=0.55, capsize=4, capthick=1.1, zorder=4)
        ax.axhline(0, color=GRAY, lw=0.9, ls='--', zorder=1)
        ax.set_xlim(-0.25, 1.25)
        ax.set_ylim(-65, 168)
        ax.set_yticks([-50, 0, 50, 100, 150])
        ax.set_xticks([0, 1], ['0.25', '0.125'])
        ax.set_xlabel('Integration step (ms)')
        ax.set_title(row['person'].replace('_', ' '), loc='left', fontsize=10.5, pad=6, color=BLACK)
        ax.text(-0.22 if i == 0 else -0.15, 1.04, chr(65 + i), transform=ax.transAxes,
                fontweight='bold', fontsize=14.0, va='bottom', color=BLACK)
        ax.text(0.50, 0.95, f'Mean: {means[0]:.2f} → {means[1]:.2f}', transform=ax.transAxes,
                ha='center', va='top', fontsize=8.8, color=DARK)
        if i > 0:
            ax.set_yticklabels([])
    axes[0].set_ylabel(r'Paired $\Delta H$ ($\times 10^{-3}$)')

    return save_figure(fig, 'Figure_S4')


qa = [build_figure_s3(), build_figure_s4()]
print(json.dumps(qa, indent=2))
