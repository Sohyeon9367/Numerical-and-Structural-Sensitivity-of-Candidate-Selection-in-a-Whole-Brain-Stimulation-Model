"""Generate Main Figures 1-5 from archived numerical outputs in this repository.

Usage (from repository root):
    python code/figures/plot_main_figures.py
    python code/figures/plot_main_figures.py --out figures/main
"""
from pathlib import Path
import argparse, io, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyBboxPatch, FancyArrowPatch, Polygon, Patch
from matplotlib.lines import Line2D
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR  = REPO_ROOT / 'data'

ap = argparse.ArgumentParser(description='Generate Main Figures 1-5 (600 DPI PNG/TIFF + PDF/SVG).')
ap.add_argument('--out', type=Path, default=REPO_ROOT / 'figures' / 'main')
ARGS = ap.parse_args()
OUT_DIR = ARGS.out
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Classic Academic HBM Palette
BLACK   = '#111111'
DARK    = '#333333'
GRAY    = '#666666'
BORDER  = '#B5B5B5'
GRID    = '#E6E6E6'

BLUE    = '#356D9E'
ORANGE  = '#D97B29'
GREEN   = '#3D8E70'
RED     = '#C45550'
PURPLE  = '#7E5AA2'

GROUPS  = ['HC', 'MCI', 'mild_AD', 'moderate_AD']
GLABELS = ['HC', 'MCI', 'Mild AD', 'Moderate AD']
GCOLORS = [BLUE, ORANGE, GREEN, PURPLE]
GMARKER = ['o', 's', '^', 'D']

FIG_W_IN = 6.60

plt.rcParams.update({
    'font.family': 'Arial',
    'font.size': 10.5,
    'axes.labelsize': 11.5,
    'axes.titlesize': 11.0,
    'axes.titleweight': 'normal',
    'xtick.labelsize': 10.2,
    'ytick.labelsize': 10.2,
    'axes.edgecolor': BORDER,
    'axes.linewidth': 0.85,
    'axes.facecolor': 'white',
    'figure.facecolor': 'white',
    'savefig.facecolor': 'white',
    'text.color': BLACK,
    'axes.labelcolor': BLACK,
    'xtick.color': DARK,
    'ytick.color': DARK,
    'xtick.direction': 'out',
    'ytick.direction': 'out',
    'xtick.major.size': 3.5,
    'ytick.major.size': 3.5,
    'xtick.major.width': 0.8,
    'ytick.major.width': 0.8,
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
    'svg.fonttype': 'none',
})


def theme_bw(ax, grid_axis='both'):
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_edgecolor(BORDER)
        sp.set_linewidth(0.85)
    ax.set_facecolor('white')
    if grid_axis:
        ax.grid(axis=grid_axis, color=GRID, linewidth=0.65, linestyle='-')
        ax.set_axisbelow(True)


def panel_letter(ax, letter, x=-0.16, y=1.03):
    ax.text(x, y, letter, transform=ax.transAxes, fontweight='bold',
            fontsize=15.0, va='bottom', ha='left', color=BLACK)


def save_figure(fig, name):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    inactive = set()
    for ax in fig.axes:
        if not ax.axison:
            continue
        for axis in (ax.xaxis, ax.yaxis):
            all_lbl = {t.label1 for t in axis.get_major_ticks() + axis.get_minor_ticks()} | \
                      {t.label2 for t in axis.get_major_ticks() + axis.get_minor_ticks()}
            active = {t.label1 for t in axis._update_ticks()} | {t.label2 for t in axis._update_ticks()}
            inactive.update(all_lbl - active)
    outside = []
    for t in fig.findobj(matplotlib.text.Text):
        if not t.get_visible() or not t.get_text() or t in inactive:
            continue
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
    meta = {
        'figure': name, 'outside_text': outside,
        'width_in': round(fig.get_figwidth(), 2), 'height_in': round(fig.get_figheight(), 2), 'dpi': 600,
    }
    plt.close(fig)
    return meta


# Load saved data directly from repository data/ folders
D1 = DATA_DIR / 'D1_model_and_cohorts'
D3 = DATA_DIR / 'D3_structural_sensitivity'
D6 = DATA_DIR / 'D6_auxiliary_and_signals'
D7 = DATA_DIR / 'D7_benchmark_evaluation'
RES_DIR = D7 / 'results'

base_sc  = np.load(D1 / 'base_sc.npy')
perm     = np.asarray(json.loads((D3 / 'PERMUTATION.json').read_text(encoding='utf-8')), dtype=int)
mixed_sc = 0.5 * base_sc + 0.5 * base_sc[np.ix_(perm, perm)]

ex_npz     = np.load(D6 / 'examples' / '44a61dc2d8ea86975cd43c0a_0.npz')
eeg_sample = ex_npz['eeg500'][:3, 35000:36000]

ext_contrasts  = pd.read_csv(D7 / 'planned_contrasts_by_individual.csv')
ext_summary    = json.loads((D7 / 'planned_contrast_summary.json').read_text(encoding='utf-8'))
ext_scales     = pd.read_csv(D7 / 'grid_and_noise_scales_by_individual.csv')
ext_fine       = pd.read_csv(D7 / 'finer_grid_assessment.csv')

meas_agree     = pd.read_csv(D7 / 'measurement_choice_agreement.csv')
meas_contrasts = pd.read_csv(D7 / 'measurement_policy_contrasts.csv')

struct_cases   = pd.read_csv(D3 / 'per_case_contrasts.csv')
struct_summary = json.loads((D3 / 'planned_sensitivity_summary.json').read_text(encoding='utf-8'))
struct_sel     = pd.read_csv(D3 / 'selection_grid_comparison.csv').sort_values('dt_ms', ascending=False)

paths_summary  = pd.read_csv(RES_DIR / 'selection_paths_summary.csv')
cost_df        = pd.read_csv(RES_DIR / 'cost_performance.csv').set_index('policy')
near_cost      = json.loads((RES_DIR / 'near_cost_summary.json').read_text(encoding='utf-8'))
cross_meas     = pd.read_csv(RES_DIR / 'measurement_cross_evaluation_summary.csv')


# ==============================================================================
# FIGURE 1 — Classic 3-column horizontal academic workflow (NO bottom footnote!)
# Width = 6.60 in (167.6 mm), height = 4.65 in (118.1 mm), 9.5-11 pt Arial at 1:1
# ==============================================================================
def build_figure_1():
    W_MM, H_MM = 167.64, 118.11
    fig = plt.figure(figsize=(FIG_W_IN, 4.65))
    ax = fig.add_axes([0.004, 0.006, 0.992, 0.988])
    ax.set_xlim(0, W_MM)
    ax.set_ylim(0, H_MM)
    ax.axis('off')

    COL_BLUE = '#2F5D8A'
    COL_LINE = '#4A5568'

    def col_frame(x, y, w, h, title):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=2.2',
                                    facecolor='white', edgecolor=COL_BLUE, lw=1.15, zorder=1))
        tw = w * 0.86
        tx = x + (w - tw) / 2
        ax.add_patch(FancyBboxPatch((tx, y + h - 4.8), tw, 9.4, boxstyle='round,pad=0,rounding_size=1.3',
                                    facecolor=COL_BLUE, edgecolor='#214263', lw=0.75, zorder=3))
        ax.text(x + w / 2, y + h - 0.1, title, ha='center', va='center',
                fontsize=10.5, fontweight='bold', color='white', zorder=4)

    def inner_box(x, y, w, h, ec=COL_BLUE, lw=0.9, fc='white', ls='-'):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=1.4',
                                    facecolor=fc, edgecolor=ec, lw=lw, linestyle=ls, zorder=2))

    def arrow(x1, y1, x2, y2, lw=1.15, col=COL_BLUE, style='-|>', scale=10.5, ls='-'):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style,
                                     mutation_scale=scale, lw=lw, color=col, linestyle=ls, zorder=5))

    def col_arrow(x1, x2, y, hw=2.6, tw=1.0, hl=2.1):
        xm = x2 - hl
        pts = [(x1, y - tw), (xm, y - tw), (xm, y - hw), (x2, y), (xm, y + hw), (xm, y + tw), (x1, y + tw)]
        ax.add_patch(Polygon(pts, closed=True, facecolor=COL_BLUE, edgecolor='#214263', lw=0.6, zorder=5))

    # ---- COLUMN 1: Model & Inputs (x = 1.5..53.5, w = 52.0) ----
    col_frame(1.5, 2.5, 52.0, 108.5, '1. Model & Inputs')

    # Box 1A: 76-node model + real SC thumbnail
    inner_box(3.5, 70.0, 48.0, 33.0)
    # Exact square 15.5 x 15.5 mm
    ax_sc = fig.add_axes([0.036, 0.665, 15.5 / W_MM, 15.5 / H_MM])
    ax_sc.imshow(base_sc, cmap='viridis', vmin=0, vmax=1, origin='lower', interpolation='nearest')
    ax_sc.set_xticks([]); ax_sc.set_yticks([])
    for sp in ax_sc.spines.values():
        sp.set_visible(True); sp.set_edgecolor(DARK); sp.set_linewidth(0.6)
    ax.text(36.3, 93.0, '76-node\nWilson–Cowan', ha='center', va='center',
            fontsize=10.0, fontweight='bold', color=BLACK, linespacing=1.18)
    ax.text(36.3, 78.8, 'Ext. (n = 24):\n14 inputs + sham\nInit. (n = 6): 42', ha='center', va='center',
            fontsize=9.2, color=DARK, linespacing=1.28)

    arrow(27.5, 70.0, 27.5, 64.2)

    # Box 1B: 19-ch EEG + real 3-ch waveform
    inner_box(3.5, 37.5, 48.0, 26.0)
    ax_eeg = fig.add_axes([0.034, 0.352, 18.5 / W_MM, 17.5 / H_MM])
    t_s = np.linspace(0, 2.0, eeg_sample.shape[1])
    for ch_i, col in enumerate([BLUE, DARK, PURPLE]):
        sig = (eeg_sample[ch_i] - eeg_sample[ch_i].mean()) / (eeg_sample[ch_i].std() + 1e-9)
        ax_eeg.plot(t_s, sig * 0.30 - ch_i * 1.15, color=col, lw=0.72)
    ax_eeg.set_xlim(0, 2.0); ax_eeg.set_ylim(-3.1, 0.9)
    ax_eeg.set_xticks([]); ax_eeg.set_yticks([])
    for sp in ax_eeg.spines.values():
        sp.set_visible(False)
    ax.text(37.8, 50.5, '19-ch EEG\n(500 Hz)\nSpectral H\n& PLV', ha='center', va='center',
            fontsize=9.6, color=BLACK, linespacing=1.24)

    arrow(27.5, 37.5, 27.5, 31.8)

    # Box 1C: Disjoint noise banks
    inner_box(3.5, 5.5, 48.0, 25.5)
    ax.text(27.5, 26.8, 'Noise banks (125-µs base)', ha='center', va='center',
            fontsize=9.6, fontweight='bold', color=BLACK)
    ax.add_patch(Rectangle((5.5, 8.2), 16.0, 14.2, facecolor='#EEF4FA', edgecolor=BLUE, lw=0.85, zorder=3))
    ax.text(13.5, 15.3, 'Select\n0–3', ha='center', va='center', fontsize=9.4, fontweight='bold', color=BLUE, linespacing=1.22, zorder=4)
    ax.add_patch(Rectangle((23.0, 8.2), 26.5, 14.2, facecolor='#F4EFF9', edgecolor=PURPLE, lw=0.85, zorder=3))
    ax.text(36.25, 15.3, 'Evaluate\n4–11 (8 paths)', ha='center', va='center', fontsize=9.4, fontweight='bold', color=PURPLE, linespacing=1.22, zorder=4)

    col_arrow(54.1, 57.3, 56.5)

    # ---- COLUMN 2: Candidate Selection (x = 57.8..109.8, w = 52.0) ----
    col_frame(57.8, 2.5, 52.0, 108.5, '2. Candidate Selection')

    inner_box(59.8, 83.0, 48.0, 20.0)
    ax.text(83.8, 96.2, 'Fast screening (0.50 ms)', ha='center', va='center', fontsize=10.2, fontweight='bold', color=BLACK)
    ax.text(83.8, 88.5, 'Rank active candidates\non selection paths', ha='center', va='center', fontsize=9.4, color=DARK, linespacing=1.22)

    arrow(71.5, 83.0, 71.5, 76.8)
    arrow(96.1, 83.0, 96.1, 76.8)

    # Fast-only vs Refinement
    inner_box(59.8, 48.5, 23.2, 27.6, ec=ORANGE, lw=1.05)
    ax.text(71.4, 71.2, 'Fast-only', ha='center', va='center', fontsize=9.8, fontweight='bold', color=ORANGE)
    ax.text(71.4, 58.6, '0.50-ms leader\nFast2, Fast4,\nFast3* (0–2)', ha='center', va='center',
            fontsize=9.0, color=BLACK, linespacing=1.28)

    inner_box(84.6, 48.5, 23.2, 27.6, ec=PURPLE, lw=1.05)
    ax.text(96.2, 71.2, 'Refinement', ha='center', va='center', fontsize=9.8, fontweight='bold', color=PURPLE)
    ax.text(96.2, 58.6, 'Retain Top2\n0.25-ms check\n(Top2Ref2)', ha='center', va='center',
            fontsize=9.0, color=BLACK, linespacing=1.28)

    arrow(71.4, 48.5, 76.0, 42.2, col=ORANGE)
    arrow(96.2, 48.5, 91.6, 42.2, col=PURPLE)

    inner_box(59.8, 28.0, 48.0, 13.8, ec=BLACK, lw=1.15)
    ax.text(83.8, 34.9, 'Fix candidate identities\nbefore held-out scoring', ha='center', va='center',
            fontsize=9.8, fontweight='bold', color=BLACK, linespacing=1.24)

    arrow(83.8, 21.8, 83.8, 27.6, col=GRAY, lw=1.0, ls='--')
    inner_box(59.8, 5.5, 48.0, 16.3, ec=GRAY, lw=0.95, ls='--')
    ax.text(83.8, 17.6, 'Exhaustive 0.25 ms', ha='center', va='center', fontsize=9.6, fontweight='bold', color=DARK)
    ax.text(83.8, 10.6, 'Ref2 / Ref4 baseline\n(coverage & cost)', ha='center', va='center',
            fontsize=9.0, color=GRAY, linespacing=1.22)

    col_arrow(110.4, 113.6, 56.5)

    # ---- COLUMN 3: Held-out Evaluation (x = 114.1..166.1, w = 52.0) ----
    col_frame(114.1, 2.5, 52.0, 108.5, '3. Held-out Evaluation')

    inner_box(116.1, 83.0, 48.0, 20.0, ec=PURPLE, lw=1.0)
    ax.text(140.1, 96.2, 'Held-out scoring (0.25 ms)', ha='center', va='center', fontsize=10.0, fontweight='bold', color=BLACK)
    ax.text(140.1, 88.5, 'Score fixed choices on\n8 held-out paths (4–11)', ha='center', va='center', fontsize=9.4, color=DARK, linespacing=1.22)

    arrow(140.1, 83.0, 140.1, 76.8)

    inner_box(116.1, 42.5, 48.0, 33.6, ec=GREEN, lw=1.05)
    ax.text(140.1, 70.8, 'Three evaluation outputs', ha='center', va='center', fontsize=9.8, fontweight='bold', color=GREEN)
    ax.text(118.2, 55.2,
            '1. Top2 coverage vs. Ref2\n'
            '2. Held-out ΔH & CIs\n'
            '3. Cost (worker-min)',
            ha='left', va='center', fontsize=9.4, color=BLACK, linespacing=1.55)

    arrow(140.1, 42.5, 140.1, 36.8)

    inner_box(116.1, 5.5, 48.0, 30.6, ec=COL_LINE, lw=0.95)
    ax.text(140.1, 31.2, 'Sensitivity checks', ha='center', va='center', fontsize=10.0, fontweight='bold', color=BLACK)
    ax.text(118.2, 17.5,
            '• All 6 selection-path pairs\n'
            '• Measurement & rescoring\n'
            '• Connectivity & 125-µs grid',
            ha='left', va='center', fontsize=9.1, color=DARK, linespacing=1.50)

    return save_figure(fig, 'Figure_1')


# ==============================================================================
# FIGURE 2 — Pure white theme_bw 2x2 (10.2-11.5 pt Arial at 1:1 Word scale)
# ==============================================================================
def build_figure_2():
    fig = plt.figure(figsize=(FIG_W_IN, 5.72))

    handles = [Line2D([], [], color=c, marker=m, ls='', ms=7.2, markeredgecolor=DARK, markeredgewidth=0.6, label=lbl)
               for c, m, lbl in zip(GCOLORS, GMARKER, GLABELS)]
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.54, 0.992),
               ncol=4, frameon=False, fontsize=10.5, handletextpad=0.35, columnspacing=1.4)

    ax_a = fig.add_axes([0.195, 0.570, 0.295, 0.325])
    ax_b = fig.add_axes([0.650, 0.570, 0.325, 0.325])
    ax_c = fig.add_axes([0.195, 0.105, 0.295, 0.325])
    ax_d = fig.add_axes([0.650, 0.105, 0.325, 0.325])

    # Panel A
    theme_bw(ax_a, 'x')
    panel_letter(ax_a, 'A', x=-0.42, y=1.03)
    ax_a.axvline(0, color=GRAY, lw=0.9, ls='--', zorder=1)
    for j, name in enumerate(['refinement_minus_fast2', 'fast4_minus_refinement']):
        q = ext_contrasts[(ext_contrasts.endpoint == 'spectral') & (ext_contrasts.contrast == name)]
        pos_y = {}
        for g, c, m in zip(GROUPS, GCOLORS, GMARKER):
            v = q[q.group == g]
            offs = np.linspace(-0.15, 0.15, len(v))
            ax_a.scatter(v.difference * 1000, j + offs, s=28, marker=m, color=c,
                         alpha=0.55, edgecolor='none', zorder=3)
            for p_name, y_pos in zip(v['person'], j + offs):
                pos_y[p_name] = y_pos
        if j == 0:
            top3 = q[q.difference > 0].sort_values('difference', ascending=False)
            for (_, row), (dx, dy) in zip(top3.iterrows(), [(-6, 10), (-6, 10), (16, -15)]):
                ax_a.annotate(row['person'].replace('_', ' '), xy=(row.difference * 1000, pos_y[row['person']]),
                              xytext=(dx, dy), textcoords='offset points', ha='center',
                              fontsize=9.2, color=DARK)
        s = next(x for x in ext_summary if x['endpoint'] == 'spectral' and x['contrast'] == name)
        lo97, hi97 = np.array(s['familywise_two_contrasts_CI97_5']) * 1000
        lo95, hi95 = np.array(s['CI95']) * 1000
        ax_a.plot([lo97, hi97], [j, j], color=BLACK, lw=1.1, zorder=4)
        ax_a.plot([lo95, hi95], [j, j], color=BLACK, lw=3.0, solid_capstyle='butt', zorder=5)
        ax_a.scatter(s['mean'] * 1000, j, s=48, marker='D', facecolor='white',
                     edgecolor=BLACK, linewidth=1.3, zorder=6)
    ax_a.text(-31, 0.42, '21/24 = 0', fontsize=9.4, color=GRAY)
    ax_a.set_yticks([0, 1], ['Top2Ref2 −\nFast2', 'Fast4 −\nTop2Ref2'])
    ax_a.set_ylim(1.55, -0.60)
    ax_a.set_xlim(-34, 67)
    ax_a.set_xticks([-20, 0, 20, 40, 60])
    ax_a.set_xlabel(r'Held-out $\Delta H$ ($\times 10^{-3}$)')

    # Panel B
    theme_bw(ax_b, 'both')
    panel_letter(ax_b, 'B', x=-0.31, y=1.03)
    q = ext_scales[ext_scales.endpoint == 'spectral']
    limits = [min(q.paired_grid_RMS.min(), q.heldout_noise_SD.min()) * 0.55,
              max(q.paired_grid_RMS.max(), q.heldout_noise_SD.max()) * 1.9]
    ax_b.plot(limits, limits, ls='--', color=GRAY, lw=1.0, zorder=1)
    for g, c, m in zip(GROUPS, GCOLORS, GMARKER):
        v = q[q.group == g]
        ax_b.scatter(v.paired_grid_RMS, v.heldout_noise_SD, s=38, marker=m, color=c,
                     alpha=0.82, edgecolor=DARK, linewidth=0.45, zorder=3)
    ax_b.set_xscale('log'); ax_b.set_yscale('log')
    ax_b.set_xlim(limits); ax_b.set_ylim(limits)
    decades = 10.0 ** np.arange(int(np.ceil(np.log10(limits[0]))), int(np.floor(np.log10(limits[1]))) + 1)
    ax_b.set_xticks(decades); ax_b.set_yticks(decades)
    ax_b.text(0.95, 0.06, '22/24 above unity\nMedian ratio = 0.06',
              transform=ax_b.transAxes, va='bottom', ha='right', fontsize=9.8, color=BLACK)
    ax_b.set_xlabel('Paired grid RMS difference')
    ax_b.set_ylabel('Held-out path SD')

    # Panel C
    theme_bw(ax_c, 'x')
    panel_letter(ax_c, 'C', x=-0.42, y=1.03)
    ax_c.axvline(0, color=GRAY, ls='--', lw=0.9, zorder=1)
    for j, v in paths_summary.iterrows():
        mean_m = v['mean'] * 1000
        lo_m, hi_m = v['CI95_low'] * 1000, v['CI95_high'] * 1000
        col = BLUE if v.paths == '0,1' else RED if mean_m < 0 else DARK
        mk  = 'D' if v.paths == '0,1' else 'o'
        ax_c.plot([lo_m, hi_m], [j, j], color=col, lw=1.8 if v.paths == '0,1' else 1.4, zorder=3)
        for bx in (lo_m, hi_m):
            ax_c.plot([bx, bx], [j - 0.14, j + 0.14], color=col, lw=0.95, zorder=3)
        ax_c.scatter(mean_m, j, color=col, s=44 if v.paths == '0,1' else 34, marker=mk,
                     edgecolor=BLACK, linewidth=0.5, zorder=4)
        s_val = f'+{mean_m:.2f}' if mean_m > 0 else f'−{abs(mean_m):.2f}'
        ax_c.text(18.0, j, s_val, ha='right', va='center', fontsize=9.4, color=col)
    ax_c.set_yticks(range(6), ['0,1 (prim.)', '0,2', '0,3', '1,2', '1,3', '2,3'])
    ax_c.set_ylim(5.6, -0.65)
    ax_c.set_xlim(-13.8, 19.2)
    ax_c.set_xticks([-10, -5, 0, 5, 10])
    ax_c.set_xlabel(r'Top2Ref2 − Fast2, $\Delta H$ ($\times 10^{-3}$)')
    ax_c.set_ylabel('Selection paths')

    # Panel D
    theme_bw(ax_d, 'y')
    panel_letter(ax_d, 'D', x=-0.31, y=1.03)
    for shift, bank, col, hatch in [(-0.18, 'selection', BLUE, ''), (0.18, 'evaluation', ORANGE, '//')]:
        counts = [int(ext_fine[(ext_fine.endpoint == e) & (ext_fine.bank == bank)].top1_match.sum())
                  for e in ['spectral', 'locking_10', 'locking_40']]
        ax_d.bar(np.arange(3) + shift, counts, width=0.34, color=col, alpha=0.88,
                 label=bank.capitalize(), hatch=hatch, edgecolor=DARK, linewidth=0.6, zorder=3)
        for i, cnt in enumerate(counts):
            ax_d.text(i + shift, cnt + 0.22, f'{cnt}/8', ha='center', va='bottom',
                      fontsize=9.6, color=BLACK)
    ax_d.set_xticks(range(3), ['Spectral', '10-Hz\nlocking', '40-Hz\nlocking'])
    ax_d.set_yticks([0, 2, 4, 6, 8])
    ax_d.set_ylim(0, 11.0)
    ax_d.set_ylabel('Matching choices (n/8)')
    ax_d.legend(frameon=False, fontsize=9.6, loc='upper right', ncol=2, handlelength=1.3, columnspacing=0.8)

    return save_figure(fig, 'Figure_2')


# ==============================================================================
# FIGURE 3 — Pure white theme_bw Cost & Performance + Fast3* (NO bottom footnote!)
# ==============================================================================
def build_figure_3():
    order   = ['Fast1', 'Fast2', 'Fast3', 'Fast4', 'Top2Ref1', 'Top2Ref2', 'Ref2', 'Ref4']
    ylabels = ['Fast1', 'Fast2', 'Fast3*', 'Fast4', 'Top2Ref1', 'Top2Ref2', 'Ref2', 'Ref4']

    fig = plt.figure(figsize=(FIG_W_IN, 5.50))

    leg_h = [
        Line2D([], [], color=DARK,   marker='o', ls='', ms=6.6, label='Fast-only'),
        Line2D([], [], color=ORANGE, marker='o', ls='', ms=6.8, label='Fast3* (post hoc)'),
        Line2D([], [], color=PURPLE, marker='D', ls='', ms=6.4, label='Refinement'),
        Line2D([], [], color=BLUE,   marker='s', ls='', ms=6.4, label='Exhaustive'),
    ]
    fig.legend(handles=leg_h, loc='upper center', bbox_to_anchor=(0.54, 0.992),
               ncol=4, frameon=False, fontsize=10.0, handletextpad=0.35, columnspacing=1.0)

    ax_a = fig.add_axes([0.160, 0.398, 0.242, 0.482])
    ax_b = fig.add_axes([0.440, 0.398, 0.242, 0.482])
    ax_c = fig.add_axes([0.720, 0.398, 0.255, 0.482])
    ax_d = fig.add_axes([0.160, 0.105, 0.815, 0.142])

    for ax, letter, x_l in [(ax_a, 'A', -0.28), (ax_b, 'B', -0.10), (ax_c, 'C', -0.10)]:
        theme_bw(ax, 'x')
        panel_letter(ax, letter, x=x_l, y=1.03)
        ax.axhline(3.5, color=BORDER, lw=0.75, ls=':', zorder=1)
        ax.axhline(5.5, color=BORDER, lw=0.75, ls=':', zorder=1)

    ax_c.axvline(0, color=GRAY, lw=0.9, ls='--', zorder=1)

    for j, p in enumerate(order):
        v = cost_df.loc[p]
        col = PURPLE if p.startswith('Top2') else ORANGE if p == 'Fast3' else BLUE if p.startswith('Ref') else DARK
        mk  = 'D' if p.startswith('Top2') else 's' if p.startswith('Ref') else 'o'
        lw  = 1.8 if p in ('Top2Ref2', 'Fast3') else 1.35

        ax_a.barh(j, v.mean_decision_worker_min, height=0.52, color=col, alpha=0.80,
                  edgecolor=DARK, linewidth=0.55, zorder=2)
        ax_a.text(v.mean_decision_worker_min + 0.30, j, f'{v.mean_decision_worker_min:.2f}',
                  va='center', ha='left', fontsize=9.4, color=BLACK)

        ax_b.plot([v.score_CI95_low, v.score_CI95_high], [j, j], color=col, lw=lw, zorder=2)
        for bx in (v.score_CI95_low, v.score_CI95_high):
            ax_b.plot([bx, bx], [j - 0.14, j + 0.14], color=col, lw=0.9, zorder=2)
        ax_b.scatter(v.mean_score, j, color=col, s=46, marker=mk, edgecolor=BLACK, linewidth=0.55, zorder=3)

        g_lo, g_hi = v.gain_CI95_low * 1000, v.gain_CI95_high * 1000
        ax_c.plot([g_lo, g_hi], [j, j], color=col, lw=lw, zorder=2)
        if g_hi > g_lo:
            for bx in (g_lo, g_hi):
                ax_c.plot([bx, bx], [j - 0.14, j + 0.14], color=col, lw=0.9, zorder=2)
        ax_c.scatter(v.mean_gain_vs_Fast2 * 1000, j, color=col, s=46, marker=mk, edgecolor=BLACK, linewidth=0.55, zorder=3)

    for ax in (ax_a, ax_b, ax_c):
        ax.set_ylim(7.6, -0.6)
        ax.set_yticks(range(8))
    ax_a.set_yticklabels(ylabels)
    ax_b.set_yticklabels([]); ax_c.set_yticklabels([])
    ax_a.set_xlabel('Decision cost\n(worker-min)'); ax_a.set_xlim(0, 13.0); ax_a.set_xticks([0, 5, 10])
    ax_b.set_xlabel(r'Mean held-out $H$'); ax_b.set_xlim(0.0, 0.084); ax_b.set_xticks([0, 0.04, 0.08])
    ax_c.set_xlabel(r'Gain vs. Fast2 ($\times 10^{-3}$)'); ax_c.set_xlim(-5.5, 10.8); ax_c.set_xticks([-5, 0, 5, 10])

    # Panel D
    theme_bw(ax_d, 'x')
    panel_letter(ax_d, 'D', x=-0.10, y=1.06)
    ax_d.axvline(0, color=GRAY, lw=0.95, ls='--', zorder=1)
    lo_d, hi_d, mn_d = near_cost['CI95_low'] * 1000, near_cost['CI95_high'] * 1000, near_cost['mean'] * 1000
    ax_d.plot([lo_d, hi_d], [0, 0], color=PURPLE, lw=2.2, zorder=3)
    for bx in (lo_d, hi_d):
        ax_d.plot([bx, bx], [-0.16, 0.16], color=PURPLE, lw=1.1, zorder=3)
    ax_d.scatter(mn_d, 0, color=PURPLE, marker='D', s=62, edgecolor=BLACK, linewidth=0.7, zorder=4)
    ax_d.set_xlim(-1.4, 9.6); ax_d.set_ylim(-0.68, 0.85)
    ax_d.set_xticks([0, 2, 4, 6, 8])
    ax_d.set_yticks([0], ['Top2Ref2\n− Fast3*'])
    ax_d.set_xlabel(r'Held-out $\Delta H$ ($\times 10^{-3}$); pointwise 95% CI', labelpad=4)
    ax_d.text(0.985, 0.88,
              r'+3.70 [−0.39, 8.78] ($\times 10^{-3}$); 3.88 vs. 3.83 worker-min (+1.27%)',
              transform=ax_d.transAxes, ha='right', va='top', fontsize=9.6, color=BLACK)

    return save_figure(fig, 'Figure_3')


# ==============================================================================
# FIGURE 4 — Pure white theme_bw 3-panel A-C (10.0-11.5 pt Arial at 1:1 scale)
# ==============================================================================
def build_figure_4():
    fig = plt.figure(figsize=(FIG_W_IN, 4.65))

    leg_top = [
        Line2D([], [], color=PURPLE, marker='D', lw=2.0, ms=6.2, markeredgecolor=BLACK, markeredgewidth=0.5, label='Top2Ref2 − Fast2'),
        Line2D([], [], color=BLUE,   marker='o', lw=2.0, ms=6.2, markeredgecolor=BLACK, markeredgewidth=0.5, label='Fast4 − Top2Ref2'),
        Line2D([], [], color=GRAY,   lw=1.1, label='Thin: 97.5% CI (orig.)'),
    ]
    fig.legend(handles=leg_top, loc='upper right', bbox_to_anchor=(0.985, 0.992),
               ncol=3, frameon=False, fontsize=9.8, handletextpad=0.35, columnspacing=0.85)

    ax_a = fig.add_axes([0.130, 0.255, 0.175, 0.600])
    ax_b = fig.add_axes([0.495, 0.255, 0.210, 0.600])
    ax_c = fig.add_axes([0.735, 0.255, 0.245, 0.600])

    # Panel A
    theme_bw(ax_a, 'x')
    panel_letter(ax_a, 'A', x=-0.52, y=1.03)
    policies = ['Fast2', 'Top2Ref2', 'Fast4']
    for method, offset, col in [('common50_normalized_mean', -0.17, BLUE), ('common50_mean_log', 0.17, ORANGE)]:
        for i, pol in enumerate(policies):
            val = int(meas_agree[(meas_agree.method == method) & (meas_agree.policy == pol)]['sum'].iloc[0])
            ax_a.barh(i + offset, val, height=0.28, color=col, alpha=0.85, edgecolor=DARK, linewidth=0.55, zorder=2)
            ax_a.text(val + 0.8, i + offset, f'{val}/24', va='center', ha='left', fontsize=9.4, color=BLACK)
    ax_a.set_yticks(range(3), policies)
    ax_a.set_ylim(2.55, -0.55)
    ax_a.set_xlim(0, 36.5)
    ax_a.set_xticks([0, 12, 24])
    ax_a.set_xlabel('Matching choices\n(n/24)')
    leg_a = [
        Patch(facecolor=BLUE,   edgecolor=DARK, lw=0.55, alpha=0.85, label='Normalized means'),
        Patch(facecolor=ORANGE, edgecolor=DARK, lw=0.55, alpha=0.85, label='Mean log ratio'),
    ]
    ax_a.legend(handles=leg_a, loc='upper left', bbox_to_anchor=(-0.55, -0.25),
                frameon=False, fontsize=9.8, handlelength=1.2, ncol=2, columnspacing=0.9)

    endpoints = ['spectral', 'common50_global', 'common50_normalized_mean', 'common50_mean_log']
    ep_labels = [
        'Original\npooled',
        'Common 50-s\npooled',
        'Common 50-s\nnormalized',
        'Common 50-s\nmean log',
    ]

    # Panel B
    theme_bw(ax_b, 'x')
    panel_letter(ax_b, 'B', x=-0.30, y=1.03)
    ax_b.axvline(0, color=GRAY, ls='--', lw=0.9, zorder=1)
    ax_b.axhline(0.5, color=BORDER, ls=':', lw=0.85, zorder=1)
    for i, ep in enumerate(endpoints):
        for contrast, off, col, mk in [('refinement_minus_fast2', -0.16, PURPLE, 'D'), ('fast4_minus_refinement', 0.16, BLUE, 'o')]:
            r = meas_contrasts[(meas_contrasts.endpoint == ep) & (meas_contrasts.contrast == contrast)].iloc[0]
            mn, lo, hi = r['mean'] * 1000, r['CI95_low'] * 1000, r['CI95_high'] * 1000
            if ep == 'spectral':
                ax_b.plot([r['CI97_5_low'] * 1000, r['CI97_5_high'] * 1000], [i + off, i + off], color=col, lw=1.05, zorder=3)
            ax_b.plot([lo, hi], [i + off, i + off], color=col, lw=2.1, zorder=4)
            if hi > lo:
                for bx in (lo, hi):
                    ax_b.plot([bx, bx], [i + off - 0.08, i + off + 0.08], color=col, lw=0.9, zorder=4)
            ax_b.scatter(mn, i + off, color=col, marker=mk, s=40, edgecolor=BLACK, linewidth=0.5, zorder=5)
    ax_b.set_yticks(range(4), ep_labels)
    ax_b.set_ylim(3.55, -0.55)
    ax_b.set_xlim(-9.5, 13.8)
    ax_b.set_xticks([-5, 0, 5, 10])
    ax_b.set_xlabel(r'Own objective ($\times 10^{-3}$)')

    # Panel C
    theme_bw(ax_c, 'x')
    panel_letter(ax_c, 'C', x=-0.10, y=1.03)
    ax_c.axvline(0, color=GRAY, ls='--', lw=0.9, zorder=1)
    ax_c.axhline(0.5, color=BORDER, ls=':', lw=0.85, zorder=1)
    for i, ep in enumerate(endpoints):
        for contrast, off, col, mk in [('refinement_minus_fast2', -0.16, PURPLE, 'D'), ('fast4_minus_refinement', 0.16, BLUE, 'o')]:
            r = cross_meas[(cross_meas.selection_definition == ep) &
                           (cross_meas.evaluation_definition == 'spectral') &
                           (cross_meas.contrast == contrast)].iloc[0]
            mn, lo, hi = r['mean'] * 1000, r['CI95_low'] * 1000, r['CI95_high'] * 1000
            if ep == 'spectral':
                r0 = meas_contrasts[(meas_contrasts.endpoint == 'spectral') & (meas_contrasts.contrast == contrast)].iloc[0]
                ax_c.plot([r0['CI97_5_low'] * 1000, r0['CI97_5_high'] * 1000], [i + off, i + off], color=col, lw=1.05, zorder=3)
            ax_c.plot([lo, hi], [i + off, i + off], color=col, lw=2.1, zorder=4)
            if hi > lo:
                for bx in (lo, hi):
                    ax_c.plot([bx, bx], [i + off - 0.08, i + off + 0.08], color=col, lw=0.9, zorder=4)
            ax_c.scatter(mn, i + off, color=col, marker=mk, s=40, edgecolor=BLACK, linewidth=0.5, zorder=5)
            if contrast == 'refinement_minus_fast2':
                lbl_s = f'+{mn:.2f}' if mn > 0 else ('0.00' if abs(mn) < 1e-9 else f'−{abs(mn):.2f}')
                ax_c.text(19.6, i + off, lbl_s, ha='right', va='center', fontsize=9.4,
                          color=RED if mn < 0 else BLACK)
    ax_c.set_yticks(range(4), [])
    ax_c.set_ylim(3.55, -0.55)
    ax_c.set_xlim(-7.2, 20.6)
    ax_c.set_xticks([-5, 0, 5, 10])
    ax_c.set_xlabel(r'Original $\Delta H$ ($\times 10^{-3}$)')

    return save_figure(fig, 'Figure_4')


# ==============================================================================
# FIGURE 5 — Pure white theme_bw 2x2 A-D (NO Panel A sub-note, 10-11.5 pt Arial)
# ==============================================================================
def build_figure_5():
    order = ['HC:0', 'HC:2', 'MCI:0', 'MCI:1', 'mild_AD:0', 'mild_AD:1', 'moderate_AD:0', 'moderate_AD:1']
    d = struct_cases[(struct_cases.endpoint == 'spectral') & (struct_cases.contrast == 'refinement_minus_fast2')]
    a = d[d.condition == 'original'].set_index('person').loc[order]
    b = d[d.condition == 'mixed'].set_index('person').loc[order]

    FIG_H_IN = 5.72
    fig = plt.figure(figsize=(FIG_W_IN, FIG_H_IN))

    # Panel A: Real 76x76 matrices (exact square aspect = w * (FIG_W_IN / FIG_H_IN))
    m_w = 0.156
    m_h = m_w * (FIG_W_IN / FIG_H_IN)
    m_y = 0.675
    ax_m1 = fig.add_axes([0.075, m_y, m_w, m_h])
    ax_m2 = fig.add_axes([0.264, m_y, m_w, m_h])
    ax_cb = fig.add_axes([0.436, m_y, 0.015, m_h])

    ax_m1.imshow(base_sc, vmin=0, vmax=1, cmap='viridis', origin='lower', interpolation='nearest')
    im2 = ax_m2.imshow(mixed_sc, vmin=0, vmax=1, cmap='viridis', origin='lower', interpolation='nearest')
    for ax_m, st in [(ax_m1, 'Original (M)'), (ax_m2, r'Mixture ($\mathrm{M_{alt}}$)')]:
        ax_m.set_xticks([0, 37, 75], ['1', '38', '76'])
        ax_m.set_yticks([0, 37, 75], ['1', '38', '76'])
        ax_m.set_xlabel('Node', fontsize=10.5, labelpad=2)
        ax_m.set_title(st, fontsize=10.5, pad=4, color=BLACK)
        for sp in ax_m.spines.values():
            sp.set_visible(True); sp.set_edgecolor(DARK); sp.set_linewidth(0.75)
    ax_m1.set_ylabel('Node', fontsize=10.5, labelpad=2)
    ax_m2.set_yticklabels([])
    cb = fig.colorbar(im2, cax=ax_cb)
    cb.set_label('Weight', fontsize=10.2, labelpad=3)
    cb.ax.tick_params(labelsize=9.6)
    cb.outline.set_linewidth(0.6)

    fig.text(0.022, 0.922, 'A', fontweight='bold', fontsize=15.0, color=BLACK, va='bottom')

    # Panel B
    ax_b = fig.add_axes([0.675, 0.610, 0.305, 0.305])
    theme_bw(ax_b, 'x')
    panel_letter(ax_b, 'B', x=-0.40, y=1.03)
    ax_b.axvline(0, color=GRAY, ls='--', lw=0.9, zorder=1)
    for i in range(8):
        v_o, v_m = a['mean'].iloc[i] * 1000, b['mean'].iloc[i] * 1000
        if abs(v_o - v_m) > 1e-6:
            ax_b.plot([v_o, v_m], [i, i], color=DARK, lw=1.4, zorder=2)
    ax_b.scatter(a['mean'] * 1000, np.arange(8), s=56, marker='o', facecolor='white',
                 edgecolor=BLUE, linewidth=1.35, label='Original', zorder=3)
    ax_b.scatter(b['mean'] * 1000, np.arange(8), s=40, marker='D', color=PURPLE,
                 edgecolor=BLACK, linewidth=0.5, label='Mixture', zorder=4)
    ax_b.text(14.5, 3.0, '+12.5', va='center', ha='left', fontsize=9.6, color=BLACK)
    ax_b.text(18.5, 4.58, '+34.2 → 0', va='center', ha='center', fontsize=9.4, color=BLACK)
    ax_b.set_yticks(range(8), [lbl.replace('_', ' ') for lbl in order])
    ax_b.tick_params(axis='y', labelsize=9.8)
    ax_b.set_ylim(7.6, -0.6)
    ax_b.set_xlim(-2.5, 39.5)
    ax_b.set_xticks([0, 10, 20, 30])
    ax_b.set_xlabel(r'Top2Ref2 − Fast2 ($\times 10^{-3}$)')
    ax_b.legend(frameon=False, fontsize=9.8, loc='upper right', handletextpad=0.3)

    # Panel C
    ax_c = fig.add_axes([0.240, 0.145, 0.270, 0.320])
    theme_bw(ax_c, 'x')
    panel_letter(ax_c, 'C', x=-0.80, y=1.03)
    ax_c.axvline(0, color=GRAY, ls='--', lw=0.9, zorder=1)
    ax_c.axhline(1.5, color=BORDER, ls=':', lw=0.85, zorder=1)
    c_labels = []
    for i, r in enumerate(struct_summary):
        mn = r['mean'] * 1000
        lo95, hi95 = np.asarray(r['CI95']) * 1000
        lo98, hi98 = np.asarray(r['CI98_75_four_contrasts']) * 1000
        nl, nh = np.asarray(r['nested_CI98_75']) * 1000
        ax_c.plot([lo98, hi98], [i - 0.14, i - 0.14], color=PURPLE, lw=1.05, zorder=3)
        ax_c.plot([lo95, hi95], [i - 0.14, i - 0.14], color=PURPLE, lw=2.8, solid_capstyle='butt', zorder=4)
        ax_c.scatter(mn, i - 0.14, color=PURPLE, marker='D', s=38, edgecolor=BLACK, linewidth=0.5, zorder=5)
        ax_c.plot([nl, nh], [i + 0.17, i + 0.17], color=BLUE, lw=1.25, zorder=3)
        for bx in (nl, nh):
            ax_c.plot([bx, bx], [i + 0.08, i + 0.26], color=BLUE, lw=0.9, zorder=3)
        ax_c.scatter(mn, i + 0.17, facecolor='white', edgecolor=BLUE, marker='o', s=36, linewidth=1.2, zorder=5)
        cname = 'Top2Ref2 − Fast2' if r['contrast'] == 'refinement_minus_fast2' else 'Fast4 − Top2Ref2'
        c_labels.append(cname + '\n' + ('(Mixture)' if r['condition'] == 'mixed' else '(Mix − orig.)'))
    ax_c.set_yticks(range(4), c_labels)
    ax_c.tick_params(axis='y', labelsize=9.8)
    ax_c.set_ylim(3.6, -0.58)
    ax_c.set_xlim(-15.5, 15.5)
    ax_c.set_xticks([-10, 0, 10])
    ax_c.set_xlabel(r'Mean contrast ($\times 10^{-3}$)')
    leg_c = [
        Line2D([], [], color=PURPLE, marker='D', lw=2.2, ms=6.0, markeredgecolor=BLACK, markeredgewidth=0.5, label='Case 95%/98.75%'),
        Line2D([], [], color=BLUE,   marker='o', mfc='white', lw=1.2, ms=6.0, label='Nested 98.75%'),
    ]
    ax_c.legend(handles=leg_c, frameon=False, fontsize=9.5, loc='upper center',
                bbox_to_anchor=(0.24, -0.24), ncol=2, handletextpad=0.35, columnspacing=0.8)

    # Panel D
    ax_d = fig.add_axes([0.675, 0.145, 0.305, 0.320])
    theme_bw(ax_d, 'y')
    panel_letter(ax_d, 'D', x=-0.40, y=1.03)
    for col_name, lbl, col, mk in [
        ('old_refinement_mean', 'Orig. Top2Ref2', PURPLE, 'D'),
        ('old_fast2_mean',      'Orig. Fast2',    ORANGE, 'o'),
    ]:
        vals = struct_sel[col_name].values * 1000
        ax_d.plot([0, 1], vals, marker=mk, color=col, ms=7.4, lw=2.1,
                  markeredgecolor=BLACK, markeredgewidth=0.6, label=lbl, zorder=4)
        for i, v_val in enumerate(vals):
            dy = 0.34 if (col_name == 'old_refinement_mean' and i == 0) or (col_name == 'old_fast2_mean' and i == 1) else -0.44
            s_lbl = f'−{abs(v_val):.3f}' if v_val < 0 else f'{v_val:.3f}'
            ax_d.text(i, v_val + dy, s_lbl, ha='center', va='center',
                      fontsize=9.6, color=BLACK)

    ax_d.text(0.05, 0.94, 'MCI:1 shortlist\nSwitches to Fast2\n(+0.38 → −2.56)',
              transform=ax_d.transAxes, ha='left', va='top', fontsize=9.4, color=DARK)
    ax_d.set_xticks([0, 1], ['0.25 ms', '0.125 ms'])
    ax_d.set_xlim(-0.34, 1.34)
    ax_d.set_ylim(-8.20, -3.50)
    ax_d.set_yticks([-8, -7, -6, -5, -4])
    ax_d.set_xlabel('Integration step')
    ax_d.set_ylabel(r'Selection mean $H$ ($\times 10^{-3}$)')
    ax_d.legend(frameon=False, fontsize=9.5, loc='upper center',
                bbox_to_anchor=(0.48, -0.24), ncol=2, handletextpad=0.35, columnspacing=0.8)

    return save_figure(fig, 'Figure_5')


qa_report = [fn() for fn in (build_figure_1, build_figure_2, build_figure_3, build_figure_4, build_figure_5)]
print(json.dumps(qa_report, indent=2))
