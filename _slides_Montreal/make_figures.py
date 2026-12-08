#!/usr/bin/env python3
"""
Figures drawn specifically for the slides (large fonts, landscape, sans-serif).
Figure sizes are the real size on the 160 x 90 mm slide, so font sizes are true.

  figures/fig_strength_vs_temperature.pdf  flexural strength vs temperature (slide "Ice Strength")
  figures/fig_strength_vs_time.pdf         reconstructed strength, May-June 2024 ("Thermal Weakening")
  figures/fig_temperature_profile.pdf      temperature profiles, 3 m ice ("Temperature Profile")
  figures/fig_timing.pdf                   drag, strength, fractured fraction ("Timing")
  figures/fig_points.pdf                   material points over a floe schematic ("Material Points")
  figures/mpm_points.tex                   point lists for the TikZ panels ("MPM Time Step")

The physics is not re-implemented here: the thermal solver and the strength
formulas are imported from _python_code (the same scripts that made the paper
figures), and the timing data is the CSV used for the paper's Fig. 13.
"""
import sys
import datetime
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.patches import Polygon
from matplotlib.path import Path as MPath

HERE = Path(__file__).resolve().parent
PY = HERE.parent / '_python_code'
OUT = HERE / 'figures'
sys.path.insert(0, str(PY))
sys.path.insert(0, str(PY / 'fig_thermal_profile'))
sys.path.insert(0, str(PY / 'fig_diagnostics'))

from solve_heat_equation_point import load_csv
import make_strength_figure as msf
import plot_region_diagnostics as prd

MM = 1 / 25.4
NAVY, TEAL, ACCENT, GREY = '#1F3A5F', '#2A7F8E', '#C8553D', '#6B7785'


def style(font=9):
    plt.rcParams.update(plt.rcParamsDefault)
    plt.rcParams['font.family'] = 'Liberation Sans'
    plt.rcParams['mathtext.fontset'] = 'dejavusans'
    plt.rcParams['font.size'] = font
    plt.rcParams['pdf.fonttype'] = 42
    plt.rcParams['axes.linewidth'] = 0.8


def clean(ax):
    ax.grid(alpha=0.3, lw=0.5)
    ax.tick_params(direction='in', top=True, right=True)


def strength_vs_temperature():
    style(10)
    T = np.linspace(-22, -1.0, 400)
    fig, ax = plt.subplots(figsize=(100 * MM, 72 * MM))
    for S, c, lw in ((4, GREY, 1.2), (6, ACCENT, 2.4), (8, GREY, 1.2)):
        vb = msf.brine_volume_frankenstein_garner(T, S)
        ax.plot(T, msf.flexural_strength_timco_obrien(vb), color=c, lw=lw)
    for S, dy, va in ((4, 0.025, 'bottom'), (6, 0.0, 'center'), (8, -0.03, 'top')):
        vb = msf.brine_volume_frankenstein_garner(-20.3, S)
        y = msf.flexural_strength_timco_obrien(vb)
        kw = dict(color=ACCENT, fontweight='bold', bbox=dict(facecolor='white', edgecolor='none', pad=1.5)) if S == 6 else dict(color=GREY)
        ax.text(-20.3 if S != 6 else -17.5, y + dy if S != 6 else msf.flexural_strength_timco_obrien(msf.brine_volume_frankenstein_garner(-17.5, 6)),
                f'S = {S} ppt', va=va, ha='left' if S != 6 else 'center', **kw)
    ax.set_xlabel('Ice temperature (°C)')
    ax.set_ylabel('Flexural strength (MPa)')
    ax.set_xlim(-22, 0)
    ax.set_ylim(0, 1.1)
    clean(ax)
    fig.tight_layout(pad=0.3)
    fig.savefig(OUT / 'fig_strength_vs_temperature.pdf')
    plt.close(fig)


def strength_vs_time():
    timestamps, temps = load_csv(msf.CSV_PATH)
    dates = msf.to_datetimes(timestamps)
    thin = msf.strength_series(timestamps, temps, msf.H_THIN, msf.ICE_SALINITY)
    thick = msf.strength_series(timestamps, temps, msf.H_THICK, msf.ICE_SALINITY)
    style(10)
    fig, ax = plt.subplots(figsize=(104 * MM, 72 * MM))
    ax.plot(dates, thin * 1e3, color=ACCENT, lw=1.8, label=f'ice thickness {msf.H_THIN:g} m')
    ax.plot(dates, thick * 1e3, color=NAVY, lw=1.8, label=f'ice thickness {msf.H_THICK:g} m')
    breakup = datetime.datetime(2024, 6, 10, tzinfo=datetime.timezone.utc)
    ax.axvline(breakup, color='black', lw=1.0, ls='--')
    ax.text(breakup, 585, ' breakup,\n June 10', va='top', ha='left')
    ax.set_ylabel('Flexural strength (kPa)')
    ax.set_ylim(0, 600)
    ax.xaxis.set_major_locator(mdates.DayLocator(bymonthday=(1, 15)))
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %d'))
    ax.legend(loc='lower left', frameon=False)
    clean(ax)
    fig.tight_layout(pad=0.3)
    fig.savefig(OUT / 'fig_strength_vs_time.pdf')
    plt.close(fig)


def temperature_profile():
    """Fig. 3b of the paper in slide style: vertical profiles for H = 3 m at four dates."""
    import make_thermal_figure as mtf
    from solve_heat_equation_point import solve_amplitudes, reconstruct_profile
    timestamps, temps = load_csv(mtf.CSV_PATH)
    Ts, A = solve_amplitudes(timestamps, temps, mtf.H_PROFILE, mtf.N_MODES, mtf.KAPPA_ICE)
    z = np.linspace(0.0, mtf.H_PROFILE, 101)
    labels = ('May 1', 'June 1', 'June 10 (breakup)', 'June 20')
    style(10)
    fig, ax = plt.subplots(figsize=(96 * MM, 74 * MM))
    for k, date_str in enumerate(mtf.PROFILE_DATES):
        i = mtf.nearest_index(timestamps, date_str)
        ax.plot(reconstruct_profile(z, Ts[i], A[i, :], mtf.H_PROFILE, mtf.T_BOTTOM), z,
                color=mtf.PROFILE_COLORS[k], lw=2.6 if k == 2 else 1.8, label=labels[k])
    ax.axvline(mtf.T_BOTTOM, color=NAVY, ls=':', lw=1.0)
    ax.set_xlabel('Temperature (°C)')
    ax.set_ylabel('Depth below the surface (m)')
    ax.set_ylim(mtf.H_PROFILE, 0)
    ax.legend(loc='lower left', frameon=False)
    clean(ax)
    fig.tight_layout(pad=0.3)
    fig.savefig(OUT / 'fig_temperature_profile.pdf')
    plt.close(fig)


def timing():
    # CSV of the paper's Fig. 13: transition 23:35 Jun 9 -> 04:05 Jun 10, 3.0% -> 15.6%
    d = prd.load_csv(PY / 'fig_diagnostics' / 'region_diagnostics_20k_Wisteria.csv')
    dates = prd.to_datetimes(d[:, prd.COL_EPOCH])
    frac = d[:, prd.COL_FRACTURED_FRACTION] * 100
    win = prd.find_transition_window(d[:, prd.COL_EPOCH], frac)
    style(9)
    fig, axs = plt.subplots(3, 1, figsize=(146 * MM, 74 * MM), sharex=True,
                            gridspec_kw=dict(height_ratios=(1.15, 1, 1)))
    for ax in axs:
        ax.axvspan(dates[0], dates[win[0]], color=prd.COLOR_INTACT, zorder=0)
        ax.axvspan(dates[win[0]], dates[win[1]], color='#f4a6a6', zorder=0)
        ax.axvspan(dates[win[1]], dates[-1], color=prd.COLOR_FRAGMENTED, zorder=0)
        clean(ax)
        ax.set_xlim(dates[0], dates[-1])
    a, b, c = axs
    a.plot(dates, d[:, prd.COL_CURRENT_DRAG_MEAN], color=prd.COLOR_CURRENT, lw=1.0, label='ocean current')
    a.plot(dates, d[:, prd.COL_WIND_DRAG_MEAN], color=prd.COLOR_WIND, lw=1.8, label='wind')
    a.set_ylabel('Drag stress (Pa)')
    a.set_ylim(0, 0.95)
    a.legend(loc='upper right', ncol=2, frameon=True, framealpha=0.9, borderpad=0.3)
    b.plot(dates, d[:, prd.COL_ICE_STRENGTH_MEAN] / 1e3, color='black', lw=1.8)
    b.set_ylabel('Strength (kPa)')
    b.set_ylim(50, 270)
    c.plot(dates, frac, color=prd.COLOR_FRACTURED, lw=1.8)
    c.set_ylabel('Fractured (%)')
    c.set_ylim(0, 45)
    c.text(0.14, 0.80, 'intact', transform=c.transAxes, ha='center', style='italic', color='#333333')
    c.text(0.65, 0.30, 'fractured', transform=c.transAxes, ha='center', style='italic', color='#333333')
    c.xaxis.set_major_locator(mdates.DayLocator(interval=2))
    c.xaxis.set_major_formatter(mdates.DateFormatter('%b %d'))
    fig.align_ylabels(axs)
    fig.tight_layout(pad=0.3, h_pad=0.4)
    fig.savefig(OUT / 'fig_timing.pdf')
    plt.close(fig)


def points():
    """Two solid floes, a band of crushed ice between them, an opening of water.
    One grid cell is 50 m. Point positions: figures/points_9x9.csv, made by
    poisson_points.cpp with the project's poisson_disk_sampling.h (5 points per cell)."""
    style(9)
    nx, ny = 9, 9
    fig, ax = plt.subplots(figsize=(77 * MM, 77 * MM))
    ax.set_xlim(0, nx)
    ax.set_ylim(0, ny)
    ax.set_aspect('equal')
    ax.axis('off')
    water = '#0B2A4A'
    ax.add_patch(Polygon([(0, 0), (nx, 0), (nx, ny), (0, ny)], color=water, zorder=0))
    left = [(5.2, 0), (4.3, 1.9), (3.6, 3.7), (2.5, 5.6), (1.7, 7.6), (1.2, 9)]
    right = [(6.9, 0), (6.4, 1.6), (5.6, 3.5), (5.1, 5.2), (3.9, 6.6), (3.3, 8), (2.9, 9)]
    floe_a = [(0, 0)] + left + [(0, 9)]
    floe_b = [(9, 0)] + right + [(9, 9)]
    band = left + right[::-1]
    opening = [(4.25, 4.55), (4.75, 4.2), (5.0, 5.0), (4.2, 6.1), (3.3, 7.3), (2.85, 7.1), (3.45, 5.7)]
    ax.add_patch(Polygon(band, color='#E6D9A8', zorder=1))
    ax.add_patch(Polygon(opening, color=water, zorder=2))
    for f in (floe_a, floe_b):
        ax.add_patch(Polygon(f, facecolor='#E9F1F6', edgecolor='#8FA3B3', lw=0.8, zorder=3))
    for i in range(nx + 1):
        ax.plot([i, i], [0, ny], color='#7A8794', lw=0.35, zorder=4)
    for j in range(ny + 1):
        ax.plot([0, nx], [j, j], color='#7A8794', lw=0.35, zorder=4)
    pts = np.loadtxt(OUT / 'points_9x9.csv', delimiter=',')
    solid = MPath(floe_a).contains_points(pts) | MPath(floe_b).contains_points(pts)
    gran = ~solid & ~MPath(opening).contains_points(pts)
    ax.scatter(*pts[solid].T, s=7, color=NAVY, zorder=5, linewidths=0)
    ax.scatter(*pts[gran].T, s=7, color=ACCENT, zorder=5, linewidths=0)
    ax.plot([7.0, 8.0], [0.42, 0.42], color='black', lw=1.6, zorder=6)
    ax.text(7.5, 0.52, '50 m', ha='center', va='bottom', zorder=6, fontsize=9,
            bbox=dict(facecolor='white', edgecolor='none', pad=1.2, alpha=0.9))
    fig.subplots_adjust(0, 0, 1, 1)
    fig.savefig(OUT / 'fig_points.pdf')
    plt.close(fig)


def mpm_points_tex():
    """Point list for the TikZ panels of the 'MPM Time Step' slide (4 x 4 cells),
    from figures/points_4x4.csv. \\ptsIn: within 1.5 cells of the centre node (2,2)."""
    pts = np.loadtxt(OUT / 'points_4x4.csv', delimiter=',')
    inside = (np.abs(pts[:, 0] - 2) < 1.5) & (np.abs(pts[:, 1] - 2) < 1.5)
    fmt = lambda a: ','.join(f'{x:.3f}/{y:.3f}' for x, y in a)
    # the point followed in panel 3: the one closest to (2.3, 1.7)
    k = np.argmin(np.hypot(pts[:, 0] - 2.3, pts[:, 1] - 1.7))
    rest = np.delete(pts, k, axis=0)
    (OUT / 'mpm_points.tex').write_text(
        '\\def\\ptsIn{%s}\n\\def\\ptsOut{%s}\n\\def\\ptsRest{%s}\n\\def\\ptOneX{%.3f}\\def\\ptOneY{%.3f}\n'
        % (fmt(pts[inside]), fmt(pts[~inside]), fmt(rest), pts[k, 0], pts[k, 1]))


if __name__ == '__main__':
    strength_vs_temperature()
    strength_vs_time()
    temperature_profile()
    timing()
    points()
    mpm_points_tex()
    print('wrote figures to', OUT)
