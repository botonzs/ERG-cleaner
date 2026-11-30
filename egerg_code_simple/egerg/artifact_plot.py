"""Picture of the rhythm- and dip-aware artifact detection.

Rows: the residual over a stretch with the masked dips and artifacts; the artifact score against
its threshold; the score over the whole recording; and, side by side, the dip shape check, the
clock-locked average with and without masking (and with robust z's rejections), and how much data
each approach leaves out. Used by the app's "Artifacts" tab.
"""

import numpy as np
from matplotlib.collections import LineCollection

import outliers
from residual_artifacts import cycle_view, masked_average

LABELS = {
    'en': {
        'title': 'Artifact detection on the residual (recording - stimulus part - rhythm)',
        'r1': 'residual over {secs:.0f} s (orange: dips, masked as a known event; red: artifacts)',
        'residual': 'residual', 'dip': 'dip', 'artifact': 'artifact',
        'r2': 'artifact score (largest robust z of excursion, jump/{j:g}, signal loss)',
        'threshold': 'threshold', 'r3': 'whole recording: largest score per 50 ms (shading: stretch above)',
        'd': 'dip shape check: {n} candidates, median match {m:.2f}',
        'accepted': 'accepted', 'rejected': 'not accepted', 'template': 'template',
        'avg': 'clock-locked average', 'unmasked': 'all samples', 'masked': 'dips and artifacts masked',
        'rz': 'robust z rejections removed', 'floor': 'noise floor',
        'cost': 'data left out (%)', 'cost_labels': ['dips', 'artifacts', 'robust z', 'Isol. Forest'],
        'cost_note': 'samples masked vs whole cycles rejected',
        's': 's', 'ms': 'ms', 'uv': 'µV', 'z': 'z',
    },
    'hu': {
        'title': 'Műtermék-detektálás a maradékon (felvétel - ingerhez kötött rész - ritmus)',
        'r1': 'a maradék {secs:.0f} s-on (narancs: kimaszkolt hullámvölgy, piros: műtermék)',
        'residual': 'maradék', 'dip': 'hullámvölgy', 'artifact': 'műtermék',
        'r2': 'műtermék-pontszám (a kitérés, az ugrás/{j:g} és a jelkiesés robusztus z-jének maximuma)',
        'threshold': 'küszöb', 'r3': 'a teljes felvétel: legnagyobb pontszám 50 ms-onként (sáv: a fenti szakasz)',
        'd': 'a hullámvölgyek alakja: {n} jelölt, medián egyezés {m:.2f}',
        'accepted': 'elfogadott', 'rejected': 'nem elfogadott', 'template': 'sablon',
        'avg': 'az ingerórához kötött átlag', 'unmasked': 'minden minta',
        'masked': 'hullámvölgyek és műtermékek kimaszkolva', 'rz': 'robusztus z szerint elvetett ciklusok nélkül',
        'floor': 'zajszint',
        'cost': 'kihagyott adat (%)', 'cost_labels': ['hullámvölgy', 'műtermék', 'robusztus z', 'Isol. Forest'],
        'cost_note': 'kimaszkolt minták, illetve elvetett teljes ciklusok',
        's': 's', 'ms': 'ms', 'uv': 'µV', 'z': 'z',
    },
}

GREY, ORANGE, RED, BLUE = '0.55', '#e08a2c', '#c0392b', '#1f4fd8'


def _spans(ax, mask, t0, fs, colour, alpha):
    edges = np.flatnonzero(np.diff(np.r_[0, mask.astype(int), 0]))
    for a, b in zip(edges[::2], edges[1::2]):
        ax.axvspan(t0 + a / fs, t0 + b / fs, color=colour, alpha=alpha, lw=0)


def draw_artifacts(fig, parts, art, fs, start_s=None, seconds=3.0, lang='en'):
    """Draws the artifact picture on 'fig'. 'art' is residual_artifacts.detect_artifacts()'s result."""
    from residual_artifacts import JUMP_STRICTNESS
    L = LABELS[lang]
    fig.clear()
    grid = fig.add_gridspec(4, 3, height_ratios=[1, 0.8, 0.7, 1.2], hspace=0.6, wspace=0.28)
    ax_res = fig.add_subplot(grid[0, :])
    ax_z = fig.add_subplot(grid[1, :], sharex=ax_res)
    ax_all = fig.add_subplot(grid[2, :])
    ax_dip = fig.add_subplot(grid[3, 0])
    ax_avg = fig.add_subplot(grid[3, 1])
    ax_cost = fig.add_subplot(grid[3, 2])
    uv = 1e6
    n = len(art.residual)

    if start_s is None:
        # start at the most prominent artifact if there is one, else a quarter of the way in
        if art.artifact_mask.any():
            start_s = max(np.argmax(np.where(art.artifact_mask, art.score, 0)) / fs - seconds / 2, 0)
        else:
            start_s = 0.25 * n / fs
    start = int(min(max(start_s, 0.0), max(n / fs - seconds, 0.0)) * fs)
    stop = min(start + int(seconds * fs), n)
    t = np.arange(start, stop) / fs

    ax = ax_res
    ax.plot(t, art.residual[start:stop] * uv, color=GREY, lw=0.7)
    _spans(ax, art.dip_mask[start:stop], t[0], fs, ORANGE, 0.35)
    _spans(ax, (art.artifact_mask & ~art.dip_mask)[start:stop], t[0], fs, RED, 0.3)
    shown = art.dips[(art.dips >= start) & (art.dips < stop)]
    ax.plot(shown / fs, art.residual[shown] * uv, 'v', color=ORANGE, ms=5, label=L['dip'])
    ax.axvspan(0, 0, color=RED, alpha=0.3, label=L['artifact'])
    ax.set_title(L['r1'].format(secs=seconds), fontsize=9, loc='left')
    ax.set_ylabel(L['uv'], fontsize=8)
    ax.legend(fontsize=7, loc='upper right')
    ax.tick_params(labelbottom=False)

    ax = ax_z
    cap = 3 * art.threshold
    ax.plot(t, np.minimum(art.score[start:stop], cap), color='0.3', lw=0.7)
    ax.axhline(art.threshold, color=RED, ls='--', lw=1, label=L['threshold'])
    _spans(ax, art.dip_mask[start:stop], t[0], fs, ORANGE, 0.35)
    _spans(ax, (art.artifact_mask & ~art.dip_mask)[start:stop], t[0], fs, RED, 0.3)
    ax.set_ylim(0, cap * 1.05)
    ax.set_title(L['r2'].format(j=JUMP_STRICTNESS), fontsize=9, loc='left')
    ax.set_ylabel(L['z'], fontsize=8)
    ax.set_xlabel(L['s'], fontsize=8)
    ax.legend(fontsize=7, loc='upper right')
    for a in (ax_res, ax_z):
        a.set_xlim(t[0], t[-1])

    ax = ax_all
    block = max(int(0.05 * fs), 1)
    m = n // block
    env = art.score[:m * block].reshape(m, block).max(axis=1)
    tb = (np.arange(m) + 0.5) * block / fs
    ax.plot(tb, np.minimum(env, cap), color='0.3', lw=0.6)
    ax.axhline(art.threshold, color=RED, ls='--', lw=1)
    dip_b = art.dip_mask[:m * block].reshape(m, block).any(axis=1)
    art_b = (art.artifact_mask & ~art.dip_mask)[:m * block].reshape(m, block).any(axis=1)
    ax.plot(tb[dip_b], np.full(dip_b.sum(), cap * 0.98), '|', color=ORANGE, ms=6)
    ax.plot(tb[art_b], np.full(art_b.sum(), cap * 0.9), '|', color=RED, ms=6)
    ax.axvspan(start / fs, stop / fs, color='0.85', zorder=0)
    ax.set_ylim(0, cap * 1.05)
    ax.set_xlim(0, n / fs)
    ax.set_title(L['r3'], fontsize=9, loc='left')
    ax.set_xlabel(L['s'], fontsize=8)
    ax.set_ylabel(L['z'], fontsize=8)

    # dip shape check
    ax = ax_dip
    half = art.dip_half
    tt = (np.arange(-half, half + 1)) / fs * 1000
    from scipy.signal import butter, sosfiltfilt
    sharp = sosfiltfilt(butter(4, 15, btype='high', fs=fs, output='sos'), art.residual)
    accepted = set(art.dips.tolist())
    acc, rej = [], []
    for c in art.dip_candidates:
        seg = np.column_stack([tt, sharp[c - half:c + half + 1] * uv])
        (acc if c in accepted else rej).append(seg)
    if rej:
        ax.add_collection(LineCollection(rej, colors='0.75', linewidths=0.6))
    if acc:
        ax.add_collection(LineCollection(acc, colors=ORANGE, linewidths=0.5, alpha=0.5))
    # one template per accepted class (dips, and peaks if those are tied to the rhythm too)
    labelled = False
    for sign in (-1, 1):
        members = [s[:, 1] for s in acc if np.sign(s[half, 1]) == sign]
        if len(members) >= 3:
            ax.plot(tt, np.median(members, axis=0), color='k', lw=1.8,
                    label=None if labelled else L['template'])
            labelled = True
    ax.plot([], [], color=ORANGE, label=L['accepted'])
    ax.plot([], [], color='0.75', label=L['rejected'])
    ax.autoscale_view()
    ax.set_title(L['d'].format(n=len(art.dip_candidates), m=art.dip_consistency), fontsize=9)
    ax.set_xlabel(L['ms'], fontsize=8)
    ax.set_ylabel(L['uv'], fontsize=8)
    ax.legend(fontsize=7)

    # clock-locked average with and without masking
    ax = ax_avg
    cycles = cycle_view(parts['cleaned'])
    ms = np.arange(cycles.shape[0]) / fs * 1000
    full = cycles.mean(axis=1)
    masked, _ = masked_average(cycles, cycle_view(art.mask))
    kept = ~outliers.detect(cycles, 'robust_z').mask
    rz = cycles[:, kept].mean(axis=1)
    rng = np.random.default_rng(0)
    flips = [(cycles * np.where(rng.random(cycles.shape[1]) < .5, 1, -1)).mean(axis=1) for _ in range(20)]
    floor = np.sqrt(np.mean(np.square(flips), axis=0)) * uv
    ax.fill_between(ms, -floor, floor, color='0.88', label=L['floor'])
    ax.plot(ms, (full - full.mean()) * uv, color=GREY, lw=1.0, label=L['unmasked'])
    ax.plot(ms, (rz - rz.mean()) * uv, color='#2a9d3c', lw=1.0, ls='--', label=L['rz'])
    ax.plot(ms, (masked - np.nanmean(masked)) * uv, color=BLUE, lw=1.6, label=L['masked'])
    ax.set_title(L['avg'], fontsize=9)
    ax.set_xlabel(L['ms'], fontsize=8)
    ax.legend(fontsize=6)

    # how much data each approach leaves out
    ax = ax_cost
    values = [100 * art.dip_mask.mean(), 100 * (art.artifact_mask & ~art.dip_mask).mean(),
              100 * outliers.detect(cycles, 'robust_z').mask.mean(),
              100 * outliers.detect(cycles, 'isolation_forest').mask.mean()]
    bars = ax.bar(range(4), values, color=[ORANGE, RED, '0.6', '0.6'])
    for b, v in zip(bars, values):
        ax.text(b.get_x() + b.get_width() / 2, v, f'{v:.1f}', ha='center', va='bottom', fontsize=7)
    ax.set_xticks(range(4), L['cost_labels'], fontsize=7)
    ax.set_ylabel(L['cost'], fontsize=8)
    ax.set_title(L['cost_note'], fontsize=9)

    for a in (ax_res, ax_z, ax_all, ax_dip, ax_avg, ax_cost):
        a.grid(alpha=0.3)
        a.tick_params(labelsize=7)
    fig.suptitle(L['title'] + ' — ' + art.summary(), fontsize=9)
    return fig
