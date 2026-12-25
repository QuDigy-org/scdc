"""Example 6: an airbridge over a slot: which share of the current takes it?

A strip 60 um long and 20 um wide has a slot 6 um long across its middle, of
height s. A bridge 4 um wide, 3 um above the film, crosses the slot with its
feet on both sides. With s = 20 um the strip is cut: the bridge is the only path.

The pillar formula of the package needs a height much larger than the side of
the pillar, so a 3 um bridge is computed with `pillars=False` (--no-pillars).

Known answers:
  * s = 20 um (strip cut): the bridge carries 100 % of I;
  * conservation: current in the film + current in the bridge = I;
  * the current leaving one foot equals the current entering the other.
No closed formula gives the share for s < 20 um.
"""

import os

from shapely.geometry import Polygon, box

from _common import (BLUE, INK, MUTED, ORANGE, arrow, check, current_map, info,
                     label, np, pad, plt, rect, save, work_dir, write_gds)
from run import run

I = 1e-3
HS = [4.5, 8.0, 12.0, 16.0, 18.0, 19.0, 20.0]       # slot heights, um


def geometry(s):
    import gdstk
    strip = rect(-30, -10, 30, 10, 1)
    metal = gdstk.boolean(strip, rect(-3, -s / 2, 3, s / 2, 1), 'not', layer=1)
    return list(metal) + [
        rect(-9, -2, 9, 2, 2),                                  # bridge
        rect(-30, -10, -28, 10, 3), label('IN', -29, 0, 3),
        rect(28, -10, 30, 10, 4)]


def cut_current(asm, K, sheet, half=1.0):
    """Current crossing x = 0 along +x in one sheet (mean over |x| < half)."""
    t0 = asm.tri_offset[sheet]
    tri = asm.points[asm.triangles[t0:t0 + len(asm.sheets[sheet].triangles)]]
    near = (tri[:, :, 0].max(axis=1) > -half) & (tri[:, :, 0].min(axis=1) < half)
    band = box(-half, -50, half, 50)
    return sum(Polygon(tri[t]).intersection(band).area * K[t0 + t, 0]
               for t in np.nonzero(near)[0]) / (2 * half)


def solve(folder, s, **kw):
    gds = write_gds(os.path.join(folder, f'bridge_{s:g}.gds'), geometry(s))
    opts = dict(seg_len=0.5, seg_max=1.5, thickness=0.1, lambda_L=0.09, current=I,
                bridge_height=3.0, pillars=False, plot=False, verbose=False,
                out_prefix=os.path.join(folder, f'bridge_{s:g}'))
    opts.update(kw)
    model, sols, _ = run(gds, **opts)
    return model['assembly'], sols[0]


def main():
    folder = work_dir()
    print('Example 6: bridge 3 um above a strip with a slot, I = 1 mA')
    res = {}
    for s in HS:
        asm, sol = solve(folder, s)
        feet = sol.info['contact_currents']             # upward, one per foot
        res[s] = dict(asm=asm, K=sol.K, share=np.abs(feet).max() / I,
                      film=cut_current(asm, sol.K, 0) / I,
                      bridge=cut_current(asm, sol.K, 1) / I, feet=feet / I)
        r = res[s]
        print(f' slot height s = {s:g} um')
        check('film + bridge, current through x = 0', 1.0, r['film'] + r['bridge'],
              'mA', '{:.4f}')
        check('bridge sheet current = foot current', r['share'], r['bridge'], 'mA',
              '{:.4f}')
        check('current up one foot + current up the other', 0.0, r['feet'].sum(),
              'mA', '{:.1e}')
        if s == 20:
            check('strip cut: share of the bridge', 100.0, 100 * r['share'], '%',
                  '{:.4f}')
        else:
            info('share of the current in the bridge', 100 * r['share'], '%',
                 '{:.2f}', note='no closed formula')
    asm, sol = solve(folder, 12.0, pillars=True)
    default_pillars = np.abs(sol.info['contact_currents']).max() / I
    info('s = 12 um with the default 30 um pillars (invalid at 3 um)',
         100 * default_pillars, '%', '{:.2f}', note='trap, do not use')

    # ---------------------------------------------------------------- figure
    fig = plt.figure(figsize=(11.5, 6.6))
    gs = fig.add_gridspec(3, 3, height_ratios=[0.9, 0.35, 1.3], hspace=0.55,
                          wspace=0.12)
    for k, s in enumerate((4.5, 12.0, 20.0)):
        r = res[s]
        ax = fig.add_subplot(gs[0, k])
        pc = current_map(ax, r['asm'], r['K'], sheet=0, vmax=250)
        ax.add_patch(plt.Rectangle((-9, -2), 18, 4, fill=False, ec=ORANGE, lw=1.5,
                                   ls='--'))
        pad(ax, -30, -10, -28, 10)
        pad(ax, 28, -10, 30, 10)
        arrow(ax, (-37, 0), (-29, 0))
        arrow(ax, (29, 0), (37, 0))
        ax.text(-37, 2.5, '1 mA', fontsize=8)
        ax.text(31, 2.5, 'return', fontsize=8)
        ax.set_xlim(-38, 38)
        ax.set_ylim(-11, 11)
        ax.set_title(f"slot s = {s:g} um: film, {100 * r['film']:.0f} % of I")
        if k:
            ax.set_ylabel('')
            ax.set_yticklabels([])
        ax.set_xlabel('')
        ax.set_xticklabels([])
        ax = fig.add_subplot(gs[1, k])
        current_map(ax, r['asm'], r['K'], sheet=1, vmax=250)
        ax.set_xlim(-38, 38)
        ax.set_ylim(-3, 3)
        ax.set_yticks([-2, 2])
        ax.set_title(f"bridge (3 um above): {100 * r['share']:.0f} % of I",
                     color=INK)
        if k:
            ax.set_ylabel('')
            ax.set_yticklabels([])
    cax = fig.add_axes([0.915, 0.51, 0.01, 0.35])
    fig.colorbar(pc, cax=cax, label='|K| (uA/um)')

    ax = fig.add_subplot(gs[2, :])
    share = np.array([100 * res[s]['share'] for s in HS])
    ax.plot(HS, share, 'o-', color=BLUE, lw=1.8, label='in the bridge')
    ax.plot(HS, 100 - share, 's-', color=ORANGE, lw=1.8, label='in the film')
    ax.plot([12], [100 * default_pillars], 'x', color=MUTED, ms=9, mew=2,
            label='bridge share with the default pillars (wrong here)')
    for s, v in zip(HS, share):
        ax.text(s - (0.25 if s == 20 else 0), v + (-14 if s in (18, 19) else 6),
                f'{v:.0f} %', ha='center', fontsize=8.5)
    ax.set_xlabel('height of the slot s (um), strip width 20 um')
    ax.set_ylabel('share of I (%)')
    ax.set_xlim(3.5, 21)
    ax.set_ylim(-4, 135)
    ax.legend(loc='upper left', ncol=3, fontsize=8.5)
    fig.suptitle(f'The bridge takes {share[0]:.0f} % of the current over a small '
                 'slot and all of it when the strip is cut', fontsize=10.5, y=0.95)
    save(fig, 'ex6_airbridge.png')


if __name__ == '__main__':
    main()
