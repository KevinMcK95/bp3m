"""j38d (12-13, coordinator follow-up (4); read-only): L F062 (BAM 0012, E2) exposures vs normal L exposures.
(a) detector-frame residual-vector maps (j15 layout: every SCA in its own pixels, WFI physical layout), 8 x 8 cells per SCA, mean vectors in mas:
    BEFORE = A' residual + camera model (camera + e1 prediction mapped to detector px), MODEL = camera, AFTER = A' residual (j38 dumps;
    per-exposure aff + lat refitted with the camera fixed, so BEFORE = data minus the per-exposure terms only).
    Rows: L F062 CAL _0007, L F062 TEST _0001, normal same-epoch (E2, BAM 0012) L F158 TEST _0007, normal E1 (BAM 0009) L F087 TEST _0001.
(b) header / metadata comparison from extract/L_hdr.parquet + match/L_exp.parquet (per exposure; per-SCA counts summed), all L exposures.
usage: j38d_l_f062.py <dump tag> <out tag>   writes figs/g38_<out>_LF062_maps.png, gates/g38_<out>_LF062_meta.csv."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parent))
from j15_detframe import layout, frame, finish, NP, H

RUN = Path(__file__).resolve().parent.parent; PX = 110.0; NB = 8
EXP = [('L_0105502001001002001_0007', 'F062 CAL (E2, BAM 0012)'), ('L_0105502001001002001_0001', 'F062 TEST (E2, BAM 0012)'),
       ('L_0105502001001005001_0007', 'F158 TEST (E2, BAM 0012) normal'), ('L_0105501001001002001_0001', 'F087 TEST (E1, BAM 0009) normal')]


def main():
    dt, ot = sys.argv[1], sys.argv[2]
    fo, mo = RUN / 'figs' / f'g38_{ot}_LF062_maps.png', RUN / 'gates' / f'g38_{ot}_LF062_meta.csv'
    for o in (fo, mo):
        if o.exists(): raise SystemExit(f'{o} exists (never overwrite)')
    T = pd.concat([pd.read_parquet(RUN / 'gates' / f'rows38_{dt}_L_{r}.parquet') for r in ('CAL', 'TEST')], ignore_index=True)
    T = T[T.use & T.expkey.isin([e for e, _ in EXP])]
    C = layout(); edges = np.linspace(-0.5, NP - 0.5, NB + 1)
    fig, ax = plt.subplots(len(EXP), 3, figsize=(21, 6.4 * len(EXP)))
    stats = []
    for i, (ek, lab) in enumerate(EXP):
        t = T[T.expkey == ek]
        comps = {'BEFORE (A\' resid + camera)': (t.ex + t.cx, t.ey + t.cy), 'MODEL (camera + e1)': (t.cx, t.cy), 'AFTER (A\' resid)': (t.ex, t.ey)}
        cells = {}
        for k, (vx, vy) in comps.items():
            D = pd.DataFrame(dict(det=t.det, ix=np.digitize(t.x, edges) - 1, iy=np.digitize(t.y, edges) - 1, vx=vx * PX, vy=vy * PX))
            cells[k] = D.groupby(['det', 'ix', 'iy']).agg(vx=('vx', 'mean'), vy=('vy', 'mean'), n=('vx', 'size')).reset_index()
        good = pd.concat([cells[k] for k in list(cells)[:2]]); good = good[good.n >= 10]; sc0 = np.nanpercentile(np.hypot(good.vx, good.vy), 95) if len(good) else 1.0
        ga = cells[list(cells)[2]]; ga = ga[ga.n >= 10]; sca = np.nanpercentile(np.hypot(ga.vx, ga.vy), 95) if len(ga) else 1.0
        for j, (k, Cc) in enumerate(cells.items()):
            a = ax[i, j]; sc = sc0 if j < 2 else sca
            for d in range(1, 19): frame(a, C, d, f'WFI{d:02d} n={int((t.det == d).sum())}')
            q = Cc[Cc.n >= 10]; cx_ = np.array([C[d][0] for d in q.det]) - H + (q.ix + 0.5) * NP / NB; cy_ = np.array([C[d][1] for d in q.det]) - H + (q.iy + 0.5) * NP / NB
            a.quiver(cx_, cy_, q.vx, q.vy, angles='xy', scale_units='xy', scale=sc / (NP / NB), width=0.0016, color='C3' if j == 0 else ('C0' if j == 1 else 'k'))
            rms = float(np.sqrt(np.average(q.vx ** 2 + q.vy ** 2, weights=q.n))) if len(q) else np.nan
            finish(a, C, f'{ek[2:]}  {lab}\n{k}: cell-mean rms {rms:.2f} mas; arrow of one cell width = {sc:.2f} mas' + (' (own scale)' if j == 2 else ''))
            stats.append(dict(expkey=ek, label=lab, comp=k, cell_rms_mas=rms, n_rows=len(t)))
        r_ = np.hypot(t.ex, t.ey) * PX
        stats.append(dict(expkey=ek, label=lab, comp='row rms AFTER (mas)', cell_rms_mas=float(np.sqrt(np.mean(r_ ** 2))), n_rows=len(t)))
    fig.tight_layout(); fig.savefig(fo, dpi=80); plt.close(fig); print(fo)
    pd.set_option('display.width', 250)
    print('\ncell-mean residual rms per exposure x component:'); print(pd.DataFrame(stats).round(3).to_string(index=False))
    Hd = pd.read_parquet(RUN / 'extract' / 'L_hdr.parquet'); Hd['expkey'] = 'L_' + Hd.dataset.str[1:].str.split('_').str[:2].str.join('_')
    num = ['mjd_mid', 'exptime', 'va_scale', 'pa_v3', 'ra_v1', 'dec_v1', 'ra_ref', 'dec_ref', 'roll_ref', 'v2_ref', 'v3_ref', 'tan_ra', 'tan_dec']
    M_ = Hd.groupby('expkey').agg(filt=('filt', 'first'), role=('role', 'first'), bam=('bam', 'first'), distortion=('distortion', 'first'), n_sca=('det', 'nunique'),
                                  n_cat=('n_cat', 'sum'), n_clean=('n_clean', 'sum'), n_kept=('n_kept', 'sum'), n_gaia_near=('n_gaia_near', 'sum'),
                                  **{c: (c, 'median') for c in num})
    E = pd.read_parquet(RUN / 'match' / 'L_exp.parquet').set_index('expkey')[['rms_pass1_mas', 'rms_pass1b_mas', 'n_pass2', 'n_pass2_cal', 'n_det', 'group']]
    M_ = M_.join(E); M_['flag'] = np.where(M_.index.isin([EXP[0][0], EXP[1][0]]), 'F062_E2', '')
    M_.to_csv(mo)
    print('\nL exposure metadata (headers per exposure; counts summed over SCAs):')
    print(M_.sort_values(['bam', 'filt']).drop(columns=['ra_v1', 'dec_v1', 'ra_ref', 'dec_ref', 'tan_ra', 'tan_dec']).round(5).to_string())
    print('\nper-SCA header values that differ within an exposure (F062 E2 vs a normal):')
    for ek in (EXP[0][0], EXP[1][0], EXP[2][0]):
        h = Hd[Hd.expkey == ek]; var = [c for c in Hd.columns if c not in ('dataset', 'det', 'expkey') and h[c].nunique() > 1]
        print(f'  {ek}: columns varying over SCAs: {var}')
    print('\nfractions kept: n_kept / n_cat per exposure:'); print((M_.n_kept / M_.n_cat).round(3).to_string())


if __name__ == '__main__':
    main()
