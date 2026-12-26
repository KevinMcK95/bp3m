"""j02b: M13 (L) split v1209b after the 12-09 extra download (coordinator 12-09): whole-visit split wherever an (epoch, filter) cell
has >= 2 visits (only F146 at MAST: CAR-912 121 visits, CAR-912.2 9 visits; one extra visit per epoch downloaded, dithers 1 and N//2+1);
the other 14 cells have ONE visit at MAST and keep the dither split of SPLIT_L_1209.csv (split_mode = dither_fallback, flagged).
Whole-visit cells: visits in time order alternate CAL / TEST, starting role alternated between epochs (E1: first visit CAL; E2: first TEST).
Writes roman/cal/SPLIT_L_1209b.csv and appends nothing to existing files (README_b is a new file); never overwrites."""
from pathlib import Path
import numpy as np, pandas as pd

CAL = Path('/home/jupyter-kmckinnon/data_bootes/bp3m/roman/cal')
RUN = Path(__file__).resolve().parent.parent


def main():
    out = CAL / 'SPLIT_L_1209b.csv'; rd = CAL / 'SPLIT_1209b_README.txt'; cnt = RUN / 'inventory' / 'split_counts_L_1209b.csv'
    for p in (out, rd, cnt):
        if p.exists():
            raise SystemExit(f'{p} exists')
    A = pd.read_csv(CAL / 'SPLIT_L_1209.csv', dtype={'visit_id': str})
    X = pd.read_parquet(RUN / 'inventory' / 'inventory_1209b_M13extra.parquet'); X['set'] = 'L'
    X = X[[c for c in A.columns if c in X.columns]]
    R = pd.concat([A, X], ignore_index=True)
    R['epoch'] = np.where(R.mjd < 61330, 'E1_CAR-912', 'E2_CAR-912.2')
    if not ((R.epoch == 'E1_CAR-912') == (R.bam == 'roman_wfi_bam_0009.asdf')).all():
        raise SystemExit('epoch / BAM grouping mismatch')
    nv = R.groupby(['epoch', 'filter']).visit_id.nunique()
    R['split_mode'] = 'dither_fallback'
    for ei, ((ep, f), n) in enumerate(nv.items()):
        if n < 2:
            continue
        m = (R.epoch == ep) & (R['filter'] == f)
        V = R[m].groupby('visit_id').mjd.min().sort_values()
        start = 0 if ep.startswith('E1') else 1
        role = {v: ('CAL' if (k + start) % 2 == 0 else 'TEST') for k, v in enumerate(V.index)}
        R.loc[m, 'role'] = R.loc[m, 'visit_id'].map(role)
        R.loc[m, 'split_mode'] = 'whole_visit'
        R.loc[m, 'rule'] = 'L 1209b: whole visit, alternating by time within (epoch, filter)'
    R.loc[R.split_mode == 'dither_fallback', 'rule'] = 'L 1209b: ONE visit at MAST for this (epoch, filter): dither split within visit (flagged)'
    R = R.sort_values(['mjd', 'visit_id', 'exposure', 'detector']).reset_index(drop=True)
    R.to_csv(out, index=False)
    R['expkey'] = R.visit_id + '_' + R.exposure.astype(int).astype(str)
    C = R.groupby(['epoch', 'filter', 'split_mode', 'detector', 'role']).agg(n_exp=('expkey', 'nunique'), n_clean=('n_clean', 'sum')).reset_index()
    C.to_csv(cnt, index=False)
    T = C.groupby(['epoch', 'filter', 'split_mode', 'role']).agg(n_exp=('n_exp', 'max'), n_sca=('detector', 'nunique'),
                                                                  clean_min_sca=('n_clean', 'min'), clean_med_sca=('n_clean', 'median'),
                                                                  clean_tot=('n_clean', 'sum')).reset_index()
    rd.write_text(f"""SPLIT_L_1209b.csv -- M13 (L) CAL / TEST split, version b (coordinator 12-09); supersedes SPLIT_L_1209.csv for M13 (kept).
Extra download 12-09 (catalogues + WCS only, census/plan_M13_L_extra_1209.csv, provenance pin v1_1209 OK on all 72 catalogues):
  F146 E1 visit 0105501001001004001 dithers 1, 4 (BAM 0009 group); F146 E2 visit 0105502001001008001 dithers 1, 46 (BAM 0012 group).
MAST has more than one visit per (epoch, filter) ONLY for F146 (E1: 121 visits, E2: 9). The other 14 cells (E1 F087/F158/F213; E2 F062,
F087, F106, F129, F158, F184, F213) have a single visit at MAST: they keep the dither split (split_mode = dither_fallback). This is
flagged in the gates: for those cells the TEST half shares visit-level conditions with the CAL half.
Whole-visit cells: visits alternate CAL / TEST in time (E1 first visit CAL, E2 first visit TEST).
BAM grouping kept: E1 = BAM 0009 (+ its distortion files) for every L row; E2 = BAM 0012. Script: {Path(__file__).resolve()}
Per cell (n_exp per half, clean detections per SCA min / median, total):
{T.to_string(index=False)}
""")
    print(rd.read_text())


if __name__ == '__main__':
    main()
