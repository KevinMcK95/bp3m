"""j01b: inventory of the 12-09 extra M13 (L) downloads (second F146 visit per epoch; plan census/plan_M13_L_extra_1209.csv),
same columns as j01 (header values from each _wcs.asdf: mjd mid-exposure start, exposure time, pointing).  Provenance pin checked.
Writes inventory/inventory_1209b_M13extra.parquet; never overwrites."""
import sys, re
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import j01_inventory as J

RUN = Path(__file__).resolve().parent.parent
PLAN = Path('/home/jupyter-kmckinnon/data_bootes/bp3m/roman/census/plan_M13_L_extra_1209.csv')
STATUS = Path('/home/jupyter-kmckinnon/data_bootes/bp3m/roman/census/status_M13_L_extra_1209.csv')


def main():
    import asdf
    out = RUN / 'inventory' / 'inventory_1209b_M13extra.parquet'
    if out.exists():
        raise SystemExit(f'{out} exists')
    P = pd.read_csv(PLAN); S = pd.read_csv(STATUS)
    bad = S[~S.status.astype(str).str.match(r'(downloaded|exists_ok)')]
    if len(bad) or len(S) != len(P):
        raise SystemExit(f'download status not complete: {len(bad)} bad, {len(S)}/{len(P)}')
    rows = []
    for dest in P.dest[P.dest.str.endswith('_cat.parquet')]:
        ds = Path(dest).name[:-len('_cat.parquet')]
        r = J.one(('L', ds, dest))
        if not r['prov_ok']:
            raise SystemExit(f'provenance FAIL {ds}: {r.get("prov_err")}')
        with asdf.open(str(Path(dest).parent / f'{ds}_wcs.asdf'), lazy_load=False) as af:
            m = af['roman']['meta']
            r.update(mjd=float(m['exposure']['start_time'].mjd), exposure_time=float(m['exposure']['exposure_time']),
                     ra_ref=float(m['wcsinfo']['ra_ref']), dec_ref=float(m['wcsinfo']['dec_ref']), roll_ref=float(m['wcsinfo']['roll_ref']))
        mm = re.match(r'r(\d{19})_(\d{4})_wfi(\d{2})_(f\d{3})', ds)
        r.update(visit_id=mm[1], exposure=int(mm[2]), detector=f'WFI{mm[3]}', filter=mm[4].upper(), holdout_1208=False, pfield='')
        rows.append(r)
    R = pd.DataFrame(rows).sort_values(['mjd', 'visit_id', 'exposure', 'detector']).reset_index(drop=True)
    R.to_parquet(out, index=False)
    print(R.groupby(['visit_id', 'exposure', 'bam', 'distortion']).agg(n=('dataset', 'size'), clean=('n_clean', 'sum')).to_string())


if __name__ == '__main__':
    main()
