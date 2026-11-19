#!/usr/bin/env python3
"""Cross-survey linking of one field (Rubin/LSST/ground_surveys/PLAN.md section 3; 11-06 user: "cross matching the telescopes down to
their faint limits").  Bookkeeping only: links decide which detections belong to one star; they never enter a likelihood as data.

Inputs: survey OBJECTS = each survey's internal links (Rubin FoF 0.2", PS1 objID, SDSS FoF 0.5"), from
  rubin: full_xy/<F>/det.parquet (DP2 ra / dec: the x, y-calibrated Rubin positions come with Rubin's production stage B; DP2 is
         Gaia DR3-tied and its differences from ours (tens of mas) are far below the link radii)
  ps1 / sdss_k1: fields/<sv>/<F>/apply_<arm>/cal.parquet (our v0 calibrated positions + covariances; fitted rows only)
  per object: error-weighted mean position (tangent plane about the field centre, mas) and epoch, its error, majority Gaia match,
  median magnitude per band, the survey-native colour.
Linking:
  1. Gaia bridge: survey objects matched (per image, 5D at the epoch, by the adapters) to the same Gaia source are one star.
  2. Non-Gaia: each survey's objects vs the master list (Rubin objects first, then unmatched objects of earlier surveys appended).
     Radius r = sqrt(R0^2 + (MU_MAX dt)^2 + 9 (s_obj^2 + s_master(t)^2)) with R0 = 0.1", MU_MAX = 20 mas/yr (PLAN), dt = epoch gap.
     One-to-one: candidates sorted by normalised distance d / r, greedy; AMBIGUOUS (not linked, flagged) when a second candidate on
     either side lies within 1.5 x the best normalised distance.
  3. Iterate (<= 4): per master star with >= 2 epochs, weighted linear motion fit (position at 2016.0 + PM; no parallax: linking only);
     re-link with the predicted position at each survey epoch and r = sqrt(R0^2 + 9 (s_obj^2 + s_pred^2)) where a motion exists,
     until no link changes.
Colours (shared): per pair of colour systems (Rubin / PS1 / SDSS g - i), a quadratic map fitted on linked stars with both colours
measured to < 0.03 mag (scatter added in quadrature); each survey object gets c_xs = the most precise colour available among its
star's surveys, mapped into its own system -> fields/<sv>/<F>/colours_xs.parquet (obj, c_xs, c_xs_err, c_xs_src).
Output fields/_links/<F>/{links.parquet, objects.parquet, summary.json}.  Usage: link_xs.py <field> [arm]"""
import sys, os, json, time, numpy as np, pandas as pd
from pathlib import Path
from scipy.spatial import cKDTree
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gxy import common as CM
from gxy.specs import SPECS
R0, MU_MAX, AMB = 100.0, 20.0, 1.5; T2016 = 57388.5; N_IT = 15


def objects(sv, f, arm):
    """survey objects of field f: index obj; x, y [mas] about the field centre, sx, sy, mjd, n, gaia source_id, point, mags, colour."""
    ra0, de0, _ = CM.field_query(f)
    if sv == 'rubin':
        d = SPECS['rubin_g']['root'] / f; D = pd.read_parquet(d / 'det.parquet')                     # 11-06: Rubin re-matched to the big Gaia table
        I = pd.read_parquet(d / 'img.parquet', columns=['visit', 'detector', 'mjd'])
        D = D.merge(I, on=['visit', 'detector'], how='left'); D = D[D.obj >= 0]
        sx = sy = np.maximum(D.raErr.values * CM.MAS, 1.0); sy = np.maximum(D.decErr.values * CM.MAS, 1.0); ra, de = D.ra.values, D.dec.values
        O = pd.read_parquet(d / 'obj.parquet'); G = pd.read_parquet(d / 'gaia.parquet', columns=['source_id'])
    else:
        d = SPECS[sv]['root'] / f; D = pd.read_parquet(d / f'apply_{arm}' / 'cal.parquet'); D = D[D.fitted & (D.obj >= 0)]
        sx, sy = np.sqrt(D.cxx.values), np.sqrt(D.cyy.values); ra, de = D.ra_cal.values, D.dec_cal.values
        O = pd.read_parquet(d / 'obj.parquet'); G = pd.read_parquet(d / 'gaia.parquet', columns=['source_id'])
    x, y = CM.gnom(ra, de, ra0, de0)
    T = pd.DataFrame(dict(obj=D.obj.values, x=x, y=y, wx=1 / sx ** 2, wy=1 / sy ** 2, mjd=D.mjd.values, band=D.band.values, mag=D.mag.values,
                          point=D.point.values.astype(float), sid=np.where(D.gaia_row.values >= 0, G.source_id.values[np.clip(D.gaia_row.values, 0, None)], -1)))
    T['wxx'] = T.wx * T.x; T['wyy'] = T.wy * T.y; T['wt'] = T.wx + T.wy; T['wtm'] = T.wt * T.mjd
    A = T.groupby('obj').agg(swx=('wx', 'sum'), swy=('wy', 'sum'), sxx=('wxx', 'sum'), syy=('wyy', 'sum'), swt=('wt', 'sum'), swm=('wtm', 'sum'),
                             n=('x', 'size'), point=('point', 'mean'), t0=('mjd', 'min'), t1=('mjd', 'max'))
    A['x'] = A.sxx / A.swx; A['y'] = A.syy / A.swy; A['sx'] = 1 / np.sqrt(A.swx); A['sy'] = 1 / np.sqrt(A.swy); A['mjd'] = A.swm / A.swt
    s = T[T.sid >= 0].groupby('obj').sid.agg(lambda v: v.mode().iloc[0] if (v == v.mode().iloc[0]).mean() >= 0.5 else -1)
    A['sid'] = s.reindex(A.index).fillna(-1).astype(np.int64)
    M = T.groupby(['obj', 'band']).mag.median().unstack(); A = A.join(M.add_prefix('m_'))
    A = A.join(O.set_index('obj')[['c', 'c_err', 'c_src']]); A['survey'] = sv
    return A[['survey', 'x', 'y', 'sx', 'sy', 'mjd', 't0', 't1', 'n', 'point', 'sid', 'c', 'c_err', 'c_src'] + [c for c in A.columns if c.startswith('m_')]]


def greedy(dn, i_s, i_m):
    """one-to-one assignment by normalised distance; returns accepted (i_s, i_m) pairs and the ambiguous survey / master indices."""
    o = np.argsort(dn); dn, i_s, i_m = dn[o], i_s[o], i_m[o]
    best_s = pd.Series(dn).groupby(i_s).min(); best_m = pd.Series(dn).groupby(i_m).min()
    # ambiguity: a second candidate of the same survey object (or master) within AMB x its best
    cnt_s = pd.Series((dn <= AMB * best_s.reindex(i_s).values).astype(int)).groupby(i_s).sum()
    cnt_m = pd.Series((dn <= AMB * best_m.reindex(i_m).values).astype(int)).groupby(i_m).sum()
    amb_s = set(cnt_s[cnt_s > 1].index); amb_m = set(cnt_m[cnt_m > 1].index)
    us, um, out = set(), set(), []
    for a, b in zip(i_s, i_m):
        if a in us or b in um or a in amb_s or b in amb_m: continue
        us.add(a); um.add(b); out.append((a, b))
    return out, amb_s, amb_m


def predict(Mst, mjd):
    """master positions at epochs mjd (array per candidate) and their sigma: motion where fitted, else static."""
    dt = (mjd - T2016) / 365.25
    has = np.isfinite(Mst.pmx.values)
    x = Mst.x16.values + np.where(has, Mst.pmx.values, 0) * dt; y = Mst.y16.values + np.where(has, Mst.pmy.values, 0) * dt
    s = np.hypot(Mst.s16.values, np.where(has, Mst.spm.values, 0) * np.abs(dt)); return x, y, s, has


def fit_motion(L, objs):
    """per master star: weighted linear fit of the member objects' mean positions vs epoch (x16, y16 at 2016.0 + pm), vectorised by
    group sums; stars with < 2 epochs or < 1 yr span keep a static weighted mean (pm NaN)."""
    P = pd.concat([objs[s].loc[g.obj.values, ['x', 'y', 'sx', 'sy', 'mjd']].assign(mid=g.mid.values) for s, g in L.groupby('survey')], ignore_index=True)
    P['t'] = (P.mjd - T2016) / 365.25; out = pd.DataFrame(index=pd.Index(sorted(P.mid.unique()), name='mid'))
    g = P.groupby('mid'); out['n_ep'] = g.size(); span = g.t.max() - g.t.min()
    for ax, sa in (('x', 'sx'), ('y', 'sy')):
        w = 1 / P[sa] ** 2; Q = pd.DataFrame(dict(mid=P.mid, w=w, wt=w * P.t, wtt=w * P.t ** 2, wx=w * P[ax], wtx=w * P.t * P[ax])).groupby('mid').sum()
        det = Q.w * Q.wtt - Q.wt ** 2; mov = (out.n_ep >= 2) & (span > 1.0) & (det > 0)
        pm = (Q.w * Q.wtx - Q.wt * Q.wx) / det; x0 = (Q.wtt * Q.wx - Q.wt * Q.wtx) / det
        out[f'{ax}16'] = np.where(mov, x0, Q.wx / Q.w); out[f'pm{ax}'] = np.where(mov, pm, np.nan)
        out[f's16_{ax}'] = np.where(mov, np.sqrt(Q.wtt / det), 1 / np.sqrt(Q.w)); out[f'spm_{ax}'] = np.where(mov, np.sqrt(Q.w / det), np.nan)
    out['s16'] = np.hypot(out.s16_x, out.s16_y) / np.sqrt(2); out['spm'] = np.hypot(out.spm_x, out.spm_y) / np.sqrt(2)
    return out


def canon(L):
    """link partition independent of star ids: each (survey, obj) -> the smallest member key of its star."""
    k = L.survey + ':' + L.obj.astype(str); c = k.groupby(L.mid.values).transform('min'); return set(zip(k, c))


def run(f, arm='I3E2_A10_S300'):
    t0 = time.time(); od = CM.FIELDS / '_links' / f; od.mkdir(parents=True, exist_ok=True)
    svs = ['rubin'] + [s for s in ('ps1', 'sdss_k1') if (SPECS[s]['root'] / f / f'apply_{arm}' / 'cal.parquet').exists()]
    arms = dict(kv.split('=') for kv in os.environ.get('GXY_LINK_ARMS', '').split(',') if kv)    # 11-06: per-survey apply arm (e.g. ps1=..._ps1_es1_pc)
    objs = {s: objects(s, f, arms.get(s, arm)) for s in svs}
    for s in svs: CM.log(f'{f} {s}: {len(objs[s]):,} objects ({int((objs[s].sid >= 0).sum()):,} Gaia)')
    # master list: Rubin objects; Gaia bridge for every survey
    L = pd.DataFrame(dict(survey='rubin', obj=objs['rubin'].index.values, mid=np.arange(len(objs['rubin']))))
    sid_mid = {int(s): int(m) for s, m in zip(objs['rubin'].sid.values, L.mid.values) if s >= 0}
    nxt = len(L); amb_total = {}
    for s in svs[1:]:
        A = objs[s]; g = A.sid.values >= 0; mids = []
        for o, sd in zip(A.index[g], A.sid.values[g]):
            if int(sd) not in sid_mid: sid_mid[int(sd)] = nxt; nxt += 1
            mids.append(sid_mid[int(sd)])
        L = pd.concat([L, pd.DataFrame(dict(survey=s, obj=A.index[g], mid=mids))], ignore_index=True)
    gaia_mids = set(sid_mid.values()); prev = None; hist = []; conv = 'cap'
    for it in range(N_IT):                                                    # 11-06: cap 5 -> N_IT (15) + cycle detection
        Lg = L[L.mid.isin(gaia_mids) | (L.survey == 'rubin')] if it == 0 else L
        F = fit_motion(Lg, objs) if it > 0 else None
        newL = [L[(L.survey == 'rubin') | L.mid.isin(gaia_mids) & (L.survey != 'rubin')]]
        newL = [pd.concat(newL, ignore_index=True).drop_duplicates(['survey', 'obj'])]
        cur = newL[0]; amb_total = {}
        for s in svs[1:]:
            A = objs[s]; ng = A[A.sid.values < 0]
            taken = set(cur[(cur.survey == s)].mid)
            Mm = cur[cur.survey != s].groupby('mid').size().index                                         # every star (a survey object that missed its
                                                                                                          # per-image Gaia match may still join a Gaia star)
            Mm = Mm.difference(list(taken))
            # master positions: from the motion fit where available, else the first member object's mean position (static)
            base = cur[cur.mid.isin(Mm)].drop_duplicates('mid').set_index('mid')
            P = pd.DataFrame(index=Mm)
            fx = [objs[sv_].loc[o] for sv_, o in zip(base.loc[Mm].survey, base.loc[Mm].obj)]
            P['x16'] = [r.x for r in fx]; P['y16'] = [r.y for r in fx]; P['s16'] = [np.hypot(r.sx, r.sy) / np.sqrt(2) for r in fx]; P['mjd_m'] = [r.mjd for r in fx]
            P['pmx'] = np.nan; P['pmy'] = np.nan; P['spm'] = np.nan
            if F is not None:
                j = P.index.intersection(F.index[np.isfinite(F.pmx)])
                P.loc[j, ['x16', 'y16', 'pmx', 'pmy', 's16', 'spm']] = F.loc[j, ['x16', 'y16', 'pmx', 'pmy', 's16', 'spm']].values
                P.loc[j, 'mjd_m'] = T2016
            if not len(P) or not len(ng): continue
            tree = cKDTree(np.c_[P.x16.values, P.y16.values]); rmax = np.sqrt(R0 ** 2 + (MU_MAX * 30) ** 2) + 3000
            cand = tree.query_ball_point(np.c_[ng.x.values, ng.y.values], rmax)
            i_s = np.repeat(np.arange(len(ng)), [len(c) for c in cand]); i_m = np.concatenate([np.asarray(c, int) for c in cand]) if len(i_s) else np.zeros(0, int)
            if not len(i_s): continue
            Pc = P.iloc[i_m]; mx, my, ms, has = predict(Pc, ng.mjd.values[i_s])
            dtm = np.where(has, 0.0, np.abs(ng.mjd.values[i_s] - Pc.mjd_m.values) / 365.25)
            so = np.hypot(ng.sx.values[i_s], ng.sy.values[i_s]) / np.sqrt(2)
            r = np.sqrt(R0 ** 2 + (MU_MAX * dtm) ** 2 + 9 * (so ** 2 + ms ** 2))
            dn = np.hypot(ng.x.values[i_s] - mx, ng.y.values[i_s] - my) / r; k = dn <= 1.0
            pairs, amb_s, amb_m = greedy(dn[k], i_s[k], i_m[k]); amb_total[s] = len(amb_s)
            add = pd.DataFrame(dict(survey=s, obj=ng.index.values[[a for a, _ in pairs]], mid=P.index.values[[b for _, b in pairs]]))
            un = np.setdiff1d(np.arange(len(ng)), [a for a, _ in pairs])
            new = pd.DataFrame(dict(survey=s, obj=ng.index.values[un], mid=np.arange(nxt, nxt + len(un)))); nxt += len(un)
            cur = pd.concat([cur, add, new], ignore_index=True)
        key = canon(cur)
        changed = None if prev is None else len(key ^ prev)
        CM.log(f'  iteration {it}: {cur.mid.nunique():,} stars; changed links {changed}; ambiguous {amb_total}')
        L = cur
        if prev is not None and changed == 0: conv = 'converged'; break
        if any(key == h for h in hist[:-1]):                                    # partition seen before (not the last one): a cycle
            j0 = max(i for i, h in enumerate(hist) if h == key); conv = f'cycle (period {len(hist) - j0})'; CM.log(f'  stopped: {conv}')
            cyc_states = hist[j0:]; break
        hist.append(key); prev = key
    # 11-06: a limit cycle (a link changes its star's motion fit, which then undoes the link): the objects whose star membership differs
    # between the cycle's states are DETACHED (each its own star, flagged cycle_detached) -- conservative: no uncertain link enters any fit.
    # Rubin objects and Gaia-anchored links never flip (they are fixed before the loop), so only PS1 / SDSS non-Gaia objects can be detached.
    L = L.assign(cycle_detached=False)
    if conv.startswith('cycle'):
        sigs = []
        for st in cyc_states:
            members = {}
            for k_, c_ in st: members.setdefault(c_, []).append(k_)
            sigs.append({k_: frozenset(members[c_]) for k_, c_ in st})
        flip = {k_ for k_ in sigs[0] if any(sg.get(k_) != sigs[0][k_] for sg in sigs[1:])}
        kk = (L.survey + ':' + L.obj.astype(str)).values; det_ = np.isin(kk, list(flip)) & (L.survey.values != 'rubin') & ~L.mid.isin(gaia_mids).values
        L.loc[det_, 'mid'] = np.arange(nxt, nxt + det_.sum()); nxt += int(det_.sum()); L.loc[det_, 'cycle_detached'] = True
        n_cyc = L[det_].survey.value_counts().to_dict(); CM.log(f'  cycle: {len(flip):,} keys change membership; detached {n_cyc}')
    else: n_cyc = {}
    F = fit_motion(L, objs)
    # summary per star
    S = L.groupby('mid').survey.agg(lambda v: '+'.join(sorted(set(v)))).rename('surveys').to_frame()
    S = S.join(F[['n_ep', 'pmx', 'pmy', 'spm']]); S['gaia'] = S.index.isin(list(gaia_mids))
    L.to_parquet(od / 'links.parquet', index=False); S.reset_index().to_parquet(od / 'objects.parquet', index=False)
    # shared colours: maps between systems on well-measured linked stars, then best colour per survey object
    C = {}
    for s in svs:
        A = objs[s][['c', 'c_err']]; m = L[L.survey == s].set_index('obj').mid; C[s] = A.join(m).dropna(subset=['mid']).groupby('mid').first()
    maps = {}
    for a in svs:
        for b in svs:
            if a == b: continue
            j = C[a].join(C[b], lsuffix='_a', rsuffix='_b', how='inner'); j = j[(j.c_err_a < 0.03) & (j.c_err_b < 0.03) & np.isfinite(j.c_a) & np.isfinite(j.c_b)]
            if len(j) < 50: continue
            p = np.polyfit(j.c_a, j.c_b, 2); res = j.c_b - np.polyval(p, j.c_a); maps[(a, b)] = (p, float(1.4826 * np.median(np.abs(res - np.median(res)))), len(j))
    summ = dict(field=f, surveys=svs, n_stars=int(S.shape[0]), iterations=it + 1, convergence=conv, changed_last=changed, cycle_detached=n_cyc, apply_arms={s: arms.get(s, arm) for s in svs if s != 'rubin'}, combos=S.surveys.value_counts().to_dict(), ambiguous_last=amb_total,
                colour_maps={f'{a}->{b}': dict(n=n, scatter=sc, poly=p.tolist()) for (a, b), (p, sc, n) in maps.items()}, created=time.strftime('%F %T'))
    for s in svs:
        m = L[L.survey == s].set_index('obj').mid; own = objs[s][['c', 'c_err', 'c_src']].join(m)
        best_c, best_e, best_s = own.c.values.copy(), own.c_err.values.copy(), np.where(np.isfinite(own.c), s, '').astype(object)
        for a in svs:
            if a == s or (a, s) not in maps: continue
            p, sc, _ = maps[(a, s)]; ca = C[a].reindex(own.mid.values)
            cm = np.polyval(p, ca.c.values); em = np.hypot(np.abs(np.polyval(np.polyder(p), ca.c.values)) * ca.c_err.values, sc)
            better = np.isfinite(cm) & (~np.isfinite(best_e) | (em < best_e))
            best_c[better], best_e[better], best_s[better] = cm[better], em[better], a
        out = pd.DataFrame(dict(obj=own.index.values, c_xs=best_c, c_xs_err=best_e, c_xs_src=best_s))
        dst = (SPECS['rubin_g' if s == 'rubin' else s]['root'] / f) / 'colours_xs.parquet'
        out.to_parquet(dst, index=False)
        summ[f'colour_{s}'] = dict(n_own=int(np.isfinite(own.c).sum()), n_xs=int(np.isfinite(best_c).sum()), src=pd.Series(best_s).value_counts().to_dict(),
                                   median_err_own=float(np.nanmedian(own.c_err)), median_err_xs=float(np.nanmedian(best_e)))
    json.dump(summ, open(od / 'summary.json', 'w'), indent=1, default=str)
    CM.log(f'{f}: {conv} after {it + 1} iterations; {S.shape[0]:,} stars; combos {S.surveys.value_counts().head(7).to_dict()} ({time.time() - t0:.0f} s)')


if __name__ == '__main__':
    run(sys.argv[1], *(sys.argv[2:3]))
