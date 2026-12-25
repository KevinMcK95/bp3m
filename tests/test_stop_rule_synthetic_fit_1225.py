"""Audit review 63 (12-25): the two-phase stopping rule BP3M_PARAM_SETTLE on a REAL BP3MSolver.fit, small and in memory.

Six images in two epochs of 80 stars.  The stated HST position errors of the second epoch are four times too small, so the
per-image error factor has to grow once Phase B switches it on.  Three fits of the same data:
    base  BP3M_PARAM_SETTLE=off (the stop before 12-25; was 'nothing set')      ps  BP3M_PARAM_SETTLE=0.05      ref  BP3M_MIN_PHASE_B=10 (the test tool)
What is asserted is the mark D1 of the field tests in miniature: with the rule the image parameters agree with the reference;
and, in the seeds chosen for it, today's stop does NOT (so the test would notice a rule that no longer acts).

Limits, stated: the seeds were chosen after looking (of seeds 1-8, three show an early stop of today's rule: 1, 3, 7; in the
other five all three fits agree); the Gaia side is the plain DR3 branch (no d4k model package in a unit test); no chip offsets,
no outliers, no two-parameter stars; the fits run on the production switch defaults of 12-24 (admission retrial on), and
with the suite's legacy values the same seeds behave differently (seed 1: no stop refused).  The field tests (jobs 1384t, 1384w, 1384x) remain the evidence for real data."""
import contextlib
import io
import numpy as np
import pandas as pd
import pytest
from bp3m import solver as SV

DEG = np.pi / 180


def _build(seed, n_star=80, noise_mult=(1.0, 4.0)):
    rng = np.random.default_rng(seed); ra0, dec0, ps = 10.0, 20.0, 50.0
    gid = (np.arange(n_star) + 1) * 128
    dra = rng.uniform(-80, 80, n_star) * 1e3; ddec = rng.uniform(-80, 80, n_star) * 1e3            # mas from the centre
    pm = rng.normal(0, 2.0, (n_star, 2)); sig = dict(pos=0.2, pm=0.25, plx=0.25)
    cat = pd.DataFrame({'Gaia_id': gid, 'source_id': gid, 'gmag': rng.uniform(17, 20, n_star), 'Gaia_time': 2016.0,
                        'ra': ra0 + dra / 3.6e6 / np.cos(dec0 * DEG) + rng.normal(0, sig['pos'], n_star) / 3.6e6 / np.cos(dec0 * DEG),
                        'dec': dec0 + ddec / 3.6e6 + rng.normal(0, sig['pos'], n_star) / 3.6e6,
                        'pmra': pm[:, 0] + rng.normal(0, sig['pm'], n_star), 'pmdec': pm[:, 1] + rng.normal(0, sig['pm'], n_star),
                        'parallax': rng.normal(0, sig['plx'], n_star), 'ra_error': sig['pos'], 'dec_error': sig['pos'],
                        'pmra_error': sig['pm'], 'pmdec_error': sig['pm'], 'parallax_error': sig['plx'], 'pseudocolour': np.nan,
                        'ruwe': 1.0, 'astrometric_excess_noise_sig': 0.0, 'gaia_astrometry_dropped': False})
    for c in ('ra_dec', 'ra_parallax', 'ra_pmra', 'ra_pmdec', 'dec_parallax', 'dec_pmra', 'dec_pmdec', 'parallax_pmra',
              'parallax_pmdec', 'pmra_pmdec'):
        cat[c + '_corr'] = 0.0
    images, spi = {}, {}; err = 0.02
    for k, (yr, rot, mult) in enumerate([(2006.0, 0.0, noise_mult[0])] * 3 + [(2022.0, 35.0, noise_mult[1])] * 3):
        name = f'jsyn{k:02d}abq'; mjd = 51544.5 + (yr - 2000.0 + 0.01 * k) * 365.25; dt = (yr + 0.01 * k) - 2016.0
        th = (rot + k) * DEG; a, b, c, d = np.cos(th), np.sin(th), -np.sin(th), np.cos(th)
        ra_t = ra0 + (dra + pm[:, 0] * dt) / 3.6e6 / np.cos(dec0 * DEG); de_t = dec0 + (ddec + pm[:, 1] * dt) / 3.6e6
        xs, ys = SV.plane_project(ra_t, de_t, ra0, dec0, ps)
        Xc = a * xs + c * ys + mult * err * rng.standard_normal(n_star); Yc = b * xs + d * ys + mult * err * rng.standard_normal(n_star)
        images[name] = dict(ra0=ra0, dec0=dec0, pixel_scale=ps, orig_pixel_scale=ps, rotation_deg=rot + k, orig_rot_deg=rot + k,
                            pixel_scale_ratio=1.0, on_skew=0.0, off_skew=0.0, hst_time_mjd=mjd, instrument='ACS', detector='WFC',
                            filter='F606W', Xo=2048.0, Yo=2048.0, Wo=0.0, Zo=0.0, AG=a, BG=b, CG=c, DG=d)
        spi[name] = pd.DataFrame({'Gaia_id': gid, 'X': Xc + 2048.0, 'Y': Yc + 2048.0, 'x_hst_err': err, 'y_hst_err': err,
                                  'xy_hst_corr': 0.0, 'q_hst': 0.05, 'use_for_alignment': True, 'use_for_fit': True,
                                  'use_for_align_init_flag': True, 'det_quality_ok': True, 'mag': cat['gmag'].values})
    return SV.BP3MSolver(images, spi, cat, {int(g): i for i, g in enumerate(gid)}, sorted(images), None, fit_chip_offset=False)


def _fit(monkeypatch, seed, env):
    """(image parameters incl. the pointing moved into the tangent point, their errors, solver, printed text)"""
    monkeypatch.setenv('BP3M_GAIA_RELEASE', 'dr3')
    from bp3m.run_provenance import SWITCH_LEGACY
    for k in ('BP3M_PARAM_SETTLE', 'BP3M_MIN_PHASE_B', 'BP3M_ALPHA_SETTLE') + tuple(SWITCH_LEGACY):   # the production defaults of
        monkeypatch.delenv(k, raising=False)                                                      # 12-24, not the suite's legacy values
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        s = _build(seed); out = s.fit(n_iter=50, inflate_hst_errors=True, two_phase_align=True)
    r = np.asarray(out[0]).reshape(-1, 6).copy(); im = [s.images[n] for n in s.image_names]
    r[:, 4] += [(m['ra0_current'] - m['ra0']) * 3.6e6 * np.cos(m['dec0'] * DEG) for m in im]
    r[:, 5] += [(m['dec0_current'] - m['dec0']) * 3.6e6 for m in im]
    return r.ravel(), np.sqrt(np.diag(np.asarray(out[1]))), s, buf.getvalue()


def _three(monkeypatch, seed):
    return {t: _fit(monkeypatch, seed, e) for t, e in (('base', {'BP3M_PARAM_SETTLE': 'off'}), ('ps', {'BP3M_PARAM_SETTLE': '0.05'}), ('ref', {'BP3M_PARAM_SETTLE': 'off', 'BP3M_MIN_PHASE_B': '10'}))}


@pytest.mark.parametrize('seed', [1, 3, 7])
def test_rule_reaches_the_reference_where_todays_stop_is_early(monkeypatch, seed):
    R = _three(monkeypatch, seed); sd = R['ref'][1]
    far = lambda a: float(np.max(np.abs(R[a][0] - R['ref'][0]) / sd))
    stop = R['ps'][2].fit_stop
    assert stop['settled'] is True and stop['param_settle'] == 0.05 and stop['last_move_sigma'] <= 0.05, stop
    assert R['ps'][3].count('put off') >= 1                                  # the rule did act: a stop was refused first
    assert far('ps') <= 0.1, far('ps')                                       # mark D1: within 0.1 sigma of 10 forced iterations
    assert far('base') > 0.5, ("today's stop agrees with the reference in this seed: the test no longer shows what the "
                               "rule is for; choose data where it does, do not delete this line", far('base'))
    assert getattr(R['base'][2], 'fit_stop', None) is None                   # nothing recorded when the rule is not in effect
    n = lambda t: int(sum(d['use_for_fit'].sum() for d in R[t][2]._img_data.values()))
    assert n('ps') == n('ref') and n('base') < n('ref')                      # the early stop left detections out


def test_rule_changes_nothing_where_the_fit_had_settled(monkeypatch):
    R = _three(monkeypatch, 2); sd = R['ref'][1]
    assert R['ps'][3].count('put off') == 0 and R['ps'][2].fit_stop['settled'] is True
    for t in ('base', 'ps'):
        assert float(np.max(np.abs(R[t][0] - R['ref'][0]) / sd)) <= 1e-6


def test_nothing_set_runs_the_rule_and_off_runs_without_it(monkeypatch):
    """12-25: BP3M_PARAM_SETTLE=0.05 is the default (was: nothing set = no rule, and this test said 'off runs as unset')."""
    a = _fit(monkeypatch, 1, {}); p = _fit(monkeypatch, 1, {'BP3M_PARAM_SETTLE': '0.05'}); b = _fit(monkeypatch, 1, {'BP3M_PARAM_SETTLE': 'off'})
    assert np.array_equal(a[0], p[0]) and np.array_equal(a[1], p[1]) and a[2].fit_stop['param_settle'] == 0.05
    assert getattr(b[2], 'fit_stop', None) is None and not np.array_equal(a[0], b[0])        # seed 1: today's stop was early
    with pytest.raises(ValueError, match='removed'):
        _fit(monkeypatch, 1, {'BP3M_ALPHA_SETTLE': '0.02'})
