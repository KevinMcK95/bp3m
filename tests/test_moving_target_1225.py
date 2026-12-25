"""Kevin 12-25 (decision 2), audit review 73 and 74: a moving-target exposure (MTFLAG=T) whose pointing moved more than
2 px over the exposure is a failed observation.  The motion is taken from the jitter file (columns Seconds, RA, DEC; one
row per 3 s): net motion from the first to the last usable row, scaled by EXPTIME / (time of last row - time of first
row).  No jitter file, or fewer than 3 usable rows: 'unknown' (neither failed nor passed silently; no GDC label).  The
header estimate (pointing change between exposures) is never used.  Pure module, not wired into any stage."""
import numpy as np
import pytest


def _track(n, step_s=3.0, rate_px_s=0.0, pix=0.04, dec0=-24.5, ang=0.3):
    t = 2.95 + step_s * np.arange(n); d = rate_px_s * (t - t[0]) * pix / 3600.0
    return t, 282.4 + d * np.cos(ang) / np.cos(np.radians(dec0)), dec0 + d * np.sin(ang)


def test_not_a_moving_target_is_not_judged():
    from bp3m import moving_target as MT
    t, ra, de = _track(45, rate_px_s=1.0)
    for flag in ('F', None, '', False):
        v = MT.judge(flag, 134.0, 0.04, t, ra, de)
        assert v['verdict'] == 'not_moving_target' and v['failed'] is False and v['gdc_label_ok'] is True


def test_trail_is_scaled_to_the_full_exposure():
    from bp3m import moving_target as MT
    t, ra, de = _track(45, rate_px_s=0.4)                   # rows span 132 s of a 134 s exposure
    v = MT.judge('T', 134.0, 0.04, t, ra, de)
    assert v['rows'] == 45 and abs(v['net_px'] - 0.4 * 134.0) < 0.02 and abs(v['raw_px'] - 0.4 * 132.0) < 0.02
    assert v['verdict'] == 'fail' and v['failed'] is True and v['gdc_label_ok'] is False
    t, ra, de = _track(4, rate_px_s=0.2)                    # 12 s exposure, 4 rows span 9 s: raw 1.8 px, scaled 2.4 px
    v = MT.judge(True, 12.0, 0.04, t, ra, de)
    assert v['raw_px'] < 2.0 < v['net_px'] and v['verdict'] == 'fail'


def test_below_the_limit_passes_and_the_limit_itself_passes():
    from bp3m import moving_target as MT
    t, ra, de = _track(45, rate_px_s=0.01)
    v = MT.judge('T', 134.0, 0.04, t, ra, de)
    assert v['verdict'] == 'pass' and v['failed'] is False and v['gdc_label_ok'] is True and v['limit_px'] == 2.0
    assert MT.LIMIT_PX == 2.0 and MT.MIN_ROWS == 3
    t, ra, de = _track(45, rate_px_s=0.0)
    assert MT.judge('T', 134.0, 0.04, t, ra, de)['net_px'] == 0.0


def test_unknown_is_neither_failed_nor_labelled():
    from bp3m import moving_target as MT
    for t, ra, de in (_track(2, rate_px_s=5.0), (None, None, None), ([], [], [])):
        v = MT.judge('T', 134.0, 0.04, t, ra, de)
        assert v['verdict'] == 'unknown' and v['failed'] is False and v['gdc_label_ok'] is False and 'trail unknown' in v['reason']
    t, ra, de = _track(45, rate_px_s=5.0); ra[5:] = 0.0; de[3] = np.nan        # unusable rows (zero / not finite) are dropped: 4 left
    assert MT.judge('T', 134.0, 0.04, t, ra, de)['rows'] == 4
    ra[2:] = 0.0
    assert MT.judge('T', 134.0, 0.04, t, ra, de)['verdict'] == 'unknown'
    t, ra, de = _track(45, rate_px_s=5.0)
    for exptime, pix in ((None, 0.04), (0.0, 0.04), (134.0, None), (134.0, 0.0)):   # nothing to scale with: unknown, not a guess
        assert MT.judge('T', exptime, pix, t, ra, de)['verdict'] == 'unknown'
    t2 = np.full(45, 2.95)                                                      # no time span
    assert MT.judge('T', 134.0, 0.04, t2, ra, de)['verdict'] == 'unknown'


def test_judge_files_reads_the_image_and_its_jitter_file(tmp_path):
    from astropy.io import fits
    from bp3m import moving_target as MT
    def flc(name, mt):
        h0 = fits.Header(); h0['MTFLAG'] = mt; h0['EXPTIME'] = 134.0; h0['ROOTNAME'] = name
        h1 = fits.Header(); h1['CD1_1'] = 0.04 / 3600; h1['CD1_2'] = 0.0; h1['CD2_1'] = 0.0; h1['CD2_2'] = 0.04 / 3600
        p = tmp_path / f'{name}_flc.fits'; fits.HDUList([fits.PrimaryHDU(header=h0), fits.ImageHDU(np.zeros((2, 2)), header=h1)]).writeto(p); return p
    def jit(name, exps):
        hd = [fits.PrimaryHDU()]
        for expname, rate in exps:
            t, ra, de = _track(45, rate_px_s=rate)
            e = fits.BinTableHDU.from_columns([fits.Column('Seconds', 'E', array=t), fits.Column('RA', 'D', array=ra), fits.Column('DEC', 'D', array=de)]); e.header['EXPNAME'] = expname; hd.append(e)
        p = tmp_path / f'{name}_jit.fits'; fits.HDUList(hd).writeto(p); return p
    a = flc('icx703c0q', 'T'); ja = jit('icx703c0j', [('icx703c0j', 0.4)])
    v = MT.judge_files(a, [ja]); assert v['verdict'] == 'fail' and abs(v['net_px'] - 53.6) < 0.1 and v['jitter_file'] == ja.name
    # an association's jitter file: the table of THIS exposure is taken, by the first 8 characters of EXPNAME
    b = flc('ibz135ugq', 'T'); jb = jit('ibz135010', [('ibz135ufj', 0.5), ('ibz135ugj', 0.005)])
    assert MT.judge_files(b, [jb])['verdict'] == 'pass'
    assert MT.judge_files(b, [])['verdict'] == 'unknown'                                  # no jitter file
    assert MT.judge_files(b, [ja])['verdict'] == 'unknown'                                # a jitter file without this exposure
    c = flc('jabc01xyq', 'F'); assert MT.judge_files(c, [])['verdict'] == 'not_moving_target'   # not read further
