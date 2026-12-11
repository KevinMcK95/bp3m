"""j04b (calib_joint_1209, 12-09): COPY of dr4_bp3m/d4kin_1208/scripts/fetch_spur_ids_1209b.py for the Roman cones; changes: BASE fixed to the
rollout dir (read-only overlap checks), overlap also checked against spur_fetch_all_1209a/b request ids.  Original docstring follows.
"""
"""fetch_spur_ids_1209b.py IDS.npy OUTDIR  = fetch_spur_ids_1209.py with ONE change (12-09 12:20): a job not finished after 600 s (was 3600 s)
is ABORTED at ESA (DELETE, so no orphan job keeps running = still one stream) and counts as a failed try (6 tries, back-off as before).
Reason: chunk 16 of request A sat EXECUTING for 1 h (other chunks take ~20 s).  Resumes the same OUTDIR (chunk files are identical).
--- fetch_spur_ids_1209.py header ---
fetch_spur_ids_1209.py IDS.npy OUTDIR  (BP3M d4kin rollout 12-09; copy of fetch_spur_lmcq.py that takes an id file)

gaiadr4.spurious_signal (TAP-only) for the ids in IDS.npy (sorted unique int64 6p ids, built by census_1209.py = every 6p row of every DR4
table on disk NOT in spur_index/requested_ids.npy nor spur_fetch_lmcq/request_ids.npy; re-checked here: hard error on overlap).
chunk() unchanged from fetch_spur_lmcq.py (itself COPIED from pop_fit_review/dr4_online/pass1/wide_inputs/fetch_spur_wide_async.py):
ESA TAP async, anonymous (no credentials), IN-lists of CHUNK = 20000 ids, ONE stream, 6 tries with 60 s x try back-off, job deleted after download.
Resumable: OUTDIR/request_ids.npy is written once (a copy of IDS.npy); chunk k -> OUTDIR/chunks/c_<k>.parquet (+ .done); finished chunks skipped.
At the end: OUTDIR/rows.parquet + OUTDIR/done.json (n_ids, n_rows, n_sig35).  A source without a row is simply absent.
Hard errors (no fallback): id integrity, a chunk failing after 6 tries (= ESA refusing / down: stop and report), duplicate / foreign ids."""
import os, sys, io, json, time, hashlib, numpy as np, pandas as pd, pyarrow.parquet as pq, requests
IDF = os.path.abspath(sys.argv[1]); OUT = os.path.abspath(sys.argv[2]); BASE = '/home/jupyter-kmckinnon/data_bootes/bp3m/dr4_bp3m/d4kin_1208'   # calib_joint_1209 copy: overlap checks against the rollout's index (read only)
SRC = '/home/jupyter-kmckinnon/data_bootes/bp3m/pop_fit_review/dr4_online/pass1/wide_inputs/fetch_spur_wide_async.py'
URL = 'https://gea.esac.esa.int/tap-server/tap/async'; CHUNK = 20000
def say(s): print(time.strftime('[%m-%d %H:%M:%S] ') + s, flush=True)
def chunk(ids):                                                             # copied from fetch_spur_wide_async.py chunk(); SELECT list reduced
    q = f"SELECT solution_id, source_id, astro_n_obs, astro_scanangle_sig35 FROM gaiadr4.spurious_signal WHERE source_id IN ({','.join(map(str, ids))})"; err = ''; hd = {'User-Agent': 'python-tap-client'}
    for a in range(6):
        try:
            r = requests.post(URL, data=dict(REQUEST='doQuery', LANG='ADQL', FORMAT='csv', PHASE='RUN', QUERY=q), timeout=900, headers=hd, allow_redirects=False)
            job = r.headers.get('Location', '')
            if r.status_code != 303 or '/tap/async/' not in job: err = f'submit HTTP {r.status_code} {r.text[-200:]!r}'
            else:
                t1 = time.time(); ph = ''
                while time.time() - t1 < 600:
                    ph = requests.get(job + '/phase', timeout=120, headers=hd).text.strip()
                    if ph in ('COMPLETED', 'ERROR', 'ABORTED'): break
                    time.sleep(5)
                if ph == 'COMPLETED':
                    r = requests.get(job + '/results/result', timeout=900, headers=hd)
                    if r.status_code == 200 and r.text.startswith('solution_id'):
                        T = pd.read_csv(io.StringIO(r.text), dtype={'source_id': np.int64, 'solution_id': np.int64})
                        if T.source_id.duplicated().any() or not np.isin(T.source_id.to_numpy(), ids).all(): raise SystemExit('reply id integrity')
                        if len(T) > len(ids): raise SystemExit('reply has more rows than ids')
                        requests.delete(job, timeout=120, headers=hd)
                        return T
                    err = f'result HTTP {r.status_code} {r.text[:200]!r}'
                else:
                    err = f'job phase {ph!r} {job}'
                    if ph not in ('ERROR', 'ABORTED'):
                        try: requests.delete(job, timeout=120, headers=hd); err += ' (aborted at ESA)'
                        except requests.RequestException as e2: err += f' (abort failed: {e2!r:.100})'
        except requests.RequestException as e: err = repr(e)[:200]
        say(f'   retry {a + 1}: {err}'); time.sleep(60 * (a + 1))
    raise SystemExit(f'chunk failed after 6 tries: {err}')


if __name__ == '__main__':
    os.makedirs(OUT + '/chunks', exist_ok=True)
    if os.path.exists(OUT + '/done.json'): raise SystemExit(f'{OUT}/done.json exists (finished)')
    rf = OUT + '/request_ids.npy'
    if not os.path.exists(rf):
        ids = np.load(IDF)
        if ids.dtype != np.int64 or len(ids) == 0 or not (np.diff(ids) > 0).all() or not (ids % 128 == 0).all() or ids.min() <= 0: raise SystemExit('id file integrity')
        for hf in (BASE + '/spur_index/requested_ids.npy', BASE + '/spur_fetch_lmcq/request_ids.npy', BASE + '/spur_fetch_all_1209a/request_ids.npy', BASE + '/spur_fetch_all_1209b/request_ids.npy'):
            have = np.load(hf, mmap_mode='r'); k = np.minimum(np.searchsorted(have, ids), len(have) - 1)
            if (np.asarray(have[k]) == ids).any(): raise SystemExit(f'id file overlaps {hf}')
        np.save(rf, ids)
        json.dump(dict(id_file=IDF, id_file_sha256=hashlib.sha256(open(IDF, 'rb').read()).hexdigest(), n_request=int(len(ids)), chunk=CHUNK, copied_from=SRC,
                       copied_from_sha256=hashlib.sha256(open(SRC, 'rb').read()).hexdigest(), script_sha256=hashlib.sha256(open(os.path.abspath(__file__), 'rb').read()).hexdigest(),
                       created=time.strftime('%F %T')), open(OUT + '/request.json', 'w'), indent=1)
    ids = np.load(rf); nch = (len(ids) + CHUNK - 1) // CHUNK; t0 = time.time(); nnew = 0
    say(f'{len(ids):,} ids, {nch} chunks of {CHUNK}')
    for k in range(nch):
        f = OUT + f'/chunks/c_{k:04d}.parquet'
        if os.path.exists(f + '.done'): continue
        sub = ids[k * CHUNK:(k + 1) * CHUNK]; t1 = time.time(); T = chunk(sub)
        T.to_parquet(f + '.part', index=False); os.replace(f + '.part', f); open(f + '.done', 'w').write(f'{len(sub)} {len(T)}\n'); nnew += 1
        el = time.time() - t0; say(f'chunk {k + 1}/{nch}: {len(sub):,} ids -> {len(T):,} rows ({int(T.astro_scanangle_sig35.notna().sum()):,} sig35) in {time.time() - t1:.0f}s; '
                                    f'ETA {el / nnew * (nch - k - 1) / 60:.0f} min')
    P = pd.concat([pd.read_parquet(OUT + f'/chunks/c_{k:04d}.parquet') for k in range(nch)], ignore_index=True)
    if P.source_id.duplicated().any() or not np.isin(P.source_id.to_numpy(), ids).all(): raise SystemExit('combined reply id integrity')
    P = P.sort_values('source_id').reset_index(drop=True); P.to_parquet(OUT + '/rows.parquet', index=False)
    json.dump(dict(n_ids=int(len(ids)), n_rows=int(len(P)), n_sig35=int(P.astro_scanangle_sig35.notna().sum()), n_missing_rows=int(len(ids) - len(P)), seconds_this_run=round(time.time() - t0, 1),
                   finished=time.strftime('%F %T')), open(OUT + '/done.json', 'w'), indent=1)
    say(f'=== SPUR 1209 DONE: {len(ids):,} requested, {len(P):,} rows, {len(ids) - len(P):,} without a row')
