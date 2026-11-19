"""MAST CasJobs (PS1 DR2) session from ~/.casjobs_credentials (user-written, mode 600; CASJOBS_USERID / CASJOBS_PW lines).
The credentials are read here and passed in-process only: never printed, logged or put on a command line.  Any exception
text is scrubbed of the password before it is re-raised.  Usage: from ps1_casjobs import session, run; jobs = session()"""
import os, stat
from pathlib import Path
CRED = Path.home() / '.casjobs_credentials'

def _creds():
    st = CRED.stat()
    if stat.S_IMODE(st.st_mode) & 0o077: raise PermissionError(f'{CRED} must be mode 600')
    kv = dict(l.split('=', 1) for l in CRED.read_text().splitlines() if '=' in l)
    u, p = kv.get('CASJOBS_USERID', '').strip(), kv.get('CASJOBS_PW', '').rstrip('\n')
    if not u or not p: raise ValueError(f'{CRED}: CASJOBS_USERID and CASJOBS_PW lines required')
    return u, p

class _Scrubbed(RuntimeError): pass

def session(context='PanSTARRS_DR2'):
    import mastcasjobs
    u, p = _creds()
    try: return mastcasjobs.MastCasJobs(username=u, password=p, context=context), p
    except Exception as e: raise _Scrubbed(f'{type(e).__name__}: {str(e).replace(p, "***")}') from None

def run(query, task='gd1', fast=True):
    """quick (synchronous) query -> astropy Table; errors scrubbed."""
    jobs, p = session()
    try: return jobs.quick(query, task_name=task, astropy=True)
    except Exception as e: raise _Scrubbed(f'{type(e).__name__}: {str(e).replace(p, "***")}') from None
