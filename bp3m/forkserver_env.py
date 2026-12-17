"""12-17 field-modes fix.

A multiprocessing forkserver is started once per process and every later forkserver worker is forked from it, so workers
see os.environ as it was when the forkserver started.  With the shared Gaia store, missing tiles are built in Step 1 with a
forkserver pool (gaia_store_build), i.e. before Step 2b sets the field-modes model (BP3M_GAIA_MODEL ...;modes=<npz>); the
cross-match and indv workers then ran without field modes (12-17 runs 1063 / 1071 / 1072).  restart_if_running() stops such
a forkserver once the environment is final, so the next pool starts a fresh one from the current environment.
"""


def restart_if_running(when: str):
    """Stop the process's forkserver if one is running (no pool may be open).  Returns the stopped pid or None."""
    from multiprocessing import forkserver as _fs
    srv = getattr(_fs, '_forkserver', None)
    pid = getattr(srv, '_forkserver_pid', None)
    if pid is None:
        return None
    stop = getattr(srv, '_stop', None)
    if stop is None:
        raise SystemExit(f'forkserver pid {pid} started before {when}, and this Python has no ForkServer._stop: '
                         f'workers would miss the final environment (12-17 modes fix)')
    stop()
    print(f'  forkserver (pid {pid}) had started before {when}: stopped; later worker pools start from the final environment',
          flush=True)
    return pid
