"""Offline mode (12-17): BP3M_OFFLINE=1 (set by bp3m_run --offline, inherited by every subprocess and worker) refuses any network use.

install_guard() replaces socket.getaddrinfo / create_connection / socket.connect / connect_ex with a function that raises OfflineError
naming the host, and turns off astropy's internet access (utils.data.conf.allow_internet, iers.conf.auto_download / auto_max_age).
refuse(what, hint) is the explicit check at each known network call site, so the error names the missing local input instead of a host.
Installed at `import bp3m` when BP3M_OFFLINE=1, so forkserver / multiprocessing workers and subprocess pythons that import bp3m get it too.
"""
import os
import socket

ENV = 'BP3M_OFFLINE'


class OfflineError(RuntimeError):
    pass


def active() -> bool:
    return os.environ.get(ENV, '') == '1'


def refuse(what: str, hint: str = '') -> None:
    """Raise OfflineError when offline; no-op otherwise."""
    if active():
        raise OfflineError(f'BP3M offline ({ENV}=1): refusing network use: {what}' + (f' -- {hint}' if hint else ''))


_installed = False


def install_guard() -> None:
    global _installed
    if _installed:
        return
    os.environ[ENV] = '1'

    def _host(args):
        a = args[0] if args else None
        return a[0] if isinstance(a, tuple) and a else a

    def _block(name):
        def f(*args, **kw):
            h = _host(args[1:]) if name in ('connect', 'connect_ex') else _host(args)
            if name in ('connect', 'connect_ex') and args and getattr(args[0], 'family', None) == getattr(socket, 'AF_UNIX', None):
                return _orig[name](*args, **kw)            # local unix sockets (multiprocessing, forkserver) stay allowed
            raise OfflineError(f'BP3M offline ({ENV}=1): network call refused: socket.{name} to {h!r}')
        return f

    _orig = {'getaddrinfo': socket.getaddrinfo, 'create_connection': socket.create_connection,
             'connect': socket.socket.connect, 'connect_ex': socket.socket.connect_ex}
    socket.getaddrinfo = _block('getaddrinfo')
    socket.create_connection = _block('create_connection')
    socket.socket.connect = _block('connect')
    socket.socket.connect_ex = _block('connect_ex')
    try:
        from astropy.utils import data as _d
        _d.conf.allow_internet = False
    except Exception:
        pass
    try:
        from astropy.utils import iers as _i
        _i.conf.auto_download = False
        _i.conf.auto_max_age = None
    except Exception:
        pass
    _installed = True
