# BP3M: Bayesian Pipeline for Proper Motion Measurements
# Simultaneous HST-Gaia alignment and astrometric update

import os as _os
if _os.environ.get('BP3M_OFFLINE', '') == '1':      # 12-17 offline mode: refuse every network call (bp3m/offline.py)
    from .offline import install_guard as _install_offline_guard
    _install_offline_guard()

from .checkpointing import save_inputs, load_inputs, save_results, load_results
