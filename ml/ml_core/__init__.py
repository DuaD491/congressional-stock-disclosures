"""Shared library for the congressional-trades ML pipeline.

Single source of truth for:

- ``feature_config``  feature column lists, feature modes, and the focused
  Shallow-MLP post-standardization scaling factors
- ``event_frame``     column defaults shared by every train/val/test split
- ``datasets``        loading historical + live events and walk-forward splits
- ``models``          the model zoo (``model_specs``) and scoring helpers
- ``metrics``         AUC / top-decile precision / top-decile excess return
- ``design``          standardized design matrices (generic and focused MLP)
- ``portfolio``       fixed-capital portfolio simulation and SPY benchmarks

Experiment scripts in ``ml/`` import from here. The historical experiment
scripts keep working because the old module-level names re-export from this
package.
"""
import sys
from pathlib import Path

# The ml/ directory uses flat top-level modules (committee_sector_features,
# vix_features, ...). Make them importable no matter where ml_core is
# imported from (tests, scripts run from the repo root, etc.).
_ML_DIR = str(Path(__file__).resolve().parents[1])
if _ML_DIR not in sys.path:
    sys.path.insert(0, _ML_DIR)
