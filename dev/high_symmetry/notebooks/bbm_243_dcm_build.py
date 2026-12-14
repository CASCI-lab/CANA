# %% [markdown]
# BBM id-243 — Dynamics Canalization Map (DCM) build timing
#
# Load the Rheumatoid Arthritis multi-cellular model (853 nodes) and build
# the network DCM via ``BooleanNetwork.dynamics_canalization_map``.
# Report wall time for load and DCM construction, plus graph size stats.
#
# Output tees to ``high_symmetry/logs/bbm_243_dcm_build.log``.

# %%
from __future__ import annotations

import sys
import time
from pathlib import Path

# Allow ``python notebooks/bbm_243_dcm_build.py`` from any cwd.
_NOTEBOOK_DIR = Path(__file__).resolve().parent
_PKG = _NOTEBOOK_DIR.parent
_DEV = _PKG.parent
for p in (_DEV, _PKG.parent.parent):
    s = str(p)
    if s not in sys.path:
        sys.path.insert(0, s)

from high_symmetry.paths import (
    BBM_MODELS,
    BBM_MODELS_ALT,
    LOGS_DIR,
    ensure_cana_on_path,
)

ensure_cana_on_path()

from cana.boolean_network import BooleanNetwork  # noqa: E402

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

MODEL_NAME = (
    "[id-243]__[var-853]__[in-223]__[RHEUMATOID-ARTHRITIS-MULTI-CELLULAR]"
)
# Match stock tutorial / DCM draw defaults unless overridden here.
SIMPLIFY = True
BUILDER = "legacy"
REMOVE_ISOLATES = True

NOTEBOOK_NAME = "bbm_243_dcm_build"
LOG_PATH = LOGS_DIR / f"{NOTEBOOK_NAME}.log"


def _model_path() -> Path:
    tried = []
    for root in (BBM_MODELS, BBM_MODELS_ALT):
        path = root / MODEL_NAME / "model.bnet"
        tried.append(path)
        if path.is_file():
            return path
    raise FileNotFoundError(
        "BBM id-243 model.bnet not found; tried:\n  "
        + "\n  ".join(str(p) for p in tried)
    )


class TeeLogger:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self._fh = path.open("w", encoding="utf-8")

    def info(self, msg: str = "") -> None:
        print(msg, flush=True)
        self._fh.write(msg + "\n")
        self._fh.flush()

    def close(self) -> None:
        self._fh.close()


# %% [markdown]
# ## Load model and build DCM


# %%
def main() -> int:
    log = TeeLogger(LOG_PATH)
    try:
        model = _model_path()
        log.info(f"model={model}")
        log.info(
            f"dcm_kwargs simplify={SIMPLIFY} builder={BUILDER!r} "
            f"remove_isolates={REMOVE_ISOLATES}"
        )

        t_load0 = time.perf_counter()
        N = BooleanNetwork.from_file(str(model), name="BBM-243-RA")
        t_load = time.perf_counter() - t_load0
        log.info(f"loaded Nnodes={N.Nnodes} in {t_load:.3f}s")

        t_dcm0 = time.perf_counter()
        DCM = N.dynamics_canalization_map(
            simplify=SIMPLIFY,
            builder=BUILDER,
            remove_isolates=REMOVE_ISOLATES,
        )
        t_dcm = time.perf_counter() - t_dcm0

        n_nodes = DCM.number_of_nodes()
        n_edges = DCM.number_of_edges()
        log.info(
            f"DCM built in {t_dcm:.3f}s  "
            f"nodes={n_nodes} edges={n_edges} name={DCM.name!r}"
        )
        log.info(f"total_wall={t_load + t_dcm:.3f}s  (load={t_load:.3f}s + dcm={t_dcm:.3f}s)")
        log.info(f"wrote {LOG_PATH}")
        return 0
    finally:
        log.close()


if __name__ == "__main__":
    raise SystemExit(main())
