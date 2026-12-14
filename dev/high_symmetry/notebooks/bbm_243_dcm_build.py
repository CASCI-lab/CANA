# %% [markdown]
# BBM id-243 — Dynamics Canalization Map (DCM) build timing
#
# Load the Rheumatoid Arthritis multi-cellular model (853 nodes) and build
# the network DCM (same steps as ``BooleanNetwork.dynamics_canalization_map``).
# Report wall time for load and DCM stages (per-node CM, per-node simplify,
# compose, post-compose simplify).
#
# Output tees to ``high_symmetry/logs/bbm_243_dcm_build.log``.

# %%
from __future__ import annotations

import sys
import time
from pathlib import Path

import networkx as nx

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
from cana.graphs.canalizing_map.simplify import (  # noqa: E402
    simplify_canalizing_map,
)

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

        # Same pipeline as BooleanNetwork.dynamics_canalization_map, timed.
        t_dcm0 = time.perf_counter()

        t0 = time.perf_counter()
        CMs = []
        t_per_node_simplify = 0.0
        for node in N.nodes:
            if N.keep_constants or not node.constant:
                cm = node.canalizing_map(builder=BUILDER)
                if SIMPLIFY:
                    t_s0 = time.perf_counter()
                    simplify_canalizing_map(
                        cm, copy=False, remove_isolates=False
                    )
                    t_per_node_simplify += time.perf_counter() - t_s0
                CMs.append(cm)
        t_cm = time.perf_counter() - t0
        t_cm_build = t_cm - t_per_node_simplify

        t0 = time.perf_counter()
        DCM = nx.compose_all(CMs)
        DCM.name = "DCM: %s" % (N.name,)
        t_compose = time.perf_counter() - t0
        n_pre = DCM.number_of_nodes()
        e_pre = DCM.number_of_edges()

        t_post_simplify = 0.0
        if SIMPLIFY:
            t0 = time.perf_counter()
            simplify_canalizing_map(
                DCM, copy=False, remove_isolates=REMOVE_ISOLATES
            )
            t_post_simplify = time.perf_counter() - t0
        elif REMOVE_ISOLATES:
            t0 = time.perf_counter()
            DCM.remove_nodes_from(list(nx.isolates(DCM)))
            t_post_simplify = time.perf_counter() - t0

        t_dcm = time.perf_counter() - t_dcm0
        n_nodes = DCM.number_of_nodes()
        n_edges = DCM.number_of_edges()

        log.info(
            f"DCM built in {t_dcm:.3f}s  "
            f"nodes={n_nodes} edges={n_edges} name={DCM.name!r}"
        )
        log.info(
            f"  stage per_node_cm={t_cm_build:.3f}s  "
            f"(two-symbol schemata + CM graph build)"
        )
        if SIMPLIFY:
            pct = (
                f"  ({100.0 * t_per_node_simplify / t_dcm:.1f}% of DCM time)"
                if t_dcm > 0
                else ""
            )
            log.info(f"  stage per_node_simplify={t_per_node_simplify:.3f}s{pct}")
        log.info(
            f"  stage compose={t_compose:.3f}s  "
            f"pre_post_simplify nodes={n_pre} edges={e_pre}"
        )
        post_label = "post_simplify" if SIMPLIFY else "remove_isolates"
        pct = (
            f"  ({100.0 * t_post_simplify / t_dcm:.1f}% of DCM time)"
            if t_dcm > 0
            else ""
        )
        log.info(f"  stage {post_label}={t_post_simplify:.3f}s{pct}")
        log.info(
            f"total_wall={t_load + t_dcm:.3f}s  "
            f"(load={t_load:.3f}s + dcm={t_dcm:.3f}s)"
        )
        log.info(f"wrote {LOG_PATH}")
        return 0
    finally:
        log.close()


if __name__ == "__main__":
    raise SystemExit(main())
