# %% [markdown]
# BBM full-orbit bypass vs schematodes (``k < 7``)
#
# Sweep every BBM ``model.bnet`` update rule with fewer than 7 inputs.
# For each polarity of one-symbol primes:
#
# 1. Try the full-orbit bypass (``try_full_orbit_two_symbol``).
# 2. If it hits, also run ``find_two_symbols_v2`` (schematodes) and check
#    that the two-symbol results match.
# 3. Record wall times for both paths.
#
# Output tees to ``high_symmetry/logs/bbm_full_orbit_vs_schemer/``.

# %%
from __future__ import annotations

import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

# notebooks/ → high_symmetry/ → dev/
_DEV_DIR = Path(__file__).resolve().parents[2]
if str(_DEV_DIR) not in sys.path:
    sys.path.insert(0, str(_DEV_DIR))

from high_k.bbm_rules import iter_bnet_rules, unique_regulators
from high_symmetry.full_orbit import try_full_orbit_two_symbol
from high_symmetry.paths import (
    BBM_MODELS,
    BBM_MODELS_ALT,
    LOGS_DIR,
    ensure_cana_on_path,
)

ensure_cana_on_path()

from cana.canalization.two_symbol import find_two_symbols_v2  # noqa: E402
from cana.function_outputs.expression import positional_names  # noqa: E402
from cana.function_outputs.one_symbol import primes_to_one_symbol  # noqa: E402
from cana.primes.cascade import on_off_primes_from_expression  # noqa: E402

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

MAX_K = 6  # keep rules with k < 7
PROGRESS_EVERY = 500
NOTEBOOK_NAME = "bbm_full_orbit_vs_schemer"
FIG_DIR = LOGS_DIR / NOTEBOOK_NAME
TIMING_LOG_PATH = FIG_DIR / f"{NOTEBOOK_NAME}.log"


def resolve_models_root() -> Path:
    """Prefer the larger / alternate BBM checkout when present."""
    for root in (BBM_MODELS_ALT, BBM_MODELS):
        if root.is_dir():
            return root
    return BBM_MODELS_ALT


def normalize_ts(ts: Sequence) -> List[Tuple[str, frozenset, frozenset]]:
    """Canonicalize TS list for equality (rep + bubble/same-symbol sets)."""
    out = []
    for rep, bubbles, same in ts:
        bub = frozenset(tuple(b) for b in bubbles)
        sm = frozenset(tuple(g) for g in same)
        out.append((str(rep), bub, sm))
    return sorted(out)


def pi_strings(pi_set) -> List[str]:
    """One-symbol cover → sorted unique PI strings."""
    if not pi_set:
        return []
    out = []
    for pi in pi_set:
        if isinstance(pi, str):
            out.append(pi)
        else:
            out.append("".join(str(int(c)) for c in pi))
    return sorted(set(out))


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


# %%
models_root = resolve_models_root()
log = TeeLogger(TIMING_LOG_PATH)
log.info(f"log_path={TIMING_LOG_PATH}")
log.info(f"models_root={models_root}")
log.info(f"MAX_K={MAX_K} (keep k < {MAX_K + 1})")

# Per-polarity hit rows: timing + match
hit_rows: List[Dict[str, Any]] = []
# Aggregate counters
n_rules_seen = 0
n_rules_kept = 0
n_cascade_fail = 0
n_polarity_total = 0  # non-empty polarities among kept rules
n_bypass_hit = 0
n_bypass_miss = 0
n_match = 0
n_mismatch = 0
mismatches: List[str] = []
by_k_hits: Dict[int, int] = defaultdict(int)
by_k_miss: Dict[int, int] = defaultdict(int)

t_sweep0 = time.perf_counter()

for model_name, target, expr in iter_bnet_rules(models_root):
    n_rules_seen += 1
    k = len(unique_regulators(expr))
    if k < 1 or k > MAX_K:
        continue
    n_rules_kept += 1

    r = on_off_primes_from_expression(expr)
    if r.status != "ok":
        n_cascade_fail += 1
        if n_cascade_fail <= 20:
            log.info(
                f"CASCADE_FAIL model={model_name} target={target} k={k} "
                f"status={r.status} msg={r.message!r}"
            )
        continue

    os_ = primes_to_one_symbol(
        r.on_primes, r.off_primes, input_names=positional_names(k)
    )
    polarities = (
        ("off", pi_strings(os_.get(0, set()))),
        ("on", pi_strings(os_.get(1, set()))),
    )

    for pol_name, pis in polarities:
        if not pis:
            # Empty cover: bypass returns []; skip schemer timing (nothing to do)
            continue
        n_polarity_total += 1

        t0 = time.perf_counter()
        bypass = try_full_orbit_two_symbol(pis)
        t_bypass = time.perf_counter() - t0

        if bypass is None:
            n_bypass_miss += 1
            by_k_miss[k] += 1
            continue

        n_bypass_hit += 1
        by_k_hits[k] += 1

        t1 = time.perf_counter()
        legacy = find_two_symbols_v2(
            k=k, prime_implicants=pis, use_full_orbit=False
        )
        t_schemer = time.perf_counter() - t1

        matched = normalize_ts(bypass) == normalize_ts(legacy)
        if matched:
            n_match += 1
        else:
            n_mismatch += 1
            msg = (
                f"MISMATCH model={model_name} target={target} k={k} pol={pol_name} "
                f"bypass={bypass!r} legacy={legacy!r}"
            )
            mismatches.append(msg)
            if len(mismatches) <= 20:
                log.info(msg)

        hit_rows.append(
            {
                "model": model_name,
                "target": target,
                "k": k,
                "pol": pol_name,
                "n_pi": len(pis),
                "t_bypass": t_bypass,
                "t_schemer": t_schemer,
                "match": matched,
            }
        )

    if n_rules_kept % PROGRESS_EVERY == 0:
        log.info(
            f"progress kept={n_rules_kept} seen={n_rules_seen} "
            f"hits={n_bypass_hit} miss={n_bypass_miss} "
            f"mismatch={n_mismatch} elapsed={time.perf_counter() - t_sweep0:.1f}s"
        )

elapsed = time.perf_counter() - t_sweep0
log.info("")
log.info("=== summary ===")
log.info(f"models_root={models_root}")
log.info(f"rules_seen={n_rules_seen} rules_kept_k<7={n_rules_kept}")
log.info(f"cascade_fail={n_cascade_fail}")
log.info(f"nonempty_polarities={n_polarity_total}")
log.info(f"bypass_hit={n_bypass_hit} bypass_miss={n_bypass_miss}")
log.info(f"match={n_match} mismatch={n_mismatch}")
log.info(f"sweep_wall_s={elapsed:.2f}")

log.info("")
log.info("hits / misses by k:")
for k in range(1, MAX_K + 1):
    log.info(f"  k={k}: hit={by_k_hits[k]} miss={by_k_miss[k]}")

if hit_rows:
    tb = [row["t_bypass"] for row in hit_rows]
    ts = [row["t_schemer"] for row in hit_rows]
    ratios = [
        row["t_schemer"] / row["t_bypass"]
        for row in hit_rows
        if row["t_bypass"] > 0
    ]
    log.info("")
    log.info("timing on bypass hits (seconds):")
    log.info(
        f"  bypass  n={len(tb)} sum={sum(tb):.6f} "
        f"median={statistics.median(tb):.6e} mean={statistics.mean(tb):.6e}"
    )
    log.info(
        f"  schemer n={len(ts)} sum={sum(ts):.6f} "
        f"median={statistics.median(ts):.6e} mean={statistics.mean(ts):.6e}"
    )
    if ratios:
        log.info(
            f"  schemer/bypass ratio median={statistics.median(ratios):.2f} "
            f"mean={statistics.mean(ratios):.2f}"
        )

    # Per-k timing
    log.info("")
    log.info("timing by k (bypass hits):")
    by_k_rows: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for row in hit_rows:
        by_k_rows[row["k"]].append(row)
    for k in sorted(by_k_rows):
        rows = by_k_rows[k]
        tb_k = [r["t_bypass"] for r in rows]
        ts_k = [r["t_schemer"] for r in rows]
        log.info(
            f"  k={k} n={len(rows)} "
            f"bypass_med={statistics.median(tb_k):.6e} "
            f"schemer_med={statistics.median(ts_k):.6e} "
            f"bypass_sum={sum(tb_k):.6f} schemer_sum={sum(ts_k):.6f}"
        )
else:
    log.info("no bypass hits; no timing comparison")

# CSV of hit timings for later plotting
csv_path = FIG_DIR / f"{NOTEBOOK_NAME}_hits.csv"
with csv_path.open("w", encoding="utf-8") as fh:
    fh.write("model,target,k,pol,n_pi,t_bypass,t_schemer,match\n")
    for row in hit_rows:
        fh.write(
            f"{row['model']},{row['target']},{row['k']},{row['pol']},"
            f"{row['n_pi']},{row['t_bypass']:.8e},{row['t_schemer']:.8e},"
            f"{int(row['match'])}\n"
        )
log.info(f"wrote {csv_path}")

if n_mismatch:
    log.info(f"FAIL: {n_mismatch} mismatches (see log)")
    status = 1
else:
    log.info("OK: all bypass hits matched schematodes")
    status = 0

log.close()
raise SystemExit(status)
