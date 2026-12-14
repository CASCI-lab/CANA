# -*- coding: utf-8 -*-
"""Probe full-orbit two-symbol bypass on BBM id-243 (RA multi-cellular).

Confirms the OR-heavy polarities that hung schematodes hit the bypass.
"""
from __future__ import annotations

import sys
from pathlib import Path

# Allow ``python notebooks/bbm_243_full_orbit_probe.py`` from any cwd.
_NOTEBOOK_DIR = Path(__file__).resolve().parent
_PKG = _NOTEBOOK_DIR.parent
_DEV = _PKG.parent
for p in (_DEV, _PKG.parent.parent):
    s = str(p)
    if s not in sys.path:
        sys.path.insert(0, s)

from high_symmetry.bypass import try_two_symbols_bypass
from high_symmetry.paths import (
    BBM_MODELS,
    BBM_MODELS_ALT,
    LOGS_DIR,
    ensure_cana_on_path,
)

ensure_cana_on_path()

from cana.boolean_network import BooleanNetwork  # noqa: E402
from cana.function_outputs.expression import positional_names  # noqa: E402
from cana.function_outputs.one_symbol import primes_to_one_symbol  # noqa: E402
from cana.one_symbol.cascade import on_off_primes_from_expression  # noqa: E402

MODEL_NAME = (
    "[id-243]__[var-853]__[in-223]__[RHEUMATOID-ARTHRITIS-MULTI-CELLULAR]"
)

# Former schematodes timeouts (OR-heavy polarity).
EXPECTED_TIMEOUT_NODES = [
    "v_GNAI3_Fibroblast___Cytoplasm",
    "v_GRB2_Fibroblast___Cytoplasm",
    "v_IKK_complex_M1_macrophage___Cytoplasm",
    "v_osteoclastogenesis_signal_phenotype",
    "v_proliferation_survival_fibroblast_phenotype",
    "v_Cell_chemotaxis_migration_fibroblast_phenotype",
    "v_Matrix_degradation_signal_phenotype",
    "v_apoptosis_M2_macrophage_phenotype",
    "v_apoptosis_fibroblast_phenotype",
    "v_PI3K_M1_macrophage___Cytoplasm",
    "v_PI3K_phosphorylated",
    "v_apoptosis_M1_macrophage_phenotype",
    "v_angiogenesis_signal_phenotype",
    "v_PIK3R5_phosphorylated",
    "v_proliferation_survival_M1_macrophage_phenotype",
    "v_proliferation_survival_M2_macrophage_phenotype",
    "v_PI3K_M2_macrophage__cytoplasm",
    "v_inflammation_signal_phenotype",
]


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


def main() -> int:
    model = _model_path()
    print(f"loading {model}", flush=True)
    N = BooleanNetwork.from_file(str(model))
    print(f"Nnodes={N.Nnodes}", flush=True)

    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    log_path = LOGS_DIR / "bbm_243_full_orbit_probe.log"

    expected = set(EXPECTED_TIMEOUT_NODES)
    heavy_hits = []
    both_hits = 0
    on_only = 0
    off_only = 0
    misses = 0
    cascade_fail = 0

    lines = []
    for n in N.nodes:
        expr = n.function.positional_expression
        r = on_off_primes_from_expression(expr)
        if r.status != "ok":
            cascade_fail += 1
            lines.append(f"CASCADE_FAIL k={n.k} {n.name} {r.status} {r.message}")
            continue
        os_ = primes_to_one_symbol(
            r.on_primes, r.off_primes, input_names=positional_names(n.k)
        )
        pi0 = os_.get(0, set())
        pi1 = os_.get(1, set())
        ts0, ts1, meta = try_two_symbols_bypass(pi0, pi1)
        if meta["both_hit"]:
            both_hits += 1
        elif meta["on_hit"] and not meta["off_hit"]:
            on_only += 1
        elif meta["off_hit"] and not meta["on_hit"]:
            off_only += 1
        else:
            misses += 1

        # OR-heavy = larger polarity
        heavy = "on" if len(pi1) >= len(pi0) else "off"
        heavy_hit = meta["on_hit"] if heavy == "on" else meta["off_hit"]
        if n.name in expected:
            tag = "EXPECTED"
            heavy_hits.append((n.name, n.k, heavy, heavy_hit, len(pi0), len(pi1)))
            lines.append(
                f"{tag} k={n.k:2d} heavy={heavy} hit={heavy_hit} "
                f"on={len(pi1)} off={len(pi0)} both={meta['both_hit']} {n.name}"
            )

    print("\n=== expected former timeouts ===", flush=True)
    ok_expected = 0
    for name, k, heavy, hit, n_off, n_on in heavy_hits:
        status = "HIT" if hit else "MISS"
        if hit:
            ok_expected += 1
        print(
            f"  {status} k={k:2d} heavy={heavy} on={n_on} off={n_off} {name}",
            flush=True,
        )

    summary = (
        f"both_hit={both_hits} on_only={on_only} off_only={off_only} "
        f"neither={misses} cascade_fail={cascade_fail}\n"
        f"expected_timeout_heavy_hits={ok_expected}/{len(expected)}"
    )
    print("\n=== summary ===", flush=True)
    print(summary, flush=True)

    log_path.write_text("\n".join(lines) + "\n" + summary + "\n", encoding="utf-8")
    print(f"wrote {log_path}", flush=True)

    if ok_expected != len(expected):
        print("FAIL: not all expected timeout nodes hit bypass on heavy polarity", flush=True)
        return 1
    print("OK: all 18 expected nodes hit full-orbit bypass on heavy polarity", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
