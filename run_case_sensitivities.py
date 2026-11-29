#!/usr/bin/env python3
"""Run portfolio sensitivities using AAD or Python quote bumps."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if SRC.exists() and str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def main() -> int:
    from native_xva_interface import run_case_sensitivities

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ore_xml", type=Path, help="Path to the case's ore.xml")
    parser.add_argument("--metric", choices=("NPV", "CVA"), default="CVA")
    parser.add_argument("--method", choices=("auto", "aad", "quote-bump"), default="auto")
    parser.add_argument("--trade-id", default=None)
    parser.add_argument("--netting-set", default=None)
    parser.add_argument("--quote-key", action="append", dest="quote_keys")
    parser.add_argument("--shift", type=float, default=1.0e-4)
    parser.add_argument("--paths", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    risk = run_case_sensitivities(
        args.ore_xml,
        metric=args.metric,
        method=args.method,
        trade_id=args.trade_id,
        netting_set=args.netting_set,
        quote_keys=args.quote_keys,
        shift=args.shift,
        paths=args.paths,
        seed=args.seed,
    )
    print(f"metric={risk.metric} method={risk.method} value={risk.value:.10g}")
    print(f"trades={len(risk.trade_ids)} shift={risk.shift:g}")
    if risk.reason:
        print(f"reason={risk.reason}")
    if risk.rows and risk.rows[0][1] is not None:
        print("curve,node_years,signed_dv01")
        for curve, tenor, value in risk.rows:
            print(f"{curve},{tenor:.10g},{value:.10g}")
    else:
        print("quote_key,signed_bump_change")
        for quote, _, value in risk.rows:
            print(f"{quote},{value:.10g}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
