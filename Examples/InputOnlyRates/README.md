# Input-only EUR swap

This example uses the existing `Examples/MinimalSetup/Input` market and trade definition as its source. The runnable acceptance script copies only those inputs into two fresh temporary directories, enables only NPV and cashflow analytics, prices one EUR fixed versus EUR-EURIBOR-6M swap with the Python CLI, then runs native ORE independently in the second directory.

PythonORE follows the active `default` market configuration to build the separate EUR1D discount and EUR6M forwarding curves. Direct zero quotes use the linked Zero conventions for spot lag, calendar, day counter, compounding, and the curve's configured interpolation day counter. The current supported scope is one EUR vanilla fixed/6M-float swap, EUR NPV base, NPV and cashflow reports only. Curves reports, XVA, sensitivity, other indices/currencies, and other product structures fail explicitly.

Run with a native ORE executable:

```bash
python scripts/run_input_only_eur_swap_acceptance.py \
  --ore-exe /path/to/ore
```

The acceptance compares the full report schemas and every output field, using a `1e-6` tolerance for numeric fields. On the MinimalSetup case, Python NPV matches fresh ORE exactly at EUR 1,335.214177; all 60 cashflow rows match within `9.1e-10`.
