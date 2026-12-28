#!/usr/bin/env python
"""Task 1 (O-B, O-C; O-A and O-D come from the 36-run benchmark), the reflection ablation (O-D vs O-C on
C05, C09) and the reduced budget (O-D, 5 model calls, C05, C09)."""
import copy
from bench_util import new_dir, run_case, common_cases, COMMON_EXPECTED

out = new_dir("orchestration")
cases = common_cases()
for cid in ("C01", "C02", "C05", "C09"):
    for strategy in ("O-B", "O-C"):
        run_case(out, strategy, cases[cid], COMMON_EXPECTED, env={"VAIDH_ORCH": strategy})
for cid in ("C05", "C09"):
    small = copy.deepcopy(cases[cid])
    small["limits"]["max_model_calls"] = 5
    run_case(out, "O-D_budget5", small, COMMON_EXPECTED)
print("saved to", out)
