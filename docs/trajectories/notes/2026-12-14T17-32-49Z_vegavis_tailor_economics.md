# 2026-12-14T17-32-49Z_vegavis_tailor_economics

- **Timestamp:** `2026-12-14T17:32:49Z`
- **Teacher:** `openai/gpt-6.3-astra` (`cot_access=none`, `effort=n/a`)
- **Domain:** `sexos-agent-design`
- **Verifier:** `PASS` via `python3 - <<'PY'
from itertools import combinations
from math import comb
masks=list(combinations(range(100),2))
hits=[sum(i<10 for i in pair) for pair in masks]
assert sum(hits)==990 and hits.count(0)==comb(90,2)
print('100 tasks, 10 affected, 2 sampled:',len(hits),'pairs,',hits.count(0),'miss both')
print('miss probability',hits.count(0)/len(hits))
print('minimum sample for 95% detection',next(k for k in range(101) if comb(90,k)/comb(100,k)<=.05))
for fallback in (0,.1,.25,.5):
    print(fallback,round(100*(1-(.03+fallback)/1),1),'percent savings',next(n for n in range(1,100) if 4+n*(.03+fallback)<n),'runs to profit')
PY` (repaired=False)

## Task
Find leaner alternatives to Hermes features for Vegavis and Tailor, with quantitative tradeoffs.

## Context
SexOS apps/vegavis and apps/tailor. Design study only.

## Trajectory
### Turn 1
**Action:**
```
git log -3 --oneline -- apps/vegavis apps/tailor
```
**Observation:**
```
21b15d210 vegavis: Learn tab in the Soma window and Learn This on a chat message
```

### Turn 2
**Action:**
```
sed -n '612,639p' apps/vegavis/src/app.rs
```
**Observation:**
```
The default provider sends core tools, a short index and USE_TOOL. Named providers send full schemas.
```

### Turn 3
**Action:**
```
rg -n 'tool_planner|context_budget|ToolPlanner|ContextBudgetManager' apps/vegavis/src -g '!tool_planner.rs' -g '!context_budget.rs'
```
**Observation:**
```
apps/vegavis/src/main.rs:11:pub(crate) mod context_budget;
apps/vegavis/src/main.rs:23:pub(crate) mod tool_planner;
```

### Turn 4
**Action:**
```
Read https://hermesagent.com/docs/user-guide/features/cron
```
**Observation:**
```
Hermes supports script-only schedules and event triggers.
```

### Turn 5
**Action:**
```
python3 - <<'PY'
from itertools import combinations
from math import comb
masks=list(combinations(range(100),2))
hits=[sum(i<10 for i in pair) for pair in masks]
assert sum(hits)==990 and hits.count(0)==comb(90,2)
print('100 tasks, 10 affected, 2 sampled:',len(hits),'pairs,',hits.count(0),'miss both')
print('miss probability',hits.count(0)/len(hits))
print('minimum sample for 95% detection',next(k for k in range(101) if comb(90,k)/comb(100,k)<=.05))
for fallback in (0,.1,.25,.5):
    print(fallback,round(100*(1-(.03+fallback)/1),1),'percent savings',next(n for n in range(1,100) if 4+n*(.03+fallback)<n),'runs to profit')
PY
```
**Observation:**
```
100 tasks, 10 affected, 2 sampled: 4950 pairs, 4005 miss both
miss probability 0.8090909090909091
minimum sample for 95% detection 25
0 97.0 percent savings 5 runs to profit
0.1 87.0 percent savings 5 runs to profit
0.25 72.0 percent savings 6 runs to profit
0.5 47.0 percent savings 9 runs to profit

```

## Verifier Notes
Exact sampling arithmetic and hypothetical cost model only. One full run costs 1 unit, setup costs 4, replay costs 0.03 plus a full run on fallback. No app benchmark.
