#!/usr/bin/env python3
"""Turn one or more run_table.sh result files into the table used in the post."""
import json, sys, collections, statistics as st
sp, ram = collections.defaultdict(list), collections.defaultdict(list)
for f in sys.argv[1:]:
    for r in json.load(open(f)):
        if r.get("status") != "ok": continue
        ds, side, mode = r["label"].split("/")[:3]
        sp[(ds, side, mode)].append(r["samples_per_s"]); ram[(ds, side, mode)].append(r.get("sys_mem_consumed_gb") or 0)
m = lambda k: st.mean(sp[k]) if sp[k] else None
g = lambda k: st.mean(ram[k]) if ram[k] else None
f = lambda x: f"{x:,.0f}" if x else "fails"
datasets = sorted({k[0] for k in sp}, key=lambda d: (d != "droid_1.0.1", d))
print("| dataset | same batches: LanceDB, object store | same batches: upstream streaming | LanceDB vs streaming | RAM LanceDB | RAM streaming | global shuffle: LanceDB, object store | global shuffle: upstream, local NVMe | LanceDB vs local |")
print("|---|---|---|---|---|---|---|---|---|")
for ds in datasets:
    w = next((k[2] for k in sp if k[0] == ds and k[1] == "upstream-stream"), None)
    same = m((ds, "lance", f"recorded{w}")) if w else None; stm = m((ds, "upstream-stream", w)) if w else None
    gl, lo = m((ds, "lance", "global")), m((ds, "upstream-local", "global"))
    r1 = f"{same/stm:.1f}x" if same and stm else ""; r2 = f"{gl/lo:.1f}x" if gl and lo else ""
    print(f"| {ds} | {f(same)} | {f(stm)} | {r1} | {g((ds,'lance',f'recorded{w}')) or 0:.0f} GB | {g((ds,'upstream-stream',w)) or 0:.0f} GB | {f(gl)} | {f(lo)} | {r2} |")
