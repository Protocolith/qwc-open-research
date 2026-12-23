#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Break the threshold-transfer results down by application domain.

Input: the three recorded runs of Gate B and the record of Gate E. No raw data are needed. The domain of a sensor family is the
domain token in the file names of TSB-AD-U; a family whose files belong to several domains is called "Mixed".

This breakdown is descriptive. It was made after the results were known, it was not preregistered, and the groups are small.

Run: python scripts/analysis/domains.py        writes docs/reruns/domains.json and prints two tables
"""
import collections
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[2]
HIST = ROOT / "docs/proofs/hist"
RUNS = ["GateB-TSB-AD-family-transfer", "GateB-expanded-TSB-AD-family-transfer", "GateB-run3-TSB-AD-family-transfer"]
GATE_E = "GateE-multitenant-transfer"
DOMAIN = {
    "CATSv2": "Sensor", "MSL": "Sensor", "SMAP": "Sensor", "SWaT": "Sensor",
    "Daphnet": "Human activity", "OPPORTUNITY": "Human activity",
    "Exathlon": "Facility", "Power": "Facility", "SMD": "Facility",
    "IOPS": "Web service", "NEK": "Web service", "WSD": "Web service",
    "LTDB": "Medical", "MITDB": "Medical", "SED": "Medical", "SVDB": "Medical",
    "MGAB": "Synthetic", "TODS": "Synthetic", "Stock": "Finance", "TAO": "Environment",
    "NAB": "Mixed", "UCR": "Mixed", "YAHOO": "Mixed",
}
METHODS = {"QWC-LSHIFT-fixed": "qwc", "range-check": "range_check", "CUSUM": "cusum", "BOCPD": "bocpd"}


def load(name):
    return json.loads((HIST / f"{name}.json").read_text())


def table(pairs, key):
    groups = collections.defaultdict(list)
    for p in pairs:
        groups[key(p)].append(p)
    out = {}
    for g, ps in sorted(groups.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        out[g] = {"pairs": len(ps)}
        for m, short in METHODS.items():
            out[g][short + "_usable"] = sum(bool(p["methods"][m]["usable"]) for p in ps)
    return out


def show(title, t):
    print(f"\n{title}\n{'domain':16}{'pairs':>6}{'QWC':>14}{'range check':>14}{'CUSUM':>14}{'BOCPD':>14}")
    for d, r in t.items():
        print(f"{d:16}{r['pairs']:6}" + "".join(f"{r[s + '_usable']:6} {100 * r[s + '_usable'] / r['pairs']:5.1f}%" + " " for s in METHODS.values()))


def main():
    pool = {}
    for name in RUNS:                      # later runs override earlier ones, as in the recorded pool
        for p in load(name)["per_pair"]:
            if p.get("methods"):
                pool[p["source_family"], p["target_family"]] = p
    pairs = list(pool.values())
    b = table(pairs, lambda p: DOMAIN[p["target_family"]])
    split = table(pairs, lambda p: "Finance involved" if "Stock" in (p["source_family"], p["target_family"]) else "No finance")
    e = table([p for p in load(GATE_E)["per_pair"] if p.get("methods")], lambda p: DOMAIN[p["family"]])
    show("Gate B, by domain of the TARGET family", b)
    show("Gate B, with and without finance", split)
    show("Gate E, transfer inside one family", e)
    out = ROOT / "docs/reruns/domains.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"note": "descriptive, post hoc, not preregistered", "gate_b_by_target_domain": b, "gate_b_finance_split": split,
                               "gate_e_by_domain": e}, indent=1) + "\n")


if __name__ == "__main__":
    main()
