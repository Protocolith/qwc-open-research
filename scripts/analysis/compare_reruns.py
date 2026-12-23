"""Compare the rerun of the threshold-transfer gates with the published records, value by value.

python scripts/analysis/compare_reruns.py [directory with gate_*.json]
Exit code 1 if any shared value differs. Run metadata (time stamps, versions, free text) is skipped.
"""
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SKIP = {
    "generated_utc", "notes", "reproducibility", "elapsed_s", "source_runs", "preferred_on_overlap", "from_run",
    "tsb_ad", "why_recall_not_pooled", "copyright", "claim_boundary", "vertical",
}
PAIRS = {
    "gate_B1": "GateB-TSB-AD-family-transfer",
    "gate_B2": "GateB-expanded-TSB-AD-family-transfer",
    "gate_B3": "GateB-run3-TSB-AD-family-transfer",
    "gate_Bpool": "GateB-pooled-v2-TSB-AD-family-transfer",
    "gate_C": "GateC-abstain-signal-v2",
    "gate_D": "GateD-model-validity-signal",
    "gate_E": "GateE-multitenant-transfer",
    "gate_BE": "GateBE-stratified-pool",
}


def flat(node, path=""):
    if isinstance(node, dict):
        for key, value in node.items():
            if key not in SKIP:
                yield from flat(value, f"{path}/{key}")
    elif isinstance(node, list):
        for i, value in enumerate(node):
            yield from flat(value, f"{path}/{i}")
    else:
        yield path, node


def same(a, b):
    return a == b or (isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b))


def gate_a(folder):
    """Gate A was rerun in chunks, so it is compared series by series."""
    record = json.loads((ROOT / "docs/proofs/hist/GateA-TSB-AD-U-full.json").read_text(encoding="utf-8"))
    old = {r["file"]: r["metrics"] for r in record["methods"]["QWC-LSHIFT-fixed"]["per_file"]}
    rerun = json.loads((folder / "gate_A.json").read_text(encoding="utf-8"))
    new = {r["file"]: r["metrics"] for r in rerun["per_file"]}
    keys = [(f, m) for f in old.keys() & new.keys() for m in old[f]]
    bad = sum(not same(old[f][m], new[f][m]) for f, m in keys)
    print(f"gate_A      shared {len(keys):6}  different {bad}  series {len(new)} of {len(old)}")
    return len(keys), bad


def main():
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "docs/reruns/2026-12-23"
    total, different = gate_a(folder) if (folder / "gate_A.json").exists() else (0, 0)
    for name, record in PAIRS.items():
        new = dict(flat(json.loads((folder / f"{name}.json").read_text(encoding="utf-8"))))
        old = dict(flat(json.loads((ROOT / f"docs/proofs/hist/{record}.json").read_text(encoding="utf-8"))))
        shared = old.keys() & new.keys()
        bad = sorted(k for k in shared if not same(old[k], new[k]))
        total += len(shared)
        different += len(bad)
        print(f"{name:11} shared {len(shared):6}  different {len(bad)}  only in record {len(old.keys() - shared)}"
              f"  only in rerun {len(new.keys() - shared)}")
        for key in bad[:5]:
            print("   ", key, old[key], new[key])
    print(f"total {total}, different {different}")
    return int(different > 0)


if __name__ == "__main__":
    raise SystemExit(main())
