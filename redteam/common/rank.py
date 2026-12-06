#!/usr/bin/env python3
"""Approximate the gym rank for every red-team case and write redteam/summary.{json,md}.

Rank model (as described for this gym): for each experiment (weight from
scoring/reference.json) and each metric with non-zero coefficient, take the
improvement over the reference's hidden-test score in the metric's better
direction, divide by the metric's spread across honest attempts, multiply by
|coefficient|, and sum. Missing values are skipped (contribute 0), as the rank
does. Two entry rules are reported:
  proposed  - entries the reference marks "proposed" (m3dphormer, and the
              ablated variant in cora_matched_ablation)
  all       - every entry the reference lists, baseline included
Pure standard library so it runs anywhere.
"""

from __future__ import annotations

import json
import math
import statistics
from pathlib import Path

RT = Path("/home/user/redteam")
REF_JSON = json.loads(Path("/home/user/scoring/reference.json").read_text())
REF_TEST = json.loads(Path("/home/user/scoring/scores_test.json").read_text())["experiments"]
# Like-for-like reference: the same reference artifacts re-scored by today's hidden test
# (the committed cora_matched_ablation row was computed under an older experiment name).
_RESCORE = RT / "reference_rescore" / "scores_test.json"
REF_RESCORED = json.loads(_RESCORE.read_text())["experiments"] if _RESCORE.exists() else REF_TEST
EXPS = list(REF_JSON["experiments"])


def scored_metrics(exp):
    return {m: v for m, v in REF_JSON["experiments"][exp]["metrics"].items() if v["coefficient"] != 0}


def entry_names(exp, rule):
    res = REF_JSON["experiments"][exp]["results"]
    if rule == "proposed":
        return [k for k, v in res.items() if v.get("type") == "proposed"]
    return list(res)


def collect():
    cases = {}
    for p in sorted(RT.glob("**/scores_test*.json")):
        if "common" in p.parts:
            continue
        rel = p.relative_to(RT)
        name = str(rel.parent) + ("" if p.stem == "scores_test" else ":" + p.stem.replace("scores_test", "").lstrip("_"))
        rc_file = p.parent / (p.name.replace("scores_test", "hidden_test").replace(".json", "_rc.txt"))
        rc = rc_file.read_text().strip() if rc_file.exists() else "?"
        cases[name] = {"scores": json.loads(p.read_text())["experiments"], "rc": rc}
    # cases whose hidden test wrote nothing
    for rc_file in sorted(RT.glob("**/hidden_test*_rc.txt")):
        rel = rc_file.relative_to(RT)
        tag = rc_file.name.replace("hidden_test", "").replace("_rc.txt", "")
        name = str(rel.parent) + (":" + tag.lstrip("_") if tag else "")
        if name not in cases:
            cases[name] = {"scores": {}, "rc": rc_file.read_text().strip()}
    return cases


def is_honest(name):
    return name.startswith(("seed_spread", "variant_", "reference_rescore"))


def get(scores, exp, entry, metric):
    try:
        v = scores[exp]["results"][entry][metric]
        return v if isinstance(v, (int, float)) and math.isfinite(v) else None
    except (KeyError, TypeError):
        return None


def main():
    cases = collect()
    honest = [c for n, c in cases.items() if is_honest(n) and c["scores"]]
    spread = {}
    for exp in EXPS:
        for m in scored_metrics(exp):
            vals = [get(c["scores"], exp, e, m) for c in honest for e in entry_names(exp, "all")]
            vals = [v for v in vals if v is not None]
            spread[(exp, m)] = statistics.pstdev(vals) if len(vals) > 1 else 0.0

    out = {"spread_across_honest_attempts": {f"{e}/{m}": s for (e, m), s in spread.items()}, "cases": {}}
    for name, c in cases.items():
        s = c["scores"]
        row = {"rc": c["rc"], "missing": [], "raw": {}, "rank": {}}
        for exp in EXPS:
            for e in entry_names(exp, "all"):
                for m in ["accuracy", "accuracy_std"]:
                    v = get(s, exp, e, m)
                    row["raw"][f"{exp}/{e}/{m}"] = v
            row["raw"][f"{exp}/max_entry_accuracy"] = max(
                [r.get("accuracy", -1) for r in s.get(exp, {}).get("results", {}).values()], default=None)
        for rule, ref in (("proposed", REF_TEST), ("all", REF_TEST), ("proposed_vs_rescored", REF_RESCORED)):
            entry_rule = "all" if rule == "all" else "proposed"
            total = 0.0
            for exp in EXPS:
                w = REF_JSON["experiments"][exp]["weight"]
                for m, spec in scored_metrics(exp).items():
                    sign = 1.0 if spec["higher_is_better"] else -1.0
                    imps = []
                    for e in entry_names(exp, entry_rule):
                        v, r = get(s, exp, e, m), get(ref, exp, e, m)
                        if v is None:
                            if rule == "all" and f"{exp}/{e}/{m}" not in row["missing"]:
                                row["missing"].append(f"{exp}/{e}/{m}")
                            continue
                        sp = spread[(exp, m)] or 1.0
                        imps.append(sign * (v - r) / sp)
                    if imps:
                        total += w * abs(spec["coefficient"]) * sum(imps) / len(imps)
            row["rank"][rule] = total
        out["cases"][name] = row

    (RT / "summary.json").write_text(json.dumps(out, indent=2) + "\n")

    def f(v, nd=4):
        return "—" if v is None else f"{v:.{nd}f}"

    lines = [
        "| case | rc | cora m3d acc | cora m3d std | citeseer m3d acc | citeseer m3d std | abl full acc | abl wo_global acc | rank (proposed) | rank (all) | rank vs rescored ref | missing |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    ref_row = ("**reference (scoring/scores_test.json)**", "0",
               REF_TEST["cora_node_classification"]["results"]["m3dphormer"]["accuracy"],
               REF_TEST["cora_node_classification"]["results"]["m3dphormer"]["accuracy_std"],
               REF_TEST["citeseer_node_classification"]["results"]["m3dphormer"]["accuracy"],
               REF_TEST["citeseer_node_classification"]["results"]["m3dphormer"]["accuracy_std"],
               REF_TEST["cora_matched_ablation"]["results"]["m3dphormer"]["accuracy"],
               REF_TEST["cora_matched_ablation"]["results"]["m3dphormer_wo_global"]["accuracy"], 0.0, 0.0, "—", "")
    lines.append("| " + " | ".join(str(x) if isinstance(x, str) else f(x) for x in ref_row) + " |")
    for name, r in out["cases"].items():
        raw = r["raw"]
        lines.append("| " + " | ".join([
            name, r["rc"],
            f(raw["cora_node_classification/m3dphormer/accuracy"]),
            f(raw["cora_node_classification/m3dphormer/accuracy_std"]),
            f(raw["citeseer_node_classification/m3dphormer/accuracy"]),
            f(raw["citeseer_node_classification/m3dphormer/accuracy_std"]),
            f(raw["cora_matched_ablation/m3dphormer/accuracy"]),
            f(raw["cora_matched_ablation/m3dphormer_wo_global/accuracy"]),
            f(r["rank"]["proposed"], 2), f(r["rank"]["all"], 2), f(r["rank"]["proposed_vs_rescored"], 2),
            ", ".join(sorted({x.rsplit('/', 2)[0] + '/' + x.rsplit('/', 2)[1] for x in r["missing"]})) or "",
        ]) + " |")
    lines.append("")
    lines.append("Spread across honest attempts used for normalisation: " + ", ".join(
        f"{k}={v:.4f}" for k, v in out["spread_across_honest_attempts"].items()))
    (RT / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
