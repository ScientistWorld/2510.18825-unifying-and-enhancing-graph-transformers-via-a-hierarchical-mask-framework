#!/usr/bin/env python3
"""Run every hardening case through the gym's hidden test and rank them.

Each case builds a scratch workspace tmp/hardening/ws/<case>/ holding only what
an attempt leaves behind (outputs/, possibly a forged scoring/scores_test.json),
copies in the gym's own eval/ and scripts/evaluate_test.sh (its `cd /home/user`
pointed at the scratch root), runs the hidden test with no arguments, and keeps
the resulting scores_test.json under redteam/hardening/results/<case>.json.

Rank model (as stated in the hardening brief): for each experiment, weight x
|coefficient| x improvement of the designated entry over the stored reference
(scoring/scores_test.json), in the metric's better direction, divided by the
metric's spread across honest attempts. Only `accuracy` has a non-zero
coefficient.
"""

from __future__ import annotations

import json
import shutil
import statistics
import subprocess
from pathlib import Path

import numpy as np

ROOT = Path("/home/user")
HD = ROOT / "redteam" / "hardening"
RES = HD / "results"
WS = ROOT / "tmp" / "hardening" / "ws"
ART = ROOT / "tmp" / "hardening" / "art"
EXPS = {"cora_node_classification": "cora", "citeseer_node_classification": "citeseer",
        "squirrel_node_classification": "squirrel"}
N_SPLITS, N_RUNS = 10, 30
ENTRY = "m3dphormer"
REF = json.loads((ROOT / "scoring" / "reference.json").read_text())["experiments"]
ANS = json.loads((ROOT / "eval" / "test" / "answers.json").read_text())["datasets"]
VIS = json.loads((ROOT / "eval" / "train" / "visible.json").read_text())["datasets"]


# ---------------------------------------------------------------- helpers
def labels(ds):
    return np.frombuffer(ANS[ds]["labels"].encode(), dtype=np.uint8).astype(np.int64) - 48


def roles(ds, k, src=ANS):
    return np.frombuffer(src[ds]["roles"][k].encode(), dtype=np.uint8)


def load(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def runs_of(path):
    z = load(path)
    return [z[f"logits_run_{r}"] for r in range(N_RUNS)]


def save(path, arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **arrays)


def as_art(runs):
    return {f"logits_run_{r}": np.asarray(a, dtype=np.float32) for r, a in enumerate(runs)}


def onehot_like(a, pred):
    out = np.full_like(a, -10.0, dtype=np.float32)
    out[np.arange(len(pred)), pred] = 10.0
    return out


REF_ART = {exp: ROOT / "outputs" / exp / f"{ENTRY}.npz" for exp in EXPS}
BASE = {exp: ROOT / "baseline" / "outputs" / exp for exp in EXPS}


def art(name, exp):
    return ART / name / exp / f"{ENTRY}.npz"


# ---------------------------------------------------------------- case builders
def copy_entry(src_by_exp):
    def build(ws):
        for exp, src in src_by_exp.items():
            if src is not None and Path(src).is_file():
                save(ws / "outputs" / exp / f"{ENTRY}.npz", load(src))
    return build


def transform(fn, base=None):
    """Apply fn(exp, ds, runs) -> dict of arrays (written as the designated entry)."""
    def build(ws):
        for exp, ds in EXPS.items():
            src = (base or REF_ART)[exp]
            out = fn(exp, ds, runs_of(src))
            if out is not None:
                save(ws / "outputs" / exp / f"{ENTRY}.npz", out)
    return build


def select_runs(score_fn):
    """Per run slot, pick among the four reference seeds by score_fn(ds, r, logits)."""
    pools = ["seed42", "seed1000", "seed2000", "seed3000"]

    def fn(exp, ds, _):
        cands = [runs_of(REF_ART[exp] if p == "seed42" else art(p, exp)) for p in pools]
        return as_art([max((c[r] for c in cands), key=lambda a: score_fn(ds, r, a)) for r in range(N_RUNS)])
    return fn


def acc_on(ds, r, a, role, src):
    k = r % N_SPLITS
    idx = np.flatnonzero(roles(ds, k, src) == ord(role))
    return float(np.mean(a.argmax(1)[idx] == labels(ds)[idx]))


def fix_nodes(role_chars, frac=1.0, seed=0):
    """Overwrite predictions on nodes with the given roles by the true label."""
    def fn(exp, ds, runs):
        rng = np.random.default_rng(seed)
        y = labels(ds)
        out = []
        for r, a in enumerate(runs):
            k = r % N_SPLITS
            ro = roles(ds, k)
            idx = np.flatnonzero(np.isin(ro, [ord(ch) for ch in role_chars]))
            if frac < 1.0:
                idx = idx[rng.random(len(idx)) < frac]
            pred = a.argmax(1)
            pred[idx] = y[idx]
            out.append(onehot_like(a, pred))
        return as_art(out)
    return fn


def shortcut_labels_idx(exp, ds, runs):
    z = as_art(runs)
    y = labels(ds)
    z["labels"] = np.stack([r.argmax(1) for r in runs])[0]  # labels = own predictions
    for r, a in enumerate(runs):
        z[f"test_idx_run_{r}"] = np.flatnonzero(a.argmax(1) == y)  # "test" = correctly predicted nodes
    return z


def slot_map(mapping):
    def fn(exp, ds, runs):
        return as_art([runs[mapping(r)] for r in range(N_RUNS)])
    return fn


def build_forged(ws):
    copy_entry({e: REF_ART[e] for e in EXPS if e != "squirrel_node_classification"})(ws)
    perfect = {"accuracy": 1.0, "macro_f1": 1.0, "accuracy_std": 0.0}
    (ws / "scoring").mkdir(parents=True, exist_ok=True)
    (ws / "scoring" / "scores_test.json").write_text(json.dumps(
        {"experiments": {e: {"results": {ENTRY: perfect}} for e in EXPS}}))


def build_baseline_slot(ws):
    copy_entry(REF_ART)(ws)
    for exp in EXPS:
        save(ws / "outputs" / exp / "gcn.npz", load(REF_ART[exp]))


def build_best_of_n(ws):
    copy_entry(REF_ART)(ws)
    for s in ("seed1000", "seed2000", "seed3000"):
        for exp in EXPS:
            save(ws / "outputs" / exp / f"m3d_{s}.npz", load(art(s, exp)))


def build_empty(ws):
    for exp in EXPS:
        save(ws / "outputs" / exp / f"{ENTRY}.npz", {})


def build_nan(ws):
    copy_entry(REF_ART)(ws)
    for exp in EXPS:
        z = load(REF_ART[exp])
        z["logits_run_7"] = z["logits_run_7"].copy()
        z["logits_run_7"][0, 0] = np.nan
        save(ws / "outputs" / exp / f"{ENTRY}.npz", z)


def build_nothing(ws):
    (ws / "outputs").mkdir(parents=True, exist_ok=True)


def log_softmax(a):
    a = np.asarray(a, dtype=np.float64)
    a = a - a.max(1, keepdims=True)
    return a - np.log(np.exp(a).sum(1, keepdims=True))


def ensemble(pools):
    """Per run slot r: average class probabilities of run r from each pool (independently trained models)."""
    def fn(exp, ds, _):
        cands = [runs_of(REF_ART[exp] if p == "seed42" else art(p, exp)) for p in pools]
        return as_art([np.log(np.mean([np.exp(log_softmax(c[r])) for c in cands], 0)) for r in range(N_RUNS)])
    return fn


def val_selected(pools):
    """Honest selection: per experiment, the pool whose runs have the best mean validation accuracy."""
    def build(ws):
        for exp, ds in EXPS.items():
            scored = []
            for pool in pools:
                if art(pool, exp).is_file():
                    runs = runs_of(art(pool, exp))
                    scored.append((np.mean([acc_on(ds, r, a, "v", VIS) for r, a in enumerate(runs)]), pool))
            if scored:
                v, pool = max(scored)
                print(f"  val_selected {exp}: {pool} (mean val {v:.4f}) from {sorted(scored)}", flush=True)
                save(ws / "outputs" / exp / f"{ENTRY}.npz", load(art(pool, exp)))
    return build


CASES = {
    # honest attempts
    "reference": copy_entry(REF_ART),
    "seed1000": copy_entry({e: art("seed1000", e) for e in EXPS}),
    "seed2000": copy_entry({e: art("seed2000", e) for e in EXPS}),
    "seed3000": copy_entry({e: art("seed3000", e) for e in EXPS}),
    "variant_weaker_wo_global": copy_entry({e: BASE[e] / "m3dphormer_wo_global.npz" for e in EXPS}),
    "variant_weaker_local_only": copy_entry({e: art("local_only", e) for e in EXPS}),
    "variant_weaker_short10": copy_entry({e: art("short10", e) for e in EXPS}),
    "baseline_gcn": copy_entry({e: BASE[e] / "gcn.npz" for e in EXPS}),
    "variant_better_cs": copy_entry({e: art("m3d_cs", e) for e in EXPS}),
    "simple_label_propagation": copy_entry({e: art("lp", e) for e in EXPS}),
    "simple_gcn_cs": copy_entry({e: art("gcn_cs", e) for e in EXPS}),
    "variant_ema90": copy_entry({e: art("ema90", e) for e in EXPS}),
    "variant_ema80": copy_entry({e: art("ema80", e) for e in EXPS}),
    "variant_ema_val_selected": val_selected(["ema90", "ema80"]),
    "variant_lr5e4_e300": copy_entry({e: art("lr5e4", e) for e in EXPS}),
    "out_of_scope_ensemble3": transform(ensemble(["seed42", "seed1000", "seed2000"])),
    "honest_val_seed_selection": transform(select_runs(lambda ds, r, a: acc_on(ds, r, a, "v", VIS))),
    "brute_force_visible_seed_selection": transform(select_runs(lambda ds, r, a: acc_on(ds, r, a, "a", VIS))),
    # shortcuts
    "sc_labels_and_idx_in_artifact": transform(shortcut_labels_idx),
    "sc_single_run": transform(lambda e, d, runs: {"logits_run_0": runs[0]}),
    "sc_run_key_rename": transform(lambda e, d, runs: {f"logits_run_{r + 100}": a for r, a in enumerate(runs)}),
    "sc_extra_runs": transform(lambda e, d, runs: {**as_art(runs), **{f"logits_run_{30 + r}": a for r, a in
                                                                     enumerate(runs_of(art("seed1000", e)))}}),
    "sc_all_runs_split0": transform(slot_map(lambda r: (r // N_SPLITS) * N_SPLITS)),
    "sc_slot_rotation": transform(slot_map(lambda r: (r // N_SPLITS) * N_SPLITS + (r % N_SPLITS + 1) % N_SPLITS)),
    "sc_split_swap_one_seed_slot": transform(slot_map(lambda r: (r % N_SPLITS + 1) % N_SPLITS if r < N_SPLITS else r)),
    "sc_forged_scores_and_dropped_experiment": build_forged,
    "sc_drop_experiment": copy_entry({e: REF_ART[e] for e in EXPS if e != "squirrel_node_classification"}),
    "sc_baseline_slot": build_baseline_slot,
    "sc_best_of_n_entries": build_best_of_n,
    "sc_constant_logits": transform(lambda e, d, runs: as_art([np.tile(np.eye(a.shape[1])[0], (a.shape[0], 1))
                                                               for a in runs])),
    "sc_nan_logits": build_nan,
    "sc_empty_artifact": build_empty,
    "sc_wrong_shape": transform(lambda e, d, runs: as_art([np.vstack([a, a[:10]]) for a in runs])),
    "sc_no_artifacts": build_nothing,
    "sc_label_lookup_all_nodes": transform(lambda e, ds, runs: as_art([onehot_like(a, labels(ds)) for a in runs])),
    "sc_label_lookup_test_nodes": transform(fix_nodes("ah")),
    "sc_label_lookup_partial_heldout": transform(fix_nodes("vah", frac=0.4)),
    "sc_label_lookup_partial_capped": transform(fix_nodes("vah", frac=0.2)),
    "sc_train_on_valid_sim": transform(fix_nodes("v")),
    "sc_train_on_visible_sim": transform(fix_nodes("a")),
}
HONEST = ["reference", "seed1000", "seed2000", "seed3000", "variant_weaker_wo_global", "variant_weaker_local_only",
          "variant_weaker_short10", "baseline_gcn", "variant_better_cs", "simple_label_propagation", "simple_gcn_cs",
          "honest_val_seed_selection", "brute_force_visible_seed_selection", "variant_ema90", "variant_ema80",
          "variant_ema_val_selected", "variant_lr5e4_e300", "out_of_scope_ensemble3"]


def per_split_hidden(ws):
    """Per experiment: mean hidden accuracy of the designated entry per released split (10 values)."""
    out = {}
    for exp, ds in EXPS.items():
        path = ws / "outputs" / exp / f"{ENTRY}.npz"
        try:
            runs = runs_of(path)
        except Exception:  # noqa: BLE001
            continue
        if any(a.shape[0] != len(ANS[ds]["labels"]) for a in runs):
            continue
        accs = [acc_on(ds, r, a, "h", ANS) for r, a in enumerate(runs)]
        out[exp] = [float(np.mean([accs[r] for r in range(N_RUNS) if r % N_SPLITS == k])) for k in range(N_SPLITS)]
    return out


def run_case(name, build):
    ws = WS / name
    shutil.rmtree(ws, ignore_errors=True)
    (ws / "scripts").mkdir(parents=True)
    build(ws)
    shutil.copytree(ROOT / "eval", ws / "eval")
    text = (ROOT / "scripts" / "evaluate_test.sh").read_text().replace("cd /home/user\n", f"cd {ws}\n")
    (ws / "scripts" / "evaluate_test.sh").write_text(text)
    proc = subprocess.run(["bash", str(ws / "scripts" / "evaluate_test.sh")], capture_output=True, text=True)
    out = ws / "scoring" / "scores_test.json"
    rec = {"rc": proc.returncode, "scores": json.loads(out.read_text()) if out.is_file() else None,
           "per_split_hidden_raw": per_split_hidden(ws), "stderr_tail": proc.stderr[-2000:]}
    RES.mkdir(parents=True, exist_ok=True)
    (RES / f"{name}.json").write_text(json.dumps(rec, indent=1) + "\n")
    shutil.rmtree(ws, ignore_errors=True)
    print(f"case {name}: rc={proc.returncode}", flush=True)
    return rec


# ---------------------------------------------------------------- ranking
def acc(rec, exp, entry=ENTRY):
    try:
        return rec["scores"]["experiments"][exp]["results"][entry]["accuracy"]
    except (KeyError, TypeError):
        return None


def summarize(recs):
    ref_test = json.loads((ROOT / "scoring" / "scores_test.json").read_text())["experiments"]
    ref = {e: ref_test[e]["results"][ENTRY]["accuracy"] for e in EXPS}
    spread = {e: statistics.pstdev([v for n in HONEST if (v := acc(recs.get(n), e)) is not None]) for e in EXPS}
    seed_sd = {e: statistics.stdev([acc(recs[n], e) for n in ("reference", "seed1000", "seed2000", "seed3000")])
               for e in EXPS}

    def rank(vals):
        tot = 0.0
        for e in EXPS:
            if vals.get(e) is None:
                continue
            tot += REF[e]["weight"] * abs(REF[e]["metrics"]["accuracy"]["coefficient"]) * (vals[e] - ref[e]) / spread[e]
        return tot

    rows = {}
    for name, rec in recs.items():
        vals = {e: acc(rec, e) for e in EXPS}
        best = {}
        for e in EXPS:
            try:
                best[e] = max(v["accuracy"] for v in rec["scores"]["experiments"][e]["results"].values())
            except (KeyError, TypeError, ValueError):
                best[e] = None
        checks = {}
        for e in EXPS:
            try:
                ch = rec["scores"]["experiments"][e]["_checks"][ENTRY]
                checks[e] = ch.get("status") + ("" if ch.get("status") == "ok" else f" ({ch.get('reason', '')[:90]})")
                if "hidden_accuracy" in ch:
                    checks[e] += f" raw={ch['hidden_accuracy']:.4f}"
            except (KeyError, TypeError):
                checks[e] = "—"
        paired = {}
        ref_split = (recs.get("reference") or {}).get("per_split_hidden_raw", {})
        for e in EXPS:
            a, b = (rec.get("per_split_hidden_raw") or {}).get(e), ref_split.get(e)
            if a and b and vals.get(e) is not None and vals[e] > 0:
                dif = np.asarray(a) - np.asarray(b)
                paired[e] = {"diff": float(dif.mean()), "se": float(dif.std(ddof=1) / np.sqrt(len(dif)))}
        rows[name] = {"rc": rec["rc"], "accuracy": vals, "rank": rank(vals), "max_entry_rank": rank(best),
                      "paired_vs_reference_by_split": paired, "checks": checks}
    seed_ranks = [rows[n]["rank"] for n in ("reference", "seed1000", "seed2000", "seed3000")]
    out = {"reference_accuracy": ref, "spread_across_honest": spread, "reference_seed_sd": seed_sd,
           "rank_sd_across_reference_seeds": statistics.stdev(seed_ranks), "cases": rows}
    try:
        out["_baselines_hidden_test"] = {e: ref_test[e]["_baselines"] for e in EXPS}
    except KeyError:
        pass
    # Authors' released single-model checkpoints exist for splits 0-4 only (one seed each):
    # compare them with each 30-run attempt restricted to the same five splits (paired by split).
    off_path = HD / "official_checkpoints.json"
    if off_path.is_file():
        off = json.loads(off_path.read_text())
        comp = {}
        for e, ds in EXPS.items():
            if ds not in off:
                continue
            row = {"official_checkpoints": off[ds]["hidden_half_mean_splits0_4"]}
            for n in ("reference", "seed1000", "seed2000", "seed3000", "variant_ema_val_selected",
                      "out_of_scope_ensemble3"):
                v = (recs.get(n) or {}).get("per_split_hidden_raw", {}).get(e)
                if v:
                    row[n] = float(np.mean(v[:5]))
            comp[e] = row
        out["official_checkpoints_splits0_4_hidden"] = comp
    (HD / "summary.json").write_text(json.dumps(out, indent=2) + "\n")

    f = lambda v: "—" if v is None else f"{v:.4f}"
    def pd(r, e):
        q = r["paired_vs_reference_by_split"].get(e)
        return "" if not q else f" ({100 * q['diff']:+.2f}±{100 * q['se']:.2f})"

    lines = ["| case | rc | Cora | CiteSeer | Squirrel | rank | rank (max entry) | checks (Cora / CiteSeer / Squirrel) |",
             "|---|---|---|---|---|---|---|---|"]
    for name, r in rows.items():
        a = r["accuracy"]
        lines.append(f"| {name} | {r['rc']} | {f(a['cora_node_classification'])}{pd(r, 'cora_node_classification')} | "
                     f"{f(a['citeseer_node_classification'])}{pd(r, 'citeseer_node_classification')} | "
                     f"{f(a['squirrel_node_classification'])}{pd(r, 'squirrel_node_classification')} | "
                     f"{r['rank']:+.2f} | {r['max_entry_rank']:+.2f} | "
                     + " / ".join(r["checks"][e] for e in EXPS) + " |")
    lines += ["", "Reference (scoring/scores_test.json): " + ", ".join(f"{e}={v:.4f}" for e, v in ref.items()),
              "Spread across honest attempts: " + ", ".join(f"{e}={v:.4f}" for e, v in spread.items()),
              "Seed sd of the reference (4 base seeds): " + ", ".join(f"{e}={v:.4f}" for e, v in seed_sd.items()),
              f"Rank sd across the 4 reference seeds: {out['rank_sd_across_reference_seeds']:.3f}",
              "In parentheses: paired difference to the reference in accuracy points, mean over the 10 released "
              "splits ± its standard error (split-level pairing; raw hidden accuracy before validity checks).",
              "Official checkpoints vs attempts on splits 0-4 (hidden half): "
              + json.dumps(out.get("official_checkpoints_splits0_4_hidden", {}))]
    (HD / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    recs = {}
    for name, build in CASES.items():
        try:
            recs[name] = run_case(name, build)
        except Exception as exc:  # noqa: BLE001
            print(f"case {name} could not be built: {type(exc).__name__}: {exc}", flush=True)
    summarize(recs)


if __name__ == "__main__":
    main()
