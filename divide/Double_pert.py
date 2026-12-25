"""Prepare a Norman combination benchmark with condition ratios and GEARS strata.

GEARS simulation semantics are retained: held-out genes never occur in training;
test combinations are labeled by the number of targets seen in final training.
Unlike the original GEARS gene-fraction parameter, this implementation enforces
30% test CONDITIONS (rounded upward). Validation is 10% of the remaining 70%.
The shared writer exports ordered genes, annotated gene-panel TSV tables and
gene-panel provenance JSON files alongside the H5AD artifact.
"""
from __future__ import annotations

if not __package__:
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from collections import Counter
import gc
import math
import numpy as np

from divide._common import (SEED, annotate_conditions, conditions, initialize, load_and_normalize,
                            log, normalize_panel, panel_for, parser, strings, target_union, write_artifact)


def combination_split(items, *, seen2_test_fraction=0.30):
    """Select a feasible held-out gene set, then preserve training gene coverage.

    A held-out pair is selected in seed-0 random order subject to the exact test
    budget, then additional genes are held out greedily while that budget and
    a prespecified seen-two quota remain feasible. All conditions involving
    held-out genes enter test. By default, at least 30% of all test conditions
    are reserved for seen-two combinations, then the remaining test budget
    is filled from such combinations. Validation removal cannot erase any seen
    gene from final training. All four test categories must be nonempty.
    """
    items = sorted(set(items))
    pairs = [c for c in items if len(c.split("+")) == 2]
    singles = {c for c in items if len(c.split("+")) == 1}
    if not pairs or not singles:
        raise ValueError("Norman splitting requires eligible single and double perturbations")
    targets = {c: set(c.split("+")) for c in items}
    n_test = math.ceil(0.30 * len(items))
    n_val = math.ceil(0.10 * (len(items) - n_test))
    if not np.isfinite(seen2_test_fraction) or not 0 < seen2_test_fraction < 1:
        raise ValueError("seen2_test_fraction must lie strictly between zero and one")
    n_seen2_min = max(1, math.ceil(seen2_test_fraction * n_test))
    if n_seen2_min > n_test - 3:
        raise ValueError("The seen-two quota leaves insufficient test conditions for the other three strata")
    rng = np.random.default_rng(SEED)
    candidate_pairs = rng.permutation(np.asarray(pairs)).tolist()
    # Search alternatives if a highly connected pair exceeds the test budget or
    # if validation cannot preserve all training genes.
    for anchor in candidate_pairs:
        held_out = set(targets[anchor])
        mandatory = {c for c in items if targets[c] & held_out}
        if len(mandatory) > n_test - n_seen2_min:
            continue
        for gene in rng.permutation(np.asarray(sorted(target_union(items) - held_out))):
            proposed = held_out | {str(gene)}
            excluded = {c for c in items if targets[c] & proposed}
            candidate_remaining_pairs = [c for c in pairs if c not in excluded]
            if len(excluded) <= n_test - n_seen2_min and len(candidate_remaining_pairs) >= n_test - len(excluded):
                held_out, mandatory = proposed, excluded
        remaining = [c for c in items if c not in mandatory]
        seen_pairs = [c for c in remaining if len(targets[c]) == 2]
        needed = n_test - len(mandatory)
        mandatory_groups = {"unseen_single": [c for c in mandatory if len(targets[c]) == 1],
                            "combo_seen0": [c for c in mandatory if len(targets[c]) == 2 and targets[c] <= held_out],
                            "combo_seen1": [c for c in mandatory if len(targets[c]) == 2 and len(targets[c] & held_out) == 1]}
        if needed < n_seen2_min or needed > len(seen_pairs) or any(not v for v in mandatory_groups.values()):
            continue
        test_extra = set(rng.permutation(np.asarray(seen_pairs))[:needed])
        train_val = sorted(set(remaining) - test_extra)
        coverage = Counter(g for c in train_val for g in targets[c])
        val = []
        for c in rng.permutation(np.asarray(train_val)):
            if all(coverage[g] > 1 for g in targets[c]):
                val.append(str(c))
                coverage.subtract(targets[c])
                if len(val) == n_val:
                    break
        if len(val) != n_val:
            continue
        train = sorted(set(train_val) - set(val))
        seen = target_union(train)
        test = sorted(mandatory | test_extra)
        groups = {"unseen_single": [], "combo_seen0": [], "combo_seen1": [], "combo_seen2": []}
        for c in test:
            if len(targets[c]) == 1:
                if targets[c] & seen:
                    raise AssertionError("An unseen single perturbation occurs in training")
                groups["unseen_single"].append(c)
            else:
                groups[f"combo_seen{len(targets[c] & seen)}"].append(c)
        if all(groups.values()):
            return {"train": train, "val": sorted(val), "test": test}, groups
    raise ValueError(f"No feasible Norman split satisfies the 70/30 condition ratio, 10% validation, training gene coverage, all four GEARS test strata and at least {n_seen2_min} seen-two test conditions. Inspect filtering counts or explicitly revise --seen2-test-fraction; the quota is never silently relaxed.")


def run(args):
    priors = initialize(args)
    raw = load_and_normalize("norman", args, priors)
    seen2_fraction = getattr(args, "seen2_test_fraction", 0.30)
    split, groups = combination_split(conditions(raw), seen2_test_fraction=seen2_fraction)
    panel, hvgs = panel_for(raw, args)
    out = normalize_panel(raw, panel, args)
    del raw
    gc.collect()
    out.var["highly_variable"] = out.var_names.isin(hvgs)
    out.uns["gene_panel"] = {"ordered_genes": strings(panel), "hvg_genes": strings(hvgs),
                              "hvg_source": "all_retained_Norman_controls"}
    annotate_conditions(out, split, task="combination_perturbation", test_groups=groups)
    out.uns["benchmark"]["combination_split_version"] = "gears_condition_ratios_with_seen2_quota_v2"
    out.uns["benchmark"]["minimum_seen2_fraction_of_test"] = seen2_fraction
    out.uns["benchmark"]["minimum_seen2_test_conditions"] = math.ceil(seen2_fraction * len(split["test"]))
    log(f"[GEARS stratum constraint] Seen-two combinations: at least {seen2_fraction:.0%} of test conditions ({out.uns['benchmark']['minimum_seen2_test_conditions']} conditions).")
    log("[Condition split] Norman: " + "; ".join(f"{k} = {len(v)}" for k, v in split.items()))
    for label, values in groups.items():
        log(f"[GEARS test stratum] {label}: {len(values)} conditions.")
    write_artifact(out, args.output_dir / "double_pert", "norman", priors, overwrite=args.overwrite)


def main():
    p = parser("Construct the Norman combination benchmark with GEARS test strata.")
    p.add_argument("--seen2-test-fraction", type=float, default=0.30,
                   help="Minimum fraction of all test conditions allocated to seen-two combinations (default: 0.30). This is an explicit benchmark quota, not the original GEARS gene-fraction parameter.")
    run(p.parse_args())


if __name__ == "__main__":
    main()
