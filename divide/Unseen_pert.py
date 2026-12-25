"""Prepare six unseen single-gene perturbation benchmarks with seed 0.

Run from any directory: python divide/Unseen_pert.py
Results: divide/result/unseen_pert/<dataset>.h5ad and split manifests.
Each dataset also has ordered genes (.genes.txt), annotated panel membership
(.genes.tsv), and panel provenance (.gene_panel.json) sidecars.
"""
from __future__ import annotations

if not __package__:
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import gc
from divide._common import (SINGLE_KEYS, annotate_conditions, condition_split, conditions,
                            initialize, load_and_normalize, normalize_panel, panel_for,
                            parser, strings, write_artifact, log)


def run(args):
    priors = initialize(args)
    for key in args.datasets:
        raw = load_and_normalize(key, args, priors)
        split = condition_split(conditions(raw))
        panel, hvgs = panel_for(raw, args)
        out = normalize_panel(raw, panel, args)
        del raw
        gc.collect()
        out.var["highly_variable"] = out.var_names.isin(hvgs)
        out.uns["gene_panel"] = {"ordered_genes": strings(panel), "hvg_genes": strings(hvgs),
                                  "hvg_source": "all_retained_controls_of_this_dataset"}
        annotate_conditions(out, split, task="unseen_perturbation")
        log(f"[Condition split] {key}: " + "; ".join(f"{label} = {len(values)}" for label, values in split.items()) + "; all controls assigned to training.")
        write_artifact(out, args.output_dir / "unseen_pert", key, priors, overwrite=args.overwrite)
        del out
        gc.collect()


def main():
    p = parser("Construct six condition-disjoint unseen perturbation benchmarks.")
    p.add_argument("--datasets", nargs="+", choices=SINGLE_KEYS, default=list(SINGLE_KEYS))
    run(p.parse_args())


if __name__ == "__main__":
    main()
