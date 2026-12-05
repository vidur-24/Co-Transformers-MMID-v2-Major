"""Stage 05: Union-Find anti-leakage splitting, master manifest compilation, and IMDL-BenCo JSON generation."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Set

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (
    load_config,
    read_json,
    resolve_mmid_path,
    to_abs_posix,
    write_json,
)


class UnionFind:
    def __init__(self) -> None:
        self.parent: Dict[str, str] = {}

    def find(self, x: str) -> str:
        if x not in self.parent:
            self.parent[x] = x
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def _allocate_in_domain_components(
    components: List[List[Dict[str, Any]]], ratios: Dict[str, float]
) -> Dict[str, List[Dict[str, Any]]]:
    """Assign connected components to train/val/test_in_domain keeping both auth & tampered balanced."""
    split_names = ["train", "val", "test_in_domain"]
    total_n = sum(len(c) for c in components)
    targets = {k: max(1, int(round(float(ratios[k]) * total_n))) for k in split_names}
    # Ensure exact sum
    targets["train"] += total_n - sum(targets.values())

    assigned: Dict[str, List[Dict[str, Any]]] = {k: [] for k in split_names}
    # Sort largest connected components first for balanced bin-packing
    ordered = sorted(components, key=lambda c: -len(c))

    for comp in ordered:
        comp_has_auth = any(r["num_edits"] == 0 for r in comp)
        comp_has_tamp = any(r["num_edits"] > 0 for r in comp)

        def score_split(sname: str) -> float:
            cur = assigned[sname]
            rem_ratio = (targets[sname] - len(cur)) / max(1, targets[sname])
            # Prefer filling val/test_in_domain if they still lack authentic or tampered samples
            bonus = 0.0
            if sname in ("val", "test_in_domain"):
                if comp_has_auth and not any(r["num_edits"] == 0 for r in cur):
                    bonus += 2.0
                if comp_has_tamp and not any(r["num_edits"] > 0 for r in cur):
                    bonus += 2.0
            return rem_ratio + bonus

        best_split = max(split_names, key=score_split)
        assigned[best_split].extend(comp)

    return assigned


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 05: Compile leakage-free splits & manifests.")
    parser.add_argument("--config", type=str, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    records = read_json(resolve_mmid_path(cfg["paths"]["qa_passed_manifest_path"]))["records"]

    # 1. Union-Find over ALL base_source_ids and base_group_ids
    uf = UnionFind()
    for rec in records:
        tokens = [f"src:{sid}" for sid in rec["base_source_ids"]] + [
            f"grp:{gid}" for gid in rec["base_group_ids"]
        ]
        anchor = tokens[0]
        for tok in tokens[1:]:
            uf.union(anchor, tok)

    comp_buckets: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for rec in records:
        root = uf.find(f"src:{rec['base_source_ids'][0]}")
        comp_buckets[root].append(rec)

    ood_comps: List[List[Dict[str, Any]]] = []
    in_comps: List[List[Dict[str, Any]]] = []
    for root, members in sorted(comp_buckets.items()):
        if any(m["is_ood"] for m in members):
            ood_comps.append(members)
        else:
            in_comps.append(members)

    in_assigned = _allocate_in_domain_components(in_comps, cfg["in_domain_split_ratios"])
    split_map: Dict[str, List[Dict[str, Any]]] = {
        "train": in_assigned["train"],
        "val": in_assigned["val"],
        "test_in_domain": in_assigned["test_in_domain"],
        "test_ood": [m for comp in ood_comps for m in comp],
    }

    # Tag split field on every record
    final_records: List[Dict[str, Any]] = []
    for sname, items in split_map.items():
        for rec in items:
            rec_copy = dict(rec)
            rec_copy["split"] = sname
            final_records.append(rec_copy)
    final_records.sort(key=lambda r: r["image_id"])

    # 2. Strict Zero-Leakage Verification across all 4 splits
    src_sets: Dict[str, Set[str]] = defaultdict(set)
    grp_sets: Dict[str, Set[str]] = defaultdict(set)
    for rec in final_records:
        sp = rec["split"]
        src_sets[sp].update(rec["base_source_ids"])
        grp_sets[sp].update(rec["base_group_ids"])

    split_names = ["train", "val", "test_in_domain", "test_ood"]
    leak_pairs: Dict[str, int] = {}
    for i in range(len(split_names)):
        for j in range(i + 1, len(split_names)):
            s1, s2 = split_names[i], split_names[j]
            src_inter = src_sets[s1] & src_sets[s2]
            grp_inter = grp_sets[s1] & grp_sets[s2]
            key = f"{s1}_vs_{s2}"
            leak_pairs[key] = len(src_inter) + len(grp_inter)
            if src_inter or grp_inter:
                raise AssertionError(
                    f"Source/group leakage detected between {s1} and {s2}: "
                    f"sources={src_inter}, groups={grp_inter}"
                )

    for sname in split_names:
        if len(split_map[sname]) == 0:
            raise AssertionError(f"Split {sname} is empty; IMDL-BenCo JsonDataset requires non-empty manifests.")

    # 3. Write IMDL-BenCo compatible JSON manifests (clean + degraded eval mirrors)
    imdl_dir = resolve_mmid_path(cfg["paths"]["imdl_manifests_dir"])
    imdl_dir.mkdir(parents=True, exist_ok=True)

    for sname in split_names:
        items = sorted(split_map[sname], key=lambda r: r["image_id"])
        clean_manifest = [
            [
                to_abs_posix(r["image_path"]),
                to_abs_posix(r["composite_mask_path"]) if r["num_edits"] > 0 else "Negative",
            ]
            for r in items
        ]
        write_json(imdl_dir / f"{sname}.json", clean_manifest)

        if sname.startswith("test"):
            deg_manifest = [
                [
                    to_abs_posix(r["degraded_path"]),
                    to_abs_posix(r["composite_mask_path"]) if r["num_edits"] > 0 else "Negative",
                ]
                for r in items
            ]
            write_json(imdl_dir / f"{sname}_degraded.json", deg_manifest)

    # 4. Build summary and write master dataset_manifest.json
    split_summary = {}
    for sname in split_names:
        items = split_map[sname]
        split_summary[sname] = {
            "total": len(items),
            "authentic_0_edit": sum(1 for r in items if r["num_edits"] == 0),
            "tampered": sum(1 for r in items if r["num_edits"] > 0),
            "overlap_samples": sum(1 for r in items if r["has_overlap"]),
            "domains": dict(Counter(r["source_domain"] for r in items)),
        }

    master_manifest = {
        "dataset": cfg["project"]["name"],
        "version": cfg["project"]["version"],
        "total_images": len(final_records),
        "connected_components": len(comp_buckets),
        "multiclass_palette": cfg.get("multiclass_palette", {}),
        "leakage_verification": {
            "source_id_overlap_count": 0,
            "source_group_id_overlap_count": 0,
            "pairwise_checks": leak_pairs,
            "status": "PASS_ZERO_LEAKAGE",
        },
        "splits": split_summary,
        "samples": final_records,
    }
    manifest_path = resolve_mmid_path(cfg["paths"]["dataset_manifest_path"])
    write_json(manifest_path, master_manifest)

    print("=== Stage 05: Union-Find Splits & IMDL-BenCo Manifests Compiled ===")
    print(json.dumps(master_manifest["leakage_verification"], indent=2))
    print(json.dumps(split_summary, indent=2))
    print(f"[05_compile] Master manifest -> {manifest_path}")
    print(f"[05_compile] IMDL-BenCo manifests -> {imdl_dir}")


if __name__ == "__main__":
    main()
