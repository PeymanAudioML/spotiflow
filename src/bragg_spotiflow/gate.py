"""Stage ``gate``: the pre-training review (run prompt, section 5).

Writes ``<runs>/review/PRE_TRAINING.md`` from the summaries of the earlier stages. Training starts automatically only
if every check passed, nothing in force deviates provisionally from the plan, and the estimated time for all fits is
within ``gate.max_days``. Otherwise the run stops until Peyman creates ``<runs>/review/APPROVED``.
"""

import json

from . import core


def _load(cfg: dict, *parts) -> dict:
    return core.read_json(cfg["machine"]["runs"].joinpath(*parts))


def render(cfg: dict, audit, split, labels, cache, tests, bench, reasons) -> str:
    t = tests["results"]
    lines = ["# Pre-training review", "", f"Written {core.utc_now()} by `run.py gate` (commit {core.git_commit()[:12]}).", ""]
    if reasons:
        lines += ["## Decision needed from Peyman", ""] + [f"- {r}" for r in reasons] + [
            "", "To approve and start training: `touch /mnt/data/spotiflow_runs/review/APPROVED` and "
            "`sudo systemctl start spotiflow-bragg`.", ""]
    else:
        lines += ["All checks passed and the estimate is within the limit: training starts automatically.", ""]
    ex = audit["excluded_frames"]
    lines += ["## 1. Data audit", "",
              f"- {audit['files']} files, {audit['crystals']} crystals, {audit['frames']} frames; "
              f"{audit['eligible_frames']} eligible. All {len(audit['checks'])} checks passed: {audit['passed']}.",
              f"- Excluded frames: {len(ex)}" + (f" ({ex[0]['exclusion']}; crystal {ex[0]['crystal'][:8]}, "
                                                 f"{ex[0]['thickness_A']} A, all three angles)." if ex else "."),
              "- Probe radius / nominal radius at 300 kV: " + ", ".join(
                  f"{a} mrad {v['radius_ratio']:.3f}" for a, v in audit["by_angle"].items()) + ".",
              "- Alignment (dataMeas disk centroid minus dataPots peak, 1 mrad): row "
              f"{audit['checks']['alignment_no_shift']['offset_px_by_angle']['1.0']['row_median']:+.3f} px, col "
              f"{audit['checks']['alignment_no_shift']['offset_px_by_angle']['1.0']['col_median']:+.3f} px.",
              f"- Largest dataMeas value {audit['intensity']['meas_max_overall']:.3f} against the window ceiling "
              f"{audit['intensity']['window']['ceiling']}: no clipping.", ""]
    fc = split["fingerprint_check"]
    lines += ["## 2. Crystal groups and split", "",
              f"- {split['crystals']} crystals in {split['groups']} groups ({split['groups_with_several_crystals']} "
              f"groups of {split['largest_group']}); {len(split['merges'])} merges, all by near-duplicate fingerprint.",
              f"- Crystals per split: {split['crystals_per_split']}; groups: {split['groups_per_split']}.",
              f"- Eligible frames per split: {split['eligible_frames_per_split']}.",
              f"- Split SHA-256: `{split['split_sha256']}`; seed {split['seed']}.",
              f"- Fingerprint status: **{split['fingerprint_status']}**.", "",
              "| Fingerprint | Known-different pairs at or above 0.99 (of 561) | Known-different max | "
              "Known-same min | All pairs at or above 0.99 (of 79,800) | Check |", "| --- | --- | --- | --- | --- | --- |"]
    for name, c in fc.items():
        lines.append(f"| {name}: rings {c['spec']['r_min']}..127, {c['spec']['transform']} | "
                     f"{c['known_different_at_or_above_threshold']} | {c['known_different_max']:.4f} | "
                     f"{c['known_same_min']:.5f} | {c['all_pairs_at_or_above_threshold']} | "
                     f"{'passed' if c['passed'] else 'FAILED'} |")
    lines += ["", f"- Pairs between 0.95 and 0.99 (not merged): {len(split['pairs_in_report_band'])}, listed in "
              "`split/split.json`.",
              f"- Known crystal systems per split: {json.dumps(split['known_crystal_systems_per_split'])}.",
              f"- Crystals of the earlier DINO study per split: {split['prior_dino_study_crystals_per_split']}.",
              f"- Registry roles per split (treated like any crystal): {json.dumps(split['registry_roles_per_split'])}.",
              f"- Limits: {split['limits']}", ""]
    p, fx = labels["prior_labels_check"], labels["fixtures_check"]
    lines += ["## 3. A7 labels", "",
              f"- {labels['centres']:,} centres on {labels['frames']:,} frames; per frame min "
              f"{labels['centres_per_frame']['min']}, median {labels['centres_per_frame']['median']:.0f}, max "
              f"{labels['centres_per_frame']['max']}; frames without centres: {labels['frames_without_centres']}.",
              "- Median centres per frame by angle: " + ", ".join(
                  f"{a} mrad {v['median']:.0f}" for a, v in labels["by_angle"].items()) + ".",
              f"- A7 source: `{labels['a7']['ref']}` at `{labels['a7']['ref_commit'][:12]}`, file last changed in "
              f"`{labels['a7']['last_change']}`, SHA-256 `{labels['a7']['sha256'][:16]}`.",
              f"- Comparison with the earlier labels ({p.get('frames')} frames, {p.get('crystals')} crystals): "
              f"passed = {p.get('passed')}; count mismatches {p.get('count_mismatch')}, position mismatches "
              f"{p.get('position_mismatch')}, strength mismatches {p.get('strength_mismatch')}; largest position "
              f"difference {p.get('max_abs_position_diff_px')} px. By angle: {json.dumps(p.get('by_angle'))}.",
              f"- Legacy fixtures P46204 and P37236: **{fx['status']}**" + (f" ({fx.get('reason')})."
                                                                           if fx["status"] != "run" else
                                                                           f": {json.dumps(fx['fixtures'])}."), ""]
    v = cache["verify"]
    lines += ["## 4. Target cache", "",
              f"- {cache['shards']} shards, {cache['bytes'] / 1e9:.1f} GB float16 on instance storage (rebuildable).",
              f"- Against Spotiflow's own dataset class on {v['frames']} frames: equal after float16 rounding = "
              f"{v['equal_after_float16_rounding']}; valid centres unsupervised at some level: "
              f"{v['valid_centres_unsupervised_at_some_level']}.", ""]
    lines += ["## 5. Checks before training", "", "| Check | Passed | Key numbers |", "| --- | --- | --- |"]
    keys = {"set_agreement": ("two_matches_one_extra", "one_px_displacement", "optimal", "greedy"),
            "irap_three_ways": ("irap_point_vs_v3", "irap_v3_vs_brute"), "nms_gpu": ("frames", "mismatches"),
            "oracle_decode_gpu": ("points", "missed", "extra", "error_px_max"),
            "loss_equals_package_synthetic": ("max_relative_difference",),
            "loss_equals_package_real_batch": ("relative_difference", "valid_pixel_share"),
            "dice_zero_masks_gradients": ("dice_zero_same_gradients", "gradient_on_masked_outputs",
                                          "parameter_tensors_with_gradient", "parameters_without_gradient"),
            "precision_float16_vs_float32": ("worst_relative_component_difference", "worst_gradient_cosine",
                                             "precision"),
            "overfit_tiny_subset": ("loss_first", "loss_last", "irap_on_the_16_frames"),
            "interrupted_vs_uninterrupted": ("final_state_identical", "max_abs_parameter_difference"),
            "batch_order": ("batches_per_epoch", "frames_per_epoch")}
    for name, result in t.items():
        numbers = ", ".join(f"{k} = {result[k]:.3g}" if isinstance(result[k], float) else f"{k} = {result[k]}"
                            for k in keys.get(name, ()) if k in result)
        lines.append(f"| {name} | {result['passed']} | {numbers} |")
    lines += ["", f"- Precision for every fit: **{tests['precision']}** (tolerance {json.dumps(t['precision_float16_vs_float32']['tolerance'])}).",
              "- The network's coarsest heatmap head (1,770,496 of 11,826,115 parameters) is outside the package's "
              "loss and stays at its initial values, as in the package.", ""]
    b = bench
    lines += ["## 6. Measured cost and frozen budget", "",
              f"- Budget: batch {b['budget']['batch']}" + (" (2 x 8 accumulated)" if b["budget"]["accumulate"] == 2
                                                         else "") + f", {b['budget']['epochs']} epochs, "
              f"{b['updates_per_epoch']} updates per epoch, {b['updates_per_fit']:,} updates per fit, "
              f"{b['budget']['precision']}.",
              "- Seconds per update (real data loading, masked loss, checkpoints): " + ", ".join(
                  f"{k} {r['s_per_update']:.3f}" for k, r in b["runs"].items()) + " (C1 = Spotiflow loss, C2 = with "
              "Soft Dice).",
              f"- GPU memory: peak allocated {max(r['peak_allocated_GB'] for r in b['runs'].values()):.1f} GB, "
              f"reserved {max(r['peak_reserved_GB'] for r in b['runs'].values()):.1f} GB of 15 GB.",
              f"- One validation pass ({b['validation_frames']} frames, decode and IR-AP): "
              f"{b['validation']['seconds']:.0f} s, {b['validation']['candidates_per_frame']:.0f} candidates per "
              f"frame; {b['validation']['validations_per_fit']} per fit.",
              "- Hours per fit: " + ", ".join(f"{k} {h:.1f}" for k, h in b["hours_per_fit"].items()) + ".",
              f"- **Total for {b['fits']} fits: {b['total_gpu_hours']:.0f} GPU-hours = {b['total_days']:.1f} days** "
              f"(limit for an automatic start: {cfg['gate']['max_days']} days).",
              f"- Disk: resume checkpoints {b['disk_GB']['resume_checkpoints_all_fits']:.1f} GB, best checkpoints "
              f"{b['disk_GB']['best_checkpoints_all_fits']:.1f} GB on /mnt/data.", "",
              "## 7. Files", "",
              "`audit/audit.json`, `audit/pairs.png`, `split/split.json`, `split/crystals.csv`, `labels/labels.json`, "
              "`labels/overlay.png`, `cache/cache.json`, `tests/tests.json`, `benchmark/benchmark.json`, "
              "`benchmark/budget.json`, all under `/mnt/data/spotiflow_runs/`.", ""]
    return "\n".join(lines)


def run(cfg: dict, status=None, force: bool = False) -> None:
    runs = cfg["machine"]["runs"]
    audit, split = _load(cfg, "audit", "audit.json"), _load(cfg, "split", "split.json")
    labels, cache = _load(cfg, "labels", "labels.json"), _load(cfg, "cache", "cache.json")
    tests, bench = _load(cfg, "tests", "tests.json"), _load(cfg, "benchmark", "benchmark.json")
    reasons = []
    for name, passed in (("data audit", audit["passed"]), ("split", split["passed"]), ("labels", labels["passed"]),
                         ("target cache", cache["verify"]["passed"]), ("pre-training checks", tests["passed"])):
        if not passed:
            reasons.append(f"The {name} did not pass.")
    if str(split["fingerprint_status"]).upper().startswith("PROVISIONAL"):
        plan = split["fingerprint_check"]["plan (rings 0..127, raw)"]
        used = split["fingerprint_check"]["in use"]
        reasons.append(
            "Duplicate fingerprint. The plan's profile (rings 0..127) fails its own check: all "
            f"{plan['known_different_at_or_above_threshold']} pairs of the 34 different catalog materials correlate "
            f"at or above 0.99 and {plan['all_pairs_at_or_above_threshold']:,} of 79,800 crystal pairs would merge. "
            f"The split in use takes rings {used['spec']['r_min']}..127 (outside the unscattered peak), threshold "
            f"0.99 unchanged: known-different max {used['known_different_max']:.3f}, known-same min "
            f"{used['known_same_min']:.4f}, {used['all_pairs_at_or_above_threshold']} pairs merged. Approve this "
            "change to the plan's definition, or say which fingerprint to use.")
    if labels["fixtures_check"]["status"] != "run":
        pass   # the plan allows "not run" for the fixtures; reported above, not a reason to stop
    if bench["total_days"] > float(cfg["gate"]["max_days"]):
        reasons.append(f"The estimated time for the {bench['fits']} fits is {bench['total_days']:.1f} days, above "
                       f"the limit of {cfg['gate']['max_days']} days. Approve it, or choose fewer epochs for every "
                       "arm or fewer fits.")
    approved = runs / "review" / "APPROVED"
    core.write_text(runs / "review" / "PRE_TRAINING.md", render(cfg, audit, split, labels, cache, tests, bench, reasons))
    inputs = {"split": split["split_sha256"], "budget": bench["budget"], "reasons": reasons}
    if reasons and not approved.exists():
        raise core.StopAndAsk("Review gate before training: " + " | ".join(reasons) + " | Read "
                              f"{runs / 'review' / 'PRE_TRAINING.md'}; approve with `touch {approved}` and "
                              "`sudo systemctl start spotiflow-bragg`.")
    core.write_marker(cfg, "gate", inputs=inputs, settings=cfg["gate"], outputs=[runs / "review" / "PRE_TRAINING.md"],
                      extra={"automatic": not reasons, "approved_file": approved.exists(),
                             "approved_note": approved.read_text()[:500] if approved.exists() else None})
    core.log(f"gate: passed ({'automatic' if not reasons else 'approved by Peyman'})")
