"""Stage ``gate``: the pre-training review (run prompt, section 5).

Writes ``<runs>/review/PRE_TRAINING.md`` from the summaries of the earlier stages. Training starts automatically only
if every check passed, nothing in force deviates provisionally from the plan, and the estimated time for all fits is
within ``gate.max_days``. Otherwise the run stops until Peyman creates ``<runs>/review/APPROVED``.
"""

import json

from . import core


def _load(cfg: dict, *parts) -> dict:
    return core.read_json(cfg["machine"]["runs"].joinpath(*parts))


def render(cfg: dict, audit, split, labels, cache, tests, bench, budget, reasons) -> str:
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
              f"- Crystals per split as drawn: {split['crystals_per_split']}; in use: "
              f"{split['crystals_in_use_per_split']}; groups in use: {split['groups_in_use_per_split']}.",
              "- Crystals excluded by decision: " + ("; ".join(
                  f"`{c[:8]}` ({v['split']} split): {v['reason']}" for c, v in split["excluded_crystals"].items())
                  or "none") + ".",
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
                                                                           f": {json.dumps(fx['fixtures'])}."),
              "- Crystals with few centres (median below 50 per frame; A7 unchanged, kept in training): "
              + ("; ".join(f"`{c[:8]}` median {v['median']:.0f}, {v['empty_frames']:.0f} empty frames, "
                           f"{v['ignored_median']:.0f} ignore pixels per frame"
                           for c, v in labels["crystals_with_few_centres"]["crystals"].items()) or "none") + ". "
              "For `151e7407` dataPots holds a very dense, weak lattice, so almost every candidate fails z >= 7 while "
              "dataMeas shows clear disks: `review/anomalous_crystal_151e7407.png`. Whether such a crystal is used "
              "is Peyman's decision (see the excluded crystals in section 2).", ""]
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
    lines += ["", "- The network's coarsest heatmap head (1,770,496 of 11,826,115 parameters) is outside the package's "
              "loss and stays at its initial values, as in the package.", ""]
    b, chosen = bench, budget["precision"]
    pr = t["precision_float16_vs_float32"]
    lines += ["## 6. Measured cost and frozen budget", "",
              f"- Budget: batch {budget['batch']}" + (" (2 x 8 accumulated)" if budget["accumulate"] == 2 else "")
              + f", {budget['epochs']} epochs, {b['updates_per_epoch']} updates per epoch, "
              f"{b['updates_per_fit']:,} updates per fit, precision **{chosen}** ({budget['precision_source']}).",
              f"- float16 against float32 on a real batch: loss components differ by at most "
              f"{pr['worst_relative_component_difference']:.1e} (tolerance "
              f"{pr['tolerance']['loss_component_relative']:.0e}); gradient cosine "
              + ", ".join(f"{c} {v['gradient_cosine']:.4f}" for c, v in pr["by_configuration"].items())
              + f" (my added criterion: at least {pr['tolerance']['gradient_cosine_min']}).", "",
              "| Precision | s per update, Spotiflow loss | s per update, with Soft Dice | Hours per fit | "
              f"Total for {b['fits']} fits | Peak GPU memory allocated / reserved |", "| --- | --- | --- | --- | --- | --- |"]
    for precision, e in b["estimates"].items():
        lines.append(f"| {precision}{' (in force)' if precision == chosen else ''} | "
                     f"{b['runs'][f'C1/{precision}']['s_per_update']:.3f} | "
                     f"{b['runs'][f'C2/{precision}']['s_per_update']:.3f} | "
                     f"{e['hours_per_fit']['C1']:.1f} to {e['hours_per_fit']['C2']:.1f} | "
                     f"{e['total_gpu_hours']:.0f} h = **{e['total_days']:.1f} days** | "
                     f"{e['peak_allocated_GB']:.1f} / {e['peak_reserved_GB']:.1f} GB |")
    ab = b["after_benchmark_updates"]
    lines += ["", "- Seconds per update include real data loading (3 workers), the masked loss and checkpoints.",
              f"- After the {b['runs']['C1/float32']['updates']} benchmark updates of the random start (same batches, "
              "same initial state): validation IR-AP "
              + ", ".join(f"{p} {v['val_irap']:.4f}" for p, v in ab.items()) + "; validation loss "
              + ", ".join(f"{p} {v['val_loss']:.4f}" for p, v in ab.items()) + "; training loss in the last 200 "
              "updates " + ", ".join(f"{p} {v['train_loss_windows']['C1'][1]:.4f}" for p, v in ab.items()) + ".",
              "- Gradient check during early training of the random start (same batch, float16 against float32): "
              "cosine 0.995 at update 0, 0.985 at update 25, 0.56 at update 100, 0.55 at update 300; for scale, the "
              "cosine between two different batches in float32 is 0.975, 0.968, 0.45 and -0.17 at the same points.",
              f"- One validation pass ({b['validation_frames']} frames, decode and IR-AP): "
              f"{b['validation']['seconds']:.0f} s, {b['validation']['candidates_per_frame']:.0f} candidates per "
              f"frame; {b['validation']['validations_per_fit']} per fit.",
              f"- Limit for an automatic start: {cfg['gate']['max_days']} days.",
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
    # Precision: Peyman's explicit choice in the configuration, else the result of the predeclared check.
    choice = str(cfg["train"].get("precision", "auto"))
    check = tests["results"]["precision_float16_vs_float32"]
    precision = choice if choice in ("float16", "float32") else tests["precision"]
    budget = {"batch": bench["batch"], "epochs": bench["epochs"], "accumulate": bench["accumulate"],
              "precision": precision}
    source = "set in configs/study.yaml" if choice != "auto" else "from the float16 check"
    est = bench["estimates"]
    components_ok = check["worst_relative_component_difference"] <= check["tolerance"]["loss_component_relative"]
    if choice == "auto" and components_ok and not check["float16_agrees"]:
        reasons.append(
            "Precision. float16 and float32 give the same loss components (worst relative difference "
            f"{check['worst_relative_component_difference']:.1e}, tolerance 1e-3), which is the plan's criterion. The "
            f"gradient direction agrees less for the random start at initialization (cosine "
            f"{check['worst_gradient_cosine']:.4f}; pretrained starts at least 0.999), below the 0.999 I had added "
            f"as a second criterion. float16: {est['float16']['total_days']:.1f} days for the fits; float32: "
            f"{est['float32']['total_days']:.1f} days. Choose one (set `train.precision` in configs/study.yaml); "
            "until then float32 is in force.")
    # Cost for the frames now in training (the benchmark's seconds per update and validation time, current counts).
    from . import data as data_mod
    from . import split as split_mod
    n_train = len(data_mod.frames_of(split_mod.load_manifest(cfg), "train"))
    per_epoch = -(-n_train // int(bench["batch"]))
    updates = per_epoch * int(bench["epochs"])
    n_val = bench["validation"]["validations_per_fit"]
    for p_name, e in est.items():
        per_fit = {c: (updates * bench["runs"][f"{c}/{p_name}"]["s_per_update"]
                       + n_val * bench["validation"]["seconds"]) / 3600 for c in ("C1", "C2")}
        hours = sum(per_fit["C2" if str(c).endswith("2") else "C1"] for c, _ in cfg["fits"])
        e.update(hours_per_fit=per_fit, total_gpu_hours=hours, total_days=hours / 24)
    bench = dict(bench, updates_per_epoch=per_epoch, updates_per_fit=updates, training_frames=n_train)
    days = est[precision]["total_days"]
    if days > float(cfg["gate"]["max_days"]):
        reasons.append(f"The estimated time for the {bench['fits']} fits in {precision} is {days:.1f} days, above "
                       f"the limit of {cfg['gate']['max_days']} days. Approve it, or choose fewer epochs for every "
                       "arm or fewer fits.")
    approved = runs / "review" / "APPROVED"
    core.write_text(runs / "review" / "PRE_TRAINING.md",
                    render(cfg, audit, split, labels, cache, tests, bench, dict(budget, precision_source=source),
                           reasons))
    inputs = {"split": split["split_sha256"], "budget": budget, "reasons": reasons}
    budget |= {"updates_per_epoch": per_epoch, "updates_per_fit": updates, "training_frames": n_train}
    if reasons and not approved.exists():
        raise core.StopAndAsk("Review gate before training: " + " | ".join(reasons) + " | Read "
                              f"{runs / 'review' / 'PRE_TRAINING.md'}; approve with `touch {approved}` and "
                              "`sudo systemctl start spotiflow-bragg`.")
    core.write_json(runs / "benchmark" / "budget.json", budget)
    core.write_marker(cfg, "gate", inputs=inputs, settings=cfg["gate"], outputs=[runs / "review" / "PRE_TRAINING.md"],
                      extra={"automatic": not reasons, "approved_file": approved.exists(),
                             "approved_note": approved.read_text()[:500] if approved.exists() else None})
    core.log(f"gate: passed ({'automatic' if not reasons else 'approved by Peyman'})")
