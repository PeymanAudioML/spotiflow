"""Stage ``split``: crystal groups and the 90/5/5 split by group (plan, section 3, items 3-4).

A group starts as one crystal UUID (three files, 75 frames). Groups are merged transitively when

a. two crystals share a Materials Project ID or a formula in the local catalog table (34 crystals), or
b. their structures are duplicates: identical ``dataPots`` arrays (SHA-256), or a near-duplicate fingerprint, i.e. the
   Pearson correlation of their radial ``dataPots`` profiles (thickest slice) is at least the threshold at all three
   convergence angles.

The fingerprint is checked before it is used: known-different pairs are the catalog crystals with different IDs and
formulas, known-same pairs are the three angle files of one crystal (three independent ``dataPots`` of one structure).
The check fails if any known-different pair reaches the threshold or any known-same pair falls below it.

The split assigns whole groups: groups are shuffled with the seed, then given to test, validation and training until
test and validation each hold their target number of crystals.

Outputs (``<runs>/split/``): ``split.json`` (groups, merges, checks, counts, hash), ``manifest.parquet`` (the audit
manifest with ``group`` and ``split`` columns), ``crystals.csv``.
"""

import hashlib
import re
import subprocess

import numpy as np
import pandas as pd

from . import core

RECONCILIATION = ("origin/v4-dinov3-bragg", "reports/v4/v4-r1/sealed/tables/archive_reconciliation.csv")


def read_catalog(path) -> pd.DataFrame:
    """Rows of the catalog table: crystal UUID, Materials Project ID, formula, crystal system."""
    rows = []
    for line in path.read_text().splitlines():
        cells = [c.strip() for c in line.split("|")]
        if len(cells) > 8 and re.fullmatch(r"`[0-9a-f-]{36}`", cells[2]):
            rows.append({"crystal": cells[2].strip("`"), "mat_id": cells[4].split("/")[0].strip(),
                         "formula": cells[5].split("/")[0].strip(), "crystal_system": cells[6].split("/")[0].strip()})
    return pd.DataFrame(rows)


def profile_matrix(fingerprints: np.ndarray, n_crystals: int, spec: dict) -> np.ndarray:
    """``(crystals, 3, rings)`` profiles of the chosen variant: rings ``r_min..127``, raw or log."""
    profiles = fingerprints.reshape(n_crystals, 3, -1)[:, :, int(spec["r_min"]):]
    return np.log(profiles) if spec["transform"] == "log" else profiles


def pair_correlation(profiles: np.ndarray) -> np.ndarray:
    """``(crystals, crystals)`` minimum over the three angles of the Pearson correlation between profiles."""
    out = None
    for a in range(profiles.shape[1]):
        x = profiles[:, a] - profiles[:, a].mean(axis=1, keepdims=True)
        x /= np.linalg.norm(x, axis=1, keepdims=True)
        c = x @ x.T
        out = c if out is None else np.minimum(out, c)
    return out


def same_structure_correlation(profiles: np.ndarray) -> np.ndarray:
    """Correlations between the angle files of one crystal (pairs 0-1, 0-2, 1-2): known-same structures."""
    out = []
    for a, b in ((0, 1), (0, 2), (1, 2)):
        x = profiles[:, a] - profiles[:, a].mean(axis=1, keepdims=True)
        y = profiles[:, b] - profiles[:, b].mean(axis=1, keepdims=True)
        out.append((x * y).sum(axis=1) / (np.linalg.norm(x, axis=1) * np.linalg.norm(y, axis=1)))
    return np.concatenate(out)


class Groups:
    """Union-find over crystals that records the reason for every merge."""

    def __init__(self, crystals):
        self.parent = {c: c for c in crystals}
        self.merges = []

    def find(self, c):
        while self.parent[c] != c:
            self.parent[c] = self.parent[self.parent[c]]
            c = self.parent[c]
        return c

    def union(self, a, b, reason, **details):
        self.merges.append({"a": a, "b": b, "reason": reason, **details})
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)


def run(cfg: dict, status=None, force: bool = False) -> None:
    m, s = cfg["machine"], cfg["split"]
    audit_dir, out_dir = m["runs"] / "audit", m["runs"] / "split"
    inputs = {"manifest": core.sha256_file(audit_dir / "manifest.parquet"),
              "fingerprints": core.sha256_file(audit_dir / "fingerprints.npy"),
              "catalog": core.sha256_file(m["catalog_table"])}
    if not force and core.marker_valid(cfg, "split", inputs=inputs, settings=s):
        core.log("split: marker valid, skipped")
        return
    files = pd.read_parquet(audit_dir / "files.parquet")
    manifest = pd.read_parquet(audit_dir / "manifest.parquet")
    fingerprints = np.load(audit_dir / "fingerprints.npy")
    crystals = sorted(files["crystal"].unique())
    index = {c: i for i, c in enumerate(crystals)}
    n = len(crystals)
    catalog = read_catalog(m["catalog_table"])
    catalog = catalog[catalog["crystal"].isin(index)].reset_index(drop=True)
    threshold, band = float(s["duplicate_correlation"]), tuple(s["report_band"])
    iu = np.triu_indices(n, 1)

    # ---- Fingerprint check: the plan's literal definition and the variant in use ----
    variants = {"plan (rings 0..127, raw)": {"r_min": 0, "transform": "raw"}, "in use": dict(s["fingerprint"])}
    cat_i = np.array([index[c] for c in catalog["crystal"]])
    different = np.array([(a, b) for a in range(len(catalog)) for b in range(a + 1, len(catalog))
                          if catalog["mat_id"][a] != catalog["mat_id"][b]
                          and catalog["formula"][a] != catalog["formula"][b]])
    check = {}
    for name, spec in variants.items():
        profiles = profile_matrix(fingerprints, n, spec)
        corr = pair_correlation(profiles)
        diff = corr[cat_i[different[:, 0]], cat_i[different[:, 1]]]
        same = same_structure_correlation(profiles)
        check[name] = {
            "spec": spec, "threshold": threshold,
            "known_different_pairs": int(len(diff)), "known_different_max": float(diff.max()),
            "known_different_at_or_above_threshold": int((diff >= threshold).sum()),
            "known_same_pairs": int(len(same)), "known_same_min": float(same.min()),
            "known_same_below_threshold": int((same < threshold).sum()),
            "all_pairs": int(len(iu[0])), "all_pairs_at_or_above_threshold": int((corr[iu] >= threshold).sum()),
            "passed": bool((diff < threshold).all() and (same >= threshold).all())}
    in_use = check["in use"]
    corr = pair_correlation(profile_matrix(fingerprints, n, s["fingerprint"]))

    # ---- Groups ----
    groups = Groups(crystals)
    for key in ("mat_id", "formula"):
        for value, rows in catalog.groupby(key):
            members = rows["crystal"].tolist()
            for other in members[1:]:
                groups.union(members[0], other, f"catalog: same {key}", value=value)
    for sha, rows in files.groupby("pots_sha256"):
        members = sorted(rows["crystal"].unique())
        for other in members[1:]:
            groups.union(members[0], other, "identical dataPots array (SHA-256)")
    for a, b in zip(*iu):
        if corr[a, b] >= threshold:
            groups.union(crystals[a], crystals[b], "near-duplicate fingerprint", correlation=float(corr[a, b]))
    near = [{"a": crystals[a], "b": crystals[b], "correlation": float(corr[a, b])}
            for a, b in zip(*iu) if band[0] <= corr[a, b] < band[1]]
    group_of = {c: groups.find(c) for c in crystals}
    members = pd.Series(group_of).groupby(lambda c: group_of[c]).apply(lambda x: sorted(x.index))
    group_ids = sorted(members.index)

    # ---- Split by group ----
    rng = np.random.default_rng(int(s["seed"]))
    order = [group_ids[i] for i in rng.permutation(len(group_ids))]
    target = {k: int(round(s["fractions"][k] * n)) for k in ("test", "val")}
    split_of, held = {}, {"test": 0, "val": 0}
    for g in order:
        size = len(members[g])
        if held["test"] < target["test"]:
            name = "test"
        elif held["val"] < target["val"]:
            name = "val"
        else:
            name = "train"
        if name != "train":
            held[name] += size
        split_of[g] = name
    table = pd.DataFrame({"crystal": crystals})
    table["group"] = table["crystal"].map(group_of)
    table["split"] = table["group"].map(split_of)
    table["group_size"] = table["group"].map(lambda g: len(members[g]))

    # ---- Context per crystal: catalog, prior exposure, registry roles ----
    table = table.merge(catalog, on="crystal", how="left")
    prior = set()
    if m["prior_labels"].exists():
        prior = {str(x) for x in np.load(m["prior_labels"])["specimens"]}
    table["prior_dino_study"] = table["crystal"].isin(prior)
    roles = pd.DataFrame(columns=["uuid", "registry_role", "sealed_role"])
    try:
        text = subprocess.run(["git", "-C", str(m["a7_repo"]), "show", ":".join(RECONCILIATION)],
                              capture_output=True, text=True, check=True).stdout
        from io import StringIO
        roles = pd.read_csv(StringIO(text))
    except Exception as error:   # noqa: BLE001 - the roles are context only
        core.log(f"split: registry roles not read ({error!r})")
    table = table.merge(roles[["uuid", "registry_role", "sealed_role"]].rename(columns={"uuid": "crystal"}),
                        on="crystal", how="left")

    manifest = manifest.merge(table[["crystal", "group", "split"]], on="crystal", how="left")
    # Crystals dropped by decision after the split was drawn: assignment kept, frames ineligible.
    excluded = dict(s.get("excluded_crystals") or {})
    unknown = sorted(set(excluded) - set(crystals))
    if unknown:
        raise core.StopAndAsk(f"split.excluded_crystals names crystals that are not in the data: {unknown}")
    for crystal, reason in excluded.items():
        rows = (manifest["crystal"] == crystal) & manifest["eligible"]
        manifest.loc[rows, "exclusion"] = f"crystal excluded: {reason}"
        manifest.loc[rows, "eligible"] = False
    table["excluded"] = table["crystal"].isin(excluded)
    lines = "\n".join(f"{r.crystal},{r.group},{r.split}" for r in table.sort_values("crystal").itertuples())
    split_hash = hashlib.sha256(lines.encode()).hexdigest()

    # ---- Assertions of the plan (item 4) ----
    per_group = table.groupby("group")["split"].nunique()
    files_split = files.merge(table[["crystal", "split"]], on="crystal")
    dup_across = files_split.groupby("meas_sha256")["split"].nunique().max() > 1
    assertions = {"groups_disjoint_across_splits": bool((per_group == 1).all()),
                  "no_duplicate_dataMeas_across_splits": not bool(dup_across),
                  "every_frame_assigned": bool(manifest["split"].notna().all())}

    # ---- Log window on the training groups (plan, Inputs) ----
    w = cfg["data"]["log_window"]
    train_files = files_split[files_split["split"] == "train"]
    prior_files = files_split[files_split["crystal"].isin(prior)]

    def window_stats(frame):
        return {str(a): {"files": int(len(g)), "meas_max": float(g["meas_max"].max()),
                         "meas_p999_median": float(g["meas_p999"].median()),
                         "frac_below_offset_median": float(g["meas_frac_below_offset"].median()),
                         "frac_above_ceiling_max": float(g["meas_frac_above_ceiling"].max())}
                for a, g in frame.groupby("alpha_mrad")}
    train_w, prior_w = window_stats(train_files), window_stats(prior_files)
    same_units = all(0.5 <= train_w[a]["meas_p999_median"] / prior_w[a]["meas_p999_median"] <= 2.0
                     for a in train_w if a in prior_w) if prior_w else None
    window = {"offset": w["offset"], "ceiling": w["ceiling"], "training_files": train_w,
              "prior_34_crystals": prior_w, "no_clipping_in_training": bool(
                  train_files["meas_frac_above_ceiling"].max() == 0),
              "same_units_as_prior_34": same_units,
              "passed": bool(train_files["meas_frac_above_ceiling"].max() == 0 and same_units is not False),
              "note": "same units = median 99.9th percentile of dataMeas per angle within a factor 2 of the 34 "
                      "crystals on which the constants were confirmed earlier"}

    def counts(frame, by):
        return {k: int(v) for k, v in frame.groupby(by).size().items()}
    eligible = manifest[manifest["eligible"]]
    summary = {
        "seed": int(s["seed"]), "fractions_target": s["fractions"], "threshold": threshold,
        "fingerprint": s["fingerprint"], "fingerprint_status": s["fingerprint_status"],
        "fingerprint_check": check, "catalog_crystals": int(len(catalog)),
        "crystals": n, "groups": len(group_ids), "groups_with_several_crystals": int((members.map(len) > 1).sum()),
        "largest_group": int(members.map(len).max()),
        "merges": groups.merges, "pairs_in_report_band": sorted(near, key=lambda p: -p["correlation"]),
        "crystals_per_split": counts(table, "split"),
        "excluded_crystals": {c: {"reason": r, "split": table.set_index("crystal").loc[c, "split"]}
                              for c, r in excluded.items()},
        "crystals_in_use_per_split": counts(table[~table["excluded"]], "split"),
        "groups_in_use_per_split": {k: int(v) for k, v in table[~table["excluded"]].groupby("split")[
            "group"].nunique().items()},
        "groups_per_split": {k: int(v) for k, v in table.groupby("split")["group"].nunique().items()},
        "fractions_actual": {k: round(v / n, 4) for k, v in counts(table, "split").items()},
        "frames_per_split": counts(manifest, "split"), "eligible_frames_per_split": counts(eligible, "split"),
        "eligible_frames_per_split_and_angle": {
            f"{k[0]}/{k[1]:g}": int(v) for k, v in eligible.groupby(["split", "alpha_mrad"]).size().items()},
        "known_crystal_systems_per_split": {
            k: counts(g.dropna(subset=["crystal_system"]), "crystal_system") for k, g in table.groupby("split")},
        "prior_dino_study_crystals_per_split": counts(table[table["prior_dino_study"]], "split"),
        "registry_roles_per_split": {k: counts(g.dropna(subset=["registry_role"]), "registry_role")
                                     for k, g in table.groupby("split")},
        "assertions": assertions, "log_window": window, "split_sha256": split_hash,
        "limits": "Groups catch copied and near-identical structures only. Chemically related materials (for example "
                  "substitution series) can fall into different splits. Crystal systems are known for 34 crystals "
                  "and are not balanced. Reserved registry roles are treated like any other crystal.",
    }
    summary["passed"] = bool(all(assertions.values()) and in_use["passed"] and window["passed"])
    out_dir.mkdir(parents=True, exist_ok=True)
    with core.atomic_path(out_dir / "manifest.parquet") as tmp:
        manifest.to_parquet(tmp, index=False)
    with core.atomic_path(out_dir / "crystals.csv") as tmp:
        table.to_csv(tmp, index=False)
    core.write_json(out_dir / "split.json", summary)
    core.log(f"split: {n} crystals in {len(group_ids)} groups; crystals in use per split "
             f"{summary['crystals_in_use_per_split']} ({len(excluded)} excluded); "
             f"fingerprint check in use passed={in_use['passed']}, plan's literal definition passed="
             f"{check['plan (rings 0..127, raw)']['passed']}; hash {split_hash[:12]}")
    if not summary["passed"]:
        raise core.StopAndAsk(f"Split checks failed: assertions {assertions}, fingerprint {in_use}, window "
                              f"{window['passed']}. See {out_dir / 'split.json'}.")
    core.write_marker(cfg, "split", inputs=inputs, settings=s,
                      outputs=[out_dir / "split.json", out_dir / "manifest.parquet", out_dir / "crystals.csv"],
                      extra={"split_sha256": split_hash, "crystals_per_split": summary["crystals_per_split"],
                             "fingerprint_status": s["fingerprint_status"]})


def load_manifest(cfg: dict) -> pd.DataFrame:
    """The frame manifest with ``group`` and ``split`` columns."""
    return pd.read_parquet(cfg["machine"]["runs"] / "split" / "manifest.parquet")
