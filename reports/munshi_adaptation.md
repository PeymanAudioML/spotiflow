# Intensity-weighted accuracy: an adaptation of Munshi et al. (2022)

Added on 22 December 2026, after the plan was fixed and while the fits were training. It is an extra reported number.
It changes no training setting, no decoding or matching setting of the study, no threshold, and no existing table or
figure.

## 1. Decision

Peyman, 22 December 2026:

> Proceed with option B using linear-scale dataMeas. First verify whether A7's intensity estimator is appropriate for
> extended CBED disks. If necessary, evaluate background-subtracted integrated disk intensity. Retain I_G from
> dataPots for ground truth. Report this as an adaptation of Munshi et al.'s intensity-weighted accuracy, clearly
> documenting the intensity definitions. Preserve all existing training and evaluation settings.

Option B was "A7's `I_G` estimator applied to `dataMeas` at the predicted centre". The check he asked for shows that
this estimator fails on extended disks (section 4), so the predicted intensity is the background-subtracted
integrated disk intensity (section 3), as he allowed.

## 2. The metric

Munshi et al., npj Comput. Mater. 8, 254 (2022), p. 3, Eqs. (1) to (4), per diffraction pattern:

```
TP_int   = T / P                                  (2)
FP_int   = F / P                                  (3)
FN_int   = M / G                                  (4)
Accuracy = TP_int / (TP_int + FP_int + FN_int)    (1)
```

| Symbol | Sum of intensities over |
| --- | --- |
| P | all predicted peaks |
| G | all ground-truth peaks |
| T | matched predicted peaks (so T + F = P) |
| F | unmatched predicted peaks |
| M | missed ground-truth peaks |

Rules given by Peyman:

- Matching: every prediction-reference pair within 0.05 Å⁻¹ (inclusive) is processed from the shortest distance to
  the longest, and a pair is accepted only if both peaks are unused. Every file of this dataset stores
  `qx`, `qy` = (i − 128) × 0.02 Å⁻¹, so the threshold is 2.5 px here (2.304 px at the paper's 0.0217 Å⁻¹ per pixel).
  This is the metric's own matching. The study's matcher (candidates ranked by score, 2 px) is unchanged and still
  produces every other number, so counts can differ slightly between the two.
- Eq. (2) uses the predicted intensities of the matched peaks.
- A zero denominator makes the affected value undefined. It is flagged with its reason, left out of means and counted.
- Confidence and unit weights are never used as intensities.

## 3. Intensity definitions

| Side | Signal | Definition |
| --- | --- | --- |
| Ground truth | `dataPots` | A7's `I_G`, as stored with the labels: the plane blurred with σ = 0.5 px, bilinear value at the refined centre minus the median of the 124 pixels of the ring 3 to 7 px around the nearest pixel, floored at zero. |
| Prediction | linear `dataMeas` (no log window) | Background-subtracted integrated disk intensity: (a) background image = at every pixel the 10th percentile of the pattern over the ring of the same integer radius about pixel (128, 128); (b) sum of pattern minus background over all pixels within the nominal disk radius α / (λ Δq) of the pixel nearest the predicted centre, using only pixels inside the image; (c) floored at zero. |

Disk radius: 2.54, 5.08 and 10.16 px at 1, 2 and 4 mrad (300 kV, 0.02 Å⁻¹ per pixel): 21, 81 and 325 pixels.

Code: `src/bragg_spotiflow/munshi.py` (`intensity_accuracy`, `disk_intensity`, `radial_background`,
`a7_point_intensity`, `to_reciprocal`, `match_by_distance`), `src/bragg_spotiflow/munshi_eval.py` (tables, summary,
report section), tests in `tests/test_munshi.py`.

### Why it is an adaptation, not the paper's number

- The detector (Spotiflow) returns centres and a confidence, not intensities. The predicted intensity is therefore
  measured afterwards, in the diffraction pattern, at the predicted centre.
- The two sides are measured on different signals: predictions in the diffraction pattern, references in the
  projected potential. TP_int and FP_int are fractions of P, and FN_int is a fraction of G, so the two scales are
  never mixed inside one ratio. They are combined only in Eq. (1).
- The predicted intensity is an integrated disk intensity; the reference intensity is a peak height.

## 4. Verification: is A7's estimator appropriate for extended CBED disks? No.

A7's estimator subtracts the median of a ring 3 to 7 px from the centre. That suits the sharp peaks of `dataPots`.
A disk of 4 mrad has a radius of 10.2 px, so the ring lies inside the disk.

**Synthetic flat-top disks** (height 10 on a background of 1; `tests/test_munshi.py` and
`review/munshi/evidence/synth.py` in the run folder):

| Angle | Disk radius | A7 estimate, isolated disk (true 10) | A7 estimate with a neighbouring disk |
| --- | --- | --- | --- |
| 1 mrad | 2.5 px | 10.0 | 10.0 to 10.6 |
| 2 mrad | 5.1 px | 8.2 | 1.1 to 4.9 |
| 4 mrad | 10.2 px | 0.0 | 0.0 |

The disk sum returns height × number of footprint pixels exactly when the footprint coincides with the disk (unit
test).

**Real data**: all 1,500 validation frames (20 crystals), each estimator evaluated in linear `dataMeas` at the A7
reference positions (`review/munshi/evidence/explore.py`, `explore2.py`). The implementation of A7's estimator was
checked first: on `dataPots` it reproduces the stored `I_G` (largest relative difference within a frame below 1e-5
in 99% of the frames; 1.5e-2 in the worst frame, where float32 rounding of a stored centre changes its nearest pixel).

| A7's estimator on `dataMeas` | 1 mrad | 2 mrad | 4 mrad |
| --- | --- | --- | --- |
| Share of references with an estimate of zero | 0.29 | 0.44 | 0.50 |
| Same, among the strongest tenth of references | 0.05 | 0.28 | 0.54 |
| Rank correlation with `I_G` (`dataPots`) | 0.58 | 0.31 | 0.11 |
| AUC, references against positions at least 4 px from every reference | 0.70 | 0.58 | 0.51 |
| Mean estimate at such positions / mean at references | 0.05 | 0.69 | 3.75 |

At 4 mrad it cannot tell a reference from an empty position (AUC 0.51) and gives empty positions more intensity than
references. (The 2 mrad ratio depends on the random sample of positions: 0.37 in the first run, 0.69 in the second.
The other entries agreed between the runs.)

## 5. Choice of the background

Candidates for the integrated disk intensity, same frames and positions. "Far" positions are farther than a disk
radius plus 3 px from every reference; 445 of the 500 frames at 4 mrad have at least 20 of them.

| Estimator | Rank correlation with `I_G` (1 / 2 / 4 mrad) | References with zero | Far positions / references | Positions ≥ 4 px away / references |
| --- | --- | --- | --- | --- |
| Disk sum, no background | 0.77 / 0.76 / 0.75 | 0 | 0.32 / 0.55 / 0.04 | 0.18 / 1.00 / 0.55 |
| **Disk sum − radial 10th percentile** | **0.76 / 0.74 / 0.74** | **0** | **0.08 / 0.16 / 0.05** | **0.09 / 0.41 / 0.51** |
| Disk sum − radial 25th percentile | 0.73 / 0.70 / 0.70 | 0.01 / 0.01 / 0.00 | 0.08 / 0.14 / 0.05 | 0.08 / 0.40 / 0.50 |
| Disk sum − radial median | 0.62 / 0.46 / 0.36 | 0.19 / 0.23 / 0.21 | 0.06 / 0.06 / 0.05 | 0.06 / 0.26 / 0.47 |
| Disk sum − local 20th percentile (annulus R to R + 4 px) | 0.74 / 0.73 / 0.73 | 0.00 | 0.32 / 0.57 / 0.04 | 0.17 / 1.08 / 0.55 |
| Disk sum − local annulus median (R + 1 to R + 4 px) | 0.64 / 0.50 / 0.52 | 0.18 / 0.21 / 0.16 | not measured | 0.14 / 0.74 / 0.56 |
| A7 point estimator | 0.58 / 0.31 / 0.11 | 0.29 / 0.44 / 0.50 | 0.08 / 0.13 / 0.12 | 0.05 / 0.69 / 3.75 |

The radial 10th percentile keeps the ranking of the plain disk sum, never returns zero at a reference, and removes
most of the intensity at positions far from every disk at 1 and 2 mrad (0.32 → 0.08, 0.55 → 0.16). A local annulus
is contaminated by neighbouring disks; a radial median removes real disk intensity. The choice was made on
validation frames only, before any test prediction existed.

## 6. Limits

- **FP_int at 2 and 4 mrad.** Disks are wider than the matching distance and neighbouring disks touch or overlap. A
  prediction more than 2.5 px from every reference still integrates part of the real disks around it: positions at
  least 4 px from every reference carry 0.09, 0.41 and 0.51 of the mean reference-position intensity at 1, 2 and
  4 mrad. FP_int is therefore the intensity found at false positions, not intensity that does not exist.
- **Dominance of the low orders at 4 mrad.** About half of the summed disk intensity at reference positions belongs
  to the disks next to the direct beam (0.49, against 0.15 of the summed `I_G`), partly because overlapping disks
  count the shared pixels more than once. A pattern's TP_int and FP_int are dominated by few peaks.
- **Two signals.** Disk intensity in `dataMeas` and `I_G` in `dataPots` agree in order (rank correlation about 0.75)
  but not in value; dynamical scattering changes disk intensities with thickness.
- **References invisible in the pattern** count in FN_int with their `I_G` weight. Because they are weak in
  `dataPots` too, they weigh little: validation crystal `4b585c8f`, with a count recall near 0.15, has an accuracy
  near 0.5 (first fit, epoch 5).
- **Edges.** A disk cut by the image edge is integrated over the part inside the image. The footprint is centred on
  the nearest pixel, not on the sub-pixel centre.
- The metric is evaluated at one operating threshold. It is reported at the study's two thresholds (F1 and FP cap),
  both frozen on validation.

## 7. Where it is computed and reported

| When | What | Where |
| --- | --- | --- |
| Final report | Section 13 of `REPORT.md` and `figures/munshi.png`: per configuration (mean of seeds 0 and 1, whole-group bootstrap interval with the report's own resamples), by angle, planned contrasts; from the saved candidates (`predictions/<fit>/{val,test}.npy`) at the frozen thresholds, clean inputs only | `python run.py report` calls `munshi_eval.build`; per-pattern tables in `results/munshi/<fit>__<set>__<threshold>.parquet`, summary in `results/munshi/summary.json` |
| While training | One fit on validation frames, from its `best.pt` | `python launch/munshi_validation.py [FIT]` → `review/munshi/` |
| Prediction figures | The four values of each shown frame, as a caption line | `python launch/preview_predictions.py --compare ...` |

The report section is guarded: if it fails, the planned report is written without it and says so. The module never
computes test candidates, so it cannot open the test set before the thresholds are frozen. The counted-noise test
set is not scored with this metric.
