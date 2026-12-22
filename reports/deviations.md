Deviations from the plan (`Spotiflow_Bragg_Detection_Master_Prompt_EC2.md`) and implementation choices it left open.
Maintained by hand; the full record with dates is `AGENT_LOG.md` in the run folder.

**Deviations**

1. **Duplicate fingerprint.** The plan defines the structure fingerprint as the radial `dataPots` profile (rings 0 to
   127) and merges crystals whose profiles correlate at least 0.99 at all three angles. That profile fails its own
   check: all 561 pairs of the 34 catalog materials (all different) correlate at least 0.99, because rings 0 to 3 hold
   the unscattered peak. The split uses rings 4 to 127 with the same threshold: different materials at most 0.946,
   same structure at least 0.9994, 6 pairs merged.
   Approved by Peyman on 21 December 2026.
2. **Excluded frames.** Crystal `6705f9af` has an all-zero `dataPots` plane at 20 Å in its three files. These 3 frames
   have no reference and are excluded. The plan allows recorded exclusions of invalid entries.
3. **Excluded crystal.** Crystal `151e7407` (training split, 75 frames) was dropped by Peyman on 21 December 2026:
   A7 accepts 0 to 4 centres per frame, because its `dataPots` holds a very dense, weak lattice, while `dataMeas` shows
   clear disks. The split was not redrawn; 399 crystals and 29,922 frames are in use (training 359 crystals,
   26,922 frames).
4. **Precision.** float32 for every fit, Peyman's choice on 21 December 2026. The plan prescribes float16 when the
   loss components of the two precisions agree, and they do (3.2e-4). The gradient direction agreed less (cosine
   0.995 for the random start at the first update, about 0.55 after 100 updates), although 800 updates of the random
   start gave the same validation loss and IR-AP in both precisions. Cost: about 12 days for the 22 fits, not 6.
5. **Launcher.** The plan suggests `nohup setsid`; the fits run under a systemd service with resume checkpoints at
   least every 15 minutes (requirement of the run instructions).
6. **Predictions on persistent disk.** The plan puts raw predictions on instance storage; they are kept on
   `/mnt/data` so that the report can be regenerated after an instance stop.

**Choices the plan left open**

- **Convergence angle for A7:** the nominal angle (closest of 1, 2, 4 mrad to the probe's half-maximum radius), as in
  the earlier labels, which the new labels reproduce exactly on 2,500 frames.
- **Supervision mask:** a pixel is supervised if it can be the nearest pixel of a centre A7 accepts (farther than the
  beam radius minus √0.5 px from the centre, at least 2 px from every edge) and is not an A7 ignore pixel. At coarser
  levels a pixel is supervised if any of its fine pixels is. The same geometric mask is the eligibility mask at
  inference.
- **Loss weight domain:** as in Spotiflow 0.6.5, the level-0 weight tests the raw logit (not the probability) against
  0.01. Kept unchanged.
- **Unused head:** the network has five heatmap heads; like the package, the loss uses levels 0 to 3, so the coarsest
  head (1,770,496 of 11,826,115 parameters) keeps its initial values.
- **Scores:** candidates are ranked by the logit (probability = sigmoid), which avoids ties from float saturation.
- **Refinement:** the package's default (`subpix_radius = 0`): the flow at the anchor pixel, rejected if longer than
  √2 px.
- **Last batch:** an epoch has 1,683 updates; the last one holds the remaining 10 frames.
- **Inference precision:** float32 for every fit, whatever the training precision.
- **Thresholds on logits**, chosen on validation; "FP per frame" counts all eligible frames.

**Additions after the plan was fixed**

- **Intensity-weighted accuracy, adapted from Munshi et al. (2022)** (Peyman, 22 December 2026, while the fits were
  training). An extra reported number: section 13 of the report, `figures/munshi.png`, `results/munshi/`. It is
  computed from the saved candidates at the thresholds frozen on validation and changes no training, decoding,
  matching or threshold setting and no planned table or figure. Predicted intensity: background-subtracted
  integrated disk intensity in linear `dataMeas` (radial 10th-percentile background); reference intensity: A7 `I_G`
  in `dataPots`; the metric's own matching, 0.05 Å⁻¹ = 2.5 px, shortest pairs first. A7's point estimator was
  checked and rejected for predictions (it returns zero for a 4 mrad disk). The estimator was chosen on validation
  frames only. Definitions, evidence and limits: `reports/munshi_adaptation.md`.

**Checks not run**

- Legacy A7 fixtures P46204 and P37236: the files are on Perlmutter only.
