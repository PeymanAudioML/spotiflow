Deviations from the plan (`Spotiflow_Bragg_Detection_Master_Prompt_EC2.md`) and implementation choices it left open.
Maintained by hand; the full record with dates is `AGENT_LOG.md` in the run folder.

**Deviations**

1. **Duplicate fingerprint.** The plan defines the structure fingerprint as the radial `dataPots` profile (rings 0 to
   127) and merges crystals whose profiles correlate at least 0.99 at all three angles. That profile fails its own
   check: all 561 pairs of the 34 catalog materials (all different) correlate at least 0.99, because rings 0 to 3 hold
   the unscattered peak. The split uses rings 4 to 127 with the same threshold: different materials at most 0.946,
   same structure at least 0.9994, 6 pairs merged.
2. **Excluded frames.** Crystal `6705f9af` has an all-zero `dataPots` plane at 20 Å in its three files. These 3 frames
   have no reference and are excluded (29,997 eligible frames). The plan allows recorded exclusions of invalid entries.
3. **Launcher.** The plan suggests `nohup setsid`; the fits run under a systemd service with resume checkpoints at
   least every 15 minutes (requirement of the run instructions).
4. **Predictions on persistent disk.** The plan puts raw predictions on instance storage; they are kept on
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
- **Last batch:** an epoch has 1,688 updates; the last one holds the remaining 5 frames.
- **Inference precision:** float32 for every fit, whatever the training precision.
- **Thresholds on logits**, chosen on validation; "FP per frame" counts all eligible frames.
- **Crystal `151e7407`:** A7 accepts 0 to 4 centres per frame (its `dataPots` holds a very dense, weak lattice), while
  `dataMeas` shows disks. It is kept in training as the plan says (0.28% of training frames).

**Checks not run**

- Legacy A7 fixtures P46204 and P37236: the files are on Perlmutter only.
