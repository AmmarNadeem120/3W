# Category 1 Claim Audit

The 15 claims total **88 raw points** under a **73-point cap**. The handout supplies the exact wording. Pinned evidence links use commit `308f061` on Duke GitLab.

The standalone runs support claim 5. The four-model blend at its original cutoff supports claim 6. The ensemble cutoff sweep on three validation wells supports claim 7. The flagship cross-sensor ridge development history supports claim 9, and the controlled forecast and relationship contrasts support claim 13. The Transformer’s layer normalization supports claim 14. Verified GPU fitting supports claim 15.

## 1. 10 points

> Reproduced quantitative results from published research paper with documented validation (10 pts)

Course handout, L212. The Vargas notebook replay matched all 2,592 window decisions across six detectors, all six means and sample standard deviations, and the Friedman and Holm tests. The Isolation Forest scored 72.69% mean micro-F1. The Fernandes replay fit the notebook's Local Outlier Factor and matched all 36 published recording scores, with a mean of 87.04% and 432 decisions aligned to the Vargas replay.

Vargas. [Run the authors' cells and capture Isolation Forest decisions](../benchmark/replays/replay_vargas.py#L181-225) · [Check the replay against saved decisions](../benchmark/replays/replay_vargas.py#L254-286) · [Verified results](results/3w_benchmark2_legacy.md#validation)

Fernandes. [Fit and predict with the authors' LOF](../benchmark/replays/replay_fernandes.py#L43-86) · [Check all 36 published scores and the 432 test labels](../benchmark/replays/replay_fernandes.py#L89-111) · [Verified results](results/3w_model_inventory.md#published-targets)


## 2. 10 points

> Demonstrated improved performance over baseline from published or documented (e.g., preprint, research codebase) research paper, with documentation (10 pts)

Course handout, L214. On the same 432 windows, full-window screened ridge scored 87.50% vs 72.69% for the Vargas replay. Fault detections rose from 154 to 180 and false alarms fell from 56 to 18. The descriptive paired well-bootstrap interval for the gain was +9.72 to +20.71 percentage points. [Final full-window metrics](results/3w_all_model_metrics.md#flagship). The pinned links below document the earlier screened revision.

Implementation. [Frozen flagship runner](https://gitlab.oit.duke.edu/san53/3w-oil-well-fault-detection/-/blob/308f061fdaadb92c6e17bf30358d4fcf5f649606/scripts/run_3w_main_model.py#L32-46) · [Paired control evaluation](https://gitlab.oit.duke.edu/san53/3w-oil-well-fault-detection/-/blob/308f061fdaadb92c6e17bf30358d4fcf5f649606/src/process_sentinel/three_w/sensor_change.py#L126-164)

Results or supporting evidence. [Matched results](https://gitlab.oit.duke.edu/san53/3w-oil-well-fault-detection/-/blob/308f061fdaadb92c6e17bf30358d4fcf5f649606/reports/3w_borderline_alarm_screening.md?plain=1#L11-16) · [Paired interval](https://gitlab.oit.duke.edu/san53/3w-oil-well-fault-detection/-/blob/308f061fdaadb92c6e17bf30358d4fcf5f649606/reports/3w_borderline_alarm_screening.md?plain=1#L84-86)

## 3. 10 points

> Completed project individually without a partner (10 pts)

Course handout, L220. Ammar confirmed solo work. The contribution record attributes AI assistance and documents the student’s decisions. The evidence is authorship.

Results or supporting evidence. [Solo confirmation](https://gitlab.oit.duke.edu/san53/3w-oil-well-fault-detection/-/blob/308f061fdaadb92c6e17bf30358d4fcf5f649606/ATTRIBUTION.md?plain=1#L108-111)

## 4. 7 points

> Applied ML to time-series forecasting or anomaly detection (7 pts)

Course handout, L174. The detector fits on normal multivariate sensor windows and flags unexpected levels, simultaneous sensor disagreement, and next-change forecast errors. A block-shift score screens borderline alarms.

Implementation. [Causal forecasting inputs](https://gitlab.oit.duke.edu/san53/3w-oil-well-fault-detection/-/blob/308f061fdaadb92c6e17bf30358d4fcf5f649606/src/process_sentinel/three_w/sensor_dynamics.py#L36-47) · [Fit and score nominal windows](https://gitlab.oit.duke.edu/san53/3w-oil-well-fault-detection/-/blob/308f061fdaadb92c6e17bf30358d4fcf5f649606/src/process_sentinel/three_w/sensor_dynamics.py#L97-165) · [Alarm decision rule](https://gitlab.oit.duke.edu/san53/3w-oil-well-fault-detection/-/blob/308f061fdaadb92c6e17bf30358d4fcf5f649606/src/process_sentinel/three_w/sensor_change.py#L109-123)

Results or supporting evidence. [Flagship architecture](https://gitlab.oit.duke.edu/san53/3w-oil-well-fault-detection/-/blob/308f061fdaadb92c6e17bf30358d4fcf5f649606/reports/3w_borderline_alarm_screening.md?plain=1#L20-65)

## 5. 7 points

> Compared multiple model architectures or approaches quantitatively with controlled experimental setup (7 pts)

Course handout, L198. Four standalone models shared 36 recordings, 432 test windows, labels, and nominal fit policy. The linked table reports all classification and sampled-detection metrics, confusion counts, and dispersion across recordings. The LSTM had the highest mean micro-F1 (76.16%); the Transformer raised the fewest false alarms (46).

Implementation. [Standalone candidate fits](https://gitlab.oit.duke.edu/san53/3w-oil-well-fault-detection/-/blob/308f061fdaadb92c6e17bf30358d4fcf5f649606/src/process_sentinel/three_w/benchmark2_comparison.py#L93-139) · [Matched windows and labels](https://gitlab.oit.duke.edu/san53/3w-oil-well-fault-detection/-/blob/308f061fdaadb92c6e17bf30358d4fcf5f649606/src/process_sentinel/three_w/benchmark2_comparison.py#L156-183)

Results or supporting evidence. [Full standalone metric suite](https://gitlab.oit.duke.edu/san53/3w-oil-well-fault-detection/-/blob/308f061fdaadb92c6e17bf30358d4fcf5f649606/reports/3w_all_model_metrics.md?plain=1#L17-37) · [Experimental controls](https://gitlab.oit.duke.edu/san53/3w-oil-well-fault-detection/-/blob/308f061fdaadb92c6e17bf30358d4fcf5f649606/reports/3w_benchmark2_comparison.md?plain=1#L43-56)

## 6. 7 points

> Implemented ensemble method combining predictions from at least two distinct models with evidence of impact (7 pts)

Course handout, L186. The ensemble averages normalized anomaly scores from PCA, the denoising autoencoder, stacked LSTM, and causal Transformer. On the 432-window benchmark at its original cutoff, it matched the autoencoder’s 213 fault detections and reduced false alarms from 174 to 159. Mean micro-F1 rose from 59.03% to 62.50%.

Implementation. [Four-member ensemble](https://gitlab.oit.duke.edu/san53/3w-oil-well-fault-detection/-/blob/308f061fdaadb92c6e17bf30358d4fcf5f649606/src/process_sentinel/three_w/benchmark2_comparison.py#L139-143) · [Normalized score average](https://gitlab.oit.duke.edu/san53/3w-oil-well-fault-detection/-/blob/308f061fdaadb92c6e17bf30358d4fcf5f649606/src/process_sentinel/three_w/benchmark2_models.py#L171-176)

Results or supporting evidence. [Full benchmark ensemble and standalone models](https://gitlab.oit.duke.edu/san53/3w-oil-well-fault-detection/-/blob/308f061fdaadb92c6e17bf30358d4fcf5f649606/reports/3w_benchmark2_comparison.md?plain=1#L8-15)

## 7. 5 points

> Conducted systematic hyperparameter tuning using validation data or cross-validation (evidence: comparison of at least three configurations with documented results) (5 pts)

Course handout, L103. With the ensemble members and blend weights fixed, the selection code swept 85 cutoffs on 84 windows from three validation wells. The cutoff of about 225.138 times the original cutoff maximized correct validation decisions within a two-false-alarm budget. On 108 test windows from five other wells, the selected cutoff increased micro-F1 from 57.41% to 82.41% and reduced false alarms from 45 to 2. Fault detections fell from 53 to 37. Each recording still supplies its own normal fitting windows.

Implementation. [Threshold sweep and selection](../benchmark/src/process_sentinel/three_w/operating_points.py#L29) · [Frozen well partitions](../benchmark/configs/3w_extension_split.json)

Results or supporting evidence. [Validation candidates and matched test results](results/3w_operating_points.md#same-ensemble-cutoff-check) · [Explorer](../demo/index.html#ensemble-tuning)

## 8. 5 points

> Applied regularization techniques to prevent overfitting (at least two of: L1/L2 penalty, dropout, early stopping) (5 pts)

Course handout, L102. The LSTM and Transformer used two techniques: 10% dropout and Adam weight decay of 0.0001. The flagship also uses L2 ridge in both regressions. The claim concerns implementation and documented settings.

Implementation. [Dropout in both models](https://gitlab.oit.duke.edu/san53/3w-oil-well-fault-detection/-/blob/308f061fdaadb92c6e17bf30358d4fcf5f649606/src/process_sentinel/three_w/benchmark2_models.py#L60-80) · [Adam weight decay](https://gitlab.oit.duke.edu/san53/3w-oil-well-fault-detection/-/blob/308f061fdaadb92c6e17bf30358d4fcf5f649606/src/process_sentinel/three_w/benchmark2_models.py#L134-135) · [L2 ridge regressions](https://gitlab.oit.duke.edu/san53/3w-oil-well-fault-detection/-/blob/308f061fdaadb92c6e17bf30358d4fcf5f649606/src/process_sentinel/three_w/sensor_dynamics.py#L67-115) · [Regularization configuration](https://gitlab.oit.duke.edu/san53/3w-oil-well-fault-detection/-/blob/308f061fdaadb92c6e17bf30358d4fcf5f649606/configs/3w_benchmark2_comparison.json#L5-10)

Results or supporting evidence. [Regularization by model](https://gitlab.oit.duke.edu/san53/3w-oil-well-fault-detection/-/blob/308f061fdaadb92c6e17bf30358d4fcf5f649606/reports/3w_comprehensive_audit.md?plain=1#L124-139)

## 9. 5 points

> Documented at least two iterations of model improvement driven by evaluation results, showing what you tried, what you measured, what you changed, and how performance improved (5 pts)

Course handout, L205. Revision 1 added a separate level score for the last 30 readings and lowered forecast weight from 30% to 15%. Correct decisions rose from 373 to 376 (86.34% to 87.04%). Revision 2 added block-shift confirmation and cleared one false alarm (377/432, 87.27%). Revision 3 used the ablation to identify the cost of the last-30 score. Removing it recovered one fault window while retaining 18 false alarms (378/432, 87.50%). [Revision history](../demo/index.html#iterations)

Implementation. [Short-window revision runner](https://gitlab.oit.duke.edu/san53/3w-oil-well-fault-detection/-/blob/308f061fdaadb92c6e17bf30358d4fcf5f649606/scripts/run_3w_sensor_dynamics.py#L89-104) · [Short-window and weight search](https://gitlab.oit.duke.edu/san53/3w-oil-well-fault-detection/-/blob/308f061fdaadb92c6e17bf30358d4fcf5f649606/src/process_sentinel/three_w/sensor_dynamics.py#L226-234) · [Block-shift corroboration rule](https://gitlab.oit.duke.edu/san53/3w-oil-well-fault-detection/-/blob/308f061fdaadb92c6e17bf30358d4fcf5f649606/src/process_sentinel/three_w/sensor_change.py#L109-123) · [Frozen screened ridge runner](https://gitlab.oit.duke.edu/san53/3w-oil-well-fault-detection/-/blob/308f061fdaadb92c6e17bf30358d4fcf5f649606/scripts/run_3w_main_model.py#L32-46)

Results or supporting evidence. [Two revisions and their evidence](https://gitlab.oit.duke.edu/san53/3w-oil-well-fault-detection/-/blob/308f061fdaadb92c6e17bf30358d4fcf5f649606/reports/3w_comprehensive_audit.md?plain=1#L149-179) · [Matched Revision 2 outcomes](https://gitlab.oit.duke.edu/san53/3w-oil-well-fault-detection/-/blob/308f061fdaadb92c6e17bf30358d4fcf5f649606/reports/3w_borderline_alarm_screening.md?plain=1#L11-16) · [Screened PCA versus ridge](https://gitlab.oit.duke.edu/san53/3w-oil-well-fault-detection/-/blob/308f061fdaadb92c6e17bf30358d4fcf5f649606/reports/3w_screen_refinement.md?plain=1#L10-36)

## 10. 3 points

> Properly normalized or standardized input features/data appropriate to your modality (3 pts)

Course handout, L106. The normal training readings supply the mean and scale of each retained sensor. The same fitted scaler transforms the test readings. The linked development test checks centering, scaling, and removal of a constant channel.

Implementation. [Fit on nominal rows](https://gitlab.oit.duke.edu/san53/3w-oil-well-fault-detection/-/blob/308f061fdaadb92c6e17bf30358d4fcf5f649606/src/process_sentinel/three_w/features.py#L11-23) · [Apply the fitted scaler](https://gitlab.oit.duke.edu/san53/3w-oil-well-fault-detection/-/blob/308f061fdaadb92c6e17bf30358d4fcf5f649606/src/process_sentinel/three_w/benchmark2_comparison.py#L66-88)

Results or supporting evidence. [Scaling regression test](https://gitlab.oit.duke.edu/san53/3w-oil-well-fault-detection/-/blob/308f061fdaadb92c6e17bf30358d4fcf5f649606/tests/test_three_w_features.py#L25-30)

## 11. 3 points

> Used at least three distinct and appropriate evaluation metrics for your task (3 pts)

Course handout, L196. On the 432-window benchmark, the flagship made 87.50% correct decisions (mean micro-F1), caught 83.33% of fault windows (fault recall), flagged 8.33% of normal windows (false-positive rate), and had 90.91% of its alarms occur on fault windows (fault precision). [Final benchmark results](results/3w_all_model_metrics.md#flagship)

Implementation. [Precision, recall, and FPR](https://gitlab.oit.duke.edu/san53/3w-oil-well-fault-detection/-/blob/308f061fdaadb92c6e17bf30358d4fcf5f649606/src/process_sentinel/three_w/metrics.py#L29-52) · [Window and episode accounting](https://gitlab.oit.duke.edu/san53/3w-oil-well-fault-detection/-/blob/308f061fdaadb92c6e17bf30358d4fcf5f649606/src/process_sentinel/three_w/detection_evaluation.py#L128-150) · [Consistent table export](https://gitlab.oit.duke.edu/san53/3w-oil-well-fault-detection/-/blob/308f061fdaadb92c6e17bf30358d4fcf5f649606/scripts/build_3w_metric_inventory.py#L20-118)

Results or supporting evidence. [All model metrics](https://gitlab.oit.duke.edu/san53/3w-oil-well-fault-detection/-/blob/308f061fdaadb92c6e17bf30358d4fcf5f649606/reports/3w_all_model_metrics.md?plain=1#L9-15) · [Definitions and results](https://gitlab.oit.duke.edu/san53/3w-oil-well-fault-detection/-/blob/308f061fdaadb92c6e17bf30358d4fcf5f649606/reports/3w_comprehensive_audit.md?plain=1#L9-32) · [Full metric export](https://gitlab.oit.duke.edu/san53/3w-oil-well-fault-detection/-/blob/308f061fdaadb92c6e17bf30358d4fcf5f649606/reports/3w_all_model_metrics.csv)

## 12. 3 points

> Measured and reported inference time, throughput, or computational efficiency (3 pts)

Course handout, L195. The final flagship took a median 2.53 ms per single-window prediction on one CPU thread. All eight models run on the same 432 windows. The timer starts with an already-cut window in memory and includes scaling, feature extraction, scoring and thresholding. [Timing harness](../benchmark/scripts/studies/prediction_latency.py) · [All eight measurements](results/3w_prediction_latency.json)

Implementation. [Warm-up and timer](https://gitlab.oit.duke.edu/san53/3w-oil-well-fault-detection/-/blob/308f061fdaadb92c6e17bf30358d4fcf5f649606/scripts/study_3w_model_timing.py#L32-39) · [Single-thread batch harness](https://gitlab.oit.duke.edu/san53/3w-oil-well-fault-detection/-/blob/308f061fdaadb92c6e17bf30358d4fcf5f649606/scripts/study_3w_model_timing.py#L139-151)

Results or supporting evidence. [Timing protocol and results](https://gitlab.oit.duke.edu/san53/3w-oil-well-fault-detection/-/blob/308f061fdaadb92c6e17bf30358d4fcf5f649606/reports/3w_comprehensive_audit.md?plain=1#L186-207)

## 13. 7 points

> Conducted ablation study systematically varying at least two independent design choices — not just hyperparameter values, but architectural or methodological decisions (e.g., with/without attention, frozen vs. unfrozen backbone, different loss functions) — with controlled comparisons presented in a summary table or figure (7 pts)

Course handout, L201. The 24-configuration ablation isolates the recent level score, causal forecast, relationship model, and screen. The primary contrasts vary forecasting and the relationship branch. Forecasting reduced false alarms and improved accuracy in every matched pair. At the flagship setting it removed 12 real false alarms and cost five fault detections. The matched PCA and ridge models made identical decisions; ridge provides a residual for each sensor.

Implementation. [Four crossed architecture choices](https://gitlab.oit.duke.edu/san53/3w-oil-well-fault-detection/-/blob/308f061fdaadb92c6e17bf30358d4fcf5f649606/scripts/study_3w_flagship_ablation.py#L40-66) · [Independent design switches](https://gitlab.oit.duke.edu/san53/3w-oil-well-fault-detection/-/blob/308f061fdaadb92c6e17bf30358d4fcf5f649606/src/process_sentinel/three_w/sensor_dynamics.py#L217-226) · [Fixed-window factorial evaluation](https://gitlab.oit.duke.edu/san53/3w-oil-well-fault-detection/-/blob/308f061fdaadb92c6e17bf30358d4fcf5f649606/scripts/run_3w_sensor_dynamics.py#L49-74) · [Relationship and screen switches](https://gitlab.oit.duke.edu/san53/3w-oil-well-fault-detection/-/blob/308f061fdaadb92c6e17bf30358d4fcf5f649606/scripts/study_3w_screen_refinement.py#L112-119) · [Unscreened relationship switches](https://gitlab.oit.duke.edu/san53/3w-oil-well-fault-detection/-/blob/308f061fdaadb92c6e17bf30358d4fcf5f649606/scripts/study_3w_pca_replacement.py#L89-107)

Results or supporting evidence. [New factorial results](https://gitlab.oit.duke.edu/san53/3w-oil-well-fault-detection/-/blob/308f061fdaadb92c6e17bf30358d4fcf5f649606/reports/3w_flagship_ablation.md?plain=1#L25-98) · [Factorial table](https://gitlab.oit.duke.edu/san53/3w-oil-well-fault-detection/-/blob/308f061fdaadb92c6e17bf30358d4fcf5f649606/reports/3w_comprehensive_audit.md?plain=1#L234-250) · [Ridge and screen table](https://gitlab.oit.duke.edu/san53/3w-oil-well-fault-detection/-/blob/308f061fdaadb92c6e17bf30358d4fcf5f649606/reports/3w_comprehensive_audit.md?plain=1#L259-270)

## 14. 3 points

> Applied batch normalization or layer normalization in model architecture (3 pts)

Course handout, L114. The trained causal Transformer uses a PyTorch encoder that applies two layer-normalization operations across its 16 hidden features. One follows the attention residual connection and the other follows the feed-forward residual connection. Both execute at each time step. This claim uses the encoder architecture. Claim 8 uses dropout and weight decay. [Transformer encoder in project code](https://gitlab.oit.duke.edu/san53/3w-oil-well-fault-detection/-/blob/308f061fdaadb92c6e17bf30358d4fcf5f649606/src/process_sentinel/three_w/benchmark2_models.py#L48-63) · [PyTorch layer definitions](https://github.com/pytorch/pytorch/blob/v2.5.1/torch/nn/modules/transformer.py#L724-L727) · [PyTorch forward path](https://github.com/pytorch/pytorch/blob/v2.5.1/torch/nn/modules/transformer.py#L900-L906)

## 15. 3 points

> Trained model using GPU/TPU/CUDA acceleration (3 pts)

Course handout, L116. An RTX 3060 ran all three neural architectures for 36 recordings and 20 epochs each. We verified 108 GPU gradient and weight updates, one check per completed fit. CUDA also fitted the PCA subspace and both flagship ridge regressions. The ensemble combined its four GPU-fitted members. [Matched CUDA outcomes](results/3w_cuda_training.json) · [Trace validation](../benchmark/scripts/reporting/summarize_cuda_training.py)

Implementation. [CUDA training and weight-change check](https://gitlab.oit.duke.edu/san53/3w-oil-well-fault-detection/-/blob/308f061fdaadb92c6e17bf30358d4fcf5f649606/scripts/train_3w_lstm_cuda.py#L31-58) · [CUDA tensor transfers and update](https://gitlab.oit.duke.edu/san53/3w-oil-well-fault-detection/-/blob/308f061fdaadb92c6e17bf30358d4fcf5f649606/src/process_sentinel/three_w/benchmark2_models.py#L137-149)

Results or supporting evidence. [CUDA run report](https://gitlab.oit.duke.edu/san53/3w-oil-well-fault-detection/-/blob/308f061fdaadb92c6e17bf30358d4fcf5f649606/reports/3w_lstm_cuda.md?plain=1#L1-22) · [Saved device trace](https://gitlab.oit.duke.edu/san53/3w-oil-well-fault-detection/-/blob/308f061fdaadb92c6e17bf30358d4fcf5f649606/reports/3w_lstm_cuda.json#L15-20)

## Category 3 — Project Cohesion and Motivation

The current self-assessment claims **10 points**. The category cap is 15.

| Rubric item | Points | Evidence |
| --- | ---: | --- |
| README clearly articulates a single, unified project goal or research question | 3 | The opening states the goal of building and testing an oil-well fault detector that learns from normal sensor readings. It explains the benchmark comparison and what the experiments measure. [What it Does](../README.md#what-it-does) |
| Project addresses a real-world problem or explores a meaningful research question | 3 | The work compares detections on real oil-well recordings with published Vargas and Fernandes notebook results. [Evaluation](../README.md#evaluation) |
| Evaluation metrics directly measure the stated project objectives | 2 | Fault recall measures faults caught and false-positive rate measures unnecessary alarms. The report also measures when alarms first occur on the sampled windows. [Metrics and timing definitions](results/3w_comprehensive_audit.md#full-cohort-results-and-metric-definitions) |
| Clean codebase with readable code and no extraneous, stale, or unused files | 2 | The setup points to the tested 3W runner, shared sampling and scoring code, and the offline explorer. [Repository structure](../README.md#project-structure) · [Reproduction setup](../SETUP.md) |

**Progression from problem to evaluation (2 points, in progress).**
Connect the published replay, the first models' false-alarm tradeoff,
and each flagship revision to the result that motivated the next step.
[Current design progression](../README.md#from-baseline-to-detector)

**Justification of design choices (2 points, in progress).**
Explain what forecasting, sensor agreement, and screening each add.
Use the weight trials and ablation to show what happened when we
changed or removed those components and why the final detector drops
the separate last-30 score.
[Weight trials](results/3w_sensor_dynamics.md#simulation-weight-comparisons) ·
[Controlled ablation](results/3w_flagship_ablation.md)

The demo's explanation of why the project matters (3 points) and the
walkthrough's explanation of how the components work together (2 points)
need the finished recordings. The draft also leaves the no-superfluous-work
item (2 points) unclaimed. [Recording scripts](../demo/3W_VIDEO_OUTLINES.md)

## Course concepts

Lecture 02 (pp. 31–35) covers L2 shrinkage and validation. Lecture 03 (pp. 9, 18, 24–27) connects alarm thresholds, feature scaling, and classification metrics. Lecture 04 (pp. 10, 37) supports score averaging and controlled ablation. Lecture 05 (p. 21) explains dropout.
