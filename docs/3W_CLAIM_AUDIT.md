# Category 1 Claim Audit

The 15 claims total **88 raw points** under a **73-point cap**. The handout supplies the exact wording. The course template asks for the rubric item, point value, and a precise evidence pointer in each row.

The standalone runs support claim 5. The four-model blend and its cutoff follow-up support claim 6. The simulated flagship screen grid supports claim 7. The two chronological revisions support claim 9, and the controlled forecast and relationship contrasts support claim 13. The CPU learning curves and separate CUDA execution support claims 14 and 15.

## 1. 10 points

> Reproduced quantitative results from published research paper with documented validation (10 pts)

Course handout, L212. Exact replay matched 2,592 of 2,592 decisions across six detectors, six means and sample SDs, and the Friedman and Holm tests. Isolation Forest mean micro-F1 was 72.69%.

Implementation. [Prediction capture](../scripts/replay_3w_benchmark2_legacy.py#L181-L197) (L181-L197) · [Replay validation](../scripts/replay_3w_benchmark2_legacy.py#L261-L284) (L261-L284)

Results or supporting evidence. [Exact replay results](../reports/3w_benchmark2_legacy.md#L3-L20) (L3-L20)

## 2. 10 points

> Demonstrated improved performance over baseline from published or documented (e.g., preprint, research codebase) research paper, with documentation (10 pts)

Course handout, L214. On the same 432 windows, screened ridge scored 87.27% vs 72.69% for the Vargas replay. Fault detections rose from 154 to 179 and false alarms fell from 56 to 18. The paired well-bootstrap interval for the gain was +9.57 to +20.50 percentage points. Fernandes is a separate aggregate comparison.

Implementation. [Frozen flagship runner](../scripts/run_3w_main_model.py#L32-L46) (L32-L46) · [Paired control evaluation](../src/process_sentinel/three_w/sensor_change.py#L126-L164) (L126-L164)

Results or supporting evidence. [Matched results](../reports/3w_borderline_alarm_screening.md#L11-L16) (L11-L16) · [Paired interval](../reports/3w_borderline_alarm_screening.md#L84-L86) (L84-L86)

## 3. 10 points

> Completed project individually without a partner (10 pts)

Course handout, L220. Ammar confirmed solo work. The contribution record attributes AI assistance and documents the student’s decisions. The evidence is authorship.

Results or supporting evidence. [Solo confirmation](../ATTRIBUTION.md#L108-L111) (L108-L111)

## 4. 7 points

> Applied ML to time-series forecasting or anomaly detection (7 pts)

Course handout, L174. The detector fits on normal multivariate sensor windows and flags unexpected levels, simultaneous sensor disagreement, and next-change forecast errors. A block-shift score screens borderline alarms.

Implementation. [Causal forecasting inputs](../src/process_sentinel/three_w/sensor_dynamics.py#L36-L47) (L36-L47) · [Fit and score nominal windows](../src/process_sentinel/three_w/sensor_dynamics.py#L97-L165) (L97-L165) · [Alarm decision rule](../src/process_sentinel/three_w/sensor_change.py#L109-L123) (L109-L123)

Results or supporting evidence. [Flagship architecture](../reports/3w_borderline_alarm_screening.md#L20-L65) (L20-L65)

## 5. 7 points

> Compared multiple model architectures or approaches quantitatively with controlled experimental setup (7 pts)

Course handout, L198. Four standalone models shared 36 recordings, 432 test windows, labels, and nominal fit policy. The linked table reports all classification and sampled-detection metrics, confusion counts, and dispersion across recordings. The LSTM had the highest mean micro-F1 (76.16%); the Transformer raised the fewest false alarms (46).

Implementation. [Standalone candidate fits](../src/process_sentinel/three_w/benchmark2_comparison.py#L93-L139) (L93-L139) · [Matched windows and labels](../src/process_sentinel/three_w/benchmark2_comparison.py#L156-L183) (L156-L183)

Results or supporting evidence. [Full standalone metric suite](../reports/3w_all_model_metrics.md#L17-L37) (L17-L37) · [Experimental controls](../reports/3w_benchmark2_comparison.md#L43) (L43)

## 6. 7 points

> Implemented ensemble method combining predictions from at least two distinct models with evidence of impact (7 pts)

Course handout, L186. Averaging the four normalized scores gave 98.61% fault recall and 73.61% FPR (159/216) on the full cohort at the nominal cutoff. With the same models and weights on the same 108 windows, a cutoff calibrated on three separate wells reduced FPR from 83.33% to 3.70% (45/54 to 2/54). Micro-F1 rose from 57.41% to 82.41%; fault detections fell from 53 to 37.

Implementation. [Four-member ensemble](../src/process_sentinel/three_w/benchmark2_comparison.py#L139-L143) (L139-L143) · [Normalized score average](../src/process_sentinel/three_w/benchmark2_models.py#L171-L176) (L171-L176) · [Four-model cutoff check](../src/process_sentinel/three_w/operating_points.py#L185-L202) (L185-L202)

Results or supporting evidence. [Matched 108-window results](../reports/3w_operating_points.md#L112-L131) (L112-L131) · [Full benchmark ensemble](../reports/3w_benchmark2_comparison.md#L30) (L30)

## 7. 5 points

> Conducted systematic hyperparameter tuning using validation data or cross-validation (evidence: comparison of at least three configurations with documented results) (5 pts)

Course handout, L103. Nine flagship screen settings crossed three log-band widths and three shift thresholds on 107 simulated recordings from the earlier calibration pool. The three widths scored 92.06%, 91.98%, and 91.82% under a 49-false-alarm ceiling; shift thresholds tied within each width. Width 0.025 and ratio 1.25 recovered the frozen setting that scored 87.27% on 432 real windows.

Implementation. [Nine flagship settings and selection rule](../scripts/study_3w_main_validation.py#L113-L130) (L113-L130) · [Historical screen calibration run](../scripts/study_3w_sensor_change.py#L44-L58) (L44-L58)

Results or supporting evidence. [Validation grid and flagship result](../reports/3w_comprehensive_audit.md#L90-L121) (L90-L121) · [Machine-readable settings and outcomes](../reports/3w_main_validation.json)

## 8. 5 points

> Applied regularization techniques to prevent overfitting (at least two of: L1/L2 penalty, dropout, early stopping) (5 pts)

Course handout, L102. The LSTM and Transformer used two techniques: 10% dropout and Adam weight decay of 0.0001. The flagship also uses L2 ridge in both regressions. The claim concerns implementation and documented settings.

Implementation. [Dropout in both models](../src/process_sentinel/three_w/benchmark2_models.py#L60-L80) (L60-L80) · [Adam weight decay](../src/process_sentinel/three_w/benchmark2_models.py#L134-L135) (L134-L135) · [L2 ridge regressions](../src/process_sentinel/three_w/sensor_dynamics.py#L67-L115) (L67-L115) · [Regularization configuration](../configs/3w_benchmark2_comparison.json#L5-L10) (L5-L10)

Results or supporting evidence. [Regularization by model](../reports/3w_comprehensive_audit.md#L124-L139) (L124-L139)

## 9. 5 points

> Documented at least two iterations of model improvement driven by evaluation results, showing what you tried, what you measured, what you changed, and how performance improved (5 pts)

Course handout, L205. Revision 1 added a separate level score for the last 30 readings and lowered forecast weight from 30% to 15%. On the same 432 windows, correct decisions rose from 373 to 376 (86.34% to 87.04%), matching the Fernandes aggregate. Fault detections rose from 175 to 179 and false alarms from 18 to 19. Revision 2 required a block-shift confirmation for borderline alarms. It preserved all 179 detections and cleared one false alarm, for 377 correct decisions (87.27%). Screened ridge is the single flagship; screened PCA made the same benchmark decisions and serves as the ablation comparator.

Implementation. [Short-window revision runner](../scripts/run_3w_sensor_dynamics.py#L89) (L89) · [Short-window and weight search](../src/process_sentinel/three_w/sensor_dynamics.py#L226-L234) (L226-L234) · [Block-shift corroboration rule](../src/process_sentinel/three_w/sensor_change.py#L109-L123) (L109-L123) · [Frozen screened ridge runner](../scripts/run_3w_main_model.py#L32-L46) (L32-L46)

Results or supporting evidence. [Two revisions and their evidence](../reports/3w_comprehensive_audit.md#L149-L179) (L149-L179) · [Matched Revision 2 outcomes](../reports/3w_borderline_alarm_screening.md#L11-L16) (L11-L16) · [Screened PCA versus ridge](../reports/3w_screen_refinement.md#L10-L36) (L10-L36)

## 10. 3 points

> Properly normalized or standardized input features/data appropriate to your modality (3 pts)

Course handout, L106. The normal training readings supply the mean and scale of each retained sensor. The same fitted scaler transforms the test readings. The active-path test checks centering, scaling, and removal of a constant channel.

Implementation. [Fit on nominal rows](../src/process_sentinel/three_w/features.py#L11-L23) (L11-L23) · [Apply the fitted scaler](../src/process_sentinel/three_w/benchmark2_comparison.py#L66-L88) (L66-L88)

Results or supporting evidence. [Scaling regression test](../tests/test_three_w_features.py#L25-L30) (L25-L30)

## 11. 3 points

> Used at least three distinct and appropriate evaluation metrics for your task (3 pts)

Course handout, L196. The tables report mean micro-F1, pooled fault precision, fault recall, fault F1, false-positive rate, and confusion counts for 101 full-cohort model/experiment rows, including the 24 flagship ablations. A separate table reports the five-well cutoff experiment. The flagship scored 90.86% precision, 82.87% recall, and 8.33% FPR.

Implementation. [Precision, recall, and FPR](../src/process_sentinel/three_w/metrics.py#L29-L52) (L29-L52) · [Window and episode accounting](../src/process_sentinel/three_w/detection_evaluation.py#L128-L150) (L128-L150) · [Consistent table export](../scripts/build_3w_metric_inventory.py#L20-L118) (L20-L118)

Results or supporting evidence. [All model metrics](../reports/3w_all_model_metrics.md#L9) (L9) · [Definitions and results](../reports/3w_comprehensive_audit.md#L9-L32) (L9-L32) · [Full metric export](../reports/3w_all_model_metrics.csv)

## 12. 3 points

> Measured and reported inference time, throughput, or computational efficiency (3 pts)

Course handout, L195. Flagship median single-thread CPU scoring was 3.40 ms per batch of 12 pre-standardized windows. The timer used a warm-up and five repeats per recording across 36 recordings. Training, CSV loading, and standardization are outside the timed region.

Implementation. [Warm-up and timer](../scripts/study_3w_model_timing.py#L32-L39) (L32-L39) · [Single-thread batch harness](../scripts/study_3w_model_timing.py#L139-L151) (L139-L151)

Results or supporting evidence. [Timing protocol and results](../reports/3w_comprehensive_audit.md#L186-L207) (L186-L207)

## 13. 7 points

> Conducted ablation study systematically varying at least two independent design choices — not just hyperparameter values, but architectural or methodological decisions (e.g., with/without attention, frozen vs. unfrozen backbone, different loss functions) — with controlled comparisons presented in a summary table or figure (7 pts)

Course handout, L201. The 24-configuration ablation isolates the recent level score, causal forecast, relationship model, and screen. The primary contrasts vary forecasting and the relationship branch. Forecasting reduced false alarms and improved accuracy in every matched pair. At the flagship setting it removed 12 real false alarms and cost five fault detections. The matched PCA and ridge models made identical decisions; ridge provides a residual for each sensor.

Implementation. [Four crossed architecture choices](../scripts/study_3w_flagship_ablation.py#L40-L66) (L40-L66) · [Independent design switches](../src/process_sentinel/three_w/sensor_dynamics.py#L217-L226) (L217-L226) · [Fixed-window factorial evaluation](../scripts/run_3w_sensor_dynamics.py#L49-L74) (L49-L74) · [Relationship and screen switches](../scripts/study_3w_screen_refinement.py#L112-L119) (L112-L119) · [Unscreened relationship switches](../scripts/study_3w_pca_replacement.py#L89-L107) (L89-L107)

Results or supporting evidence. [New factorial results](../reports/3w_flagship_ablation.md#L25-L98) (L25-L98) · [Factorial table](../reports/3w_comprehensive_audit.md#L234-L250) (L234-L250) · [Ridge and screen table](../reports/3w_comprehensive_audit.md#L259-L270) (L259-L270)

## 14. 3 points

> Tracked and visualized training curves showing loss and/or metrics over time (3 pts)

Course handout, L99. CPU runs logged 20 epochs each for 36 LSTM and 36 Transformer fits and plotted median MSE and the middle 50%. Median training MSE went from 0.042635 to 0.000857 for the LSTM and 0.399103 to 0.008066 for the Transformer.

Implementation. [CPU loss tracking](../src/process_sentinel/three_w/benchmark2_comparison.py#L108-L115) (L108-L115) · [Plot median and quartiles](../scripts/plot_3w_training_curves.py#L25-L43) (L25-L43)

Results or supporting evidence. [Training-loss results](../reports/3w_benchmark2_comparison.md#L64) (L64) · [CPU learning curves](../reports/figures/3w_training_curves.png)

## 15. 3 points

> Trained model using GPU/TPU/CUDA acceleration (3 pts)

Course handout, L116. In a dedicated GPU run, an RTX 3060 completed 36 LSTM fits of 20 epochs. The CPU staged the mini-batches. The GPU performed the forward pass, loss, backpropagation, and weight updates. The CPU learning curves came from separate training runs. The saved GPU run scored 76.16% mean micro-F1.

Implementation. [CUDA training and weight-change check](../scripts/train_3w_lstm_cuda.py#L31-L58) (L31-L58) · [CUDA tensor transfers and update](../src/process_sentinel/three_w/benchmark2_models.py#L137-L149) (L137-L149)

Results or supporting evidence. [CUDA run report](../reports/3w_lstm_cuda.md#L1) (L1) · [Saved device trace](../reports/3w_lstm_cuda.json#L15) (L15)

## Course concepts

Lecture 02 (pp. 31–35) covers L2 shrinkage and validation. Lecture 03 (pp. 9, 18, 24–27) connects alarm thresholds, feature scaling, and classification metrics. Lecture 04 (pp. 10, 37) supports score averaging and controlled ablation. Lecture 05 (p. 21) explains dropout.
