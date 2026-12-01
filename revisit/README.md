# 3W Fault Detection revisit list

- [ ] **Add a side-by-side published-model comparison.** The explorer dropdown
  includes the flagship, Vargas Isolation Forest, and Fernandes Local Outlier Factor
  on the same 432 test windows. The [metric tables](../reports/3w_all_model_metrics.md)
  preserve the comparison. Vargas uses the [original replay](../scripts/replay_3w_benchmark2_legacy.py)
  and the file it produces at `runs/3w-benchmark2-legacy/predictions_by_window.csv`.
  Fernandes uses its [verified replay](../scripts/replay_3w_fernandes.py) and
  [saved predictions](../reports/3w_fernandes_lof_predictions.csv). Join by
  recording path and window number and check labels before comparing.
- [ ] **Revisit fault coverage by event type.** The previous chart grouped
  labeled fault windows by event type and showed the fraction alarmed on
  by each detector. Recover the grouping from the event code at the start
  of each recording path and use the same prediction files as above.
  The [event-code names](../src/process_sentinel/three_w/schema.py) and
  [aggregate event metrics](../reports/3w_all_model_metrics.md#alarm-reliability-by-recording-and-event-type)
  are available for reference.
