# Demo Video Recording Script

This outline is modular so it can be trimmed to the exact duration posted on
the course site. Show the running application only; do not show source code.

## Opening

Industrial plants record temperatures, pressures, flows, and levels every
second. A useful warning system must catch faults early without overwhelming an
operator with false alarms. ProcessSentinel replays real NoBOOM batch
distillation runs and compares several anomaly detectors under that tradeoff.

## Application Walkthrough

1. Open **Compare models** and show that development and NoBOOM results remain
   in separate cohort tables.
2. Select Sensor z-score and point out its operational-selection status and
   directional metrics.
3. Switch to **Investigate a run** and select a named fault scenario.
4. Read the current verdict, then advance 30 seconds to show ground truth,
   alarm state, threshold ratio, and leading sensor updating.
5. Toggle Raw threshold and Operational alarm to show how persistence and
   cooldown consolidate noisy crossings.
6. Switch from Sensor z-score to Causal TCN. Explain that the TCN detects more
   events, but its false-positive rate prevents it from being the operational
   winner.
7. Show the truth-versus-alarm lane, normalized score chart, sensor evidence,
   and plain-language event outcomes.

## Result

The final model was frozen before a one-time locked test. On 32 locked runs it
achieved 0.68% false-positive rate, 80.5% point precision, 63.0% event recall,
and 1.90 alarm segments per detected event. The tradeoff is 9.2% point recall
and a 212-second median delay. The project therefore succeeds at controlling
false alarms, but does not claim complete or instant fault coverage.

## Closing

The main lesson is that model complexity did not automatically produce a more
trustworthy alarm. The replay application makes that tradeoff visible and
shows which sensors contributed to each warning.
