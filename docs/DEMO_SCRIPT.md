# Demo Video Recording Script

This outline is modular so it can be trimmed to the exact duration posted on
the course site. Show the running application only; do not show source code.

## Opening

Industrial plants record temperatures, pressures, flows, and levels every
second. A useful warning system must catch faults early without overwhelming an
operator with false alarms. ProcessSentinel replays real NoBOOM batch
distillation runs and compares several anomaly detectors under that tradeoff.

## Application Walkthrough

1. Open the default development run in `ProcessSentinel Run Replay`.
2. Point out the shaded fault phases and the current-time cursor.
3. Advance the timeline with `+30s` and show the process state, alarm state,
   score-to-threshold ratio, and leading sensor updating.
4. Toggle Raw and Controlled alarm views to show how persistence, hysteresis,
   and cooldown consolidate noisy threshold crossings.
5. Switch from Z-score to Sequence. Explain that the TCN detects more events,
   but its false-positive rate prevents it from being the operational winner.
6. Use Local window near an alarm and show the sensor evidence table.
7. Show the event table, including first-detection delay and missed events.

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
