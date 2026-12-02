# 3W Oil-Well Fault Detection Recording Scripts

Use the **on-screen** notes as shot cues and read the blockquotes aloud.
The targets are roughly four minutes for the demo and eight minutes for
the technical walkthrough, including time to show the plots and code.
Confirm the required lengths and hosting instructions on the
[current Duke course project page](https://www-ece386-f16-359885.pages.oit.duke.edu/content/project/project.html)
before uploading.

## Recording setup

1. Use a 16:9 screen capture. Make a short test clip to check microphone
   level and text size. For the walkthrough, enlarge the editor and hide
   sidebars so the relevant code fills the frame.
2. Open the [benchmark explorer](../docs/explorer/index.html) in Chrome or Edge from
   the local checkout. Use the page for the demo and keep the browser on
   screen.
3. Run the [README Quick Start](../README.md#quick-start) before recording
   the walkthrough. Leave the terminal at the line with
   `378/432 correct` and `18 false alarms`. Open the code and reports
   in the order below. Read numbers while the corresponding row or code
   is visible. Allow a short pause after each screen change.
4. Check each finished clip for intelligible audio, readable evidence,
   and accurate captions on the numeric results. Use the rubric's two
   audiences when reviewing playback. Once the recordings are hosted,
   test the direct links with the access course staff will have.

## Demo — about four minutes

### 0:00–0:45 · Why it matters

**On screen.** Open **Benchmark explorer** with **Cross-sensor ridge**
selected on the **Benchmark** tab.

> Hi, I’m Ammar Nadeem. An oil well produces a steady stream of readings:
> pressure, temperature, and flow. When those readings change, someone
> has to decide whether the change is routine or worth investigating.
> If an alarm comes too late, a real problem can go unchecked. If alarms
> go off when things are normal, people spend time checking things that
> are working. My project asks whether we can
> catch more signs of a real fault while giving operators fewer false
> alarms to sort through.

### 0:45–1:35 · What the detector looks for

**On screen.** Choose **Cross-sensor ridge** and **Vargas Isolation Forest**.
Click **Run evaluation**, then point to the detector's architecture and
the paired **Confusion matrices**.

> I start by showing the detector just the part of a recording where the
> well is behaving normally. That gives it a reference for how high or low
> the readings usually are, how the different sensors move together, and
> how much they change over time. Then it looks at a new three-minute
> stretch and checks those patterns again. A very unusual stretch sets off
> an alarm. A borderline stretch gets a second check: did the readings
> actually shift in a way we rarely saw during normal operation? That
> lets the detector pass on some weak warnings. Here I’ve chosen our
> detector and Vargas Isolation Forest. The page checks their saved
> decisions against the recorded labels.

### 1:35–2:50 · What the benchmark showed

**On screen.** Point to **Fault recall** and **False-positive rate** with
Vargas selected. Choose **Fernandes Local Outlier Factor**, click **Run
evaluation**, and show how the comparison changes. Then open **Experiments**,
go to **Flagship ablation study**, and scroll to **How we chose the score weights**.

> To give that idea a fair test, I reran the original published oil-well
> benchmark. Each version of our detector made decisions on the same four
> hundred and thirty-two windows. Half of those windows were labeled as
> normal and half were labeled as showing a fault.
>
> The final detector caught one hundred and eighty fault windows and
> raised eighteen false alarms. That’s about five out of six fault
> windows caught and one out of twelve normal windows flagged.
> Vargas caught 154 fault windows and raised 56 false alarms. Fernandes caught
> 198 fault windows and raised 38 false alarms. Our detector raised the fewest
> false alarms, and Fernandes caught the most fault windows.
>
> When we built the score, we tried giving more weight to the forecast
> and to the check that sensors agree. We measured those choices on
> simulated recordings and kept the smallest weights that tied for
> the best result. That gave us fifteen percent forecast, five percent
> sensor agreement, and eighty percent sensor levels.

### 2:50–3:30 · What the result means

**On screen.** Return to **Benchmark**. Under **Recording decisions**,
select `WELL-00006_20170801063614`. Click **Window 6** to show its timing
sentence, then point to the missed fault at **Window 7** and the alarm
at **Window 8**.

> Here the fault started four hundred and twelve seconds after Window
> Six ended. The detector cleared that normal window. It missed the
> first sampled fault window, then alarmed on the next one. Several
> fault windows can come from the same incident, so one hundred and
> eighty counts correctly flagged windows. Warning as early as possible
> is still an important goal.

### 3:30–4:00 · What comes next

**On screen.** Return to **Evaluation results** to leave the main comparison
on screen as you close. The **Research report** link is in the header.

> This was a benchmark using recorded data. Each detector had access to
> some normal history from the recording it was tested on. For monitoring,
> I would establish a healthy baseline for each well and judge the detector
> on later readings. On this benchmark, our detector caught more fault
> windows than Vargas and raised fewer false alarms than both published
> detectors. Fernandes caught the most fault windows.

## Technical walkthrough — about eight minutes

### 0:00–0:45 · Question and entry points

**On screen.** [README](../README.md#quick-start), then the
[flagship runner](../src/scripts/models/run_flagship.py#L16) and the successful
output line.

> My goal was to improve two outcomes on 3W Benchmark 2: catch more fault
> windows and raise fewer alarms on normal windows. I’ll show the
> published replay, follow one window through the detector, then show why
> I kept each part. The project has two entry points. The original
> notebook replay produces the published predictions. The flagship
> runner loads that trace and the frozen model configuration, scores the
> same windows, and writes a summary and a row for each decision. Here
> is the run with three hundred and seventy-eight of four hundred and
> thirty-two windows correct.

### 0:45–1:40 · Reproduce before comparing

**On screen.** [Replay validation](../docs/results/3w_benchmark2_legacy.json),
then [the sampler](../src/oil_well_fault_detection/three_w/sampling.py#L66).
Point to the training and test windows, then to the
[alignment check](../src/oil_well_fault_detection/three_w/detection_evaluation.py#L69).

> The first question was whether I could reproduce the original result.
> I isolated the notebook in Python three point six point eight with the
> historical package versions. It matched all two thousand five hundred
> and ninety-two saved decisions across the six original detectors, as
> well as their summary metrics and statistical tests. The published
> Isolation Forest was their strongest detector.
>
> The sampler retained thirty-six recordings from fifteen wells. Each
> recording has nine normal training windows and twelve test windows:
> six normal and six fault windows. Each window contains one hundred and
> eighty one-second readings. The paired evaluator checks the window
> IDs and labels against the replay before comparing alarms. That keeps
> the test examples fixed when we switch detectors.

### 1:40–3:25 · Fit on normal data and combine three scores

**On screen.** [Scaler fit](../src/oil_well_fault_detection/three_w/features.py#L11)
and [train/test transforms](../src/oil_well_fault_detection/three_w/benchmark2_comparison.py#L70).
Open [causal inputs](../src/oil_well_fault_detection/three_w/sensor_dynamics.py#L31),
[cross-sensor ridge](../src/oil_well_fault_detection/three_w/sensor_dynamics.py#L94),
then [score fusion](../src/oil_well_fault_detection/three_w/sensor_dynamics.py#L195)
beside the [frozen settings](../models/3w_main_model.json).

> The first step for each recording is to fit a standard scaler on its
> nine normal training windows. Applying that same scaler to the test
> windows puts pressure, temperature, and flow on comparable scales.
> This follows the feature scaling idea from Lecture Three.
>
> I score three views of each window. The first summarizes sensor levels
> over all one hundred and eighty readings. The second predicts
> each sensor from the other sensors at the same moment. A large
> residual means one sensor disagrees with what the others suggest.
> The third forecasts the next change, using the current readings and
> changes over the past one, five, and fifteen readings. The target is
> the next increment, which the forecast inputs cannot see. Both
> regressions use ridge, applying the L2 coefficient penalty from
> Lecture Two.
>
> For each view, I compare the new window’s distance from the normal
> references with how far apart those references typically are. The
> detector combines the log distance ratios. Full-window levels get
> eighty percent. Cross-sensor disagreement
> gets five percent, and next-change error gets fifteen percent. This
> yields one base score that uses both absolute levels and the errors in
> predicting relationships and motion.

### 3:25–4:35 · Trace one decision

**On screen.** [Decision rule](../src/oil_well_fault_detection/three_w/sensor_change.py#L89)
and the worked window under **Flagship model iterations** in **Experiments**.
Highlight `3.277` and `0.872` while reading them. The display
command at the end shows the same values from the saved decisions.

> The base ratio has a cutoff at three point two five. A ratio at or below
> that cutoff clears the window, and a ratio above about three point
> three three two confirms the alarm directly. There is a narrow band
> in between. Inside the band, I split the window into six blocks of
> thirty readings and look for unusual changes between their medians.
> An alarm in this band needs a shift ratio above one point five.
> The configuration stores the thresholds on a log scale. The ratios
> I’m saying are on the scale shown in the results.
>
> Here is one normal window from Well Seventeen, ending one hundred and
> ninety-one seconds before the annotated onset. The base score was
> three point two seven seven. It crossed the cutoff.
> Its shift score was about zero point eight seven, so the screen cleared
> the alarm. This changed one of the four hundred and thirty-two decisions
> and preserved all one hundred and eighty fault detections.

### 4:35–5:45 · How the experiments shaped that rule

**On screen.** [Standalone models](../docs/results/3w_benchmark2_comparison.json),
[Claim 7 in Experiments](../docs/explorer/index.html#ensemble-tuning),
and [the flagship revisions](../docs/explorer/index.html#iterations).
Point out the simulated validation table and the separate 432-window real evaluation.

> I started with reconstruction and sequence forecasting baselines.
> The stacked LSTM had the highest micro-F1 among those standalone
> models, and the causal Transformer raised the fewest false alarms.
> Averaging four model scores matched the autoencoder’s two hundred and
> thirteen fault detections and avoided fifteen of its false alarms on the
> published benchmark. For cutoff tuning, I used 426 simulated 3W recordings
> and compared 3,197 settings. The four architectures and weights stayed
> fixed. I chose the cutoff on simulations, froze it, and applied both the
> default and tuned rules to the same 432 real windows with fitting overlap
> removed. Correct decisions went from 267 to 300. False alarms dropped
> from 161 to 1, while fault detections dropped from 212 to 85.
>
> The flagship took a different path. I added a recent level score and
> lowered the forecast weight. Together those changes improved the
> benchmark score from eighty-six point three four to eighty-seven
> point zero four percent. The screen then brought it to eighty-seven
> point two seven percent. I checked the width and shift settings on
> simulated validation recordings.

### 5:45–6:50 · What the ablation answers

**On screen.** [Factorial study code](../src/scripts/studies/flagship_ablation.py#L40)
and the [interactive ablation](../docs/explorer/index.html#ablation-study).
Start from **Flagship settings**. Turn off **Forecast the next reading**,
then reset and choose **PCA** under **Cross-sensor relationship**. Reset again
and toggle **Give the last 30 seconds extra weight** to show the effect of
restoring the short-window score.

> To separate the effects of those choices, I ran twenty-four matched
> configurations. I crossed the recent-level score, the causal forecast,
> three options for the relationship score, and the screen. Across
> these comparisons I held the windows, scaler, distance rule, and base
> cutoff fixed. That follows the controlled ablation idea from Lecture
> Four.
>
> In the earlier screened configuration, keeping the forecast removed twelve
> false alarms while giving up five fault detections. Replacing ridge
> with PCA at the same weight produced identical real-window decisions.
> Ridge gives me a residual for each sensor, so it’s easier to inspect
> the disagreement. Dropping the separate last-thirty score caught one
> extra real fault window, but produced two more false alarms in
> simulation. I adopted the simpler full-window detector. It scored
> eighty-seven point five percent with eighteen false alarms.

### 6:50–8:00 · Results, tradeoff, and scope

**On screen.** [README results](../README.md#evaluation), then
[timing definitions and results](../docs/results/3w_prediction_latency.json)
and the **Limitations and conclusion** section of the [report](../docs/3W_REPORT.pdf).

> On the paired comparison with Vargas, the flagship caught one
> hundred and eighty fault windows versus one hundred and
> fifty-four, and raised eighteen false alarms versus fifty-six.
> Recall rose from about seventy-one to eighty-three percent, and the
> false-positive rate fell from about twenty-six to eight percent.
> Micro-F1 here equals the fraction of correct decisions because each
> window has one label and every recording contributes twelve windows.
>
> The flagship detected thirty-five episodes versus thirty-three for
> the baseline. It warned on the first sampled fault window in sixteen
> recordings versus eighteen for the baseline. The speed of the warning
> still matters. Our rerun of Fernandes’s notebook matched the published
> eighty-seven point zero four percent. On the same windows, the flagship
> raised twenty fewer false alarms and caught eighteen fewer fault windows.
>
> The original protocol fits on normal windows from the same recording.
> In both notebooks, sixteen normal test windows shared some raw readings
> with fitting windows. The results shown here use the original windows
> so the comparison matches the papers. With two more weeks, I would
> tune alarm settings on development recordings using the same false-alarm
> target for each detector. Then I would freeze those settings, give each
> detector the same early healthy readings from the well it monitors, and
> compare their alarms on later, nonoverlapping readings.

## Walkthrough display command

Run this from the repository root after Quick Start. The signed labels
in the trace use `1` for normal and `-1` for fault or alarm.

```powershell
Import-Csv ./runs/3w-main-model-cuda/predictions_by_window.csv |
    Where-Object {
        $_.instance_path -eq '5/WELL-00017_20140319141450.csv' -and $_.sample -eq '5'
    } |
    Select-Object @{Name='Detector'; Expression={$_.model}},
        @{Name='Actual'; Expression={$_.actual}},
        @{Name='Predicted'; Expression={$_.predicted}},
        @{Name='Base ratio'; Expression={$_.base_ratio}},
        @{Name='Shift ratio'; Expression={$_.auxiliary_ratio}} |
    Format-List
```

## Lecture references for rehearsal

- `02-LinearModels.pdf`, slides 31–35. Ridge coefficient shrinkage and
  validation. The project uses ridge to forecast a change and to predict
  one sensor from the others.
- `03-LogisticRegression.pdf`, slides 9, 18, and 24–27. Scaling,
  thresholded decisions, precision, recall, and the false-alarm tradeoff.
  The block-shift screening rule is a project design choice.
- `04-NeuralNetwork.pdf`, slides 10 and 37. Combining models and
  comparing controlled architectural variants. The project uses
  normalized anomaly-score averaging and a factorial ablation.
