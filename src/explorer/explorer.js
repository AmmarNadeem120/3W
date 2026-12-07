/* AI assistance: OpenAI Codex drafted the evaluation report interactions. */
"use strict";

const byId = (id) => document.getElementById(id);
const { windows, models, benchmark1 } = benchmarkData;
const modelPicker = byId("model");
const paperPicker = byId("paper-model");
const protocolPicker = byId("fitting-protocol");
const mixPicker = byId("training-mix");
const recordingPicker = byId("recording");
const benchmark1Comparators = ["Random Forest", "Decision Tree", "AdaBoost", "Gradient Boosting"]
  .map((name) => ({ id: name, name: `Vargas ${name}` }))
  .concat({ id: "fernandes_b1", name: "Fernandes-style LOF (adapted)" });

const outcomeLabels = {
  tp: "Fault caught", tn: "Normal cleared", fp: "False alarm", fn: "Missed fault",
};
const architectures = {
  flagship: [
    "The model fits one ridge regression per sensor on normal data. Each regression predicts that sensor from the other sensors at the same instant. The detector scores full-window sensor levels (80%), cross-sensor prediction errors (5%), and next-reading forecast errors (15%).",
    "Scores above 3.25 trigger an alarm. In the narrow band up to 3.33227, changes between 30-reading blocks must also exceed 1.50 times the normal reference distance.",
  ],
  pca: [
    "Principal component analysis learns the directions of greatest variation in normal sensor readings, keeping half the sensor dimensions, rounded down.",
    "It reconstructs the sensors from those components. A window raises an alarm when its mean squared reconstruction error exceeds the largest normal training score.",
  ],
  autoencoder: [
    "A neural network learns to recover clean readings from noisy normal inputs. Two 16-unit hidden layers surround a bottleneck with roughly half the input dimensions.",
    "It reconstructs each reading. Mean squared reconstruction error above the normal training cutoff triggers an alarm.",
  ],
  lstm: [
    "Two recurrent LSTM layers with 16 hidden units learn from earlier readings to predict the next change in each sensor.",
    "It adds the predicted change to the current reading. A window alarms when its average squared next-reading error exceeds the normal training cutoff.",
  ],
  transformer: [
    "A single 16-dimensional Transformer encoder uses two attention heads and learned positions. Layer normalization follows the attention and feed-forward blocks. A causal mask restricts each forecast to the current and earlier readings.",
    "It predicts a correction to the current reading. A window alarms when its average squared next-reading error exceeds the normal training cutoff.",
  ],
  ensemble: [
    "PCA, the denoising autoencoder, the LSTM, and the Transformer each score the window. We divide each score by that model’s largest healthy fitting score, take the logarithm of one plus each ratio, then average the four. The logarithm reduces the influence of unusually large scores.",
    `A window raises an alarm if its combined score exceeds ${benchmarkData.research.ensembleTuning.selectedMultiplier.toFixed(2)} times the largest combined score on that recording’s nine healthy fitting windows. We selected the multiplier on 426 simulated recordings.`,
  ],
};
const nameOf = (model) => model.id === "flagship" ? "Cross-sensor ridge" : model.name;
const percent = (number) => number === null ? "—" : `${(number * 100).toFixed(2)}%`;
const divide = (numerator, denominator) => denominator ? numerator / denominator : null;
const secondsLabel = (seconds) => `${seconds} ${seconds === 1 ? "second" : "seconds"}`;
const windowEndLabel = (offset) => offset === 0
  ? "As the fault started"
  : `${secondsLabel(Math.abs(offset))} ${offset < 0 ? "before" : "after"} the fault started`;
const outcomeOf = (truth, decision) => truth ? (decision ? "tp" : "fn") : (decision ? "fp" : "tn");
const pageSize = 16;
let run;
let tablePage = 0;
let activeWindow = 0;
let playTimer;

function element(tag, content = "", className = "") {
  const node = document.createElement(tag);
  node.textContent = content;
  if (className) node.className = className;
  return node;
}

function option(value, title) {
  return new Option(title, value);
}

function fillModelPickers() {
  const project = models.filter(({ study }) => study === "Project models");
  modelPicker.replaceChildren(...project.map((model) => option(model.id, nameOf(model))));
  mixPicker.replaceChildren(...Object.entries(benchmark1?.scenarios ?? {}).map(([id, scenario]) => option(id, scenario.label)));
  if (!benchmark1) {
    protocolPicker.querySelector('option[value="benchmark1"]').disabled = true;
    protocolPicker.value = "original";
  }
  modelPicker.value = "flagship";
}

function updateComparators(benchmarkOne) {
  const choices = benchmarkOne ? benchmark1Comparators : models.filter(({ study }) => study === "Published models");
  let previous = paperPicker.value;
  if (previous === "fernandes" && benchmarkOne) previous = "fernandes_b1";
  if (previous === "fernandes_b1" && !benchmarkOne) previous = "fernandes";
  paperPicker.replaceChildren(...choices.map((model) => option(model.id, nameOf(model))));
  if (choices.some(({ id }) => id === previous)) paperPicker.value = previous;
  return choices.find(({ id }) => id === paperPicker.value);
}

function showArchitecture(model, scenario) {
  let [fit, alarm] = architectures[model.id];
  if (scenario) {
    if (model.id === "flagship") {
      fit += " The forecast uses lags of one, two, and three minute-spaced readings.";
      alarm = "The base and shift scores are averaged over the test window’s twelve five-reading blocks. The 3.25 cutoff and borderline shift check then decide whether to raise an alarm.";
    } else if (model.id === "ensemble") {
      const multiplier = benchmarkData.research.ensembleTuning.selectedMultiplier.toFixed(2);
      alarm = `We average the twelve combined block scores. The window alarms when this average exceeds ${multiplier} times the largest combined score from a healthy fitting block.`;
    } else {
      alarm = "We average the model’s error scores across twelve five-reading blocks. An average above the highest error on a healthy fitting block triggers an alarm.";
    }
  }
  byId("architecture-title").textContent = nameOf(model) + " architecture";
  byId("architecture-fit").textContent = fit;
  byId("architecture-alarm").textContent = alarm;
}

function measure(recordings, field) {
  const counts = { tp: 0, tn: 0, fp: 0, fn: 0 };
  let recordingAccuracy = 0;
  for (const recording of recordings.values()) {
    let correct = 0;
    for (const row of recording) {
      const decision = row[field];
      counts[outcomeOf(row.actual, decision)] += 1;
      correct += Number(row.actual === decision);
    }
    recordingAccuracy += correct / recording.length;
  }
  const { tp, tn, fp, fn } = counts;
  return {
    ...counts, micro: divide(recordingAccuracy, recordings.size),
    recall: divide(tp, tp + fn), precision: divide(tp, tp + fp),
    fpr: divide(fp, fp + tn),
  };
}

function renderMetrics(headline) {
  const { projectMetrics, paperMetrics, paper } = run;
  byId("metrics").replaceChildren(...headline.map(([label, key, caption]) => {
    const card = element("div", "", "panel metric");
    const comparison = element("div", "", "metric-comparison");
    comparison.append(element("span", nameOf(paper)), element("b", percent(paperMetrics[key])));
    card.append(element("h3", label), element("strong", percent(projectMetrics[key])),
      comparison, element("span", caption, "metric-definition"));
    return card;
  }));
}

function renderSummary() {
  const { projectMetrics, paperMetrics, rows, recordings, model, paper, protocol } = run;
  const wells = new Set(rows.map(({ well }) => well)).size;
  byId("run-scope").textContent =
    `${nameOf(model)} vs. ${nameOf(paper)} · ${protocol} · ${rows.length} shared test windows · ${recordings.size} recordings · ${wells} wells`;
  renderMetrics([
    ["Mean micro-F1", "micro", "Correct decisions per recording, averaged"],
    ["Fault recall", "recall", "Share of fault windows caught"],
    ["False-positive rate", "fpr", "Share of normal windows flagged"],
    ["Fault precision", "precision", "Share of alarms on fault windows"],
  ]);
  renderMatrix(byId("project-matrix"), nameOf(model), projectMetrics);
  renderMatrix(byId("paper-matrix"), nameOf(paper), paperMetrics);
}

function renderMatrix(table, title, metrics) {
  table.caption.textContent = title;
  const matrix = table.tBodies[0];
  matrix.replaceChildren();
  for (const [label, outcomesForLabel] of [["Fault", ["tp", "fn"]], ["Normal", ["fp", "tn"]]]) {
    const row = matrix.insertRow();
    const heading = element("th", label);
    heading.scope = "row";
    row.append(heading);
    for (const key of outcomesForLabel) {
      const cell = row.insertCell();
      cell.className = ["tp", "tn"].includes(key) ? "hit" : "error";
      cell.append(element("strong", metrics[key]), element("span", outcomeLabels[key]));
    }
  }
}

function renderProtocol(scenario) {
  const { affectedWindows, affectedFaultWindows, affectedRecordings, mostSharedReadings } = benchmarkData.overlap;
  const normalWindows = affectedWindows - affectedFaultWindows;
  const mode = protocolPicker.value;
  const title = protocolPicker.selectedOptions[0].textContent;
  const fit = {
    original: `Each detector fits on nine healthy windows from the recording it scores. In the released sampler, ${normalWindows} normal test windows across ${affectedRecordings} recordings reused fitting readings. The largest overlap was ${mostSharedReadings} of 180 readings.`,
    separated: `Each detector fits on nine healthy windows from the recording it scores. In the ${affectedRecordings} affected recordings, we place the fitting windows before the first test reading and refit.`,
    benchmark1: "Each fold holds out an entire real recording. The training-source selector controls which other recordings are available. The project models and adapted LOF fit on healthy windows. Vargas’s supervised classifiers also learn from fault labels in the training recordings.",
  };
  const scored = scenario
    ? "Vargas’s demo uses 225 one-hour windows from five real recordings of event type 1. The project models and adapted LOF average scores from twelve five-reading blocks and make one decision per original window."
    : "Both Benchmark 2 fits score the same 432 three-minute windows from 36 real recordings. Each recording contributes six normal and six fault windows.";
  byId("protocol-title").textContent = title;
  byId("protocol-fit").textContent = fit[mode];
  const faultCount = scenario ? run.rows.filter(({ actual }) => actual).length : 0;
  byId("protocol-test").textContent = scenario
    ? `${scored} An alarm on every window would score ${percent(faultCount / run.rows.length)} because ${faultCount} windows are labeled fault.`
    : scored;
  const source = byId("protocol-evidence");
  source.href = scenario ? "../validation/BENCHMARK_1.md" : "../validation/OVERLAP_AUDIT.md";
  source.textContent = scenario ? "Benchmark 1 methodology and results" : "Train/test overlap audit";
  byId("recording-help").textContent = scenario
    ? "Scroll across the 45 windows, or replay the decisions in time order. Timing compares each window’s last reading with fault onset at one-minute resolution."
    : "Select a window to see when the fault began, or replay the decisions in time order.";
}

function stopReplay() {
  clearInterval(playTimer);
  playTimer = undefined;
  byId("play").textContent = "Replay decisions";
}

function currentRecording() {
  return run.recordings.get(recordingPicker.value);
}

function describeFaultTiming(offset, windowName) {
  if (offset === 0) return `The fault started as ${windowName} ended.`;
  const duration = secondsLabel(Math.abs(offset));
  return `The fault started ${duration} ${offset < 0 ? "after" : "before"} ${windowName} ended.`;
}

function showWindow(index, playing = false) {
  activeWindow = index;
  const row = currentRecording()[index];
  const buttons = byId("timeline").querySelectorAll("button");
  for (const [i, button] of buttons.entries()) button.setAttribute("aria-pressed", String(i === index));
  for (const cell of byId("timeline").querySelectorAll("td")) {
    cell.classList.toggle("unrevealed", playing && Number(cell.dataset.index) > index);
  }
  if (playing) {
    const viewport = byId("timeline").parentElement;
    const { left, right } = buttons[index].getBoundingClientRect();
    const bounds = viewport.getBoundingClientRect();
    if (left < bounds.left) viewport.scrollLeft -= bounds.left - left;
    if (right > bounds.right) viewport.scrollLeft += right - bounds.right;
  }
  byId("window-detail").textContent = describeFaultTiming(row.offset, `Window ${row.sample + 1}`);
}

function renderTimeline() {
  stopReplay();
  const rows = currentRecording();
  const timeline = byId("timeline");
  timeline.replaceChildren();
  const heading = timeline.createTHead().insertRow();
  heading.append(element("th", "Window"));
  rows.forEach((row, index) => {
    const cell = element("th");
    cell.scope = "col";
    const button = element("button", row.sample + 1);
    button.type = "button";
    const windowName = `Window ${row.sample + 1}`;
    button.title = describeFaultTiming(row.offset, windowName);
    button.setAttribute("aria-label", windowName);
    button.addEventListener("click", () => {
      stopReplay();
      showWindow(index);
    });
    cell.append(button);
    heading.append(cell);
  });
  const body = timeline.createTBody();
  for (const [label, field] of [
    ["Ground truth", "actual"], [nameOf(run.model), "prediction"], [nameOf(run.paper), "paperPrediction"],
  ]) {
    const line = body.insertRow();
    const headingCell = element("th", label);
    headingCell.scope = "row";
    line.append(headingCell);
    rows.forEach((row, index) => {
      const cell = line.insertCell();
      const isFault = row[field] === 1;
      cell.dataset.index = index;
      cell.textContent = field === "actual" ? (isFault ? "Fault" : "Normal") : (isFault ? "Alarm" : "Clear");
      cell.className = isFault ? "flag" : "clear";
      if (field !== "actual" && row.actual !== row[field]) cell.classList.add("mismatch");
    });
  }
  const firstError = rows.findIndex(({ outcome }) => outcome === "fp" || outcome === "fn");
  showWindow(Math.max(0, firstError));
}

function play() {
  if (playTimer !== undefined) {
    stopReplay();
    showWindow(activeWindow);
    return;
  }
  if (matchMedia("(prefers-reduced-motion: reduce)").matches) {
    showWindow((activeWindow + 1) % currentRecording().length);
    return;
  }
  byId("play").textContent = "Stop replay";
  showWindow(0, true);
  playTimer = setInterval(() => {
    const next = activeWindow + 1;
    if (next >= currentRecording().length) stopReplay();
    else showWindow(next, true);
  }, 420);
}

function renderTable() {
  byId("project-window-heading").textContent = nameOf(run.model);
  byId("paper-window-heading").textContent = nameOf(run.paper);
  const filter = byId("outcome-filter").value;
  const rows = run.rows.filter(({ outcome }) => (
    filter === "all" || filter === outcome || (filter === "errors" && ["fp", "fn"].includes(outcome))
  ));
  const maximum = Math.max(0, Math.ceil(rows.length / pageSize) - 1);
  tablePage = Math.min(tablePage, maximum);
  const start = tablePage * pageSize;
  const displayed = rows.slice(start, start + pageSize);
  byId("table-scope").textContent = `${rows.length} of ${run.rows.length} windows match this filter`;
  byId("page-scope").textContent = rows.length ? `${start + 1}–${start + displayed.length} of ${rows.length}` : "0 windows";
  byId("previous").disabled = tablePage === 0;
  byId("next").disabled = tablePage >= maximum;
  const body = byId("window-rows");
  body.replaceChildren();
  if (!displayed.length) {
    const cell = body.insertRow().insertCell();
    cell.colSpan = 6;
    cell.textContent = "No windows match this filter.";
  }
  for (const row of displayed) {
    const line = body.insertRow();
    const values = [
      row.path.split("/").at(-1).replace(".csv", ""), row.sample + 1, windowEndLabel(row.offset),
      row.actual ? "Fault" : "Normal",
    ];
    for (const value of values) line.insertCell().textContent = value;
    for (const decision of [row.prediction, row.paperPrediction]) {
      const cell = line.insertCell();
      const outcome = element("span", outcomeLabels[outcomeOf(row.actual, decision)], "table-outcome");
      if (decision !== row.actual) outcome.classList.add("error-text");
      cell.append(document.createTextNode(decision ? "Alarm" : "Clear"), outcome);
    }
  }
}

function benchmarkRows(testWindows, projectPredictions, paperPredictions) {
  return testWindows.map((window, index) => {
    const prediction = Number(projectPredictions[index]);
    return {
      ...window, prediction, paperPrediction: Number(paperPredictions[index]),
      outcome: outcomeOf(window.actual, prediction),
    };
  });
}

function evaluate() {
  const benchmarkOne = protocolPicker.value === "benchmark1";
  const scenario = benchmarkOne ? benchmark1.scenarios[mixPicker.value] : null;
  byId("training-mix-picker").hidden = !benchmarkOne;
  const model = models.find(({ id }) => id === modelPicker.value);
  const paper = updateComparators(benchmarkOne);
  const field = protocolPicker.value === "separated" ? "separatedPredictions" : "predictions";
  const rows = scenario
    ? benchmarkRows(benchmark1.windows, scenario.predictions[model.id], scenario.predictions[paper.id])
    : benchmarkRows(windows, model[field], paper[field]);
  const recordings = Map.groupBy(rows, (row) => row.path);
  for (const recording of recordings.values()) {
    recording.sort((left, right) => left.offset - right.offset || left.sample - right.sample);
  }
  const protocol = protocolPicker.selectedOptions[0].textContent;
  run = {
    model, paper, rows, recordings, protocol: scenario ? `${protocol} · ${scenario.label}` : protocol,
    projectMetrics: measure(recordings, "prediction"),
    paperMetrics: measure(recordings, "paperPrediction"),
  };
  const previous = recordingPicker.value;
  recordingPicker.replaceChildren(...[...recordings.keys()].map((path) => option(
    path, `${path.split("/").at(-1).replace(".csv", "")} · event ${recordings.get(path)[0].event}`,
  )));
  if (recordings.has(previous)) recordingPicker.value = previous;
  tablePage = 0;
  renderProtocol(scenario);
  showArchitecture(model, scenario);
  renderSummary();
  renderTimeline();
  renderTable();
}

function renderIterations() {
  const { screenChanges, gpu, revisions } = benchmarkData.research;
  for (const row of revisions) {
    tableRow("ridge-revisions", [
      row.description, row.correct, percent(row.microF1), row.faultsCaught, row.falseAlarms,
    ]);
  }
  const current = gpu.models.flagship;
  const normalWindows = windows.filter((window) => !window.actual).length;
  tableRow("ridge-revisions", ["Revision 3 · Remove the recent score and tighten the check",
    current.faults_caught + normalWindows - current.false_alarms,
    percent(current.micro_f1), current.faults_caught, current.false_alarms]).classList.add("key-row");
  const differences = screenChanges.map((row) => {
    const recording = row.instance_path.split("/").at(-1).replace(".csv", "");
    const offset = row.seconds_after_fault_onset;
    const timing = offset < 0
      ? `The fault started ${secondsLabel(-offset)} after the window ended.`
      : `The window ended ${windowEndLabel(offset).toLowerCase()}.`;
    return `With the final rule, window ${row.sample + 1} of ${recording} was flagged by its base score of ${row.base_ratio.toFixed(3)}. Its shift ratio of ${row.auxiliary_ratio.toFixed(3)} fell below the required 1.50, so the check cleared it. ${timing}`;
  });
  byId("changed-window").textContent = differences.join(" ");
}

const relationshipLabel = {
  none: "Off", pca: "PCA", cross_sensor: "Cross-sensor ridge",
};

function renderWeightTrials({ forecast, relationship, sensitivity, falseAlarmBudget }, weights) {
  const number = (value) => value.toLocaleString("en-US");
  const counts = ({ correct, faults_caught, false_alarms }) =>
    [correct, faults_caught, false_alarms].map(number);
  const weightLabel = (weight) => `${Math.round(weight * 100)}%`;
  for (const row of forecast) {
    const entry = tableRow("forecast-weight-grid", [weightLabel(row.weight), ...counts(row)]);
    entry.classList.toggle("key-row", row.weight === weights.forecast);
  }
  const { off, pca, cross_sensor_ridge: ridge } = relationship;
  for (const [method, rows] of [["Off", [off]], ["PCA", pca], ["Cross-sensor ridge", ridge]]) {
    for (const row of rows) {
      const entry = tableRow("relationship-weight-grid", [method, weightLabel(row.weight), ...counts(row)]);
      entry.classList.toggle("key-row", method === "Cross-sensor ridge" && row.weight === weights.relationship);
    }
  }
  const picker = byId("sensitivity-forecast");
  for (const weight of new Set(sensitivity.map((row) => row.forecast_weight))) {
    picker.append(option(weight, weightLabel(weight)));
  }
  const isDeployed = (row) => row.forecast_weight === weights.forecast
    && row.relationship === "cross_sensor" && row.relationship_weight === weights.relationship;
  const deployed = sensitivity.find(isDeployed);
  const withinBudget = sensitivity.filter((row) => row.false_alarms <= falseAlarmBudget);
  const bestCorrect = Math.max(...withinBudget.map((row) => row.correct));
  const leaders = withinBudget.filter((row) => row.correct === bestCorrect);
  const summary = `The deployed weights got ${number(deployed.correct)} correct with ${number(deployed.false_alarms)} false alarms.`;
  const best = `Within the ${number(falseAlarmBudget)}-false-alarm budget, the best result was ${number(bestCorrect)} correct across ${leaders.length} ${leaders.length === 1 ? "setting" : "settings"}.`;
  const sameTotals = sensitivity.filter((row) => row !== deployed && row.forecast_weight === weights.forecast
    && row.faults_caught === deployed.faults_caught && row.false_alarms === deployed.false_alarms);
  const alternatives = sameTotals.map((row) => row.relationship === "none"
    ? "relationship off" : `${weightLabel(row.relationship_weight)} ${relationshipLabel[row.relationship]}`);
  const comparison = alternatives.length
    ? `With the forecast fixed at ${weightLabel(weights.forecast)}, ${alternatives.join(" and ")} gave the same totals.` : "";
  byId("sensitivity-summary").textContent = [summary, best, comparison].filter(Boolean).join(" ");

  function showWeights() {
    byId("sensitivity-grid").replaceChildren();
    for (const row of sensitivity.filter((item) => item.forecast_weight === Number(picker.value))) {
      const entry = tableRow("sensitivity-grid", [
        relationshipLabel[row.relationship], weightLabel(row.relationship_weight), ...counts(row),
      ]);
      entry.classList.toggle("key-row", isDeployed(row));
    }
  }
  picker.value = weights.forecast;
  picker.addEventListener("change", showWeights);
  showWeights();
}

function tableRow(id, values) {
  const row = byId(id).insertRow();
  const header = element("th", values[0]);
  header.scope = "row";
  row.append(header);
  for (const value of values.slice(1)) row.insertCell().textContent = value;
  return row;
}

function drawCutoffSweep(canvas, candidates, normalWindows, originalIndex, selectedIndex, activeIndex) {
  const { width, height } = canvas.getBoundingClientRect();
  if (width === 0 || height === 0) return;

  const scale = window.devicePixelRatio || 1;
  canvas.width = Math.round(width * scale);
  canvas.height = Math.round(height * scale);
  const context = canvas.getContext("2d");
  context.scale(scale, scale);
  const styles = getComputedStyle(canvas);
  const color = (name) => styles.getPropertyValue(`--${name}`).trim();
  const left = 52;
  const right = width - 20;
  const top = 30;
  const bottom = height - 28;
  const maximum = Math.max(...candidates[0]);
  const x = (index) => left + index / (candidates.length - 1) * (right - left);
  const y = (count) => bottom - count / maximum * (bottom - top);

  function line(x1, y1, x2, y2, stroke, weight = 1, dash = []) {
    context.beginPath();
    context.moveTo(x1, y1);
    context.lineTo(x2, y2);
    context.strokeStyle = stroke;
    context.lineWidth = weight;
    context.setLineDash(dash);
    context.stroke();
  }

  context.font = "12px Segoe UI, system-ui, sans-serif";
  context.fillStyle = color("muted");
  context.textAlign = "right";
  for (let count = 0; count <= maximum; count += 500) {
    context.fillText(count.toLocaleString("en-US"), left - 9, y(count) + 4);
    line(left, y(count), right, y(count), color("rule"));
  }
  context.textAlign = "left";
  context.fillText("Validation windows", left, 16);
  context.fillText("1", left, height - 8);
  context.textAlign = "right";
  context.fillText(candidates.length.toLocaleString("en-US"), right, height - 8);
  context.textAlign = "center";
  context.fillText("Cutoff candidate", (left + right) / 2, height - 8);

  line(left, y(normalWindows * 0.05), right, y(normalWindows * 0.05), color("muted"), 1, [6, 5]);
  line(x(originalIndex), top, x(originalIndex), bottom, color("cutoff-original"), 1.5, [3, 4]);
  line(x(selectedIndex), top, x(selectedIndex), bottom, color("cutoff-selected"), 1.5);
  if (activeIndex !== originalIndex && activeIndex !== selectedIndex) {
    line(x(activeIndex), top, x(activeIndex), bottom, color("muted"), 1, [2, 3]);
  }

  for (const [series, variable] of ["success", "error"].entries()) {
    context.beginPath();
    context.moveTo(x(0), y(candidates[0][series]));
    for (let index = 1; index < candidates.length; index++) {
      context.lineTo(x(index), y(candidates[index - 1][series]));
      context.lineTo(x(index), y(candidates[index][series]));
    }
    context.strokeStyle = color(variable);
    context.lineWidth = 2;
    context.setLineDash([]);
    context.stroke();
    for (const index of new Set([originalIndex, selectedIndex, activeIndex])) {
      context.beginPath();
      context.arc(x(index), y(candidates[index][series]), index === activeIndex ? 5 : 3.5, 0, 2 * Math.PI);
      context.fillStyle = color(variable);
      context.fill();
    }
  }
}

function renderEnsembleTuning({
  validationWindows, recordings, normalWindows, validationCandidates, originalIndex, selectedIndex,
  selectedMultiplier, testResults,
}) {
  const number = (value) => value.toLocaleString("en-US");
  const count = validationCandidates.length;
  const selected = validationCandidates[selectedIndex];
  const correctValidation = ([caught, falseAlarms]) => caught + normalWindows - falseAlarms;
  const selectedCorrect = correctValidation(selected);
  const winnerCount = validationCandidates.filter((pair) => correctValidation(pair) === selectedCorrect).length;
  byId("tuning-count").textContent = number(count);
  byId("tuning-validation").textContent = `${number(validationWindows)} labeled windows from ${recordings} simulated recordings`;
  byId("tuning-winner").textContent = "False alarms and missed faults each count as one mistake. "
    + `Candidate ${number(selectedIndex + 1)} got ${number(selectedCorrect)} of ${number(validationWindows)} validation decisions right (${percent(selectedCorrect / validationWindows)}), the highest accuracy in the sweep.`
    + (winnerCount > 1 ? " Among candidates tied for accuracy, it raised the fewest false alarms." : "");
  byId("tuning-original-key").textContent = `Default cutoff (1×, candidate ${number(originalIndex + 1)})`;
  byId("tuning-selected-key").textContent = `Selected cutoff (${selectedMultiplier.toFixed(2)}×, candidate ${number(selectedIndex + 1)})`;
  const picker = byId("tuning-candidate");
  const chart = byId("tuning-chart");
  const draw = () => drawCutoffSweep(chart, validationCandidates, normalWindows, originalIndex, selectedIndex, Number(picker.value) - 1);
  picker.max = count;
  picker.value = selectedIndex + 1;

  function validationRow(label, counts) {
    const [caught, falseAlarms] = counts;
    const correct = correctValidation(counts);
    return tableRow("ensemble-grid", [
      label, `${number(correct)} / ${number(validationWindows)} (${percent(correct / validationWindows)})`,
      number(caught), number(falseAlarms),
    ]);
  }

  function showCandidate() {
    const index = Number(picker.value) - 1;
    const candidate = validationCandidates[index];
    const viewingSelected = index === selectedIndex;
    const accuracy = percent(correctValidation(candidate) / validationWindows);
    const indexLabel = `Candidate ${number(index + 1)} of ${number(count)} · ${accuracy} accuracy`;
    const status = viewingSelected ? `${indexLabel} · Selected cutoff` : indexLabel;
    byId("tuning-candidate-status").textContent = status;
    picker.setAttribute("aria-valuetext", status);
    byId("ensemble-grid").replaceChildren();
    validationRow("Default cutoff", validationCandidates[originalIndex]);
    validationRow("Selected cutoff", selected).classList.add("key-row");
    if (!viewingSelected) validationRow(`Candidate ${number(index + 1)}`, candidate);
    draw();
  }

  picker.addEventListener("input", showCandidate);
  byId("tuning-reset").addEventListener("click", () => {
    picker.value = selectedIndex + 1;
    showCandidate();
  });
  showCandidate();
  new ResizeObserver(draw).observe(chart);

  const { default: baseline, validation_selected: tuned } = testResults;
  const correct = ({ confusion: { true_positive, true_negative } }) => true_positive + true_negative;
  for (const [label, result] of [["Default cutoff", baseline], ["Selected cutoff", tuned]]) {
    tableRow("ensemble-real-grid", [
      label, `${correct(result)} / ${windows.length}`, percent(result.micro_f1), result.confusion.true_positive,
      `${result.confusion.false_positive} (${percent(result.false_positive_rate)})`,
    ]);
  }
  const fewerAlarms = baseline.confusion.false_positive - tuned.confusion.false_positive;
  const fewerFaults = baseline.confusion.true_positive - tuned.confusion.true_positive;
  byId("ensemble-tradeoff").textContent =
    `Tuning produced ${correct(tuned) - correct(baseline)} more correct decisions by avoiding ${fewerAlarms} false alarms while missing ${fewerFaults} additional fault windows.`;
}

function renderAblation({ variants, flagship, weights }) {
  const controls = byId("ablation-controls");
  const flagshipButton = byId("ablation-flagship");
  const findVariant = (choices) => variants.find((row) =>
    Object.entries(choices).every(([key, choice]) => row[key] === choice),
  );
  const flagshipVariant = findVariant(flagship);
  const settings = Object.keys(flagship);
  const weightFormat = new Intl.NumberFormat("en-US", { style: "percent", maximumFractionDigits: 1 });
  const signedCount = new Intl.NumberFormat("en-US", { signDisplay: "exceptZero" });
  const faults = windows.filter((window) => window.actual).length;
  const normal = windows.length - faults;
  const measures = [
    ["Correct decisions", (row) => `${percent(row.correct / windows.length)} (${row.correct}/${windows.length})`],
    ["Fault windows caught", (row) => `${percent(row.caught / faults)} (${row.caught}/${faults})`],
    ["False alarms", (row) => `${percent(row.falseAlarms / normal)} (${row.falseAlarms}/${normal})`],
  ];

  function updateResults() {
    const choices = new FormData(controls);
    const selected = findVariant({
      recent: choices.has("recent"),
      forecast: choices.has("forecast"),
      relationship: choices.get("relationship"),
      screened: choices.has("screened"),
    });
    flagshipButton.setAttribute("aria-pressed", selected === flagshipVariant);

    const forecast = selected.forecast ? weights.forecast : 0;
    const relationship = selected.relationship !== "none" ? weights.relationship : 0;
    const levels = 1 - forecast - relationship;
    const recent = selected.recent ? levels * weights.recent : 0;
    byId("ablation-mix").textContent = [
      [levels - recent, "full-window levels"], [recent, "last-30-second levels"],
      [forecast, "forecast"], [relationship, selected.relationship === "pca" ? "PCA reconstruction" : "cross-sensor ridge"],
    ].filter(([weight]) => weight > 0)
      .map(([weight, label]) => `${weightFormat.format(weight)} ${label}`).join(" · ");

    byId("ablation-metrics").replaceChildren();
    for (const [label, value] of measures) {
      tableRow("ablation-metrics", [label, value(selected)]);
    }
    byId("ablation-paired").replaceChildren();
    for (const other of variants.filter((row) => settings.filter((key) => row[key] !== selected[key]).length === 1)) {
      let label;
      if (other.forecast !== selected.forecast) label = other.forecast ? "Add forecast" : "Remove forecast";
      else if (other.relationship !== selected.relationship) label = `Relationship score → ${relationshipLabel[other.relationship]}`;
      else if (other.screened !== selected.screened) label = other.screened ? "Enable borderline check" : "Disable borderline check";
      else label = other.recent ? "Add last-30-second level score" : "Remove last-30-second level score";
      tableRow("ablation-paired", [
        label, ...["correct", "caught", "falseAlarms"].map((metric) => signedCount.format(other[metric] - selected[metric])),
      ]);
    }
    byId("ablation-status").textContent = `${selected.correct} of ${windows.length} correct, ${selected.caught} faults caught, and ${selected.falseAlarms} false alarms.`;
  }

  function setChoices(choices) {
    for (const [name, value] of Object.entries(choices)) {
      const control = controls.elements.namedItem(name);
      if (control.type === "checkbox") control.checked = value;
      else control.value = value;
    }
    updateResults();
  }

  controls.addEventListener("change", updateResults);
  flagshipButton.addEventListener("click", () => setChoices(flagship));
  setChoices(flagship);
}

function renderResearch() {
  const { ablation, timing, weightTrials, ensembleTuning } = benchmarkData.research;
  renderEnsembleTuning(ensembleTuning);
  renderAblation(ablation);
  renderWeightTrials(weightTrials, ablation.weights);
  for (const [name, median] of Object.entries(timing).sort((left, right) => left[1] - right[1])) {
    const model = models.find((model) => model.name === name);
    tableRow("timing-models", [nameOf(model), median.toFixed(3)]);
  }
}

function showView() {
  const hash = location.hash.slice(1);
  const target = byId(hash);
  const view = target?.closest(".reading-view")?.id ?? "benchmark";
  for (const link of document.querySelectorAll(".view-nav a")) {
    const id = link.hash.slice(1);
    byId(id).hidden = id !== view;
    if (id === view) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  }
  if (view !== "benchmark" && playTimer !== undefined) {
    stopReplay();
    showWindow(activeWindow);
  }
  if (hash === view) byId("explorer-nav").scrollIntoView();
  else if (target) target.scrollIntoView();
}

fillModelPickers();
renderIterations();
renderResearch();
window.addEventListener("hashchange", showView);
byId("controls").addEventListener("submit", (event) => {
  event.preventDefault();
  evaluate();
});
protocolPicker.addEventListener("change", evaluate);
mixPicker.addEventListener("change", evaluate);
recordingPicker.addEventListener("change", renderTimeline);
byId("play").addEventListener("click", play);
byId("outcome-filter").addEventListener("change", () => {
  tablePage = 0;
  renderTable();
});
byId("previous").addEventListener("click", () => { tablePage -= 1; renderTable(); });
byId("next").addEventListener("click", () => { tablePage += 1; renderTable(); });
evaluate();
showView();
