/* AI assistance: OpenAI Codex drafted the evaluation report interactions. */
"use strict";

const byId = (id) => document.getElementById(id);
const { windows, models } = benchmarkData;
const modelPicker = byId("model");
const recordingPicker = byId("recording");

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
    "The PCA, denoising autoencoder, LSTM and Transformer each produce a score. The ensemble divides each score by that model’s largest normal training score and averages the four with equal weights.",
    "A window alarms when its ensemble score exceeds the cutoff chosen on three validation wells. This run uses five other wells.",
  ],
  vargas: [
    "Isolation Forest fits randomized trees to summaries of the normal sensor windows.",
    "Unusual combinations of sensor readings tend to need fewer tree splits to isolate. The original notebook’s rule converts that score into an alarm.",
  ],
  fernandes: [
    "Local Outlier Factor summarizes each sensor window and learns what nearby normal windows look like.",
    "A window raises an alarm when its sensor summaries fall in a sparse neighborhood compared with nearby normal windows.",
  ],
};
const nameOf = (model) => ({ flagship: "Cross-sensor ridge", ensemble: "Four-model ensemble (tuned)" })[model.id] ?? model.name;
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

function fillModelPicker() {
  const groups = new Map();
  for (const model of models) {
    const label = model.study;
    if (!groups.has(label)) {
      const group = document.createElement("optgroup");
      group.label = label;
      groups.set(label, group);
      modelPicker.append(group);
    }
    groups.get(label).append(option(model.id, nameOf(model)));
  }
  modelPicker.value = "flagship";
}

function showArchitecture() {
  const model = models.find(({ id }) => id === modelPicker.value);
  const [fit, alarm] = architectures[model.id];
  byId("architecture-title").textContent = nameOf(model) + " architecture";
  byId("architecture-fit").textContent = fit;
  byId("architecture-alarm").textContent = alarm;
}

function measure(recordings) {
  const counts = { tp: 0, tn: 0, fp: 0, fn: 0 };
  let recordingAccuracy = 0;
  for (const recording of recordings.values()) {
    let correct = 0;
    for (const row of recording) {
      counts[row.outcome] += 1;
      correct += Number(row.actual === row.prediction);
    }
    recordingAccuracy += correct / recording.length;
  }
  const { tp, tn, fp, fn } = counts;
  return {
    ...counts, micro: divide(recordingAccuracy, recordings.size),
    recall: divide(tp, tp + fn), precision: divide(tp, tp + fp),
    fpr: divide(fp, fp + tn), f1: divide(2 * tp, 2 * tp + fp + fn),
  };
}

function renderMetrics(headline) {
  byId("metrics").replaceChildren(...headline.map(([label, value, caption]) => {
    const card = element("div", "", "panel metric");
    card.append(element("h3", label), element("strong", value), element("span", caption));
    return card;
  }));
}

function renderSummary() {
  const { prediction, rows, recordings, model } = run;
  const wells = new Set(rows.map(({ well }) => well)).size;
  byId("run-scope").textContent =
    `${nameOf(model)} · ${rows.length} test windows · ${recordings.size} recordings · ${wells} wells`;
  renderMetrics([
    ["Mean micro-F1", percent(prediction.micro), "Correct decisions per recording, averaged"],
    ["Fault recall", percent(prediction.recall), "Share of fault windows caught"],
    ["False-positive rate", percent(prediction.fpr), "Share of normal windows flagged"],
    ["Fault precision", percent(prediction.precision), "Share of alarms on fault windows"],
  ]);

  const matrix = byId("matrix");
  matrix.replaceChildren();
  for (const [label, outcomesForLabel] of [["Fault", ["tp", "fn"]], ["Normal", ["fp", "tn"]]]) {
    const row = matrix.insertRow();
    const heading = element("th", label);
    heading.scope = "row";
    row.append(heading);
    for (const key of outcomesForLabel) {
      const cell = row.insertCell();
      cell.className = ["tp", "tn"].includes(key) ? "hit" : "error";
      cell.append(element("strong", prediction[key]), element("span", outcomeLabels[key]));
    }
  }
  const details = element("tr", "", "matrix-note");
  const cell = details.insertCell();
  cell.colSpan = 3;
  cell.textContent = `Fault F1 ${percent(prediction.f1)}`;
  matrix.append(details);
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
  for (const [label, field] of [["Ground truth", "actual"], ["Selected model", "prediction"]]) {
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
      if (field === "prediction" && row.actual !== row.prediction) cell.classList.add("mismatch");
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
      row.actual ? "Fault" : "Normal", row.prediction ? "Alarm" : "Clear",
      outcomeLabels[row.outcome],
    ];
    for (const value of values) line.insertCell().textContent = value;
    if (["fp", "fn"].includes(row.outcome)) line.lastChild.className = "error-text";
  }
}

function benchmarkRows(model) {
  return windows.flatMap((window, index) => {
    if (model.predictions[index] === "-") return [];
    const prediction = Number(model.predictions[index]);
    return [{
      ...window, prediction,
      outcome: outcomeOf(window.actual, prediction),
    }];
  });
}

function evaluate() {
  const model = models.find(({ id }) => id === modelPicker.value);
  const rows = benchmarkRows(model);
  const recordings = Map.groupBy(rows, (row) => row.path);
  for (const recording of recordings.values()) {
    recording.sort((left, right) => left.offset - right.offset || left.sample - right.sample);
  }
  run = { model, rows, recordings, prediction: measure(recordings) };
  const previous = recordingPicker.value;
  recordingPicker.replaceChildren(...[...recordings.keys()].map((path) => option(
    path, `${path.split("/").at(-1).replace(".csv", "")} · event ${recordings.get(path)[0].event}`,
  )));
  if (recordings.has(previous)) recordingPicker.value = previous;
  tablePage = 0;
  renderSummary();
  renderTimeline();
  renderTable();
}

function renderIterations() {
  const { screenChanges, cutoffStudy, gpu } = benchmarkData.research;
  const current = gpu.models.flagship;
  tableRow("ridge-revisions", ["Remove the last-30 score and recheck screening",
    current.faults_caught + 216 - current.false_alarms,
    percent(current.micro_f1), current.faults_caught, current.false_alarms]).classList.add("key-row");
  const differences = screenChanges.map((row) =>
    `Window ${row.sample + 1} of ${row.instance_path.split("/").at(-1)} ended ${windowEndLabel(row.seconds_after_fault_onset).toLowerCase()}. Its normal label, base score (${row.base_ratio.toFixed(3)}) and shift ratio (${row.auxiliary_ratio.toFixed(3)}) explain why the screen cleared the alarm.`
  );
  byId("changed-window").textContent = differences.join(" ");
  const names = ["Ensemble · original cutoff", "Ensemble · validation-selected cutoff", "Earlier screened ridge on the same wells"];
  cutoffStudy.forEach(({ confusion, micro_f1 }, index) => {
    const { true_positive: caught, true_negative: cleared, false_positive: alarms } = confusion;
    tableRow("ensemble-revisions", [names[index], `${caught + cleared} / 108`, percent(micro_f1), caught, alarms]);
  });
}

function renderRelationshipWeights({ off, pca, cross_sensor_ridge: ridge }) {
  const result = (row) => `${row.correct.toLocaleString("en-US")} correct · ${row.false_alarms} false alarms`;
  tableRow("relationship-weight-grid", ["0% · Off", result(off)]).lastChild.colSpan = 2;
  for (const [index, row] of ridge.entries()) {
    tableRow("relationship-weight-grid", [`${Math.round(row.weight * 100)}%`, result(pca[index]), result(row)]);
  }
}

function tableRow(id, values) {
  const row = byId(id).insertRow();
  const header = element("th", values[0]);
  header.scope = "row";
  row.append(header);
  for (const value of values.slice(1)) row.insertCell().textContent = value;
  return row;
}

function renderTuning(screen) {
  for (const candidate of screen.candidates) {
    const row = tableRow("screen-grid", [
      candidate.band_log.toFixed(3), candidate.shift_ratio.toFixed(2) + "×",
      `${candidate.correct.toLocaleString("en-US")} (${percent(candidate.mean_micro_f1)})`,
      candidate.faults, candidate.false_alarms,
    ]);
    if (candidate.band_log === screen.selected.band_log && candidate.shift_ratio === screen.selected.shift_ratio) {
      row.classList.add("key-row");
      row.firstChild.append(element("span", "Selected", "selected-setting"));
    }
  }
}

function renderEnsembleTuning({ cutoff, tested, validationWindows, nearSelected }) {
  byId("tuning-count").textContent = tested;
  for (const candidate of nearSelected) {
    const row = tableRow("ensemble-grid", [
      candidate.cutoff.toFixed(3) + "×",
      `${candidate.true_positive + candidate.true_negative} / ${validationWindows}`,
      candidate.true_positive,
      candidate.false_positive,
    ]);
    if (candidate.cutoff === cutoff) {
      row.classList.add("key-row");
      row.firstChild.append(element("span", "Selected", "selected-setting"));
    }
  }
}

function renderAblation({ variants, flagship, weights }) {
  const controls = byId("ablation-controls");
  const flagshipButton = byId("ablation-flagship");
  const baseButton = byId("ablation-base");
  const base = { recent: false, forecast: false, relationship: "none", screened: false };
  const findVariant = (choices) => variants.find((row) =>
    Object.entries(choices).every(([key, choice]) => row[key] === choice),
  );
  const levelsOnly = findVariant(base);
  const flagshipVariant = findVariant(flagship);
  const weightFormat = new Intl.NumberFormat("en-US", { style: "percent", maximumFractionDigits: 1 });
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
    baseButton.setAttribute("aria-pressed", selected === levelsOnly);

    const forecast = selected.forecast ? weights.forecast : 0;
    const relationship = selected.relationship !== "none" ? weights.relationship : 0;
    const levels = 1 - forecast - relationship;
    const recent = selected.recent ? levels * weights.recent : 0;
    byId("ablation-mix").textContent = [
      [levels - recent, "full-window levels"], [recent, "last-30-second levels"],
      [forecast, "forecast"], [relationship, "sensor agreement"],
    ].filter(([weight]) => weight > 0)
      .map(([weight, label]) => `${weightFormat.format(weight)} ${label}`).join(" · ");

    byId("ablation-metrics").replaceChildren();
    for (const [label, value] of measures) {
      tableRow("ablation-metrics", [label, value(selected), value(levelsOnly)]);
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
  baseButton.addEventListener("click", () => setChoices(base));
  flagshipButton.addEventListener("click", () => setChoices(flagship));
  setChoices(flagship);
}

function renderResearch() {
  const { screen, ablation, timing, relationshipWeights, ensembleTuning } = benchmarkData.research;
  renderEnsembleTuning(ensembleTuning);
  renderTuning(screen);
  renderAblation(ablation);
  renderRelationshipWeights(relationshipWeights);
  for (const [name, median] of Object.entries(timing).sort((left, right) => left[1] - right[1])) {
    const model = models.find((model) => model.name === name);
    const label = model.id === "ensemble" ? name + " (original cutoff)" : nameOf(model);
    tableRow("timing-models", [label, median.toFixed(3)]);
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
  const disclosure = target?.closest("details");
  if (disclosure) disclosure.open = true;
  if (hash === view) byId("explorer-nav").scrollIntoView();
  else if (target) target.scrollIntoView();
}

fillModelPicker();
showArchitecture();
renderIterations();
renderResearch();
modelPicker.addEventListener("change", showArchitecture);
window.addEventListener("hashchange", showView);
byId("controls").addEventListener("submit", (event) => {
  event.preventDefault();
  evaluate();
});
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
