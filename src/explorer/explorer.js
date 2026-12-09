/* AI assistance: OpenAI Codex drafted the evaluation report interactions. */
"use strict";

const byId = (id) => document.getElementById(id);
const { windows, models } = benchmarkData;
const modelPicker = byId("model");
const paperPicker = byId("paper-model");
const protocolPicker = byId("fitting-protocol");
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
  for (const model of models) {
    const picker = model.study === "Published models" ? paperPicker : modelPicker;
    picker.append(option(model.id, nameOf(model)));
  }
  modelPicker.value = "flagship";
  paperPicker.value = "vargas";
}

function showArchitecture(model) {
  const [fit, alarm] = architectures[model.id];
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
  for (const [label, alarm, clear] of [["Fault", "tp", "fn"], ["Normal", "fp", "tn"]]) {
    const row = matrix.insertRow();
    const heading = element("th", label);
    heading.scope = "row";
    heading.append(element("span", `${metrics[alarm] + metrics[clear]} windows`, "matrix-total"));
    row.append(heading);
    for (const key of [alarm, clear]) {
      const cell = row.insertCell();
      cell.className = ["tp", "tn"].includes(key) ? "hit" : "error";
      cell.append(element("strong", metrics[key]), element("span", outcomeLabels[key]));
    }
  }
}

function renderProtocol() {
  const { affectedWindows, affectedFaultWindows, affectedRecordings, mostSharedReadings } = benchmarkData.overlap;
  const normalWindows = affectedWindows - affectedFaultWindows;
  const setup = "Each detector studies nine healthy windows from a recording, then judges 12 other windows from that same recording, six normal and six faulty (432 across all 36 recordings).";
  const fitting = protocolPicker.value === "separated"
    ? ` In the ${affectedRecordings} recordings where the published windows overlapped, the healthy windows are moved earlier, so no test window shares a reading with what the detector studied.`
    : ` This is the setup released with the Vargas and Fernandes papers, and their published results keep its overlap: ${normalWindows} normal test windows across ${affectedRecordings} recordings partly repeat readings the detector already studied (up to ${mostSharedReadings} of 180), which tends to make false alarms on them less likely. Every detector here uses these same windows so the comparison is like for like. Choose Overlap removed to rerun without the overlap.`;
  byId("protocol-title").textContent = `How it was fit and tested · ${run.protocol}`;
  byId("protocol-fit").textContent = setup + fitting;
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

function benchmarkRows(projectPredictions, paperPredictions) {
  return windows.map((window, index) => {
    const prediction = Number(projectPredictions[index]);
    return {
      ...window, prediction, paperPrediction: Number(paperPredictions[index]),
      outcome: outcomeOf(window.actual, prediction),
    };
  });
}

function evaluate() {
  const model = models.find(({ id }) => id === modelPicker.value);
  const paper = models.find(({ id }) => id === paperPicker.value);
  const field = protocolPicker.value === "separated" ? "separatedPredictions" : "predictions";
  const rows = benchmarkRows(model[field], paper[field]);
  const recordings = Map.groupBy(rows, (row) => row.path);
  for (const recording of recordings.values()) {
    recording.sort((left, right) => left.offset - right.offset || left.sample - right.sample);
  }
  run = {
    model, paper, rows, recordings, protocol: protocolPicker.selectedOptions[0].textContent,
    projectMetrics: measure(recordings, "prediction"),
    paperMetrics: measure(recordings, "paperPrediction"),
  };
  const previous = recordingPicker.value;
  recordingPicker.replaceChildren(...[...recordings.keys()].map((path) => option(
    path, `${path.split("/").at(-1).replace(".csv", "")} · event ${recordings.get(path)[0].event}`,
  )));
  if (recordings.has(previous)) recordingPicker.value = previous;
  tablePage = 0;
  renderProtocol();
  showArchitecture(model);
  renderSummary();
  renderTimeline();
  renderTable();
}

function renderIterations() {
  const { gpu, revisions } = benchmarkData.research;
  const current = gpu.models.flagship;
  const normalWindows = windows.filter((window) => !window.actual).length;
  const finalRevision = {
    description: "Revision 3 · Keep only what the ablation supported",
    correct: current.faults_caught + normalWindows - current.false_alarms,
    microF1: current.micro_f1,
    faultsCaught: current.faults_caught,
    falseAlarms: current.false_alarms,
  };
  const settings = [
    ["Starting model", "30%", "PCA (5%)", "Off", "Off"],
    ["Revision 1", "15%", "PCA (5%)", "12%", "Off"],
    ["Revision 2", "15%", "Ridge (5%)", "12%", "1.25× shift"],
    ["Revision 3 · Flagship", "15%", "Ridge (5%)", "Off", "1.50× shift"],
  ];
  [...revisions, finalRevision].forEach((revision, index) => {
    const history = tableRow("ridge-revisions", [
      revision.description, revision.correct, percent(revision.microF1), revision.faultsCaught, revision.falseAlarms,
    ]);
    const ablation = tableRow("ablation-revisions", [
      ...settings[index], revision.correct, revision.faultsCaught, revision.falseAlarms,
    ]);
    if (revision === finalRevision) {
      history.classList.add("key-row");
      ablation.classList.add("key-row");
    }
  });
}

const relationshipLabel = {
  none: "Off", pca: "PCA", cross_sensor: "Cross-sensor ridge",
};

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
  validationWindows, recordings, normalWindows, validationCandidates, testCandidates, originalIndex, selectedIndex,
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
    + (winnerCount > 1 ? " Among candidates tied for accuracy, it raised the fewest false alarms." : "")
    + " The cutoff was chosen on validation accuracy alone and frozen before the real test windows were scored. Real-test results for other candidates are shown for comparison only.";
  byId("tuning-original-key").textContent = `Default cutoff (1×, candidate ${number(originalIndex + 1)})`;
  byId("tuning-selected-key").textContent = `Selected cutoff (${selectedMultiplier.toFixed(2)}×, candidate ${number(selectedIndex + 1)})`;
  const picker = byId("tuning-candidate");
  const chart = byId("tuning-chart");
  const draw = () => drawCutoffSweep(chart, validationCandidates, normalWindows, originalIndex, selectedIndex, Number(picker.value) - 1);
  picker.max = count;
  picker.value = selectedIndex + 1;

  const testWindows = windows.length;
  const testNormal = windows.filter((window) => !window.actual).length;
  const pairOf = ({ confusion: { true_positive, false_positive } }) => [true_positive, false_positive];
  const accuracyCell = (correct, total) => `${number(correct)} / ${number(total)} (${percent(correct / total)})`;

  function cutoffRow(label, validationCounts, testCounts) {
    const [caught, falseAlarms] = validationCounts;
    const [testCaught, testFalseAlarms] = testCounts;
    return tableRow("ensemble-grid", [
      label,
      accuracyCell(correctValidation(validationCounts), validationWindows), number(caught), number(falseAlarms),
      accuracyCell(testCaught + testNormal - testFalseAlarms, testWindows), number(testCaught), number(testFalseAlarms),
    ]);
  }

  function showCandidate() {
    const index = Number(picker.value) - 1;
    const candidate = validationCandidates[index];
    const viewingSelected = index === selectedIndex;
    const accuracy = percent(correctValidation(candidate) / validationWindows);
    const indexLabel = `Candidate ${number(index + 1)} of ${number(count)} · ${accuracy} validation accuracy`;
    const status = viewingSelected ? `${indexLabel} · Selected cutoff` : indexLabel;
    byId("tuning-candidate-status").textContent = status;
    picker.setAttribute("aria-valuetext", status);
    byId("ensemble-grid").replaceChildren();
    cutoffRow("Default cutoff", validationCandidates[originalIndex], pairOf(testResults.default));
    cutoffRow("Selected cutoff (best validation)", selected, pairOf(testResults.validation_selected)).classList.add("key-row");
    if (!viewingSelected && index !== originalIndex) cutoffRow(`Candidate ${number(index + 1)}`, candidate, testCandidates[index]);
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
  const fewerAlarms = baseline.confusion.false_positive - tuned.confusion.false_positive;
  const fewerFaults = baseline.confusion.true_positive - tuned.confusion.true_positive;
  byId("ensemble-tradeoff").textContent =
    `Tuning produced ${correct(tuned) - correct(baseline)} more correct decisions by avoiding ${fewerAlarms} false alarms while missing ${fewerFaults} additional fault windows.`;
}

function renderWeights({ sensitivity, falseAlarmBudget }, { weights: deployed, variants, flagship }) {
  const number = (value) => value.toLocaleString("en-US");
  const pct = (weight) => `${Math.round(weight * 100)}%`;
  byId("weight-budget").textContent = number(falseAlarmBudget);
  const find = (forecast, relationship, weight) => sensitivity.find((row) =>
    row.forecast_weight === forecast && row.relationship === relationship && row.relationship_weight === weight);

  function sweep(id, columns, isChosen) {
    const table = byId(id);
    const head = table.createTHead().insertRow();
    head.append(element("th", "Setting"));
    const rows = [["Correct / 5,112", "correct"], ["Faults caught / 2,556", "faults_caught"], ["False alarms / 2,556", "false_alarms"]];
    for (const [label] of columns) {
      const cell = element("th", label);
      cell.scope = "col";
      head.append(cell);
    }
    const body = table.createTBody();
    for (const [label, key] of rows) {
      const row = body.insertRow();
      const header = element("th", label);
      header.scope = "row";
      row.append(header);
      for (const [, result] of columns) {
        const cell = row.insertCell();
        cell.textContent = number(result[key]) + (key === "false_alarms" && result.false_alarms > falseAlarmBudget ? " (over budget)" : "");
      }
    }
    columns.forEach(([, result], index) => {
      if (!isChosen(result)) return;
      for (const row of table.rows) row.cells[index + 1].classList.add("chosen");
    });
  }

  const forecastColumns = [0, 0.05, 0.15, 0.3].map((weight) => [pct(weight), find(weight, "cross_sensor", deployed.relationship)]);
  sweep("forecast-sweep", forecastColumns, (row) => row.forecast_weight === deployed.forecast);
  const [none, , chosen, heavy] = forecastColumns.map(([, row]) => row);
  const pick = (choices) => variants.find((row) => Object.entries(choices).every(([key, value]) => row[key] === value));
  const realExtraAlarms = pick({ ...flagship, forecast: false }).falseAlarms - pick(flagship).falseAlarms;
  byId("forecast-verdict").textContent = `More forecast weight cuts false alarms from ${number(none.false_alarms)} to ${number(chosen.false_alarms)}. `
    + `Below 15% the detector goes over the false-alarm budget, and 30% adds nothing (${number(heavy.correct)} vs. ${number(chosen.correct)} correct). `
    + `This is the one weight that clearly matters, and the ablation agrees: removing the forecast adds ${number(realExtraAlarms)} false alarms on the real windows.`;

  const relationshipColumns = [
    ["Off", find(deployed.forecast, "none", 0)],
    ...[0.05, 0.15, 0.3].map((weight) => [`Ridge ${pct(weight)}`, find(deployed.forecast, "cross_sensor", weight)]),
    ["PCA 5%", find(deployed.forecast, "pca", 0.05)],
  ];
  sweep("relationship-sweep", relationshipColumns, (row) => row.relationship === "cross_sensor" && row.relationship_weight === deployed.relationship);
  const correct = relationshipColumns.map(([, row]) => row.correct);
  byId("relationship-verdict").textContent = `Every setting lands within ${number(Math.max(...correct) - Math.min(...correct))} correct decisions of the others, so this weight has no measurable effect. `
    + "By the tie rule alone, turning the branch off would win. We keep it at the smallest tested weight anyway, because ridge reports which sensor disagrees with the others, and that costs nothing in accuracy.";
}

function renderAblation({ variants, flagship, weights }) {
  const controls = byId("ablation-controls");
  const flagshipButton = byId("ablation-flagship");
  const findVariant = (choices) => variants.find((row) =>
    Object.entries(choices).every(([key, choice]) => row[key] === choice),
  );
  const flagshipVariant = findVariant(flagship);
  const weightFormat = new Intl.NumberFormat("en-US", { style: "percent", maximumFractionDigits: 1 });
  const faults = windows.filter((window) => window.actual).length;
  const normal = windows.length - faults;
  const measures = [
    ["Correct decisions", (row) => `${percent(row.correct / windows.length)} (${row.correct}/${windows.length})`],
    ["Fault windows caught", (row) => `${percent(row.caught / faults)} (${row.caught}/${faults})`],
    ["False alarms", (row) => `${percent(row.falseAlarms / normal)} (${row.falseAlarms}/${normal})`],
  ];

  let highlightRow = () => {};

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
      tableRow("ablation-metrics", [label, value(selected), value(flagshipVariant)]);
    }
    highlightRow(selected);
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

  // Plain-language findings: change one choice at a time from the flagship.
  const withChange = (key, value) => findVariant({ ...flagship, [key]: value });
  const delta = (row, metric) => row[metric] - flagshipVariant[metric];
  const plural = (count, word) => `${count} ${word}${count === 1 ? "" : "s"}`;
  const forecastOff = withChange("forecast", false);
  const screenOff = withChange("screened", false);
  const recentOn = withChange("recent", true);
  const relationshipNeutral = ["none", "pca"].every((value) =>
    ["correct", "caught", "falseAlarms"].every((metric) => delta(withChange("relationship", value), metric) === 0));
  const findings = [
    `<strong>Forecast branch matters most.</strong> Removing it costs ${plural(-delta(forecastOff, "correct"), "correct decision")}: ${plural(delta(forecastOff, "falseAlarms"), "more false alarm")} for ${plural(delta(forecastOff, "caught"), "more fault")} caught.`,
    `<strong>Borderline check helps a little.</strong> Turning it off adds ${plural(delta(screenOff, "falseAlarms"), "false alarm")}.`,
    `<strong>Last-30-second score hurts.</strong> Adding it misses ${plural(-delta(recentOn, "caught"), "more fault")}, so the flagship leaves it out.`,
    relationshipNeutral
      ? "<strong>Relationship branch is neutral here.</strong> Ridge, PCA, or no relationship check give the same totals. Ridge is kept because it reports each sensor's prediction error."
      : "<strong>Relationship branch changes the totals.</strong> Compare the rows below.",
  ];
  byId("ablation-findings").innerHTML = findings.map((text) => `<li>${text}</li>`).join("");

  // Every combination, most correct first; clicking a row loads it into the controls.
  const onOff = (value) => (value ? "On" : "Off");
  const ordered = [...variants].sort((left, right) => right.correct - left.correct || left.falseAlarms - right.falseAlarms
    || (right === flagshipVariant) - (left === flagshipVariant));
  const rowOf = new Map();
  for (const variant of ordered) {
    const row = tableRow("ablation-all", [
      onOff(variant.forecast), relationshipLabel[variant.relationship], onOff(variant.screened), onOff(variant.recent),
      variant.correct, variant.caught, variant.falseAlarms,
    ]);
    if (variant === flagshipVariant) row.classList.add("key-row");
    row.tabIndex = 0;
    row.title = "Load this combination";
    const load = () => {
      setChoices({ recent: variant.recent, forecast: variant.forecast, relationship: variant.relationship, screened: variant.screened });
      controls.scrollIntoView({ behavior: "smooth", block: "nearest" });
    };
    row.addEventListener("click", load);
    row.addEventListener("keydown", (event) => {
      if (event.key === "Enter" || event.key === " ") { event.preventDefault(); load(); }
    });
    rowOf.set(variant, row);
  }
  highlightRow = (selected) => {
    for (const [variant, row] of rowOf) row.classList.toggle("selected-row", variant === selected);
  };

  controls.addEventListener("change", updateResults);
  flagshipButton.addEventListener("click", () => setChoices(flagship));
  setChoices(flagship);
}

function renderResearch() {
  const { ablation, timing, ensembleTuning } = benchmarkData.research;
  renderEnsembleTuning(ensembleTuning);
  renderAblation(ablation);
  renderWeights(benchmarkData.research.weightTrials, ablation);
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
