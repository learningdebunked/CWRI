const summaryPath = "../results/analysis_summary.json";
const featurePath = "../results/feature_importance.csv";
const interventionPath = "../results/intervention_effects.csv";

const state = {
  summary: null,
  features: [],
  interventions: [],
};

const formatNumber = (value, digits = 3) => {
  if (value === null || value === undefined || Number.isNaN(value)) return "--";
  return Number(value).toFixed(digits);
};

const formatPercent = (value, digits = 1) => {
  if (value === null || value === undefined || Number.isNaN(value)) return "--";
  return `${(Number(value) * 100).toFixed(digits)}%`;
};

const formatDateTime = (value) => {
  if (!value) return "--";
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return value;
  return date.toLocaleString();
};

const parseCSV = (text) => {
  if (!text) return [];
  const [headerLine, ...lines] = text.trim().split("\n");
  if (!headerLine) return [];
  const headers = headerLine.split(",").map((h) => h.trim());
  return lines
    .filter(Boolean)
    .map((line) => {
      const values = line.split(",");
      return headers.reduce((acc, header, idx) => {
        acc[header] = values[idx];
        return acc;
      }, {});
    });
};

const setText = (id, value) => {
  const el = document.getElementById(id);
  if (el) el.textContent = value;
};

const setStatus = (message) => {
  const el = document.getElementById("load-status");
  if (el) el.textContent = message;
};

const setApiStatus = (message, ok) => {
  const el = document.getElementById("api-status");
  if (!el) return;
  el.textContent = message;
  el.classList.remove("ok", "fail");
  if (ok === true) el.classList.add("ok");
  if (ok === false) el.classList.add("fail");
};

const renderBars = (containerId, rows, valueKey, labelKey, maxItems = 5) => {
  const container = document.getElementById(containerId);
  if (!container) return;
  container.innerHTML = "";

  if (!rows || rows.length === 0) {
    container.innerHTML = "<div class=\"card-note\">No data loaded.</div>";
    return;
  }

  const topRows = rows.slice(0, maxItems);
  const maxValue = Math.max(...topRows.map((row) => Number(row[valueKey]) || 0), 1);

  topRows.forEach((row) => {
    const value = Number(row[valueKey]) || 0;
    const percent = (value / maxValue) * 100;

    const bar = document.createElement("div");
    bar.className = "bar";
    bar.innerHTML = `
      <div class="bar-label">
        <span>${row[labelKey]}</span>
        <span>${formatNumber(value, 4)}</span>
      </div>
      <div class="bar-track">
        <div class="bar-fill" style="width: ${percent}%;"></div>
      </div>
    `;
    container.appendChild(bar);
  });
};

const renderHypotheses = (data) => {
  const container = document.getElementById("hypotheses");
  if (!container || !data) return;
  container.innerHTML = "";

  Object.entries(data).forEach(([key, value]) => {
    const card = document.createElement("div");
    card.className = "hypothesis";
    card.innerHTML = `
      <strong>${key}</strong>
      <span>${value.conclusion || ""}</span>
    `;
    container.appendChild(card);
  });
};

const renderInterventions = (rows) => {
  const container = document.getElementById("interventions");
  if (!container) return;
  container.innerHTML = "";

  if (!rows || rows.length === 0) {
    container.innerHTML = "<div class=\"card-note\">No intervention data loaded.</div>";
    return;
  }

  const header = document.createElement("div");
  header.className = "table-row header";
  header.innerHTML = `
    <div>Intervention</div>
    <div>ARR</div>
    <div>RRR</div>
  `;
  container.appendChild(header);

  rows.slice(0, 6).forEach((row) => {
    const div = document.createElement("div");
    div.className = "table-row";
    div.innerHTML = `
      <div>${row.intervention}</div>
      <div>${formatNumber(row.absolute_risk_reduction, 4)}</div>
      <div>${formatPercent(row.relative_risk_reduction, 2)}</div>
    `;
    container.appendChild(div);
  });
};

const renderAucBars = (summary) => {
  const container = document.getElementById("auc-bars");
  if (!container) return;
  container.innerHTML = "";

  if (!summary) {
    container.innerHTML = "<div class=\"card-note\">No summary loaded.</div>";
    return;
  }

  const rows = [
    { label: "XGBoost", value: summary.xgboost_auc },
    { label: "Differential Privacy", value: summary.dp_model_auc },
    { label: "Federated Learning", value: summary.federated_auc },
    { label: "Cross-Validation Mean", value: summary.cv_auc_mean },
  ];

  const maxValue = Math.max(...rows.map((r) => Number(r.value) || 0), 1);

  rows.forEach((row) => {
    const percent = ((Number(row.value) || 0) / maxValue) * 100;
    const bar = document.createElement("div");
    bar.className = "bar";
    bar.innerHTML = `
      <div class="bar-label">
        <span>${row.label}</span>
        <span>${formatNumber(row.value, 3)}</span>
      </div>
      <div class="bar-track">
        <div class="bar-fill" style="width: ${percent}%;"></div>
      </div>
    `;
    container.appendChild(bar);
  });
};

const applySummary = (summary) => {
  if (!summary) return;
  setText("timestamp", formatDateTime(summary.timestamp));
  setText("sample-count", summary.n_samples);
  setText("feature-count", summary.n_features);
  setText("cvd-prevalence", formatPercent(summary.cvd_prevalence, 2));
  setText("xgb-auc", formatNumber(summary.xgboost_auc, 3));
  setText("dp-auc", formatNumber(summary.dp_model_auc, 3));
  setText("fl-auc", formatNumber(summary.federated_auc, 3));
  setText("cv-auc", formatNumber(summary.cv_auc_mean, 3));
  renderAucBars(summary);
  renderHypotheses(summary.hypothesis_results);
};

const applyFeatures = (features) => {
  renderBars("feature-importance", features || [], "importance", "feature", 8);
};

const applyInterventions = (interventions) => {
  renderInterventions(interventions || []);
};

const loadDataFromResults = async () => {
  try {
    const [summaryRes, featureRes, interventionRes] = await Promise.all([
      fetch(summaryPath),
      fetch(featurePath),
      fetch(interventionPath),
    ]);

    if (!summaryRes.ok) throw new Error("Failed to load analysis summary.");

    const summary = await summaryRes.json();
    const featureText = featureRes.ok ? await featureRes.text() : "";
    const interventionText = interventionRes.ok ? await interventionRes.text() : "";

    state.summary = summary;
    state.features = featureText ? parseCSV(featureText) : [];
    state.interventions = interventionText ? parseCSV(interventionText) : [];

    applySummary(state.summary);
    applyFeatures(state.features);
    applyInterventions(state.interventions);
    setStatus("Loaded from /results.");
  } catch (error) {
    console.error(error);
    setStatus("Unable to load results (run with a local server).");
  }
};

const readFileText = (file) =>
  new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result);
    reader.onerror = () => reject(reader.error);
    reader.readAsText(file);
  });

const handleSummaryUpload = async (file) => {
  if (!file) return;
  const text = await readFileText(file);
  state.summary = JSON.parse(text);
  applySummary(state.summary);
  setStatus(`Loaded ${file.name}. Uploading to server...`);
  await uploadToServer({ summary: file });
  setStatus(`Loaded ${file.name} and uploaded.`);
};

const handleFeatureUpload = async (file) => {
  if (!file) return;
  const text = await readFileText(file);
  state.features = parseCSV(text);
  applyFeatures(state.features);
  setStatus(`Loaded ${file.name}. Uploading to server...`);
  await uploadToServer({ feature_importance: file });
  setStatus(`Loaded ${file.name} and uploaded.`);
};

const handleInterventionUpload = async (file) => {
  if (!file) return;
  const text = await readFileText(file);
  state.interventions = parseCSV(text);
  applyInterventions(state.interventions);
  setStatus(`Loaded ${file.name}. Uploading to server...`);
  await uploadToServer({ intervention_effects: file });
  setStatus(`Loaded ${file.name} and uploaded.`);
};

const uploadToServer = async (files = {}) => {
  const form = new FormData();
  if (files.summary) form.append("summary", files.summary);
  if (files.feature_importance) form.append("feature_importance", files.feature_importance);
  if (files.intervention_effects) form.append("intervention_effects", files.intervention_effects);

  if ([...form.keys()].length === 0) return;

  try {
    const response = await fetch("/api/upload", {
      method: "POST",
      body: form,
    });
    if (!response.ok) throw new Error("Upload failed");
  } catch (error) {
    console.error(error);
    setStatus("Upload failed. Is the API server running?");
  }
};

const runAnalysis = async () => {
  try {
    setStatus("Running analysis on server...");
    const response = await fetch("/api/run-analysis", { method: "POST" });
    const payload = await response.json().catch(() => ({}));
    if (!response.ok) {
      const detail = payload?.error || payload?.message || "Analysis failed";
      const excerpt = payload?.log_excerpt ? ` ${payload.log_excerpt}` : "";
      setStatus(`${detail}.${excerpt}`);
      return;
    }
    setStatus("Analysis complete. Reloading /results...");
    await loadDataFromResults();
  } catch (error) {
    console.error(error);
    setStatus("Analysis failed. Check server logs or API status.");
  }
};

const checkApiHealth = async () => {
  try {
    const res = await fetch("/api/health");
    if (!res.ok) throw new Error("API unavailable");
    setApiStatus("API: online", true);
  } catch (error) {
    setApiStatus("API: offline (start server)", false);
  }
};

const wireUploadInputs = () => {
  const summaryInput = document.getElementById("summary-upload");
  const featureInput = document.getElementById("feature-upload");
  const interventionInput = document.getElementById("intervention-upload");

  summaryInput?.addEventListener("change", (event) => {
    const file = event.target.files?.[0];
    handleSummaryUpload(file).catch((err) => {
      console.error(err);
      setStatus("Failed to load summary JSON.");
    });
  });

  featureInput?.addEventListener("change", (event) => {
    const file = event.target.files?.[0];
    handleFeatureUpload(file).catch((err) => {
      console.error(err);
      setStatus("Failed to load feature CSV.");
    });
  });

  interventionInput?.addEventListener("change", (event) => {
    const file = event.target.files?.[0];
    handleInterventionUpload(file).catch((err) => {
      console.error(err);
      setStatus("Failed to load intervention CSV.");
    });
  });

  document.getElementById("load-results")?.addEventListener("click", () => {
    loadDataFromResults();
  });

  document.getElementById("clear-uploads")?.addEventListener("click", () => {
    if (summaryInput) summaryInput.value = "";
    if (featureInput) featureInput.value = "";
    if (interventionInput) interventionInput.value = "";
    setStatus("Uploads cleared. Reloading /results.");
    loadDataFromResults();
  });

  document.getElementById("run-analysis")?.addEventListener("click", () => {
    runAnalysis();
  });
};

wireUploadInputs();
checkApiHealth();
loadDataFromResults();
