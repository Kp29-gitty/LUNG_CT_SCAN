import { useCallback, useEffect, useState } from "react";
import {
  Activity,
  AlertCircle,
  BarChart3,
  Brain,
  CheckCircle2,
  Clock3,
  FileText,
  Image as ImageIcon,
  LoaderCircle,
  ScanLine,
  ShieldCheck,
  Upload,
} from "lucide-react";
import "./App.css";

const API_BASE = "http://127.0.0.1:8000";

function StatCard({ icon: Icon, label, value, detail, tone = "blue" }) {
  return (
    <article className={`stat-card stat-${tone}`}>
      <div className="stat-card-top">
        <span className="stat-icon"><Icon size={20} /></span>
        <span className="stat-detail">{detail}</span>
      </div>
      <p className="stat-label">{label}</p>
      <strong className="stat-value">{value}</strong>
    </article>
  );
}

function PredictionBadge({ prediction }) {
  const normal = String(prediction || "").toUpperCase() === "NORMAL";
  return (
    <span className={`prediction-badge ${normal ? "badge-normal" : "badge-abnormal"}`}>
      <span className="badge-dot" />
      {prediction || "Unknown"}
    </span>
  );
}

function App() {
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState("");
  const [result, setResult] = useState(null);

  const [files, setFiles] = useState([]);
  const [previews, setPreviews] = useState([]);
  const [results, setResults] = useState([]);
  const [loading, setLoading] = useState(false);
  const [history, setHistory] = useState([]);
  const [dashboard, setDashboard] = useState(null);
  const [error, setError] = useState("");
  const [apiOnline, setApiOnline] = useState(false);
  const [dragActive, setDragActive] = useState(false);

  const refreshData = useCallback(async () => {
    try {
      const [historyResponse, dashboardResponse, healthResponse] = await Promise.all([
        fetch(`${API_BASE}/history`),
        fetch(`${API_BASE}/dashboard`),
        fetch(`${API_BASE}/health`),
      ]);
      if (!historyResponse.ok || !dashboardResponse.ok || !healthResponse.ok) {
        throw new Error("The backend returned an error.");
      }
      const historyData = await historyResponse.json();
      const dashboardData = await dashboardResponse.json();
      const healthData = await healthResponse.json();
      setHistory(Array.isArray(historyData.history) ? historyData.history.slice(0, 5) : []);
      setDashboard(dashboardData);
      setApiOnline(Boolean(healthData.model_loaded));
    } catch (fetchError) {
      console.error("Could not refresh LungScan AI data:", fetchError);
      setApiOnline(false);
    }
  }, []);

  useEffect(() => {
    refreshData();
  }, [refreshData]);

  useEffect(() => {
  return () => {
    previews.forEach((url) => URL.revokeObjectURL(url));
  };
}, [previews]);



  const selectImages = (selectedFiles) => {
    const selected = Array.from(selectedFiles || []);

    if (selected.length < 1 || selected.length > 5) {
      setError("Please select between 1 and 5 images.");
      return;
    }

    const validTypes = ["image/jpeg", "image/png", "image/jpg"];

    for (const image of selected) {
      if (!validTypes.includes(image.type)) {
        setError(`${image.name}: please select a JPG or PNG image.`);
        return;
      }

      if (image.size > 15 * 1024 * 1024) {
        setError(`${image.name}: maximum file size is 15 MB.`);
        return;
      }
    }

    // Revoke previous object URLs.
    previews.forEach((url) => URL.revokeObjectURL(url));

    setFiles(selected);
    setPreviews(selected.map((image) => URL.createObjectURL(image)));
    setResults([]);
    setError("");
  };

  const handleFileChange = (event) => {
    selectImages(event.target.files);
    event.target.value = "";
  };

  const handleDrop = (event) => {
    event.preventDefault();
    setDragActive(false);
    selectImages(event.dataTransfer.files);
  };

  const analyzeScan = async () => {
    if (!files.length) {
      setError("Please select at least one CT scan image.");
      return;
    }

    setLoading(true);
    setError("");
    setResults([]);

    try {
      const formData = new FormData();

      files.forEach((image) => {
        formData.append("files", image);
      });

      const response = await fetch(`${API_BASE}/predict-batch`, {
        method: "POST",
        body: formData,
      });

      const data = await response.json();

      if (!response.ok) {
        throw new Error(data.detail || "Batch analysis failed.");
      }

      setResults(data.results || []);
      await refreshData();
    } catch (requestError) {
      console.error(requestError);
      setError(
        requestError.message || "Unable to connect to the backend."
      );
    } finally {
      // Loader disappears only after the batch request finishes.
      setLoading(false);
    }
  };

  const resetAnalysis = () => {
    previews.forEach((url) => URL.revokeObjectURL(url));

    setFiles([]);
    setPreviews([]);
    setResults([]);
    setError("");
  };











  const retainedCount = dashboard?.retained_scans ?? history.length;
  const normalCount = dashboard?.normal_count ?? history.filter((item) => item.prediction === "NORMAL").length;
  const abnormalCount = dashboard?.abnormal_count ?? history.filter((item) => item.prediction === "ABNORMAL").length;
  const totalForChart = normalCount + abnormalCount;
  const normalPercent = totalForChart ? (normalCount / totalForChart) * 100 : 0;
  const abnormalPercent = totalForChart ? (abnormalCount / totalForChart) * 100 : 0;

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand-lockup">
          <div className="brand-mark"><Activity size={23} /></div>
          <div>
            <h1>LungScan <span>AI</span></h1>
            <p>AI-assisted CT scan analysis</p>
          </div>
        </div>
        <div className={`system-status ${apiOnline ? "online" : "offline"}`}>
          <span className="status-light" />
          {apiOnline ? "AI System Online" : "Backend Offline"}
        </div>
      </header>

      <main className="page-container">
        <section className="hero-section">
          <div className="hero-icon"><Brain size={31} /></div>
          <div className="eyebrow">CBAM · RESNET · EXPLAINABLE AI</div>
          <h2>Lung CT Scan Analysis</h2>
          <p>Upload a CT scan image to explore the model prediction and its Grad-CAM visual explanation.</p>
        </section>

        <section className="dashboard-section" aria-labelledby="dashboard-title">
          <div className="section-heading dashboard-heading">
            <div>
              <span className="section-kicker">AT A GLANCE</span>
              <h2 id="dashboard-title">AI Analytics Dashboard</h2>
              <p>Insights from your five most recent retained scans.</p>
            </div>
            <div className="dashboard-chip"><BarChart3 size={16} /> Recent scan insights</div>
          </div>

          <div className="stats-grid">
            <StatCard icon={ScanLine} label="Recent scans" value={`${retainedCount}/5`} detail="Retention limit" tone="blue" />
            <StatCard icon={CheckCircle2} label="Normal results" value={normalCount} detail={`${totalForChart ? Math.round(normalPercent) : 0}% of retained`} tone="green" />
            <StatCard icon={AlertCircle} label="Abnormal results" value={abnormalCount} detail={`${totalForChart ? Math.round(abnormalPercent) : 0}% of retained`} tone="rose" />
            <StatCard icon={Clock3} label="Latest confidence" value={dashboard?.latest_confidence != null ? `${Number(dashboard.latest_confidence).toFixed(2)}%` : "—"} detail={dashboard?.latest_prediction || "No scans yet"} tone="violet" />
          </div>

          <div className="distribution-card">
            <div className="distribution-copy">
              <div className="distribution-icon"><BarChart3 size={19} /></div>
              <div>
                <h3>Prediction distribution</h3>
                <p>Breakdown of model outputs among the retained scans.</p>
              </div>
            </div>
            <div className="distribution-visual" role="img" aria-label={`${normalCount} normal and ${abnormalCount} abnormal results`}>
              <div className="distribution-track">
                <div className="distribution-normal" style={{ width: `${normalPercent}%` }} />
                <div className="distribution-abnormal" style={{ width: `${abnormalPercent}%` }} />
              </div>
              <div className="distribution-legend">
                <span><i className="legend-dot normal-dot" /> Normal <strong>{normalCount}</strong></span>
                <span><i className="legend-dot abnormal-dot" /> Abnormal <strong>{abnormalCount}</strong></span>
              </div>
            </div>
          </div>
          <p className="metrics-note"><ShieldCheck size={14} /> Statistics use only the five most recent saved scans; they are not population-level medical statistics.</p>
        </section>

        <section className="upload-card">
          <div className="card-heading">
            <div className="card-heading-icon">
              <Upload size={19} />
            </div>

            <div>
              <h2>Upload CT Scans</h2>
              <p>Select between 1 and 5 images for batch analysis.</p>
            </div>
          </div>

          <label
            className={`upload-zone ${dragActive ? "drag-active" : ""} ${previews.length ? "has-preview" : ""
              }`}
            onDragOver={(event) => {
              event.preventDefault();
              setDragActive(true);
            }}
            onDragLeave={() => setDragActive(false)}
            onDrop={handleDrop}
          >
            <input
              type="file"
              multiple
              accept="image/jpeg,image/jpg,image/png"
              onChange={handleFileChange}
              disabled={loading}
            />

            {previews.length ? (
              <div className="batch-preview-grid">
                {previews.map((url, index) => (
                  <div
                    className="batch-preview-item"
                    key={`${files[index].name}-${index}`}
                  >
                    <img
                      src={url}
                      alt={`CT scan ${index + 1}`}
                    />
                    <span>
                      {index + 1}. {files[index].name}
                    </span>
                  </div>
                ))}

                <strong>{files.length} of 5 images selected</strong>
              </div>
            ) : (
              <div className="upload-empty-content">
                <div className="upload-empty-icon">
                  <ImageIcon size={27} />
                </div>

                <strong>Choose 1–5 CT scan images</strong>
                <span>Drag and drop images here, or click to browse</span>
                <small>JPG · JPEG · PNG · Maximum 15 MB per image</small>
              </div>
            )}
          </label>

          {error && (
            <div className="error-banner">
              <AlertCircle size={18} />
              <span>{error}</span>
            </div>
          )}

          {loading && (
            <div className="batch-loading" role="status" aria-live="polite">
              <LoaderCircle className="spin" size={25} />

              <div>
                <strong>Analyzing your CT scans…</strong>
                <span>
                  Processing {files.length} image(s). Please wait until
                  all predictions, heatmaps, and the combined PDF are ready.
                </span>

                <div className="batch-progress-track">
                  <span />
                </div>
              </div>
            </div>
          )}

          <div className="upload-actions">
            <button
              className="primary-button"
              onClick={analyzeScan}
              disabled={!files.length || loading || !apiOnline}
            >
              {loading ? (
                <>
                  <LoaderCircle className="spin" size={18} />
                  Analyzing {files.length} image(s)…
                </>
              ) : (
                <>
                  <Brain size={18} />
                  Analyze {files.length || ""} Image{files.length === 1 ? "" : "s"}
                </>
              )}
            </button>

            {previews.length > 0 && (
              <button
                className="secondary-button"
                onClick={resetAnalysis}
                disabled={loading}
              >
                Remove images
              </button>
            )}
          </div>

          {results.length > 0 && (
            <section className="results-section" aria-live="polite">
              <div className="section-heading">
                <div>
                  <span className="section-kicker">BATCH ANALYSIS COMPLETE</span>
                  <h2>Analysis Results ({results.length})</h2>
                  <p>Each image has its own prediction and Grad-CAM visualization.</p>
                </div>

                <CheckCircle2 className="result-check" size={25} />
              </div>

              {results.map((item, index) => (
                <article
                  className="batch-result-card"
                  key={item.id || `${item.filename}-${index}`}
                >
                  <div className="batch-result-heading">
                    <h3>{index + 1}. {item.filename}</h3>
                    <PredictionBadge prediction={item.prediction} />
                  </div>

                  <div className="result-summary-card">
                    <div>
                      <span className="result-label">Model prediction</span>
                      <PredictionBadge prediction={item.prediction} />
                    </div>

                    <div className="result-confidence">
                      <span>Model confidence</span>
                      <strong>{Number(item.confidence).toFixed(2)}%</strong>
                    </div>
                  </div>

                  <div className="probability-card">
                    <h3>Classification probability</h3>

                    <div className="probability-row">
                      <div>
                        <span>Abnormal</span>
                        <strong>
                          {Number(item.probabilities?.abnormal ?? 0).toFixed(2)}%
                        </strong>
                      </div>

                      <div className="probability-track">
                        <span
                          className="probability-abnormal"
                          style={{
                            width: `${item.probabilities?.abnormal ?? 0}%`,
                          }}
                        />
                      </div>
                    </div>

                    <div className="probability-row">
                      <div>
                        <span>Normal</span>
                        <strong>
                          {Number(item.probabilities?.normal ?? 0).toFixed(2)}%
                        </strong>
                      </div>

                      <div className="probability-track">
                        <span
                          className="probability-normal"
                          style={{
                            width: `${item.probabilities?.normal ?? 0}%`,
                          }}
                        />
                      </div>
                    </div>
                  </div>

                  <div className="explanation-card">
                    <div className="explanation-heading">
                      <div>
                        <span className="section-kicker">MODEL EXPLANATION</span>
                        <h3>Original Image &amp; Grad-CAM</h3>
                      </div>

                      <Brain size={20} />
                    </div>

                    <div className="image-comparison-grid">
                      <div className="analysis-image-card">
                        <div className="image-card-title">Original CT Scan</div>
                        <div className="analysis-image-frame">
                          <img
                            src={item.original_url}
                            alt={`Original scan ${item.filename}`}
                          />
                        </div>
                      </div>

                      <div className="analysis-image-card">
                        <div className="image-card-title">Grad-CAM Heatmap</div>
                        <div className="analysis-image-frame">
                          <img
                            src={item.heatmap_url}
                            alt={`Grad-CAM for ${item.filename}`}
                          />
                        </div>
                      </div>
                    </div>

                    <div className="info-banner">
                      <AlertCircle size={16} />
                      <span>
                        Grad-CAM is an explanation visualization, not a medical diagnosis.
                      </span>
                    </div>
                  </div>
                </article>
              ))}

              <div className="report-panel">
                <div>
                  <FileText size={20} />

                  <div>
                    <h3>Combined PDF Report</h3>
                    <p>One page per image, with its matching prediction and visualizations.</p>
                  </div>
                </div>

                <a
                  href={results[0].report_url}
                  target="_blank"
                  rel="noreferrer"
                  className="report-download"
                >
                  Download Combined PDF
                </a>
              </div>

              <div className="medical-disclaimer">
                <AlertCircle size={19} />

                <div>
                  <strong>Important note</strong>
                  <p>
                    This academic AI-assisted tool is for research and demonstration.
                    Its predictions are not medical diagnoses and must not replace
                    professional medical evaluation.
                  </p>
                </div>
              </div>
            </section>
          )}

          {!apiOnline && (
            <p className="connection-hint">
              Start the FastAPI backend to enable scan analysis.
            </p>
          )}
        </section>

        {result && (
          <section className="results-section" aria-live="polite">
            <div className="section-heading">
              <div><span className="section-kicker">ANALYSIS COMPLETE</span><h2>Analysis Results</h2></div>
              <CheckCircle2 className="result-check" size={25} />
            </div>
            <div className="result-summary-card">
              <div><span className="result-label">Model prediction</span><PredictionBadge prediction={result.prediction} /></div>
              <div className="result-confidence"><span>Model confidence</span><strong>{Number(result.confidence).toFixed(2)}%</strong></div>
            </div>
            <div className="probability-card">
              <h3>Classification probability</h3>
              <div className="probability-row"><div><span>Abnormal</span><strong>{Number(result.probabilities?.abnormal ?? 0).toFixed(2)}%</strong></div><div className="probability-track"><span className="probability-abnormal" style={{ width: `${result.probabilities?.abnormal ?? 0}%` }} /></div></div>
              <div className="probability-row"><div><span>Normal</span><strong>{Number(result.probabilities?.normal ?? 0).toFixed(2)}%</strong></div><div className="probability-track"><span className="probability-normal" style={{ width: `${result.probabilities?.normal ?? 0}%` }} /></div></div>
            </div>
            <div className="explanation-card">
              <div className="explanation-heading"><div><span className="section-kicker">MODEL EXPLANATION</span><h3>Original Image &amp; Grad-CAM</h3></div><Brain size={20} /></div>
              <p className="explanation-description">The heatmap highlights image regions that contributed to the model's prediction. It is an explanation visualization, not a lesion segmentation.</p>
              <div className="image-comparison-grid">
                <div className="analysis-image-card"><div className="image-card-title">Original CT Scan</div><div className="analysis-image-frame"><img src={preview} alt="Original uploaded CT scan" /></div></div>
                <div className="analysis-image-card"><div className="image-card-title">Grad-CAM Heatmap</div><div className="analysis-image-frame"><img src={result.heatmap_url} alt="Grad-CAM heatmap visualization" /></div></div>
              </div>
              <div className="info-banner"><AlertCircle size={16} /><span>Warmer colors indicate areas that contributed more strongly to the model prediction. This is not a medical diagnosis.</span></div>
              <div className="report-panel"><div><FileText size={20} /><div><h3>Download analysis report</h3><p>PDF report with the prediction, probabilities, visualization, and project metrics.</p></div></div><a href={result.report_url} target="_blank" rel="noreferrer" className="report-download">Download PDF Report</a></div>
            </div>
            <div className="medical-disclaimer"><AlertCircle size={19} /><div><strong>Important note</strong><p>This academic AI-assisted tool is for demonstration and research purposes only. Its prediction is not a medical diagnosis and must not replace professional medical evaluation.</p></div></div>
          </section>
        )}

        <section className="history-section" aria-labelledby="history-title">
          <div className="section-heading history-heading">
            <div><span className="section-kicker">YOUR LATEST ACTIVITY</span><h2 id="history-title">Previous Analyses</h2><p>Only the five newest scans are retained.</p></div>
            <div className="history-count"><ScanLine size={15} /> {history.length} / 5 scans</div>
          </div>

          {history.length === 0 ? (
            <div className="history-empty"><div className="history-empty-icon"><ImageIcon size={24} /></div><h3>No previous analyses yet</h3><p>Your five most recent scans will appear here after analysis.</p></div>
          ) : (
            <div className="history-grid">
              {history.slice(0, 5).map((item, index) => (
                <article className="history-card" key={item.id || `${item.filename}-${item.timestamp}`}>
                  <div className="history-thumb-wrap">
                    {item.image_url || item.original_url ? <img className="history-thumb" src={item.image_url || item.original_url} alt={`Preview of ${item.filename}`} loading="lazy" /> : <div className="history-thumb-placeholder"><ImageIcon size={24} /></div>}
                    <span className="history-order">{index === 0 ? "LATEST" : `#${index + 1}`}</span>
                  </div>
                  <div className="history-card-body">
                    <div className="history-card-top"><h3 title={item.filename}>{item.filename}</h3><PredictionBadge prediction={item.prediction} /></div>
                    <div className="history-confidence-line"><span>Confidence</span><strong>{Number(item.confidence).toFixed(2)}%</strong></div>
                    <div className="history-confidence-track"><span style={{ width: `${Math.max(0, Math.min(100, Number(item.confidence) || 0))}%` }} /></div>
                    <p className="history-timestamp"><Clock3 size={14} /> {item.timestamp || "Time unavailable"}</p>
                    <div className="history-actions">
                      {item.heatmap_url && <a href={item.heatmap_url} target="_blank" rel="noreferrer" className="history-action-button heatmap-action"><Brain size={14} /> View heatmap</a>}
                      {item.report_url && <a href={item.report_url} target="_blank" rel="noreferrer" className="history-action-button pdf-action"><FileText size={14} /> PDF report</a>}
                    </div>
                  </div>
                </article>
              ))}
            </div>
          )}
          <p className="retention-note"><ShieldCheck size={15} /> Older scan history and its generated files are automatically removed when a newer scan exceeds the five-scan limit.</p>
        </section>
      </main>

      <footer className="app-footer"><div className="footer-brand"><span className="brand-mark footer-mark"><Activity size={18} /></span><strong>LungScan AI</strong></div><p>CBAM + ResNet · Academic project</p><p className="footer-disclaimer">For research and educational use only.</p></footer>
    </div>
  );
}

export default App;
