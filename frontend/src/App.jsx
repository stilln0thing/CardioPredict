import { useEffect, useRef, useState } from "react";
import "./App.css";

const API_BASE = import.meta.env.VITE_API_URL || "http://127.0.0.1:5000";

const API_URL = API_BASE.endsWith("/api/predict-all")
  ? API_BASE
  : `${API_BASE.replace(/\/$/, "")}/api/predict-all`;

const MODEL_ORDER = ["logistic", "random_forest", "hybrid"];

const MODEL_META = {
  logistic: {
    name: "Logistic Regression",
    short: "Logistic Regression",
    accuracy: "86.89%",
  },
  random_forest: {
    name: "Random Forest",
    short: "Random Forest",
    accuracy: "88.52%",
  },
  hybrid: {
    name: "Hybrid MI + RFE + Ensemble",
    short: "Hybrid Ensemble",
    accuracy: "88.52%",
  },
};

const analysisSteps = [
  "Validating patient inputs",
  "Preprocessing & imputing values",
  "Ranking features with Mutual Information",
  "Refining features with RFE",
  "Ensemble soft voting across 3 models",
  "Generating risk assessment",
];

const navLinks = [
  { id: "about", label: "About" },
  { id: "methodology", label: "Method" },
  { id: "performance", label: "Results" },
  { id: "prediction", label: "Predict" },
];

function getInitialTheme() {
  if (typeof window === "undefined") return "light";

  try {
    const savedTheme = window.localStorage.getItem("cardiopredict-theme");
    if (savedTheme === "light" || savedTheme === "dark") {
      return savedTheme;
    }
  } catch {
    return "light";
  }

  return window.matchMedia?.("(prefers-color-scheme: dark)").matches
    ? "dark"
    : "light";
}

const initialForm = {
  age: 55,
  sex: 1,
  cp: 3,
  trestbps: 140,
  chol: 250,
  fbs: 0,
  restecg: 1,
  thalach: 150,
  exang: 0,
  oldpeak: 1.0,
  slope: 2,
  ca: 0,
  thal: 3,
};

const presets = [
  {
    id: "low",
    short: "No disease",
    label: "Known case: No disease",
    actual: 0,
    data: {
      age: 34,
      sex: 1,
      cp: 1,
      trestbps: 118,
      chol: 182,
      fbs: 0,
      restecg: 2,
      thalach: 174,
      exang: 0,
      oldpeak: 0.0,
      slope: 1,
      ca: 0,
      thal: 3,
    },
  },
  {
    id: "borderline",
    short: "Borderline",
    label: "Known case: Borderline",
    actual: 1,
    data: {
      age: 58,
      sex: 1,
      cp: 3,
      trestbps: 132,
      chol: 224,
      fbs: 0,
      restecg: 2,
      thalach: 173,
      exang: 0,
      oldpeak: 3.2,
      slope: 1,
      ca: 2,
      thal: 7,
    },
  },
  {
    id: "high",
    short: "High risk",
    label: "Known case: High risk",
    actual: 1,
    data: {
      age: 59,
      sex: 1,
      cp: 4,
      trestbps: 164,
      chol: 176,
      fbs: 1,
      restecg: 2,
      thalach: 90,
      exang: 0,
      oldpeak: 1.0,
      slope: 2,
      ca: 2,
      thal: 6,
    },
  },
];

const fields = [
  {
    name: "age",
    label: "Age",
    type: "number",
    min: 1,
    max: 120,
    description: "Years",
  },
  {
    name: "sex",
    label: "Sex",
    type: "select",
    options: [
      { value: 0, label: "Female" },
      { value: 1, label: "Male" },
    ],
  },
  {
    name: "cp",
    label: "Chest pain type",
    type: "select",
    options: [
      { value: 1, label: "Typical angina" },
      { value: 2, label: "Atypical angina" },
      { value: 3, label: "Non-anginal pain" },
      { value: 4, label: "Asymptomatic" },
    ],
  },
  {
    name: "trestbps",
    label: "Resting blood pressure",
    type: "number",
    min: 50,
    max: 250,
    description: "mm Hg",
  },
  {
    name: "chol",
    label: "Serum cholesterol",
    type: "number",
    min: 50,
    max: 700,
    description: "mg/dl",
  },
  {
    name: "fbs",
    label: "Fasting blood sugar",
    type: "select",
    options: [
      { value: 0, label: "120 mg/dl or below" },
      { value: 1, label: "Above 120 mg/dl" },
    ],
  },
  {
    name: "restecg",
    label: "Resting ECG",
    type: "select",
    options: [
      { value: 0, label: "Normal" },
      { value: 1, label: "ST-T wave abnormality" },
      { value: 2, label: "Left ventricular hypertrophy" },
    ],
  },
  {
    name: "thalach",
    label: "Maximum heart rate",
    type: "number",
    min: 50,
    max: 250,
    description: "Beats per minute",
  },
  {
    name: "exang",
    label: "Exercise-induced angina",
    type: "select",
    options: [
      { value: 0, label: "No" },
      { value: 1, label: "Yes" },
    ],
  },
  {
    name: "oldpeak",
    label: "ST depression (oldpeak)",
    type: "number",
    min: 0,
    max: 10,
    step: 0.1,
    description: "Exercise-induced ST depression",
  },
  {
    name: "slope",
    label: "Peak exercise ST slope",
    type: "select",
    options: [
      { value: 1, label: "Upsloping" },
      { value: 2, label: "Flat" },
      { value: 3, label: "Downsloping" },
    ],
  },
  {
    name: "ca",
    label: "Major vessels",
    type: "select",
    options: [
      { value: 0, label: "0" },
      { value: 1, label: "1" },
      { value: 2, label: "2" },
      { value: 3, label: "3" },
    ],
    description: "Coloured by fluoroscopy",
  },
  {
    name: "thal",
    label: "Thalassemia",
    type: "select",
    options: [
      { value: 3, label: "Normal" },
      { value: 6, label: "Fixed defect" },
      { value: 7, label: "Reversible defect" },
    ],
  },
];

const aboutCards = [
  {
    title: "The problem",
    text: "Heart disease prediction involves many overlapping clinical parameters. Finding the few that actually matter is the real modelling challenge.",
  },
  {
    title: "The objective",
    text: "Build a clear, reliable system that estimates heart disease likelihood from patient attributes and shows the reasoning behind each result.",
  },
  {
    title: "The approach",
    text: "Mutual information and recursive feature elimination select seven features, then a soft-voting ensemble combines three classifiers.",
  },
];

const workflowSteps = [
  ["01", "Dataset collection", "UCI Heart Disease dataset, 303 records"],
  ["02", "Preprocessing", "Missing value handling and cleaning"],
  ["03", "Feature selection", "Mutual Information followed by RFE"],
  ["04", "Model training", "Logistic Regression, Random Forest and SVC"],
  ["05", "Ensemble learning", "Soft-voting classifier across all three models"],
  ["06", "Prediction", "Flask API served to a React interface"],
];

const selectedFeatures = [
  "Chest pain type",
  "Resting blood pressure",
  "Cholesterol",
  "Maximum heart rate",
  "ST depression",
  "Major vessels",
  "Thalassemia",
];

const performanceMetrics = [
  {
    metric: "Accuracy",
    logistic: "86.89%",
    randomForest: "88.52%",
    hybrid: "88.52%",
  },
  {
    metric: "Precision",
    logistic: "81.25%",
    randomForest: "81.82%",
    hybrid: "86.21%",
  },
  {
    metric: "Recall",
    logistic: "92.86%",
    randomForest: "96.43%",
    hybrid: "89.29%",
  },
  {
    metric: "Specificity",
    logistic: "81.82%",
    randomForest: "81.82%",
    hybrid: "87.88%",
  },
  {
    metric: "F1-Score",
    logistic: "86.67%",
    randomForest: "88.52%",
    hybrid: "87.72%",
  },
  {
    metric: "ROC-AUC",
    logistic: "95.24%",
    randomForest: "95.62%",
    hybrid: "94.91%",
  },
];

const rfBest = ["Accuracy", "Recall", "F1-Score", "ROC-AUC"];
const hybridBest = ["Accuracy", "Precision", "Specificity"];

const evaluationGraphs = [
  {
    title: "Model performance comparison",
    description: "Evaluation metrics across all three models.",
    image: "/graphs/model_comparison.png",
  },
  {
    title: "ROC curve comparison",
    description: "ROC curves and AUC scores for each model.",
    image: "/graphs/roc_curve_comparison.png",
  },
  {
    title: "Logistic Regression",
    description: "Confusion matrix",
    image: "/graphs/confusion_matrix_logistic_regression.png",
  },
  {
    title: "Random Forest",
    description: "Confusion matrix",
    image: "/graphs/confusion_matrix_random_forest.png",
  },
  {
    title: "Hybrid Ensemble",
    description: "Confusion matrix of the proposed hybrid model.",
    image:
      "/graphs/confusion_matrix_hybrid_mi_plus_rfe_plus_ensemble.png",
  },
];

function getRiskInfo(percent) {
  if (percent >= 66) {
    return { key: "high", category: "High likelihood" };
  }
  if (percent >= 33) {
    return { key: "moderate", category: "Moderate likelihood" };
  }
  return { key: "low", category: "Low likelihood" };
}

function useCountUp(target, duration = 900) {
  const [value, setValue] = useState(0);

  useEffect(() => {
    let frame;
    const start = performance.now();

    const tick = (now) => {
      const progress = Math.min(1, (now - start) / duration);
      const eased = 1 - Math.pow(1 - progress, 3);
      setValue(target * eased);
      if (progress < 1) {
        frame = requestAnimationFrame(tick);
      }
    };

    frame = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(frame);
  }, [target, duration]);

  return value;
}

function RiskGauge({ probability }) {
  const percent = Math.max(
    0,
    Math.min(100, Number(probability) * 100)
  );
  const animated = useCountUp(percent);
  const risk = getRiskInfo(percent);
  const radius = 68;
  const circumference = 2 * Math.PI * radius;
  const offset = circumference - (animated / 100) * circumference;

  return (
    <div className={`risk-gauge risk-${risk.key}`}>
      <svg viewBox="0 0 160 160" className="gauge-svg" aria-hidden="true">
        <circle
          cx="80"
          cy="80"
          r={radius}
          className="gauge-track"
        />
        <circle
          cx="80"
          cy="80"
          r={radius}
          className="gauge-progress"
          strokeDasharray={circumference}
          strokeDashoffset={offset}
        />
      </svg>
      <div className="gauge-center">
        <strong>{animated.toFixed(1)}%</strong>
        <span>estimated probability</span>
      </div>
    </div>
  );
}

function getKeyFactors(data) {
  const factors = [];
  const add = (type, text) => factors.push({ type, text });
  const age = Number(data.age);
  const chol = Number(data.chol);
  const bp = Number(data.trestbps);
  const thalach = Number(data.thalach);
  const oldpeak = Number(data.oldpeak);
  const ca = Number(data.ca);
  const thal = Number(data.thal);
  const restecg = Number(data.restecg);

  if (age >= 55) add("risk", `Age ${age} (55+)`);
  else if (age <= 45) add("good", `Younger age (${age})`);

  if (chol >= 240) add("risk", `High cholesterol (${chol} mg/dl)`);
  else if (chol < 200) add("good", `Healthy cholesterol (${chol} mg/dl)`);

  if (bp >= 140) add("risk", `High resting BP (${bp} mm Hg)`);
  else if (bp <= 120) add("good", `Normal resting BP (${bp} mm Hg)`);

  if (thalach < 130) add("risk", `Low max heart rate (${thalach} bpm)`);
  else if (thalach >= 150) add("good", `Strong max heart rate (${thalach} bpm)`);

  if (Number(data.exang) === 1) add("risk", "Exercise-induced angina");
  if (Number(data.fbs) === 1) {
    add("risk", "Fasting blood sugar above 120 mg/dl");
  }

  if (oldpeak >= 1.5) add("risk", `Elevated ST depression (${oldpeak})`);
  else if (oldpeak <= 0.5) add("good", `Minimal ST depression (${oldpeak})`);

  if (ca >= 1) {
    add("risk", `${ca} major vessel${ca > 1 ? "s" : ""} detected`);
  }
  if (thal === 6 || thal === 7) {
    add(
      "risk",
      `Thalassemia defect (${thal === 6 ? "fixed" : "reversible"})`
    );
  }
  if (restecg === 2) add("risk", "LV hypertrophy on resting ECG");
  else if (restecg === 0) add("good", "Normal resting ECG");

  return [
    ...factors.filter((factor) => factor.type === "risk"),
    ...factors.filter((factor) => factor.type === "good"),
  ].slice(0, 5);
}

function formatFieldValue(field, value) {
  if (field.type === "select") {
    const option = field.options.find(
      (item) => Number(item.value) === Number(value)
    );
    return option ? option.label : String(value);
  }
  return field.description ? `${value} ${field.description}` : String(value);
}

function ArrowIcon() {
  return (
    <svg
      width="15"
      height="15"
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="2"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
    >
      <path d="M5 12h14M13 6l6 6-6 6" />
    </svg>
  );
}

function Brand() {
  return (
    <span className="brand">
      <span className="brand-mark" aria-hidden="true">
        <svg width="15" height="15" viewBox="0 0 24 24" fill="currentColor">
          <path d="M12 20.7 4.9 13.8a4.7 4.7 0 0 1 0-6.7 4.8 4.8 0 0 1 6.8 0l.3.3.3-.3a4.8 4.8 0 0 1 6.8 0 4.7 4.7 0 0 1 0 6.7Z" />
        </svg>
      </span>
      <span className="brand-name">CardioPredict</span>
    </span>
  );
}

function App() {
  const [formData, setFormData] = useState(initialForm);
  const [activePreset, setActivePreset] = useState(null);
  const [submittedData, setSubmittedData] = useState(null);
  const [submittedTruth, setSubmittedTruth] = useState(null);
  const [results, setResults] = useState(null);
  const [selectedModel, setSelectedModel] = useState("hybrid");
  const [loading, setLoading] = useState(false);
  const [loadingStep, setLoadingStep] = useState(0);
  const [error, setError] = useState("");
  const [copied, setCopied] = useState(false);
  const [lightbox, setLightbox] = useState(null);
  const [activeSection, setActiveSection] = useState("home");
  const [theme, setTheme] = useState(getInitialTheme);
  const resultRef = useRef(null);

  const result = results ? results[selectedModel] : null;

  useEffect(() => {
    document.documentElement.setAttribute("data-theme", theme);
    try {
      window.localStorage.setItem("cardiopredict-theme", theme);
    } catch {
      // Ignore storage restrictions.
    }
  }, [theme]);

  useEffect(() => {
    const ids = [
      "home",
      "about",
      "methodology",
      "performance",
      "prediction",
      "future",
    ];
    const sections = ids
      .map((id) => document.getElementById(id))
      .filter(Boolean);

    if (!("IntersectionObserver" in window)) return undefined;

    const observer = new IntersectionObserver(
      (entries) => {
        entries.forEach((entry) => {
          if (entry.isIntersecting) {
            setActiveSection(entry.target.id);
          }
        });
      },
      { rootMargin: "-30% 0px -60% 0px", threshold: 0 }
    );

    sections.forEach((section) => observer.observe(section));
    return () => observer.disconnect();
  }, []);

  useEffect(() => {
    const elements = document.querySelectorAll(".reveal");

    if (!("IntersectionObserver" in window)) {
      elements.forEach((element) => element.classList.add("visible"));
      return undefined;
    }

    const observer = new IntersectionObserver(
      (entries) => {
        entries.forEach((entry) => {
          if (entry.isIntersecting) {
            entry.target.classList.add("visible");
            observer.unobserve(entry.target);
          }
        });
      },
      { threshold: 0.08, rootMargin: "0px 0px -30px 0px" }
    );

    elements.forEach((element) => observer.observe(element));
    return () => observer.disconnect();
  }, []);

  useEffect(() => {
    if (result && resultRef.current && window.innerWidth <= 980) {
      const timer = setTimeout(() => {
        resultRef.current?.scrollIntoView({
          behavior: "smooth",
          block: "start",
        });
      }, 80);
      return () => clearTimeout(timer);
    }
    return undefined;
  }, [result]);

  useEffect(() => {
    if (!lightbox) return undefined;

    const handleKeyDown = (event) => {
      if (event.key === "Escape") {
        setLightbox(null);
      }
    };

    const previousOverflow = document.body.style.overflow;
    document.body.style.overflow = "hidden";
    window.addEventListener("keydown", handleKeyDown);

    return () => {
      document.body.style.overflow = previousOverflow;
      window.removeEventListener("keydown", handleKeyDown);
    };
  }, [lightbox]);

  const handleChange = (event) => {
    const { name, value } = event.target;

    setActivePreset(null);
    setFormData((previous) => ({
      ...previous,
      [name]: value === "" ? "" : Number(value),
    }));
  };

  const applyPreset = (preset) => {
    setFormData(preset.data);
    setActivePreset(preset.id);
    setResults(null);
    setSelectedModel("hybrid");
    setSubmittedData(null);
    setSubmittedTruth(null);
    setLoadingStep(0);
    setError("");
    setCopied(false);
  };

  const handleSubmit = async (event) => {
    event.preventDefault();

    const hasEmptyValue = Object.values(formData).some(
      (value) => value === "" || value === null || value === undefined
    );

    if (hasEmptyValue) {
      setError("Please fill in all 13 fields before submitting.");
      return;
    }

    setLoading(true);
    setLoadingStep(0);
    setError("");
    setResults(null);
    setCopied(false);

    const stepTimer = setInterval(() => {
      setLoadingStep((previous) =>
        Math.min(previous + 1, analysisSteps.length - 1)
      );
    }, 260);

    try {
      const minimumDelay = new Promise((resolve) => {
        setTimeout(resolve, 1500);
      });

      const [response] = await Promise.all([
        fetch(API_URL, {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
          },
          body: JSON.stringify(formData),
        }),
        minimumDelay,
      ]);

      const data = await response.json();

      if (!response.ok || data.status === "error" || !data.results) {
        throw new Error(
          data.error || data.message || "Prediction request failed."
        );
      }

      const activePresetData = presets.find(
        (preset) => preset.id === activePreset
      );

      setSubmittedData({ ...formData });
      setSubmittedTruth(activePresetData ? activePresetData.actual : null);
      setResults(data.results);
      setSelectedModel("hybrid");
    } catch (err) {
      setError(
        err.message.includes("Failed to fetch")
          ? "Unable to connect to the backend. Make sure your Flask server is running on port 5000."
          : err.message
      );
    } finally {
      clearInterval(stepTimer);
      setLoading(false);
    }
  };

  const resetForm = () => {
    setFormData(initialForm);
    setActivePreset(null);
    setSubmittedData(null);
    setSubmittedTruth(null);
    setResults(null);
    setSelectedModel("hybrid");
    setLoadingStep(0);
    setError("");
    setCopied(false);
  };

  const copyResult = async () => {
    if (!result) return;
    const percent = Number(result.estimated_probability) * 100;
    const risk = getRiskInfo(percent);
    const modelName = result.model_name || MODEL_META[selectedModel]?.name;
    const summary = `CardioPredict result (${modelName}): ${result.result} (${percent.toFixed(2)}% estimated probability, ${risk.category}). Educational machine-learning estimate only.`;

    try {
      await navigator.clipboard.writeText(summary);
      setCopied(true);
      setTimeout(() => setCopied(false), 1800);
    } catch {
      setCopied(false);
    }
  };

  const keyFactors =
    result && submittedData ? getKeyFactors(submittedData) : [];
  const resultPercent = result
    ? Number(result.estimated_probability) * 100
    : 0;
  const resultRisk = getRiskInfo(resultPercent);

  return (
    <div className="app">
      <header className="site-header">
        <div className="wrap header-inner">
          <a href="#home" className="brand-link" aria-label="CardioPredict home">
            <Brand />
          </a>

          <nav className="nav-links" aria-label="Primary">
            {navLinks.map((link) => (
              <a
                key={link.id}
                href={`#${link.id}`}
                className={activeSection === link.id ? "active" : ""}
                aria-current={activeSection === link.id ? "true" : undefined}
              >
                {link.label}
              </a>
            ))}
          </nav>

          <div className="header-actions">
            <button
              type="button"
              className="icon-button"
              onClick={() =>
                setTheme((current) => (current === "dark" ? "light" : "dark"))
              }
              aria-label={`Switch to ${
                theme === "dark" ? "light" : "dark"
              } mode`}
              title={`Switch to ${
                theme === "dark" ? "light" : "dark"
              } mode`}
            >
              {theme === "dark" ? (
                <svg
                  width="16"
                  height="16"
                  viewBox="0 0 24 24"
                  fill="none"
                  stroke="currentColor"
                  strokeWidth="1.8"
                  strokeLinecap="round"
                  aria-hidden="true"
                >
                  <circle cx="12" cy="12" r="4" />
                  <path d="M12 2v2M12 20v2M4.93 4.93l1.41 1.41M17.66 17.66l1.41 1.41M2 12h2M20 12h2M4.93 19.07l1.41-1.41M17.66 6.34l1.41-1.41" />
                </svg>
              ) : (
                <svg
                  width="16"
                  height="16"
                  viewBox="0 0 24 24"
                  fill="none"
                  stroke="currentColor"
                  strokeWidth="1.8"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                  aria-hidden="true"
                >
                  <path d="M21 12.8A9 9 0 1 1 11.2 3a7 7 0 0 0 9.8 9.8Z" />
                </svg>
              )}
            </button>

            <a href="#prediction" className="btn btn-primary btn-sm header-cta">
              Try prediction
            </a>
          </div>
        </div>
      </header>

      <main>
        {/* HERO */}
        <section className="hero" id="home">
          <div className="wrap hero-grid">
            <div className="hero-copy reveal">
              <span className="eyebrow">
                <span className="eyebrow-dot" />
                Machine learning · Healthcare project
              </span>

              <h1>
                Know the risk.
                <br />
                <span>Understand why.</span>
              </h1>

              <p className="hero-lead">
                A hybrid machine-learning system that combines feature
                selection with a soft-voting ensemble to estimate heart
                disease likelihood from 13 clinical parameters.
              </p>

              <div className="hero-actions">
                <a href="#prediction" className="btn btn-primary">
                  Try the prediction <ArrowIcon />
                </a>
                <a href="#methodology" className="btn btn-ghost">
                  How it works
                </a>
              </div>

              <ul className="hero-points">
                <li>3 models compared live</li>
                <li>7 selected features</li>
                <li>Instant explanation</li>
              </ul>
            </div>

            <div className="hero-panel reveal">
              <div className="panel-top">
                <span className="panel-label">Model snapshot</span>
                <span className="panel-badge">UCI dataset</span>
              </div>

              <div className="panel-score">
                <span className="panel-score-value">
                  88.52<span>%</span>
                </span>
                <span className="panel-score-label">
                  Best test accuracy
                  <small>Random Forest &amp; Hybrid Ensemble</small>
                </span>
              </div>

              <div className="snapshot-list">
                {MODEL_ORDER.map((key) => {
                  const value = parseFloat(MODEL_META[key].accuracy);
                  const width = Math.max(
                    8,
                    Math.min(100, (value - 80) * 10)
                  );
                  return (
                    <div
                      className={`snapshot-item ${
                        key === "hybrid" ? "is-hybrid" : ""
                      }`}
                      key={key}
                    >
                      <span className="snapshot-name">
                        {MODEL_META[key].short}
                      </span>
                      <span className="snapshot-value">
                        {MODEL_META[key].accuracy}
                      </span>
                      <span className="snapshot-bar">
                        <span style={{ width: `${width}%` }} />
                      </span>
                    </div>
                  );
                })}
              </div>

              <div className="panel-foot">
                <span>MI + RFE features</span>
                <span>Soft-voting ensemble</span>
              </div>
            </div>
          </div>

          <div className="wrap">
            <div className="stat-strip reveal">
              {[
                ["303", "Dataset records"],
                ["13", "Input features"],
                ["7", "Selected features"],
                ["3", "Models compared"],
              ].map(([value, label]) => (
                <div className="stat" key={label}>
                  <strong>{value}</strong>
                  <span>{label}</span>
                </div>
              ))}
            </div>
          </div>
        </section>

        {/* ABOUT */}
        <section className="section" id="about">
          <div className="wrap">
            <div className="section-head reveal">
              <span className="eyebrow">
                <span className="eyebrow-dot" />
                01 — About
              </span>
              <h2>A simpler way to see the signal.</h2>
              <p>
                Heart disease prediction involves many clinical parameters.
                CardioPredict narrows them down and explains what drives
                each result.
              </p>
            </div>

            <div className="grid-3">
              {aboutCards.map((card, index) => (
                <article className="card about-card reveal" key={card.title}>
                  <span className="card-index">0{index + 1}</span>
                  <h3>{card.title}</h3>
                  <p>{card.text}</p>
                </article>
              ))}
            </div>
          </div>
        </section>

        {/* METHODOLOGY */}
        <section className="section" id="methodology">
          <div className="wrap">
            <div className="section-head reveal">
              <span className="eyebrow">
                <span className="eyebrow-dot" />
                02 — Methodology
              </span>
              <h2>From raw data to one estimate.</h2>
              <p>
                Six steps, no black boxes. The full pipeline runs every time
                you request a prediction.
              </p>
            </div>

            <div className="steps-grid">
              {workflowSteps.map(([number, title, description]) => (
                <div className="step reveal" key={number}>
                  <span className="step-index">{number}</span>
                  <h3>{title}</h3>
                  <p>{description}</p>
                </div>
              ))}
            </div>
          </div>
        </section>

        {/* PERFORMANCE */}
        <section className="section" id="performance">
          <div className="wrap">
            <div className="section-head reveal">
              <span className="eyebrow">
                <span className="eyebrow-dot" />
                03 — Performance
              </span>
              <h2>Preliminary results on held-out data.</h2>
              <p>
                Evaluated on a 20% test split of the UCI Heart Disease
                dataset. It is a small dataset, so treat these numbers as a
                baseline — not clinical evidence.
              </p>
            </div>

            <div className="metrics-strip reveal">
              <div className="metric">
                <span className="metric-label">Best test accuracy</span>
                <strong>88.52%</strong>
                <small>Random Forest &amp; Hybrid Ensemble</small>
              </div>
              <div className="metric">
                <span className="metric-label">Hybrid precision</span>
                <strong>86.21%</strong>
                <small>Hybrid Ensemble</small>
              </div>
              <div className="metric">
                <span className="metric-label">Best ROC-AUC</span>
                <strong>95.62%</strong>
                <small>Random Forest</small>
              </div>
            </div>

            <div className="card table-card reveal">
              <div className="table-head">
                <div>
                  <h3>Performance comparison</h3>
                  <p>Test-set evaluation of three machine learning models</p>
                </div>
                <span className="tag">80:20 train-test split</span>
              </div>

              <div className="table-scroll">
                <table>
                  <thead>
                    <tr>
                      <th>Metric</th>
                      <th>Logistic Regression</th>
                      <th>Random Forest</th>
                      <th>Hybrid Ensemble</th>
                    </tr>
                  </thead>
                  <tbody>
                    {performanceMetrics.map((item) => (
                      <tr key={item.metric}>
                        <td>{item.metric}</td>
                        <td>{item.logistic}</td>
                        <td className={rfBest.includes(item.metric) ? "best-cell" : ""}>
                          {item.randomForest}
                          {rfBest.includes(item.metric) && (
                            <span className="best-mark">*</span>
                          )}
                        </td>
                        <td className={hybridBest.includes(item.metric) ? "best-cell" : ""}>
                          {item.hybrid}
                          {hybridBest.includes(item.metric) && (
                            <span className="best-mark">*</span>
                          )}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <p className="table-foot">* Highest value for the corresponding metric.</p>
            </div>

            <div className="card features-card reveal">
              <div>
                <span className="eyebrow">Hybrid feature selection</span>
                <h3>Seven selected features</h3>
                <p>
                  Selected using mutual information and recursive feature
                  elimination.
                </p>
              </div>
              <div className="feature-tags">
                {selectedFeatures.map((feature) => (
                  <span key={feature}>{feature}</span>
                ))}
              </div>
            </div>

            <div className="graphs-block">
              <div className="sub-head reveal">
                <div>
                  <span className="eyebrow">Evaluation graphs</span>
                  <h3>Visual analysis</h3>
                </div>
                <span className="hint">Click any graph to enlarge</span>
              </div>

              <div className="graphs-grid">
                {evaluationGraphs.map((graph) => (
                  <article className="card graph-card reveal" key={graph.image}>
                    <div className="graph-meta">
                      <h3>{graph.title}</h3>
                      <p>{graph.description}</p>
                    </div>
                    <button
                      type="button"
                      className="graph-media"
                      onClick={() => setLightbox(graph)}
                      aria-label={`Enlarge ${graph.title}`}
                    >
                      <img
                        src={graph.image}
                        alt={graph.title}
                        loading="lazy"
                      />
                      <span className="zoom-pill">
                        <svg
                          width="11"
                          height="11"
                          viewBox="0 0 24 24"
                          fill="none"
                          stroke="currentColor"
                          strokeWidth="2.2"
                          strokeLinecap="round"
                          aria-hidden="true"
                        >
                          <path d="M15 3h6v6M9 21H3v-6M21 3l-7 7M3 21l7-7" />
                        </svg>
                        Enlarge
                      </span>
                    </button>
                  </article>
                ))}
              </div>
            </div>

            <div className="note reveal">
              <strong>Evaluation note</strong>
              <p>
                Random Forest and Hybrid Ensemble achieved the highest test
                accuracy of 88.52%. Hybrid Ensemble achieved the highest
                precision (86.21%) and specificity (87.88%), while Random
                Forest achieved the highest recall (96.43%), F1-score
                (88.52%) and ROC-AUC (95.62%). These are preliminary results
                from a relatively small dataset and do not establish
                clinical effectiveness.
              </p>
            </div>
          </div>
        </section>

        {/* PREDICTION */}
        <section className="section" id="prediction">
          <div className="wrap">
            <div className="section-head reveal">
              <span className="eyebrow">
                <span className="eyebrow-dot" />
                04 — Try it
              </span>
              <h2>Run a prediction.</h2>
              <p>
                Enter 13 parameters, or load a real UCI dataset case with a
                known outcome. Every model runs on the same patient.
              </p>
            </div>

            <div className="prediction-layout">
              <form className="card form-card reveal" onSubmit={handleSubmit}>
                <div className="card-head">
                  <div>
                    <h3>Patient information</h3>
                    <p>All fields are required.</p>
                  </div>
                  <span className="tag">13 parameters</span>
                </div>

                <div className="presets">
                  <span className="field-label">Start from a known case</span>
                  <div className="preset-buttons">
                    {presets.map((preset) => (
                      <button
                        type="button"
                        key={preset.id}
                        className={`preset ${
                          activePreset === preset.id ? "active" : ""
                        }`}
                        onClick={() => applyPreset(preset)}
                        title={preset.label}
                      >
                        <span className={`preset-dot ${preset.id}`} />
                        {preset.short}
                      </button>
                    ))}
                  </div>
                </div>

                <div className="form-grid">
                  {fields.map((field) => (
                    <div className="field" key={field.name}>
                      <label htmlFor={field.name}>{field.label}</label>

                      {field.type === "select" ? (
                        <select
                          id={field.name}
                          name={field.name}
                          value={formData[field.name]}
                          onChange={handleChange}
                        >
                          {field.options.map((option) => (
                            <option key={option.value} value={option.value}>
                              {option.label}
                            </option>
                          ))}
                        </select>
                      ) : (
                        <input
                          id={field.name}
                          type="number"
                          name={field.name}
                          value={formData[field.name]}
                          min={field.min}
                          max={field.max}
                          step={field.step || 1}
                          onChange={handleChange}
                          required
                        />
                      )}

                      {field.description && <small>{field.description}</small>}
                    </div>
                  ))}
                </div>

                {error && <div className="error">{error}</div>}

                <div className="form-actions">
                  <button
                    type="submit"
                    className="btn btn-primary"
                    disabled={loading}
                  >
                    {loading ? "Analyzing…" : "Predict heart disease"}
                    {!loading && <ArrowIcon />}
                  </button>

                  <button
                    type="button"
                    className="btn btn-ghost"
                    onClick={resetForm}
                  >
                    Reset
                  </button>
                </div>
              </form>

              <aside className="card result-card reveal" ref={resultRef} aria-live="polite">
                <div className="card-head">
                  <div>
                    <h3>Result</h3>
                    <p>
                      {result
                        ? "Model output for this patient."
                        : loading
                          ? "Running analysis…"
                          : "Awaiting patient data."}
                    </p>
                  </div>
                  {result && (
                    <span className="tag">
                      {MODEL_META[selectedModel]?.short}
                    </span>
                  )}
                </div>

                {!result && !loading && (
                  <div className="result-empty">
                    <span className="empty-glyph" aria-hidden="true">
                      <svg
                        width="18"
                        height="18"
                        viewBox="0 0 24 24"
                        fill="none"
                        stroke="currentColor"
                        strokeWidth="1.7"
                        strokeLinecap="round"
                        strokeLinejoin="round"
                      >
                        <path d="M3 12h4l3-7 4 14 3-7h4" />
                      </svg>
                    </span>
                    <p>
                      Enter patient details and run a prediction to see the
                      estimated probability, risk factors and model
                      comparison.
                    </p>
                  </div>
                )}

                {loading && (
                  <div className="result-loading">
                    <div className="loading-head">
                      <span className="spinner" aria-hidden="true" />
                      <span>Analyzing patient parameters</span>
                    </div>
                    <ol className="analysis-steps">
                      {analysisSteps.map((step, index) => (
                        <li
                          key={step}
                          className={
                            index < loadingStep
                              ? "done"
                              : index === loadingStep
                                ? "current"
                                : ""
                          }
                        >
                          <span className="step-dot">
                            {index < loadingStep ? "✓" : index + 1}
                          </span>
                          <span>{step}</span>
                        </li>
                      ))}
                    </ol>
                  </div>
                )}

                {result && (
                  <div className="result-body">
                    <div
                      className={`verdict ${
                        Number(result.prediction) === 1 ? "pos" : "neg"
                      }`}
                    >
                      <span className="verdict-dot" aria-hidden="true" />
                      {result.result}
                    </div>

                    {submittedTruth !== null && (
                      <div
                        className={`truth ${
                          Number(result.prediction) === submittedTruth
                            ? "match"
                            : "miss"
                        }`}
                      >
                        <span className="truth-label">
                          Known dataset outcome
                        </span>
                        <strong>
                          {submittedTruth === 1
                            ? "Heart disease present"
                            : "No heart disease"}
                        </strong>
                        <small>
                          {Number(result.prediction) === submittedTruth
                            ? "✓ This model matches the known outcome"
                            : "✗ This model differs from the known outcome"}
                        </small>
                      </div>
                    )}

                    <RiskGauge probability={result.estimated_probability} />

                    <div className="risk-row">
                      <span className={`risk-pill risk-${resultRisk.key}`}>
                        {resultRisk.category}
                      </span>
                    </div>

                    {keyFactors.length > 0 && (
                      <div className="factor-section">
                        <h5>Key observations</h5>
                        <div className="factor-list">
                          {keyFactors.map((factor) => (
                            <div
                              className={`factor-chip ${factor.type}`}
                              key={factor.text}
                            >
                              <span className="factor-icon">
                                {factor.type === "risk" ? "!" : "✓"}
                              </span>
                              <span>{factor.text}</span>
                            </div>
                          ))}
                        </div>
                      </div>
                    )}

                    {submittedData && (
                      <details className="inputs-summary">
                        <summary>View submitted inputs</summary>
                        <div className="inputs-grid">
                          {fields.map((field) => (
                            <div key={field.name}>
                              <span>{field.label}</span>
                              <strong>
                                {formatFieldValue(
                                  field,
                                  submittedData[field.name]
                                )}
                              </strong>
                            </div>
                          ))}
                        </div>
                      </details>
                    )}

                    <p className="disclaimer">
                      {result.message ||
                        result.disclaimer ||
                        "This result is an educational machine learning estimate, not a medical diagnosis."}
                    </p>

                    <button
                      type="button"
                      className="btn btn-ghost btn-sm copy-button"
                      onClick={copyResult}
                    >
                      {copied ? "✓ Result copied" : "Copy result summary"}
                    </button>
                  </div>
                )}

                <p className="result-foot">
                  Educational estimate only — not a medical diagnosis.
                </p>
              </aside>
            </div>

            {results && (
              <div className="card compare-card">
                <div className="compare-head">
                  <div>
                    <span className="eyebrow">Live comparison</span>
                    <h3>Same patient, three models</h3>
                    <p>Select a model to view its full result above.</p>
                  </div>

                  {submittedTruth !== null && (
                    <span className="truth-pill">
                      Known outcome:{" "}
                      <b>
                        {submittedTruth === 1
                          ? "Heart disease present"
                          : "No heart disease"}
                      </b>
                    </span>
                  )}
                </div>

                <div className="compare-grid">
                  {MODEL_ORDER.map((key) => {
                    const modelResult = results[key];
                    if (!modelResult) return null;

                    const percent = Math.max(
                      0,
                      Math.min(100, Number(modelResult.estimated_probability) * 100)
                    );
                    const risk = getRiskInfo(percent);
                    const matches =
                      submittedTruth === null
                        ? null
                        : Number(modelResult.prediction) === submittedTruth;

                    return (
                      <button
                        type="button"
                        key={key}
                        className={`model-card ${
                          selectedModel === key ? "selected" : ""
                        }`}
                        onClick={() => setSelectedModel(key)}
                      >
                        <div className="model-head">
                          <div>
                            <strong>{MODEL_META[key].short}</strong>
                            <span>Test accuracy {MODEL_META[key].accuracy}</span>
                          </div>
                          {key === "hybrid" && (
                            <span className="tag tag-accent">Proposed</span>
                          )}
                        </div>

                        <div className="model-prob">
                          <span className={`model-number risk-${risk.key}`}>
                            {percent.toFixed(1)}%
                          </span>
                          <span className="model-state">{risk.category}</span>
                        </div>

                        <div className="model-track">
                          <span
                            className={`risk-${risk.key}`}
                            style={{ width: `${percent}%` }}
                          />
                        </div>

                        <p className="model-desc">{modelResult.result}</p>

                        <div className="model-foot">
                          {matches === null ? (
                            <span>Live prediction</span>
                          ) : (
                            <span className={matches ? "match" : "miss"}>
                              {matches
                                ? "✓ Matches known outcome"
                                : "✗ Differs from outcome"}
                            </span>
                          )}
                          <span className="model-link">
                            {selectedModel === key ? "Viewing" : "View details"}
                          </span>
                        </div>
                      </button>
                    );
                  })}
                </div>
              </div>
            )}
          </div>
        </section>

        {/* FUTURE */}
        <section className="section" id="future">
          <div className="wrap">
            <div className="section-head reveal">
              <span className="eyebrow">
                <span className="eyebrow-dot" />
                05 — Next
              </span>
              <h2>What comes next.</h2>
            </div>

            <div className="future-grid">
              {[
                ["01", "More datasets", "Validate on larger and more diverse patient populations."],
                ["02", "Model optimization", "Explore tuning, calibration and additional ensemble methods."],
                ["03", "Explainable AI", "Replace heuristics with model-driven explanations such as SHAP."],
                ["04", "Deployment", "Ship with secure, reliable and observable infrastructure."],
              ].map(([number, title, text]) => (
                <div className="future-item reveal" key={number}>
                  <span>{number}</span>
                  <h3>{title}</h3>
                  <p>{text}</p>
                </div>
              ))}
            </div>
          </div>
        </section>
      </main>

      <footer className="site-footer">
        <div className="wrap footer-top">
          <a href="#home" className="brand-link" aria-label="CardioPredict home">
            <Brand />
          </a>
          <p>
            Hybrid feature selection and ensemble learning for heart disease
            prediction.
          </p>
        </div>
        <div className="wrap footer-bottom">
          <small>Academic minor project · Machine learning</small>
          <small>
            Educational and research use only. Not a substitute for
            professional medical advice.
          </small>
        </div>
      </footer>

      {lightbox && (
        <div
          className="lightbox"
          role="dialog"
          aria-modal="true"
          aria-label={lightbox.title}
          onClick={() => setLightbox(null)}
        >
          <div className="lightbox-panel" onClick={(event) => event.stopPropagation()}>
            <div className="lightbox-head">
              <div>
                <h3>{lightbox.title}</h3>
                <p>{lightbox.description}</p>
              </div>
              <button
                type="button"
                className="icon-button"
                onClick={() => setLightbox(null)}
                aria-label="Close enlarged graph"
              >
                <svg
                  width="16"
                  height="16"
                  viewBox="0 0 24 24"
                  fill="none"
                  stroke="currentColor"
                  strokeWidth="2"
                  strokeLinecap="round"
                  aria-hidden="true"
                >
                  <path d="M6 6l12 12M18 6 6 18" />
                </svg>
              </button>
            </div>
            <div className="lightbox-media">
              <img src={lightbox.image} alt={lightbox.title} />
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

export default App;
