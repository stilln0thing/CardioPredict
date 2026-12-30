
import { useEffect, useRef, useState } from "react";
import "./App.css";

const API_BASE =
  import.meta.env.VITE_API_URL || "http://127.0.0.1:5000";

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
    description: "Age in years",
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
    label: "Chest Pain Type",
    type: "select",
    options: [
      { value: 1, label: "Typical Angina" },
      { value: 2, label: "Atypical Angina" },
      { value: 3, label: "Non-anginal Pain" },
      { value: 4, label: "Asymptomatic" },
    ],
  },
  {
    name: "trestbps",
    label: "Resting Blood Pressure",
    type: "number",
    min: 50,
    max: 250,
    description: "mm Hg",
  },
  {
    name: "chol",
    label: "Serum Cholesterol",
    type: "number",
    min: 50,
    max: 700,
    description: "mg/dl",
  },
  {
    name: "fbs",
    label: "Fasting Blood Sugar",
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
      { value: 1, label: "ST-T Wave Abnormality" },
      { value: 2, label: "Left Ventricular Hypertrophy" },
    ],
  },
  {
    name: "thalach",
    label: "Maximum Heart Rate",
    type: "number",
    min: 50,
    max: 250,
    description: "Maximum heart rate achieved",
  },
  {
    name: "exang",
    label: "Exercise-Induced Angina",
    type: "select",
    options: [
      { value: 0, label: "No" },
      { value: 1, label: "Yes" },
    ],
  },
  {
    name: "oldpeak",
    label: "ST Depression (Oldpeak)",
    type: "number",
    min: 0,
    max: 10,
    step: 0.1,
    description: "Exercise-induced ST depression",
  },
  {
    name: "slope",
    label: "Slope of Peak Exercise ST Segment",
    type: "select",
    options: [
      { value: 1, label: "Upsloping" },
      { value: 2, label: "Flat" },
      { value: 3, label: "Downsloping" },
    ],
  },
  {
    name: "ca",
    label: "Number of Major Vessels",
    type: "select",
    options: [
      { value: 0, label: "0" },
      { value: 1, label: "1" },
      { value: 2, label: "2" },
      { value: 3, label: "3" },
    ],
  },
  {
    name: "thal",
    label: "Thalassemia",
    type: "select",
    options: [
      { value: 3, label: "Normal" },
      { value: 6, label: "Fixed Defect" },
      { value: 7, label: "Reversible Defect" },
    ],
  },
];

const selectedFeatures = [
  "Chest Pain Type",
  "Resting Blood Pressure",
  "Cholesterol",
  "Maximum Heart Rate",
  "ST Depression",
  "Major Vessels",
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

const evaluationGraphs = [
  {
    title: "Model Performance Comparison",
    description: "Comparison of evaluation metrics across all three models.",
    image: "/graphs/model_comparison.png",
    wide: true,
  },
  {
    title: "ROC Curve Comparison",
    description: "Comparison of ROC curves and AUC scores.",
    image: "/graphs/roc_curve_comparison.png",
    wide: true,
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
    wide: true,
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

function useCountUp(target, duration = 950) {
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
  if (Number(data.fbs) === 1) add("risk", "Fasting blood sugar above 120 mg/dl");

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
  const resultRef = useRef(null);

  const result = results ? results[selectedModel] : null;

  useEffect(() => {
    const sections = ["home", "about", "performance", "prediction"]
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
      { rootMargin: "-35% 0px -55% 0px", threshold: 0 }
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
      { threshold: 0.12, rootMargin: "0px 0px -40px 0px" }
    );

    elements.forEach((element) => observer.observe(element));
    return () => observer.disconnect();
  }, []);

  useEffect(() => {
    if (result && resultRef.current && window.innerWidth <= 1050) {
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

    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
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
      (value) =>
        value === "" || value === null || value === undefined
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
      setSubmittedTruth(
        activePresetData ? activePresetData.actual : null
      );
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
      {/* NAVIGATION */}
      <header className="navbar">
        <a href="#home" className="brand">
          <span className="brand-icon">♥</span>
          <span>
            Cardio<span className="brand-highlight">Predict</span>
          </span>
        </a>

        <nav className="nav-links">
          <a
            href="#home"
            className={activeSection === "home" ? "active" : ""}
            aria-current={activeSection === "home" ? "true" : undefined}
          >
            Home
          </a>
          <a
            href="#about"
            className={activeSection === "about" ? "active" : ""}
            aria-current={activeSection === "about" ? "true" : undefined}
          >
            About Project
          </a>
          <a
            href="#performance"
            className={activeSection === "performance" ? "active" : ""}
            aria-current={activeSection === "performance" ? "true" : undefined}
          >
            Performance
          </a>
          <a
            href="#prediction"
            className={activeSection === "prediction" ? "active" : ""}
            aria-current={activeSection === "prediction" ? "true" : undefined}
          >
            Prediction
          </a>
        </nav>

        <a href="#prediction" className="nav-button">
          Try Prediction
        </a>
      </header>

      <main>
        {/* HERO SECTION */}
        <section className="hero-section" id="home">
          <div className="hero-content reveal">
            <div className="eyebrow">
              MACHINE LEARNING BASED HEALTHCARE PROJECT
            </div>

            <h1>
              Heart Disease
              <br />
              <span>Prediction System</span>
            </h1>

            <p>
              An intelligent prediction system combining hybrid
              feature selection and ensemble learning techniques
              to analyze cardiovascular health indicators.
            </p>

            <div className="hero-actions">
              <a href="#prediction" className="primary-button">
                Try Prediction <span>→</span>
              </a>

              <a href="#about" className="secondary-button">
                Explore Project
              </a>
            </div>

            <div className="hero-points">
              <span>✓ Hybrid Feature Selection</span>
              <span>✓ Ensemble Learning</span>
              <span>✓ Machine Learning</span>
            </div>
          </div>

          <div className="hero-visual reveal">
            <div className="heart-circle">
              <div className="heart-symbol">♥</div>
              <div className="pulse-line">
                <svg viewBox="0 0 400 100" preserveAspectRatio="none">
                  <polyline
                    points="0,50 90,50 115,50 135,20 155,80 180,5 205,65 225,50 400,50"
                    fill="none"
                    stroke="currentColor"
                    strokeWidth="3"
                  />
                </svg>
              </div>
            </div>

            <div className="floating-card floating-card-one">
              <span className="floating-icon">✚</span>
              <div>
                <strong>AI Powered</strong>
                <small>ML Prediction</small>
              </div>
            </div>

            <div className="floating-card floating-card-two">
              <span className="floating-icon">⌁</span>
              <div>
                <strong>13 Features</strong>
                <small>Patient Parameters</small>
              </div>
            </div>
          </div>
        </section>

        {/* PROJECT HIGHLIGHTS */}
        <section className="highlights-section">
          <div className="highlight-card reveal">
            <span className="highlight-number">303</span>
            <span className="highlight-label">Dataset Records</span>
          </div>

          <div className="highlight-card reveal">
            <span className="highlight-number">13</span>
            <span className="highlight-label">Input Features</span>
          </div>

          <div className="highlight-card reveal">
            <span className="highlight-number">7</span>
            <span className="highlight-label">Selected Features</span>
          </div>

          <div className="highlight-card reveal">
            <span className="highlight-number">3</span>
            <span className="highlight-label">Learning Models</span>
          </div>
        </section>

        {/* ABOUT PROJECT */}
        <section className="section about-section" id="about">
          <div className="section-heading reveal">
            <span className="section-label">ABOUT THE PROJECT</span>
            <h2>Making Heart Disease Prediction Smarter</h2>
            <p>
              A machine learning approach that combines feature
              selection techniques with ensemble learning to
              study patterns in cardiovascular health data.
            </p>
          </div>

          <div className="about-grid">
            <article className="info-card reveal">
              <div className="info-icon">◎</div>
              <h3>Problem Statement</h3>
              <p>
                Heart disease prediction involves analyzing multiple
                medical parameters. Selecting relevant features and
                choosing an effective predictive model are important
                machine learning challenges.
              </p>
            </article>

            <article className="info-card reveal">
              <div className="info-icon">⌖</div>
              <h3>Project Objective</h3>
              <p>
                To develop a machine learning system using hybrid
                feature selection and ensemble learning for predicting
                the presence of heart disease from patient attributes.
              </p>
            </article>

            <article className="info-card reveal">
              <div className="info-icon">⚙</div>
              <h3>Proposed Approach</h3>
              <p>
                The system combines Mutual Information and Recursive
                Feature Elimination for feature selection, followed
                by a soft-voting ensemble of machine learning classifiers.
              </p>
            </article>
          </div>
        </section>

        {/* METHODOLOGY */}
        <section className="section methodology-section">
          <div className="section-heading reveal">
            <span className="section-label">PROJECT METHODOLOGY</span>
            <h2>How the System Works</h2>
            <p>
              The complete workflow from dataset collection to
              final prediction.
            </p>
          </div>

          <div className="workflow">
            {[
              ["01", "Dataset Collection", "UCI Heart Disease dataset"],
              ["02", "Preprocessing", "Missing value handling and cleaning"],
              ["03", "Feature Selection", "Mutual Information + RFE"],
              [
                "04",
                "Model Training",
                "Logistic Regression, Random Forest and SVC",
              ],
              ["05", "Ensemble Learning", "Soft Voting Classifier"],
              ["06", "Prediction", "Flask API and React interface"],
            ].map(([number, title, description]) => (
              <div className="workflow-item reveal" key={number}>
                <span className="workflow-number">{number}</span>
                <div>
                  <h3>{title}</h3>
                  <p>{description}</p>
                </div>
              </div>
            ))}
          </div>
        </section>

        {/* PERFORMANCE DASHBOARD */}
        <section className="section performance-section" id="performance">
          <div className="section-heading reveal">
            <span className="section-label">MODEL EVALUATION</span>
            <h2>Model Performance Dashboard</h2>
            <p>
              Preliminary evaluation on the held-out test set of
              the UCI Heart Disease dataset.
            </p>
          </div>

          {/* SUMMARY CARDS */}
          <div className="performance-cards">
            <article className="metric-card reveal">
              <span className="metric-title">Best Test Accuracy</span>
              <strong>88.52%</strong>
              <span className="metric-caption">
                Random Forest and Hybrid Ensemble
              </span>
            </article>

            <article className="metric-card reveal">
              <span className="metric-title">Hybrid Precision</span>
              <strong>86.21%</strong>
              <span className="metric-caption">Hybrid Ensemble</span>
            </article>

            <article className="metric-card reveal">
              <span className="metric-title">Best ROC-AUC</span>
              <strong>95.62%</strong>
              <span className="metric-caption">Random Forest</span>
            </article>
          </div>

          {/* COMPARISON TABLE */}
          <div className="comparison-card reveal">
            <div className="comparison-heading">
              <div>
                <h3>Performance Comparison</h3>
                <p>
                  Test-set evaluation of three machine learning models
                </p>
              </div>
              <span className="dataset-badge">
                80:20 Train-Test Split
              </span>
            </div>

            <div className="table-wrapper">
              <table className="comparison-table">
                <thead>
                  <tr>
                    <th>Evaluation Metric</th>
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
                      <td
                        className={
                          ["Accuracy", "Recall", "F1-Score", "ROC-AUC"].includes(
                            item.metric
                          )
                            ? "best-cell"
                            : ""
                        }
                      >
                        {item.randomForest}
                        {["Accuracy", "Recall", "F1-Score", "ROC-AUC"].includes(
                          item.metric
                        ) && <span className="best-value"> *</span>}
                      </td>
                      <td
                        className={
                          ["Accuracy", "Precision", "Specificity"].includes(
                            item.metric
                          )
                            ? "best-cell"
                            : ""
                        }
                      >
                        {item.hybrid}
                        {["Accuracy", "Precision", "Specificity"].includes(
                          item.metric
                        ) && <span className="best-value"> *</span>}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <p className="metric-footnote">
              * Highest value for the corresponding metric.
            </p>
          </div>

          {/* SELECTED FEATURES */}
          <div className="feature-card reveal">
            <div>
              <span className="section-label">
                HYBRID FEATURE SELECTION
              </span>
              <h3>Seven Selected Features</h3>
              <p>
                Features selected using Mutual Information and
                Recursive Feature Elimination.
              </p>
            </div>

            <div className="feature-tags">
              {selectedFeatures.map((feature) => (
                <span key={feature}>{feature}</span>
              ))}
            </div>
          </div>

          {/* GRAPHICAL EVALUATION */}
          <div className="graphs-section">
            <div className="section-heading reveal">
              <span className="section-label">VISUAL ANALYSIS</span>
              <h2>Model Evaluation Graphs</h2>
              <p>
                Graphical comparison of model performance,
                classification results and prediction capabilities.
              </p>
            </div>

            <div className="graphs-grid">
              {evaluationGraphs.map((graph) => (
                <article
                  className={`graph-card reveal ${
                    graph.wide ? "graph-card-wide" : ""
                  }`}
                  key={graph.image}
                >
                  <h3>{graph.title}</h3>
                  <p>{graph.description}</p>
                  <button
                    type="button"
                    className="graph-image-button"
                    onClick={() => setLightbox(graph)}
                    aria-label={`Enlarge ${graph.title}`}
                  >
                    <img
                      src={graph.image}
                      alt={graph.title}
                      loading="lazy"
                    />
                    <span className="graph-zoom-hint">Click to enlarge</span>
                  </button>
                </article>
              ))}
            </div>
          </div>

          {/* EVALUATION NOTE */}
          <div className="evaluation-note reveal">
            <strong>Evaluation Note</strong>
            <p>
              Random Forest and Hybrid Ensemble achieved the highest
              test accuracy of 88.52%. Hybrid Ensemble achieved the
              highest precision (86.21%) and specificity (87.88%),
              while Random Forest achieved the highest recall (96.43%),
              F1-score (88.52%) and ROC-AUC (95.62%). These are
              preliminary results from a relatively small dataset
              and do not establish clinical effectiveness.
            </p>
          </div>
        </section>

        {/* PREDICTION FORM */}
        <section className="section prediction-section" id="prediction">
          <div className="section-heading reveal">
            <span className="section-label">HEART DISEASE ANALYSIS</span>
            <h2>Try the Prediction System</h2>
            <p>
              Enter the 13 patient parameters below to obtain a
              prediction from the trained machine learning model.
            </p>
          </div>

          <div className="prediction-layout">
            <form className="prediction-form" onSubmit={handleSubmit}>
              <div className="form-heading">
                <div>
                  <h3>Patient Information</h3>
                  <p>Complete all fields to generate a prediction.</p>
                </div>
                <span className="field-count">13 FEATURES</span>
              </div>

              <div className="preset-row">
                <span className="preset-label">
                  Real dataset cases · click to fill the form
                </span>
                <div className="preset-buttons">
                  {presets.map((preset) => (
                    <button
                      type="button"
                      key={preset.id}
                      className={`preset-button preset-${preset.id} ${
                        activePreset === preset.id ? "active" : ""
                      }`}
                      onClick={() => applyPreset(preset)}
                    >
                      {preset.label}
                    </button>
                  ))}
                </div>
              </div>

              <div className="form-grid">
                {fields.map((field) => (
                  <div className="form-group" key={field.name}>
                    <label htmlFor={field.name}>
                      {field.label}
                    </label>

                    {field.type === "select" ? (
                      <select
                        id={field.name}
                        name={field.name}
                        value={formData[field.name]}
                        onChange={handleChange}
                      >
                        {field.options.map((option) => (
                          <option
                            key={option.value}
                            value={option.value}
                          >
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

                    {field.description && (
                      <small>{field.description}</small>
                    )}
                  </div>
                ))}
              </div>

              {error && (
                <div className="error-message">
                  {error}
                </div>
              )}

              <div className="form-actions">
                <button
                  type="submit"
                  className="primary-button submit-button"
                  disabled={loading}
                >
                  {loading
                    ? "Analyzing..."
                    : "Predict Heart Disease →"}
                </button>

                <button
                  type="button"
                  className="reset-button"
                  onClick={resetForm}
                >
                  Reset Form
                </button>
              </div>
            </form>

            {/* PREDICTION RESULT */}
            <aside className="result-panel" ref={resultRef} aria-live="polite">
              <div className="result-icon">♥</div>
              <span className="section-label">PREDICTION RESULT</span>
              <h3>Your Result</h3>

              {!result && !loading && (
                <div className="empty-result">
                  <div className="empty-result-icon">⌁</div>
                  <p>
                    Your prediction will appear here after you
                    submit the patient information.
                  </p>
                </div>
              )}

              {loading && (
                <div className="loading-result">
                  <div className="analysis-heading">
                    <div className="loader mini"></div>
                    <p>Analyzing patient parameters...</p>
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
                        <span className="step-marker">
                          {index < loadingStep ? "✓" : index + 1}
                        </span>
                        <span>{step}</span>
                      </li>
                    ))}
                  </ol>
                </div>
              )}

              {result && (
                <div className="prediction-result">
                  <div className="result-model-row">
                    <span className="result-model-tag">
                      {result.model_name ||
                        MODEL_META[selectedModel]?.name}
                    </span>
                  </div>

                  <span
                    className={`result-status ${
                      Number(result.prediction) === 1
                        ? "positive"
                        : "negative"
                    }`}
                  >
                    {Number(result.prediction) === 1
                      ? "Higher likelihood"
                      : "Lower likelihood"}
                  </span>

                  <h4>{result.result}</h4>

                  {submittedTruth !== null && (
                    <div
                      className={`truth-banner ${
                        Number(result.prediction) === submittedTruth
                          ? "match"
                          : "miss"
                      }`}
                    >
                      <span>Known dataset outcome</span>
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

                  <RiskGauge
                    probability={result.estimated_probability}
                  />

                  <span
                    className={`risk-category risk-${resultRisk.key}`}
                  >
                    {resultRisk.category}
                  </span>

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

                  <p className="result-disclaimer">
                    {result.message ||
                      result.disclaimer ||
                      "This result is an educational machine learning estimate, not a medical diagnosis."}
                  </p>

                  <button
                    type="button"
                    className="copy-button"
                    onClick={copyResult}
                  >
                    {copied ? "✓ Result copied!" : "Copy result summary"}
                  </button>
                </div>
              )}

              <div className="result-footer">
                Powered by Hybrid Feature Selection and Ensemble Learning
              </div>
            </aside>
          </div>

          {/* LIVE MODEL COMPARISON */}
          {results && (
            <div className="model-compare">
              <div className="model-compare-heading">
                <div>
                  <span className="section-label">
                    LIVE MODEL COMPARISON
                  </span>
                  <h3>Same patient, three models</h3>
                  <p>
                    Click a card to inspect that model's detailed
                    result in the panel above.
                  </p>
                </div>

                {submittedTruth !== null && (
                  <span className="truth-pill">
                    Known outcome:{" "}
                    {submittedTruth === 1
                      ? "Heart disease present"
                      : "No heart disease"}
                  </span>
                )}
              </div>

              <div className="model-compare-grid">
                {MODEL_ORDER.map((key) => {
                  const modelResult = results[key];
                  if (!modelResult) return null;

                  const percent = Math.max(
                    0,
                    Math.min(
                      100,
                      Number(modelResult.estimated_probability) * 100
                    )
                  );
                  const risk = getRiskInfo(percent);
                  const matches =
                    submittedTruth === null
                      ? null
                      : Number(modelResult.prediction) ===
                        submittedTruth;

                  return (
                    <button
                      type="button"
                      key={key}
                      className={`model-card model-card-${key} ${
                        selectedModel === key ? "selected" : ""
                      }`}
                      onClick={() => setSelectedModel(key)}
                    >
                      <div className="model-card-head">
                        <div>
                          <strong>{MODEL_META[key].short}</strong>
                          <small>
                            Test accuracy {MODEL_META[key].accuracy}
                          </small>
                        </div>
                        {key === "hybrid" && (
                          <span className="proposed-tag">Proposed</span>
                        )}
                      </div>

                      <div className="model-card-value-row">
                        <span
                          className={`model-card-percent risk-${risk.key}`}
                        >
                          {percent.toFixed(1)}%
                        </span>
                        <span
                          className={`model-card-pred ${
                            Number(modelResult.prediction) === 1
                              ? "pos"
                              : "neg"
                          }`}
                        >
                          {Number(modelResult.prediction) === 1
                            ? "Higher likelihood"
                            : "Lower likelihood"}
                        </span>
                      </div>

                      <div className="model-card-track">
                        <div
                          className={`model-card-fill risk-${risk.key}`}
                          style={{ width: `${percent}%` }}
                        ></div>
                      </div>

                      <p className="model-card-result">
                        {modelResult.result}
                      </p>

                      <div className="model-card-foot">
                        <span>{risk.category}</span>
                        {matches !== null && (
                          <span
                            className={`truth-match ${
                              matches ? "match" : "miss"
                            }`}
                          >
                            {matches
                              ? "✓ Matches truth"
                              : "✗ Misses truth"}
                          </span>
                        )}
                      </div>

                      <span className="view-detail">
                        {selectedModel === key
                          ? "● Viewing details above"
                          : "Click to view details"}
                      </span>
                    </button>
                  );
                })}
              </div>
            </div>
          )}
        </section>

        {/* FUTURE WORK */}
        <section className="section future-section">
          <div className="section-heading reveal">
            <span className="section-label">FUTURE ENHANCEMENTS</span>
            <h2>What's Next?</h2>
          </div>

          <div className="future-grid">
            <div className="future-item reveal">
              <span>01</span>
              <h3>More Datasets</h3>
              <p>
                Evaluate the system using larger and more diverse datasets.
              </p>
            </div>

            <div className="future-item reveal">
              <span>02</span>
              <h3>Model Optimization</h3>
              <p>
                Explore hyperparameter tuning and additional ensemble methods.
              </p>
            </div>

            <div className="future-item reveal">
              <span>03</span>
              <h3>Explainable AI</h3>
              <p>
                Integrate SHAP or similar techniques to explain predictions.
              </p>
            </div>

            <div className="future-item reveal">
              <span>04</span>
              <h3>Deployment</h3>
              <p>
                Deploy the application with secure and reliable infrastructure.
              </p>
            </div>
          </div>
        </section>
      </main>

      {/* FOOTER */}
      <footer className="footer">
        <a href="#home" className="brand footer-brand">
          <span className="brand-icon">♥</span>
          <span>
            Cardio<span className="brand-highlight">Predict</span>
          </span>
        </a>

        <p>
          Hybrid Feature Selection + Ensemble Learning for Heart
          Disease Prediction
        </p>

        <small>
          Academic Minor Project | Machine Learning
        </small>

        <small className="footer-disclaimer">
          This application is for educational and research purposes only.
          It is not a substitute for professional medical advice.
        </small>
      </footer>

      {/* GRAPH LIGHTBOX */}
      {lightbox && (
        <div
          className="lightbox-overlay"
          role="dialog"
          aria-modal="true"
          aria-label={lightbox.title}
          onClick={() => setLightbox(null)}
        >
          <div
            className="lightbox-content"
            onClick={(event) => event.stopPropagation()}
          >
            <button
              type="button"
              className="lightbox-close"
              onClick={() => setLightbox(null)}
              aria-label="Close enlarged graph"
            >
              ×
            </button>
            <h3>{lightbox.title}</h3>
            <p>{lightbox.description}</p>
            <img src={lightbox.image} alt={lightbox.title} />
          </div>
        </div>
      )}
    </div>
  );
}

export default App;
