import { useEffect, useMemo, useState } from "react";
import {
  Activity,
  ArrowUpRight,
  Check,
  ChevronDown,
  CircleAlert,
  FileText,
  LoaderCircle,
  Newspaper,
  Sparkles,
} from "lucide-react";
import { Link } from "react-router-dom";

const CATEGORY_DETAILS = {
  business: { label: "Business", color: "#78d8ba", number: "01" },
  entertainment: { label: "Entertainment", color: "#d0a6ff", number: "02" },
  politics: { label: "Politics", color: "#f6bc72", number: "03" },
  sport: { label: "Sport", color: "#76b7ff", number: "04" },
  tech: { label: "Tech", color: "#fb8296", number: "05" },
};

function percentage(value) {
  if (typeof value !== "number" || Number.isNaN(value)) return "—";
  return `${(value * 100).toFixed(1)}%`;
}

export default function App() {
  const [models, setModels] = useState([]);
  const [modelId, setModelId] = useState("");
  const [title, setTitle] = useState("");
  const [content, setContent] = useState("");
  const [result, setResult] = useState(null);
  const [loadingModels, setLoadingModels] = useState(true);
  const [predicting, setPredicting] = useState(false);
  const [apiError, setApiError] = useState("");
  const [health, setHealth] = useState("checking");

  useEffect(() => {
    let active = true;
    Promise.all([
      fetch("/api/models/").then(async (response) => {
        if (!response.ok) throw new Error("Impossible de charger les modèles du backend.");
        return response.json();
      }),
      fetch("/api/health/").then((response) => response.json()),
    ])
      .then(([modelData, healthData]) => {
        if (!active) return;
        const available = modelData.models ?? [];
        setModels(available);
        setModelId(available[0]?.id ?? "");
        setHealth(healthData.status === "ok" ? "online" : "offline");
        if (available.length === 0) {
          setApiError("Aucun modèle n’est publié avec l’API.");
        }
      })
      .catch((error) => {
        if (!active) return;
        setHealth("offline");
        setApiError(error.message);
      })
      .finally(() => active && setLoadingModels(false));
    return () => {
      active = false;
    };
  }, []);

  const selectedModel = useMemo(
    () => models.find((model) => model.id === modelId),
    [models, modelId],
  );
  const rankedScores = useMemo(
    () =>
      [...(result?.class_scores ?? [])].sort(
        (left, right) => (right.score ?? 0) - (left.score ?? 0),
      ),
    [result],
  );

  async function submitArticle(event) {
    event.preventDefault();
    setApiError("");
    setResult(null);
    setPredicting(true);
    try {
      const response = await fetch("/api/predict/", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ model_id: modelId, title, content }),
      });
      const payload = await response.json();
      if (!response.ok) throw new Error(payload.detail || payload.error || "La prédiction a échoué.");
      setResult(payload);
    } catch (error) {
      setApiError(error.message);
    } finally {
      setPredicting(false);
    }
  }

  function loadExample() {
    setTitle("BBC News: a sample headline about technology");
    setContent(
      "The latest developments in technology are changing how people work and communicate. Researchers and companies are introducing new services, while regulators consider the impact on consumers and businesses.",
    );
    setResult(null);
    setApiError("");
  }

  const predictedCategory = result ? CATEGORY_DETAILS[result.category] : null;

  return (
    <main className="app-shell">
      <header className="topbar">
        <a className="brand" href="/" aria-label="BBC classifier home">
          <span className="brand-mark"><Newspaper size={19} strokeWidth={1.8} /></span>
          <span>BBC<span className="brand-light">/CLASSIFIER</span></span>
        </a>
        <div className="topbar-meta">
          <span className={`service-status ${health}`}>
            <i />
            {health === "online" ? "API connectée" : health === "checking" ? "Connexion…" : "API hors ligne"}
          </span>
          <nav className="top-navigation" aria-label="Navigation principale">
            <Link to="/">Classifier</Link>
            <Link to="/performance">Performances</Link>
          </nav>
          <span className="course-tag">MÉGADONNÉES · GROUPE 29</span>
        </div>
      </header>

      <section className="hero">
        <div className="hero-copy">
          <div className="eyebrow"><span /> NLP · CLASSIFICATION MULTICLASSE</div>
          <h1>Une histoire.<br /><em>Cinq univers.</em></h1>
          <p>
            Testez les modèles entraînés sur les archives BBC. Collez un article
            et découvrez la catégorie prédite, avec les scores des cinq classes.
          </p>
          <div className="hero-footnote">
            <span className="footnote-line" />
            DATASET BBC NEWS ARCHIVE <span>·</span> 2 225 ARTICLES
          </div>
        </div>

        <div className="category-orbit" aria-label="Les cinq catégories du dataset">
          <div className="orbit-ring orbit-ring-one" />
          <div className="orbit-ring orbit-ring-two" />
          <div className="orbit-center"><Newspaper size={29} strokeWidth={1.3} /></div>
          {Object.entries(CATEGORY_DETAILS).map(([key, category], index) => (
            <div className={`orbit-item orbit-item-${index + 1}`} key={key}>
              <span className="orbit-dot" style={{ "--category": category.color }} />
              <span>{category.label}</span>
            </div>
          ))}
          <span className="orbit-caption">BBC · 2004—2005</span>
        </div>
      </section>

      <section className="workspace">
        <div className="section-heading">
          <div>
            <span className="section-index">01 / TESTER UN ARTICLE</span>
            <h2>Quel est son sujet ?</h2>
          </div>
          <button className="text-button" type="button" onClick={loadExample}>
            Charger un exemple <ArrowUpRight size={15} />
          </button>
        </div>

        <div className="workspace-grid">
          <form className="article-form panel" onSubmit={submitArticle}>
            <label className="field-label" htmlFor="model">
              MODÈLE ENTRAÎNÉ
              <span className="field-hint">Sélectionnez une expérience sauvegardée</span>
            </label>
            <div className="select-wrap">
              <select
                id="model"
                value={modelId}
                onChange={(event) => {
                  setModelId(event.target.value);
                  setResult(null);
                }}
                disabled={loadingModels || models.length === 0}
              >
                {loadingModels && <option value="">Chargement des modèles…</option>}
                {!loadingModels && models.length === 0 && <option value="">Aucun modèle trouvé</option>}
                {models.map((model) => (
                  <option value={model.id} key={model.id}>{model.name}</option>
                ))}
              </select>
              <ChevronDown size={16} aria-hidden="true" />
            </div>
            {selectedModel && (
              <div className="model-meta">
                <span>{selectedModel.representation}</span>
                <span>{selectedModel.selection}</span>
                <span>{selectedModel.classifier}</span>
                {selectedModel.test_metrics && (
                  <span className="model-f1">Test F1 macro {percentage(selectedModel.test_metrics.f1_macro)}</span>
                )}
              </div>
            )}

            <div className="form-divider" />
            <label className="field-label" htmlFor="title">
              TITRE <span className="optional">(OPTIONNEL)</span>
            </label>
            <input
              id="title"
              maxLength={500}
              placeholder="Ex. The future of digital broadcasting"
              value={title}
              onChange={(event) => setTitle(event.target.value)}
            />

            <label className="field-label content-label" htmlFor="content">
              CONTENU DE L’ARTICLE
              <span className="field-hint">En anglais · jusqu’à 30 000 caractères</span>
            </label>
            <textarea
              id="content"
              maxLength={30000}
              placeholder="Collez ici le texte de l’article à classifier…"
              value={content}
              onChange={(event) => setContent(event.target.value)}
              rows={8}
            />
            <div className="form-bottom">
              <span className="character-count">{content.length.toLocaleString("fr-FR")} / 30 000</span>
              <button
                className="predict-button"
                type="submit"
                disabled={predicting || loadingModels || !modelId || (!title.trim() && !content.trim())}
              >
                {predicting ? <LoaderCircle className="spin" size={17} /> : <Sparkles size={17} />}
                {predicting ? "Analyse en cours…" : "Classifier l’article"}
              </button>
            </div>
          </form>

          <aside className={`result-panel panel ${result ? "has-result" : ""}`}>
            {!result && !apiError && (
              <div className="empty-result">
                <div className="empty-icon"><FileText size={22} /></div>
                <span className="section-index">02 / RÉSULTAT</span>
                <h3>Votre analyse<br />apparaîtra ici.</h3>
                <p>Choisissez un modèle, ajoutez un article et lancez la classification.</p>
                <div className="empty-rule"><span /></div>
                <span className="empty-note">CLASSEMENT PARMI 5 CATÉGORIES</span>
              </div>
            )}

            {apiError && (
              <div className="error-result" role="alert">
                <CircleAlert size={20} />
                <span className="section-index">ERREUR DE SERVICE</span>
                <p>{apiError}</p>
                <span className="error-hint">Vérifiez que l’API et ses artefacts de modèles sont disponibles.</span>
              </div>
            )}

            {result && predictedCategory && (
              <div className="prediction-result" aria-live="polite">
                <span className="section-index">02 / RÉSULTAT DU MODÈLE</span>
                <div className="prediction-category" style={{ "--category": predictedCategory.color }}>
                  <span className="prediction-number">{predictedCategory.number}</span>
                  <div>
                    <span className="prediction-overline">CATÉGORIE PRÉDITE</span>
                    <h3>{predictedCategory.label}</h3>
                  </div>
                  <span className="result-check"><Check size={17} /></span>
                </div>
                <p className="prediction-model">{result.model_name}</p>
                <div className="score-heading">
                  <span>SCORES PAR CATÉGORIE</span>
                  <span>SCORE ESTIMÉ</span>
                </div>
                <div className="score-list">
                  {rankedScores.map((item) => {
                    const category = CATEGORY_DETAILS[item.category] ?? {
                      label: item.category,
                      color: "#93a2b5",
                    };
                    const value = typeof item.score === "number" ? item.score : 0;
                    return (
                      <div className="score-row" key={item.category}>
                        <span>{category.label}</span>
                        <div className="score-track">
                          <span style={{ width: `${Math.min(value * 100, 100)}%`, background: category.color }} />
                        </div>
                        <span className="score-value">{percentage(item.score)}</span>
                      </div>
                    );
                  })}
                </div>
                <p className="score-disclaimer">
                  Scores estimatifs, non calibrés comme des probabilités. {result.processed_terms} termes analysés.
                </p>
              </div>
            )}
          </aside>
        </div>
      </section>

      <section className="method-strip">
        <div><Activity size={17} /><span>SPARK MLlib</span><small>TF-IDF & Naive Bayes</small></div>
        <div><span className="method-knn">K</span><span>K-NEAREST NEIGHBORS</span><small>Scikit-learn · distance euclidienne</small></div>
        <div><span className="macro-symbol">F₁</span><span>F1 MACRO</span><small>Métrique principale du projet</small></div>
      </section>

      <footer className="footer">
        <span>PROJET MÉGADONNÉES · YAHYA BOUCHAK · GROUPE 29</span>
        <span>PRÉDICTIONS VIA API · MODÈLES PRÉ-ENTRAÎNÉS</span>
      </footer>
    </main>
  );
}
