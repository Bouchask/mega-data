import { useMemo, useState } from "react";
import { Activity, ArrowLeft, BarChart3, CircleHelp, Target } from "lucide-react";
import { Link } from "react-router-dom";
import { CATEGORIES, EXPERIMENTS } from "./data/performance.js";

const BEST_EXPERIMENT = EXPERIMENTS.reduce((best, item) =>
  item.f1 > best.f1 ? item : best,
);

function percentage(value) {
  return `${(value * 100).toFixed(2)}%`;
}

function confusionTotals(matrix) {
  return {
    row: matrix.map((row) => row.reduce((sum, value) => sum + value, 0)),
    column: CATEGORIES.map((_, column) =>
      matrix.reduce((sum, row) => sum + row[column], 0),
    ),
  };
}

export default function PerformancePage() {
  const [selectedId, setSelectedId] = useState(BEST_EXPERIMENT.id);
  const selected = EXPERIMENTS.find((item) => item.id === selectedId);
  const rankedExperiments = useMemo(
    () => [...EXPERIMENTS].sort((left, right) => right.f1 - left.f1),
    [],
  );
  const totals = confusionTotals(selected.matrix);

  return (
    <main className="app-shell performance-page">
      <header className="topbar">
        <Link className="brand" to="/" aria-label="Retour au classificateur">
          <span className="brand-mark"><BarChart3 size={19} strokeWidth={1.8} /></span>
          <span>BBC<span className="brand-light">/PERFORMANCE</span></span>
        </Link>
        <nav className="top-navigation" aria-label="Navigation principale">
          <Link to="/">Classifier</Link>
          <Link className="active" to="/performance">Performances</Link>
        </nav>
        <span className="course-tag">MÉGADONNÉES · GROUPE 29</span>
      </header>

      <section className="performance-hero">
        <div className="eyebrow"><span /> ÉVALUATION · JEU DE TEST</div>
        <h1>Mesurer les<br /><em>modèles.</em></h1>
        <p>
          Comparaison des huit expériences enregistrées dans le notebook sur
          427 articles de test. Les modèles TF-IDF marqués comme disponibles
          peuvent également être testés dans le classificateur.
        </p>
        <div className="performance-summary">
          <div>
            <span className="performance-summary-icon"><Target size={17} /></span>
            <span className="section-index">MEILLEUR F1 MACRO</span>
            <strong>{percentage(BEST_EXPERIMENT.f1)}</strong>
            <small>{BEST_EXPERIMENT.name}</small>
          </div>
          <div>
            <span className="performance-summary-icon"><Activity size={17} /></span>
            <span className="section-index">EXPÉRIENCES</span>
            <strong>{EXPERIMENTS.length}</strong>
            <small>Comparées dans le notebook</small>
          </div>
          <div>
            <span className="performance-summary-icon"><BarChart3 size={17} /></span>
            <span className="section-index">JEU DE TEST</span>
            <strong>427</strong>
            <small>Articles · 5 catégories</small>
          </div>
        </div>
      </section>

      <section className="performance-section">
        <div className="section-heading">
          <div>
            <span className="section-index">01 / CLASSEMENT</span>
            <h2>F1 macro par expérience</h2>
          </div>
          <span className="performance-caption">Plus élevé = meilleur équilibre entre classes</span>
        </div>
        <div className="ranking-list">
          {rankedExperiments.map((experiment, index) => (
            <div className="ranking-row" key={experiment.id}>
              <span className="ranking-index">{String(index + 1).padStart(2, "0")}</span>
              <span className="ranking-name">{experiment.name}</span>
              <div
                className="ranking-track"
                role="img"
                aria-label={`${experiment.name}: F1 macro ${percentage(experiment.f1)}`}
              >
                <span
                  className={index === 0 ? "ranking-fill best" : "ranking-fill"}
                  style={{ width: `${experiment.f1 * 100}%` }}
                />
              </div>
              <strong className="ranking-value">{percentage(experiment.f1)}</strong>
              <span className={experiment.apiAvailable ? "availability available" : "availability"}>
                {experiment.apiAvailable ? "API" : "Notebook"}
              </span>
            </div>
          ))}
        </div>
      </section>

      <section className="performance-section">
        <div className="section-heading">
          <div>
            <span className="section-index">02 / COMPARAISON VISUELLE</span>
            <h2>Accuracy et F1 macro</h2>
          </div>
          <span className="performance-caption">Graphiques exportés depuis le notebook</span>
        </div>
        <div className="performance-visual-grid comparison-visuals">
          <figure className="performance-figure panel">
            <img
              src="/performance/f1_macro_comparison.png"
              alt="Graphique comparant le score F1 macro des huit expériences"
              loading="lazy"
            />
            <figcaption>F1 macro — moyenne non pondérée des cinq catégories.</figcaption>
          </figure>
          <figure className="performance-figure panel">
            <img
              src="/performance/accuracy_comparison.png"
              alt="Graphique comparant l’accuracy des huit expériences"
              loading="lazy"
            />
            <figcaption>Accuracy — proportion totale de prédictions correctes.</figcaption>
          </figure>
        </div>
      </section>

      <section className="performance-section">
        <div className="section-heading">
          <div>
            <span className="section-index">03 / COMPARAISON DÉTAILLÉE</span>
            <h2>Métriques sur les données de test</h2>
          </div>
        </div>
        <div className="table-scroll">
          <table className="performance-table">
            <thead>
              <tr>
                <th scope="col">Expérience</th>
                <th scope="col">Accuracy</th>
                <th scope="col">Précision macro</th>
                <th scope="col">Rappel macro</th>
                <th scope="col">F1 macro</th>
                <th scope="col">Temps enregistré (s)</th>
                <th scope="col">Application</th>
              </tr>
            </thead>
            <tbody>
              {EXPERIMENTS.map((experiment) => (
                <tr key={experiment.id}>
                  <th scope="row">
                    <span>{experiment.name}</span>
                    <small>{experiment.representation} · {experiment.selection} · {experiment.classifier}</small>
                  </th>
                  <td>{percentage(experiment.accuracy)}</td>
                  <td>{percentage(experiment.precision)}</td>
                  <td>{percentage(experiment.recall)}</td>
                  <td className={experiment.id === BEST_EXPERIMENT.id ? "best-cell" : ""}>
                    {percentage(experiment.f1)}
                  </td>
                  <td>{experiment.seconds.toFixed(3)}</td>
                  <td>
                    <span className={experiment.apiAvailable ? "table-status available" : "table-status"}>
                      {experiment.apiAvailable ? "Disponible" : "Notebook"}
                    </span>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="metric-note">
          Les durées sont celles consignées par le notebook pour cette exécution;
          elles dépendent de la machine et ne constituent pas une mesure de
          latence de l’API hébergée.
        </p>
      </section>

      <section className="performance-section confusion-section">
        <div className="section-heading">
          <div>
            <span className="section-index">04 / DÉTAIL PAR CATÉGORIE</span>
            <h2>Matrice de confusion</h2>
          </div>
          <label className="matrix-select-label">
            EXPÉRIENCE
            <select
              value={selectedId}
              onChange={(event) => setSelectedId(event.target.value)}
            >
              {EXPERIMENTS.map((experiment) => (
                <option key={experiment.id} value={experiment.id}>{experiment.name}</option>
              ))}
            </select>
          </label>
        </div>
        <div className="matrix-panel panel">
          <div className="matrix-heading">
            <div>
              <span className="section-index">RÉEL ↓ · PRÉDIT →</span>
              <h3>{selected.name}</h3>
            </div>
            <span className="matrix-total">
              {totals.row.reduce((sum, count) => sum + count, 0)} articles de test
            </span>
          </div>
          <div className="table-scroll">
            <table className="confusion-table">
              <thead>
                <tr>
                  <th scope="col">Catégorie réelle</th>
                  {CATEGORIES.map((category) => <th scope="col" key={category}>{category}</th>)}
                  <th scope="col">Support</th>
                </tr>
              </thead>
              <tbody>
                {selected.matrix.map((row, rowIndex) => {
                  const maxCount = Math.max(...row, 1);
                  return (
                    <tr key={CATEGORIES[rowIndex]}>
                      <th scope="row">{CATEGORIES[rowIndex]}</th>
                      {row.map((count, columnIndex) => (
                        <td
                          key={CATEGORIES[columnIndex]}
                          className={rowIndex === columnIndex ? "diagonal-cell" : ""}
                          style={{
                            backgroundColor: count
                              ? `rgba(120, 216, 186, ${0.08 + 0.42 * count / maxCount})`
                              : undefined,
                          }}
                        >
                          {count}
                        </td>
                      ))}
                      <td className="support-cell">{totals.row[rowIndex]}</td>
                    </tr>
                  );
                })}
                <tr className="predicted-total-row">
                  <th scope="row">Total prédit</th>
                  {totals.column.map((count, index) => <td key={CATEGORIES[index]}>{count}</td>)}
                  <td>{totals.row.reduce((sum, count) => sum + count, 0)}</td>
                </tr>
              </tbody>
            </table>
          </div>
          <figure className="performance-figure confusion-image">
            <img
              src={selected.confusionImage}
              alt={`Matrice de confusion enregistrée pour ${selected.name}; les lignes sont les classes réelles et les colonnes les classes prédites`}
              loading="lazy"
            />
            <figcaption>
              Visualisation originale du notebook. Le tableau ci-dessus donne
              les valeurs exactes et le support par catégorie.
            </figcaption>
          </figure>
          {selected.matrixNote && (
            <p className="matrix-warning" role="note">
              <CircleHelp size={16} /> {selected.matrixNote}
            </p>
          )}
          <p className="metric-note">
            La diagonale correspond aux prédictions correctes; les autres cases
            comptent les confusions. La ligne Support est le nombre réel par
            catégorie dans la matrice sauvegardée.
          </p>
        </div>
      </section>

      <section className="performance-section">
        <div className="section-heading">
          <div>
            <span className="section-index">05 / APERÇU DU CORPUS</span>
            <h2>Quelques graphiques exploratoires</h2>
          </div>
          <span className="performance-caption">BBC News Archive · après nettoyage</span>
        </div>
        <div className="performance-visual-grid corpus-visuals">
          <figure className="performance-figure panel">
            <img
              src="/performance/class_distribution.png"
              alt="Répartition des articles BBC entre les cinq catégories"
              loading="lazy"
            />
            <figcaption>Répartition des articles par catégorie.</figcaption>
          </figure>
          <figure className="performance-figure panel">
            <img
              src="/performance/article_lengths.png"
              alt="Distributions du nombre de caractères et du nombre de mots par catégorie"
              loading="lazy"
            />
            <figcaption>Longueur des articles : caractères et mots.</figcaption>
          </figure>
          <figure className="performance-figure panel">
            <img
              src="/performance/top_words.png"
              alt="Les vingt-cinq mots les plus fréquents du corpus"
              loading="lazy"
            />
            <figcaption>Les 25 mots les plus fréquents du corpus.</figcaption>
          </figure>
        </div>
      </section>

      <section className="interpretation-panel panel">
        <span className="section-index">COMMENT LIRE CES RÉSULTATS</span>
        <div>
          <h2>F1 macro plutôt que l’accuracy seule</h2>
          <p>
            Le F1 macro calcule le F1 de chaque catégorie puis en fait la
            moyenne non pondérée. Il est donc utile pour comparer les classes
            sans laisser les catégories les plus représentées dominer le score.
            La matrice révèle quelles catégories sont confondues.
          </p>
          <p>
            Les mesures proviennent du jeu de test du projet (427 articles).
            Elles ne garantissent pas la catégorie d’un nouvel article; les
            scores de prédiction dans l’interface ne sont pas calibrés comme
            des probabilités.
          </p>
        </div>
      </section>

      <footer className="footer">
        <span>PROJET MÉGADONNÉES · YAHYA BOUCHAK · GROUPE 29</span>
        <Link to="/"><ArrowLeft size={13} /> RETOUR AU CLASSIFICATEUR</Link>
      </footer>
    </main>
  );
}
