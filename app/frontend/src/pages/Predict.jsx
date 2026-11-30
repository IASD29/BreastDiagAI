import React, { useEffect, useMemo, useState } from 'react';
import {
  Stethoscope, RotateCcw, Sparkles, AlertCircle, AlertTriangle, ChevronRight, ChevronDown,
  FileText, Info, TrendingUp, TrendingDown, Download,
} from 'lucide-react';
import { api } from '../services/api';
import { MedicalDisclaimer, SectionHeader } from '../components/UI';
import Button from '../components/ui/Button';
import IconButton from '../components/ui/IconButton';
import { libelle, unite } from '../data/variables';
import EXEMPLES from '../data/exemples_patients.json';

/*
 * Formulaire RSD19 :
 *  - les 10 variables du top SHAP (ordre de results/explainability/top_features.csv, servi par /api/features) ;
 *  - « Variables avancées » repliable : les 30 autres, pré-remplies par la médiane du TRAIN
 *    (statistics_ du SimpleImputer du modèle, servie par /api/features).
 * Un champ laissé vide n'est pas envoyé : l'API le complète par la médiane et le signale dans
 * `variables_completees`. Exception : area_worst est OBLIGATOIRE (vérifié ici et par l'API, 422).
 */

const OBLIGATOIRES = {
  area_worst: "La variable area_worst (aire des noyaux les plus atypiques, en mm²) est obligatoire : "
    + "le modèle repose presque entièrement sur elle, et la remplacer par la médiane (profil bénin) "
    + "fausserait le diagnostic. Merci de la renseigner.",
};

const fmt = v => (Number.isFinite(v) ? String(Number(v.toPrecision(6))) : '');

function formatProba(p) {
  if (p === 0) return '0 %';
  if (p === 1) return '100 %';
  if (p < 1e-4) return `${(p * 100).toExponential(2)} %`;
  if (p > 1 - 1e-4) return `${(100 - (1 - p) * 100).toFixed(4)} %`;
  return `${(p * 100).toFixed(2)} %`;
}

function Champ({ nom, value, onChange, placeholder, compact = false }) {
  const u = unite(nom);
  const requis = nom in OBLIGATOIRES;
  return (
    <div>
      <label htmlFor={nom} className={`block font-medium text-text-muted mb-1 ${compact ? 'text-[11px]' : 'text-xs'}`}>
        {libelle(nom)} <span className="font-mono text-text-dim">({nom})</span>
        {requis && <span className="text-danger font-semibold"> * obligatoire</span>}
      </label>
      <div className="relative">
        <input id={nom} type="number" step="any" name={nom} value={value} onChange={onChange}
          placeholder={requis ? 'à renseigner' : placeholder} required={requis} aria-required={requis}
          className={`input-field pr-12 ${compact ? 'text-xs py-2' : ''}`} />
        {u && (
          <span className="absolute right-3 top-1/2 -translate-y-1/2 text-[10px] text-text-dim font-mono">{u}</span>
        )}
      </div>
    </div>
  );
}

function BarresShap({ variables }) {
  const max = Math.max(...variables.map(v => Math.abs(v.contribution)), 1e-12);
  return (
    <div className="space-y-3">
      {variables.map(v => {
        const hausse = v.contribution > 0;
        const largeur = Math.max(3, (Math.abs(v.contribution) / max) * 100);
        return (
          <div key={v.variable} className="space-y-1" data-testid="raison-shap">
            <div className="flex items-center justify-between text-xs">
              <span className="font-medium text-text flex items-center gap-1.5">
                {hausse ? <TrendingUp className="w-3.5 h-3.5 text-danger" /> : <TrendingDown className="w-3.5 h-3.5 text-success" />}
                {v.rang}. {libelle(v.variable)}
                {v.completee && <span className="text-[10px] text-text-dim">(médiane)</span>}
              </span>
              <span className={`font-mono ${hausse ? 'text-danger' : 'text-success'}`}>
                {hausse ? '+' : ''}{v.contribution.toFixed(3)}
              </span>
            </div>
            <div className="w-full h-2.5 rounded-full bg-surface-2 border border-border overflow-hidden">
              <div className="h-full rounded-full transition-all duration-700"
                style={{ width: `${largeur}%`, backgroundColor: hausse ? 'var(--danger)' : 'var(--success)' }} />
            </div>
            <p className="text-[11px] text-text-muted leading-snug">
              Valeur {fmt(v.valeur)} — {v.sens}. {v.phrase_clinique}
            </p>
          </div>
        );
      })}
      <p className="text-[10px] text-text-dim">
        Contributions SHAP en log-odds de malignité (rouge : augmente le risque, vert : le diminue).
        Longueur des barres proportionnelle à la plus forte contribution.
      </p>
    </div>
  );
}

export default function Predict({ setActiveTab }) {
  const [meta, setMeta]           = useState(null);   // réponse de /api/features
  const [form, setForm]           = useState({});
  const [notes, setNotes]         = useState('');
  const [avancees, setAvancees]   = useState(false);
  const [loading, setLoading]     = useState(false);
  const [error, setError]         = useState(null);
  const [result, setResult]       = useState(null);
  const [raisons, setRaisons]     = useState(null);
  const [savedId, setSavedId]     = useState(null);
  const [saisie, setSaisie]       = useState(null);   // payload envoyé (pour le rapport PDF)

  const top = meta?.top_shap ?? [];
  const autres = useMemo(
    () => (meta ? meta.variables.map(v => v.nom).filter(n => !top.includes(n)) : []),
    [meta] // eslint-disable-line react-hooks/exhaustive-deps
  );
  const medianes = useMemo(
    () => Object.fromEntries((meta?.variables ?? []).map(v => [v.nom, v.mediane_train])),
    [meta]
  );

  const formulaireInitial = m => Object.fromEntries(
    m.variables.map(v => [v.nom, m.top_shap.includes(v.nom) ? '' : fmt(v.mediane_train)])
  );

  useEffect(() => {
    api.getFeatures()
      .then(m => { setMeta(m); setForm(formulaireInitial(m)); })
      .catch(e => setError(`Impossible de charger la description du modèle : ${e.message}`));
  }, []);

  const handleChange = e => {
    setForm(f => ({ ...f, [e.target.name]: e.target.value }));
    if (error) setError(null);
  };

  const reset = () => {
    if (meta) setForm(formulaireInitial(meta));
    setNotes(''); setError(null); setResult(null); setRaisons(null); setSavedId(null);
  };

  const chargerExemple = cle => {
    const ex = EXEMPLES[cle];
    setForm(Object.fromEntries(Object.entries(ex.features).map(([k, v]) => [k, fmt(v)])));
    setNotes(`Patient réel du jeu de test (index ${ex.index_dataset}, ${cle === 'benin' ? 'bénin' : 'malin'})`);
    setError(null); setResult(null); setRaisons(null);
  };

  const handleSubmit = async e => {
    e.preventDefault();
    const absentes = Object.keys(OBLIGATOIRES).filter(k => form[k] === '' || form[k] === undefined);
    if (absentes.length) { setError(absentes.map(k => OBLIGATOIRES[k]).join(' ')); return; }
    const payload = {};
    const invalides = [];
    for (const [k, v] of Object.entries(form)) {
      if (v === '' || v === null || v === undefined) continue;   // absent -> complété par l'API
      const x = Number(v);
      if (!Number.isFinite(x)) invalides.push(k); else payload[k] = x;
    }
    if (invalides.length) { setError(`Valeur(s) non numérique(s) : ${invalides.join(', ')}`); return; }
    if (notes) payload.notes = notes;

    setLoading(true); setError(null); setResult(null); setRaisons(null);
    try {
      const [pred, expl] = await Promise.all([api.predict(payload), api.explain(payload, 5)]);
      setResult(pred.result);
      setSavedId(pred.id);
      setSaisie(payload);
      setRaisons(expl.variables);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  const isBenign = result?.classe === 'benin';
  const nbTopVides = top.filter(n => form[n] === '' || form[n] === undefined).length;

  return (
    <div className="py-8 space-y-8 animate-fade-up max-w-6xl">

      <SectionHeader
        eyebrow="Diagnostic prédictif"
        title="Analyse morphologique par IA"
        description="Saisissez les 10 variables les plus influentes du modèle ; les 30 autres sont pré-remplies par la médiane du jeu d'entraînement et modifiables dans « Variables avancées »."
      />

      <MedicalDisclaimer compact />

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">

        {/* ── Formulaire ── */}
        <div className="lg:col-span-7 card p-6 space-y-6">
          <div className="flex flex-wrap items-center justify-between gap-2 pb-4 border-b border-border">
            <p className="text-xs font-semibold text-text-muted uppercase tracking-wider">Patients réels du jeu de test</p>
            <div className="flex items-center gap-2">
              <Button variant="secondary" size="sm" onClick={() => chargerExemple('benin')} disabled={!meta}
                className="border-success-border text-success hover:bg-success-bg hover:text-success">
                Exemple bénin
              </Button>
              <Button variant="secondary" size="sm" onClick={() => chargerExemple('malin')} disabled={!meta}
                className="border-danger-border text-danger hover:bg-danger-bg hover:text-danger">
                Exemple malin
              </Button>
              <IconButton icon={RotateCcw} label="Réinitialiser le formulaire" size="sm" onClick={reset} />
            </div>
          </div>

          {error && (
            <div role="alert" className="flex items-start gap-2.5 px-4 py-3 rounded-xl bg-danger-bg border border-danger-border text-danger text-sm animate-fade-in">
              <AlertCircle className="w-4 h-4 shrink-0 mt-0.5" />
              <span className="break-words">{error}</span>
            </div>
          )}

          {!meta && !error && <p className="text-xs text-text-muted">Chargement des variables du modèle…</p>}

          {meta && (
            <form onSubmit={handleSubmit} noValidate className="space-y-5">
              <div className="space-y-3">
                <p className="text-xs font-semibold text-primary uppercase tracking-wider">
                  Top 10 des variables (importance SHAP)
                </p>
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                  {top.map(nom => (
                    <Champ key={nom} nom={nom} value={form[nom] ?? ''} onChange={handleChange}
                      placeholder={`médiane : ${fmt(medianes[nom])}`} />
                  ))}
                </div>
                {nbTopVides > 0 && (
                  <p className="text-[11px] text-text-dim">
                    {nbTopVides} champ(s) vide(s). Hors area_worst (obligatoire), ils seront complétés par la
                    médiane du jeu d'entraînement.
                  </p>
                )}
              </div>

              <div className="pt-2 border-t border-border">
                <button type="button" onClick={() => setAvancees(a => !a)} aria-expanded={avancees}
                  className="w-full flex items-center justify-between py-2 text-xs font-semibold text-text-muted uppercase tracking-wider hover:text-primary">
                  <span>Variables avancées ({autres.length}) — pré-remplies par la médiane</span>
                  {avancees ? <ChevronDown className="w-4 h-4" /> : <ChevronRight className="w-4 h-4" />}
                </button>
                {avancees && (
                  <div className="grid grid-cols-1 sm:grid-cols-3 gap-3 pt-2 animate-fade-in">
                    {autres.map(nom => (
                      <Champ key={nom} nom={nom} value={form[nom] ?? ''} onChange={handleChange}
                        placeholder={`médiane : ${fmt(medianes[nom])}`} compact />
                    ))}
                  </div>
                )}
              </div>

              <div>
                <label htmlFor="notes" className="block text-xs font-medium text-text-muted mb-1.5">Référence / Notes</label>
                <textarea id="notes" name="notes" rows={2} value={notes} onChange={e => setNotes(e.target.value)}
                  placeholder="ex : Dossier #A-204 — Contrôle annuel" className="input-field text-xs resize-none" />
              </div>

              <Button type="submit" variant="primary" size="lg" icon={Sparkles} loading={loading}
                className="w-full justify-center shadow-lg">
                {loading ? 'Analyse en cours…' : "Lancer l'analyse"}
              </Button>
            </form>
          )}
        </div>

        {/* ── Résultat ── */}
        <div className="lg:col-span-5 space-y-4">
          {result ? (
            <div data-testid="resultat" className={`card p-6 space-y-5 animate-fade-up border-2 ${
              isBenign ? 'border-success-border' : 'border-danger-border'}`}>
              <div className="flex items-center justify-between">
                <div>
                  <p className="text-xs text-text-muted font-medium uppercase tracking-wider">Résultat — #{savedId}</p>
                  <h3 className={`text-2xl font-bold mt-0.5 ${isBenign ? 'text-success' : 'text-danger'}`}>
                    {result.diagnosis}
                  </h3>
                </div>
                <span className={`badge text-sm ${isBenign ? 'badge-benign' : 'badge-malignant'}`}>
                  classe : {result.classe}
                </span>
              </div>

              <dl className="grid grid-cols-2 gap-3 text-xs">
                <div className="p-3 rounded-xl bg-surface-2 border border-border">
                  <dt className="text-text-muted">Probabilité de malignité</dt>
                  <dd className="font-mono text-base text-text" data-testid="probabilite">{formatProba(result.probabilite_malin)}</dd>
                </div>
                <div className="p-3 rounded-xl bg-surface-2 border border-border">
                  <dt className="text-text-muted">Seuil de décision</dt>
                  <dd className="font-mono text-base text-text" data-testid="seuil">{result.seuil_utilise}</dd>
                </div>
              </dl>

              <div className="space-y-1">
                <div className="relative w-full h-2.5 rounded-full bg-surface-2 overflow-hidden border border-border">
                  <div className="h-full rounded-full bg-gradient-to-r from-emerald-400 to-rose-500"
                    style={{ width: `${Math.max(0.5, result.probabilite_malin * 100)}%` }} />
                  <div className="absolute top-0 h-full w-0.5 bg-text" style={{ left: `${result.seuil_utilise * 100}%` }}
                    title={`Seuil ${result.seuil_utilise}`} />
                </div>
                <div className="flex justify-between text-[10px] text-text-dim"><span>0 (bénin)</span><span>seuil</span><span>1 (malin)</span></div>
              </div>

              {result.avertissement && (
                <div className="flex items-start gap-2 px-3 py-2.5 rounded-xl border text-xs"
                  style={{ borderColor: '#f59e0b', color: '#b45309', backgroundColor: 'rgba(245,158,11,0.10)' }}>
                  <AlertTriangle className="w-4 h-4 shrink-0 mt-0.5" />
                  <span>{result.avertissement}</span>
                </div>
              )}
              {result.variables_completees?.length > 0 && (
                <div className="text-[11px] text-text-muted">
                  <p className="flex items-center gap-1 font-medium"><Info className="w-3.5 h-3.5" />
                    Variables complétées par la médiane ({result.variables_completees.length}) :</p>
                  <p className="font-mono text-text-dim break-words">{result.variables_completees.join(', ')}</p>
                </div>
              )}

              {raisons && (
                <div className="space-y-2 pt-2 border-t border-border">
                  <p className="text-xs font-semibold text-text-muted uppercase tracking-wider">
                    Les 5 raisons principales (SHAP)
                  </p>
                  <BarresShap variables={raisons} />
                </div>
              )}

              <p className="text-[10px] text-text-dim">Modèle : {result.version_modele}</p>

              <Button variant="primary" size="md" icon={Download} disabled={!raisons}
                onClick={() => import('../services/rapportPdf').then(m => m.telechargerRapportPdf({
                  result, id: savedId, raisons: raisons ?? [], notes: saisie?.notes ?? '',
                  ordre: meta.variables.map(v => v.nom),
                  valeurs: Object.fromEntries(meta.variables.map(v => [v.nom,
                    saisie && saisie[v.nom] !== undefined ? saisie[v.nom] : v.mediane_train])),
                })).catch(e => setError(`Génération du PDF impossible : ${e.message}`))}
                className="w-full justify-center">
                Télécharger le rapport PDF
              </Button>

              <Button variant="secondary" size="md" icon={FileText} onClick={() => setActiveTab('history')}
                className="w-full justify-center">
                <span>Voir dans l'historique</span>
                <ChevronRight className="w-4 h-4 ml-auto" />
              </Button>
            </div>
          ) : (
            <div className="card p-8 text-center space-y-4 animate-fade-in border-dashed">
              <div className="w-14 h-14 rounded-2xl bg-primary-light text-primary mx-auto flex items-center justify-center animate-float-subtle">
                <Stethoscope className="w-7 h-7" />
              </div>
              <div>
                <h3 className="text-sm font-semibold text-text">En attente d'analyse</h3>
                <p className="text-xs text-text-muted mt-1 leading-relaxed max-w-xs mx-auto">
                  Remplissez le formulaire ou chargez un patient réel pour voir le résultat ici.
                </p>
              </div>
            </div>
          )}

          {meta && (
            <div className="card p-4 space-y-2 text-[11px] text-text-muted">
              <p className="text-xs font-semibold flex items-center gap-1.5">
                <Info className="w-3.5 h-3.5 text-primary" /> À propos du modèle
              </p>
              <p>Régression logistique (pipeline imputation médiane + RobustScaler + SMOTE), 40 variables,
                seuil de décision {meta.seuil_utilise}.</p>
              <p>Unité « z » : variable fournie centrée-réduite dans le jeu d'entraînement (pas d'unité physique).</p>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
