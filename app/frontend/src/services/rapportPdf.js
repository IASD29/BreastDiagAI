/**
 * Génération du rapport PDF d'une analyse BreastDiagAI (jsPDF, côté navigateur).
 *
 * Contenu : adresse de l'application, date, n° d'analyse, champs « Nom » et « Prénom » laissés
 * VIDES (à compléter à la main), résultat (diagnostic, classe, probabilité, seuil, risque),
 * variables complétées / avertissement, 5 raisons SHAP (barres rouges/vertes), valeurs des
 * 40 variables utilisées, mention d'aide à la décision et version du modèle.
 */
import { jsPDF } from 'jspdf';
import { libelle } from '../data/variables';

export const URL_APPLICATION = 'http://localhost:5173/';

const ROSE = [194, 24, 91];
const ROUGE = [220, 38, 38];
const VERT = [5, 150, 105];
const GRIS = [100, 100, 100];

// Les polices standard de jsPDF (WinAnsi) ne couvrent pas certains symboles
const propre = t => String(t ?? '')
  .replace(/[≥]/g, '>=').replace(/[≤]/g, '<=').replace(/[↑]/g, '+').replace(/[↓]/g, '-')
  .replace(/[−]/g, '-').replace(/[·]/g, '.').replace(/[  ]/g, ' ');

const nombre = v => (Number.isFinite(v) ? String(Number(v.toPrecision(6))) : '-');

function formatProba(p) {
  if (p === 0) return '0 %';
  if (p === 1) return '100 %';
  if (p < 1e-4) return `${(p * 100).toExponential(2)} %`;
  return `${(p * 100).toFixed(2)} %`;
}

/**
 * @param {object} o
 * @param {object} o.result      champ `result` de /api/predict
 * @param {number} o.id          identifiant de l'analyse (historique)
 * @param {Array}  o.raisons     `variables` de /api/explain (top 5)
 * @param {object} o.valeurs     {variable: valeur utilisée} pour les 40 variables
 * @param {string[]} o.ordre     ordre d'affichage des 40 variables
 * @param {string} [o.notes]
 */
export function telechargerRapportPdf({ result, id, raisons = [], valeurs = {}, ordre = [], notes = '' }) {
  const doc = new jsPDF({ unit: 'mm', format: 'a4' });
  const L = 210, M = 15, W = L - 2 * M;
  let y = 15;

  const saut = h => { if (y + h > 280) { doc.addPage(); y = 15; } };
  const texte = (t, x, yy, opt = {}) => doc.text(propre(t), x, yy, opt);
  const titre = t => {
    y += 3;
    saut(12);
    doc.setFont('helvetica', 'bold'); doc.setFontSize(11); doc.setTextColor(...ROSE);
    texte(t, M, y); y += 2;
    doc.setDrawColor(...ROSE); doc.setLineWidth(0.3); doc.line(M, y, M + W, y); y += 5;
    doc.setTextColor(0); doc.setFont('helvetica', 'normal'); doc.setFontSize(9.5);
  };
  const ligne = (cle, val) => {
    saut(6);
    doc.setFont('helvetica', 'bold'); texte(cle, M, y);
    doc.setFont('helvetica', 'normal'); texte(val, M + 55, y); y += 5.5;
  };
  const paragraphe = (t, taille = 9, couleur = [0, 0, 0], x = M, largeur = W) => {
    doc.setFontSize(taille); doc.setTextColor(...couleur);
    const lignes = doc.splitTextToSize(propre(t), largeur);
    lignes.forEach(l => { saut(4.5); doc.text(l, x, y); y += taille * 0.45; });
    doc.setTextColor(0); doc.setFontSize(9.5);
  };

  // ---- En-tête
  doc.setFillColor(...ROSE); doc.rect(0, 0, L, 8, 'F');
  y = 18;
  doc.setFont('helvetica', 'bold'); doc.setFontSize(16); doc.setTextColor(...ROSE);
  texte("BreastDiagAI — Rapport d'aide au diagnostic", M, y); y += 6;
  doc.setFont('helvetica', 'normal'); doc.setFontSize(9); doc.setTextColor(...GRIS);
  const maintenant = new Date();
  texte(`Application : ${URL_APPLICATION}`, M, y);
  texte(`Édité le ${maintenant.toLocaleDateString('fr-FR')} à ${maintenant.toLocaleTimeString('fr-FR')}`, M + W, y, { align: 'right' });
  y += 4.5;
  texte(`Analyse n° ${id ?? '-'}`, M, y); y += 8;
  doc.setTextColor(0);

  // ---- Patient (champs laissés vides)
  titre('Patient');
  doc.setFont('helvetica', 'bold'); doc.setFontSize(10);
  texte('Nom :', M, y); doc.setDrawColor(150); doc.setLineWidth(0.2); doc.line(M + 14, y + 0.5, M + 85, y + 0.5);
  texte('Prénom :', M + 95, y); doc.line(M + 113, y + 0.5, M + W, y + 0.5);
  y += 7;
  doc.setFont('helvetica', 'normal'); doc.setFontSize(9.5);
  if (notes) ligne('Référence / notes :', notes);

  // ---- Résultat
  titre('Résultat');
  const malin = result.classe === 'malin';
  doc.setFont('helvetica', 'bold'); doc.setFontSize(14); doc.setTextColor(...(malin ? ROUGE : VERT));
  texte(`${result.diagnosis}  (classe : ${result.classe})`, M, y); y += 7;
  doc.setTextColor(0); doc.setFontSize(9.5); doc.setFont('helvetica', 'normal');
  ligne('Probabilité de malignité :', formatProba(result.probabilite_malin));
  ligne('Seuil de décision :', String(result.seuil_utilise));
  ligne('Niveau de risque :', result.risk_level);
  ligne('Confiance (classe prédite) :', `${result.confidence} %`);

  // Barre de probabilité avec le seuil
  saut(10);
  doc.setFillColor(235, 235, 235); doc.rect(M, y, W, 3, 'F');
  doc.setFillColor(...(malin ? ROUGE : VERT));
  doc.rect(M, y, Math.max(0.6, W * result.probabilite_malin), 3, 'F');
  doc.setDrawColor(0); doc.setLineWidth(0.5);
  const xs = M + W * result.seuil_utilise; doc.line(xs, y - 1, xs, y + 4);
  y += 7;
  doc.setFontSize(7.5); doc.setTextColor(...GRIS);
  texte('0 (bénin)', M, y); texte(`seuil ${result.seuil_utilise}`, xs, y, { align: 'center' });
  texte('1 (malin)', M + W, y, { align: 'right' }); y += 6;
  doc.setTextColor(0); doc.setFontSize(9.5);

  const completees = result.variables_completees || [];
  if (result.avertissement) paragraphe(`Avertissement : ${result.avertissement}`, 9, [180, 83, 9]);
  if (completees.length) {
    paragraphe(`Variables complétées par la médiane du jeu d'entraînement (${completees.length}) : ${completees.join(', ')}`, 8.5, GRIS);
  } else {
    paragraphe('Toutes les variables ont été saisies (aucune complétée par la médiane).', 8.5, GRIS);
  }
  y += 2;

  // ---- 5 raisons SHAP
  titre('Les 5 raisons principales (contributions SHAP)');
  const max = Math.max(...raisons.map(r => Math.abs(r.contribution)), 1e-12);
  raisons.forEach(r => {
    saut(22);
    const hausse = r.contribution > 0;
    doc.setFont('helvetica', 'bold'); doc.setFontSize(9.5);
    texte(`${r.rang}. ${libelle(r.variable)} (${r.variable})${r.completee ? ' - médiane' : ''}`, M, y);
    doc.setTextColor(...(hausse ? ROUGE : VERT));
    texte(`${hausse ? '+' : ''}${r.contribution.toFixed(3)} log-odds`, M + W, y, { align: 'right' });
    doc.setTextColor(0); y += 2;
    doc.setFillColor(235, 235, 235); doc.rect(M, y, W, 2.5, 'F');
    doc.setFillColor(...(hausse ? ROUGE : VERT));
    doc.rect(M, y, Math.max(1, W * Math.abs(r.contribution) / max), 2.5, 'F');
    y += 6;
    doc.setFont('helvetica', 'normal');
    paragraphe(`Valeur ${nombre(r.valeur)} — ${r.sens}. ${r.phrase_clinique}`, 8.5, [60, 60, 60]);
    y += 2;
  });
  paragraphe('Rouge : la variable augmente le risque ; vert : elle le diminue. Longueur des barres proportionnelle à la plus forte contribution.', 7.5, GRIS);
  y += 2;

  // ---- 40 variables
  titre('Valeurs utilisées par le modèle (40 variables)');
  doc.setFontSize(8);
  const col = W / 2;
  ordre.forEach((v, i) => {
    if (i % 2 === 0) saut(4.5);
    const x = M + (i % 2) * col;
    const c = completees.includes(v);
    doc.setTextColor(...(c ? GRIS : [0, 0, 0]));
    texte(`${v}`, x, y);
    texte(`${nombre(valeurs[v])}${c ? ' (médiane)' : ''}`, x + col - 4, y, { align: 'right' });
    if (i % 2 === 1 || i === ordre.length - 1) y += 4.2;
  });
  doc.setTextColor(0); y += 4;

  // ---- Mentions
  titre('Mentions');
  paragraphe(result.disclaimer || "Outil d'aide à la décision : ne remplace pas l'avis d'un professionnel de santé.", 8.5);
  paragraphe(`Modèle : ${result.version_modele}`, 7.5, GRIS);

  // Pied de page
  const n = doc.getNumberOfPages();
  for (let p = 1; p <= n; p++) {
    doc.setPage(p); doc.setFontSize(7.5); doc.setTextColor(...GRIS);
    texte(`BreastDiagAI — ${URL_APPLICATION}`, M, 290);
    texte(`Page ${p} / ${n}`, M + W, 290, { align: 'right' });
  }

  const date = maintenant.toISOString().slice(0, 10);
  doc.save(`rapport_breastdiagai_${id ?? 'analyse'}_${date}.pdf`);
}
