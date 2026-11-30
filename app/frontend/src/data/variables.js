/**
 * Libellés et unités des 40 variables du modèle BreastDiagAI.
 * 24 variables sont fournies déjà centrées-réduites (z-score) dans le dataset d'entraînement :
 * elles n'ont pas d'unité physique (unit = 'z').
 */
const MESURES = {
  radius: 'Rayon', texture: 'Texture', perimeter: 'Périmètre', area: 'Aire', smoothness: 'Lissé',
  compactness: 'Compacité', concavity: 'Concavité', concave_points: 'Points concaves',
  symmetry: 'Symétrie', fractal_dimension: 'Dimension fractale',
};
const SUFFIXES = { mean: 'moyen(ne)', se: '— erreur standard', worst: '— pire valeur' };

// Variables en unités physiques dans le dataset (les autres sont des z-scores)
const UNITES = {
  radius_mean: 'mm', texture_mean: '', perimeter_mean: 'mm', area_mean: 'mm²',
  radius_worst: 'mm', area_worst: 'mm²', cell_density: '', nucleus_size: '', mitosis_rate: '',
  tumor_border_irregularity: 'indice',
};

const AUTRES = {
  cell_density: 'Densité cellulaire', nucleus_size: 'Taille du noyau', nucleus_texture: 'Texture du noyau',
  mitosis_rate: 'Taux de mitoses', tumor_border_irregularity: 'Irrégularité du bord tumoral',
  chromatin_density: 'Densité de la chromatine', cell_variation: 'Variabilité cellulaire',
  nuclear_variation: 'Variabilité nucléaire', cytoplasm_ratio: 'Rapport cytoplasmique',
  cell_clump_thickness: 'Épaisseur des amas cellulaires',
};

export function libelle(nom) {
  if (AUTRES[nom]) return AUTRES[nom];
  const m = nom.match(/^(.*)_(mean|se|worst)$/);
  if (m && MESURES[m[1]]) return `${MESURES[m[1]]} ${SUFFIXES[m[2]]}`;
  return nom;
}

export function unite(nom) {
  return nom in UNITES ? UNITES[nom] : 'z';
}
