import { describe, expect, it, vi } from 'vitest';
import EXEMPLES from '../src/data/exemples_patients.json';
import { telechargerRapportPdf } from '../src/services/rapportPdf';

const VALEURS = EXEMPLES.malin.features;

// On remplace save() de jsPDF : au lieu de télécharger le fichier, on garde son nom et son contenu.
const enregistres = [];
vi.mock('jspdf', async importOriginal => {
  const original = await importOriginal();
  class JsPdfEspion extends original.jsPDF {
    constructor(...args) {
      super(...args);
      this.save = nom => {
        enregistres.push({ nom, contenu: this.output('arraybuffer') });
        return this;
      };
    }
  }
  return { ...original, jsPDF: JsPdfEspion };
});

describe('Rapport PDF', () => {
  it('produit un PDF non vide', () => {
    telechargerRapportPdf({
      id: 42,
      notes: 'Test',
      result: {
        diagnosis: 'Malin', classe: 'malin', probabilite_malin: 0.97, seuil_utilise: 0.5,
        niveau_risque: 'élevé', variables_completees: [], version_modele: 'test',
        disclaimer: "Outil d'aide à la décision.",
      },
      raisons: [
        { rang: 1, variable: 'area_worst', contribution: 3.2, valeur: 1200, sens: 'augmente le risque', phrase_clinique: '' },
        { rang: 2, variable: 'radius_worst', contribution: -0.4, valeur: 12, sens: 'diminue le risque', phrase_clinique: '' },
      ],
      valeurs: VALEURS,
      ordre: Object.keys(VALEURS),
    });

    expect(enregistres).toHaveLength(1);
    const { nom: nomFichier, contenu } = enregistres[0];
    expect(nomFichier).toMatch(/^rapport_breastdiagai_42_\d{4}-\d{2}-\d{2}\.pdf$/);
    expect(contenu.byteLength).toBeGreaterThan(1000);
    const debut = new TextDecoder().decode(new Uint8Array(contenu).slice(0, 5));
    expect(debut).toBe('%PDF-');
  });
});
