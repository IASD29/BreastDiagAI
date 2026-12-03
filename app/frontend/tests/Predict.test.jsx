import React from 'react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { cleanup, fireEvent, render, screen } from '@testing-library/react';
import EXEMPLES from '../src/data/exemples_patients.json';

// L'API est simulée : les tests n'ont pas besoin du backend.
vi.mock('../src/services/api', () => ({
  api: { getFeatures: vi.fn(), predict: vi.fn(), explain: vi.fn() },
}));
import { api } from '../src/services/api';
import Predict from '../src/pages/Predict';

const VARIABLES = Object.keys(EXEMPLES.benin.features);
const TOP_SHAP = ['area_worst', ...VARIABLES.filter(v => v !== 'area_worst').slice(0, 9)];
const META = {
  variables: VARIABLES.map(nom => ({ nom, mediane_train: 1.5 })),
  top_shap: TOP_SHAP,
  seuil_utilise: 0.5,
};

async function afficherFormulaire() {
  render(<Predict setActiveTab={() => {}} />);
  await screen.findByText(/Top 10 des variables/);
}

beforeEach(() => {
  vi.clearAllMocks();
  api.getFeatures.mockResolvedValue(META);
});
afterEach(cleanup);

describe('Formulaire de diagnostic', () => {
  it('affiche les 40 champs (10 du top SHAP + 30 variables avancées)', async () => {
    await afficherFormulaire();
    expect(VARIABLES).toHaveLength(40);
    expect(document.querySelectorAll('input[type="number"]')).toHaveLength(10);

    fireEvent.click(screen.getByRole('button', { name: /Variables avancées/ }));
    const champs = document.querySelectorAll('input[type="number"]');
    expect(champs).toHaveLength(40);
    expect([...champs].map(c => c.name).sort()).toEqual([...VARIABLES].sort());
  });

  it("bloque l'envoi quand le champ obligatoire area_worst est vide", async () => {
    await afficherFormulaire();
    expect(screen.getByLabelText(/area_worst/).value).toBe('');

    fireEvent.click(screen.getByRole('button', { name: /Lancer l'analyse/ }));

    expect((await screen.findByRole('alert')).textContent).toMatch(/area_worst.*obligatoire/);
    expect(api.predict).not.toHaveBeenCalled();
    expect(api.explain).not.toHaveBeenCalled();
  });

  it("envoie le formulaire une fois area_worst renseigné", async () => {
    api.predict.mockResolvedValue({ id: 1, result: { classe: 'benin', diagnosis: 'Bénin', probabilite_malin: 0.01, seuil_utilise: 0.5 } });
    api.explain.mockResolvedValue({ variables: [] });
    await afficherFormulaire();

    fireEvent.change(screen.getByLabelText(/area_worst/), { target: { value: '520' } });
    fireEvent.click(screen.getByRole('button', { name: /Lancer l'analyse/ }));

    await screen.findByTestId('resultat');
    expect(api.predict).toHaveBeenCalledTimes(1);
    expect(api.predict.mock.calls[0][0].area_worst).toBe(520);
  });
});
