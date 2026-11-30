# Top 10 des variables — importance SHAP

Classement par moyenne de |SHAP| (log-odds de malignité) sur 10,000 patients du jeu de test (échantillon stratifié). Modèle : Régression Logistique (best_model.joblib).

| Rang | Variable | Importance SHAP moyenne | % importance | Sens de l'effet | Interprétation clinique |
|---:|---|---:|---:|---|---|
| 1 | `area_worst` | 42.7128 | 96.60 % | augmente le risque de malignité | Une surface tumorale élevée dans les cellules les plus atypiques est associée à un risque accru de malignité. |
| 2 | `radius_worst` | 0.6194 | 1.40 % | augmente le risque de malignité | Le rayon des noyaux les plus atypiques (3 plus grandes valeurs) ; des valeurs élevées sont associées à un risque accru de malignité. |
| 3 | `area_mean` | 0.2067 | 0.47 % | le diminue | La surface moyenne des noyaux est un indicateur de taille cellulaire, habituellement plus élevée dans les tumeurs malignes. Ici, le modèle associe pourtant une valeur élevée à un risque légèrement plus faible : effet contre-intuitif, probablement dû à la colinéarité avec les autres mesures de taille (ajustement « toutes choses égales par ailleurs ») ou au bruit, à ne pas interpréter isolément. |
| 4 | `perimeter_mean` | 0.1450 | 0.33 % | augmente le risque de malignité | Le périmètre moyen des noyaux augmente avec leur taille ; des noyaux plus grands sont généralement associés à un risque accru de malignité. |
| 5 | `concavity_worst` | 0.0910 | 0.21 % | augmente le risque de malignité | La concavité des noyaux les plus atypiques ; des contours très creusés sont associés à un risque accru de malignité. Variable fournie déjà centrée-réduite dans le dataset : prudence sur son sens physique. |
| 6 | `mitosis_rate` | 0.0822 | 0.19 % | augmente le risque de malignité | Le taux de mitoses reflète la prolifération cellulaire ; un index mitotique élevé est un critère reconnu de grade et de malignité. |
| 7 | `radius_mean` | 0.0678 | 0.15 % | augmente le risque de malignité | Le rayon moyen des noyaux cellulaires reflète la taille des cellules ; des noyaux plus grands sont classiquement associés à un risque accru de malignité. |
| 8 | `nuclear_variation` | 0.0232 | 0.05 % | augmente le risque de malignité | La variabilité nucléaire (anisocaryose) ; une forte hétérogénéité des noyaux est un critère d'atypie. Variable fournie déjà centrée-réduite dans le dataset : prudence sur son sens physique. |
| 9 | `concavity_mean` | 0.0202 | 0.05 % | le diminue | La profondeur des concavités du contour nucléaire ; des contours plus creusés sont associés à un risque accru de malignité. Ici, le modèle associe pourtant une valeur élevée à un risque légèrement plus faible : effet contre-intuitif, probablement dû à la colinéarité avec les autres mesures de taille (ajustement « toutes choses égales par ailleurs ») ou au bruit, à ne pas interpréter isolément. Variable fournie déjà centrée-réduite dans le dataset : prudence sur son sens physique. |
| 10 | `perimeter_worst` | 0.0196 | 0.04 % | le diminue | Le périmètre des noyaux les plus atypiques ; des valeurs élevées sont classiquement associées à la malignité. Ici, le modèle associe pourtant une valeur élevée à un risque légèrement plus faible : effet contre-intuitif, probablement dû à la colinéarité avec les autres mesures de taille (ajustement « toutes choses égales par ailleurs ») ou au bruit, à ne pas interpréter isolément. Variable fournie déjà centrée-réduite dans le dataset : prudence sur son sens physique. |

Les 10 premières variables cumulent 99.48 % de l'importance SHAP totale.

## Remarques

⚠️ Variable dominante : **area_worst** porte 96.6 % de l'importance SHAP totale, soit 69 fois plus que la 2e variable (radius_worst). Le modèle dépend presque entièrement de cette mesure : une erreur de mesure, un changement d'unité ou de protocole d'acquisition sur area_worst suffirait à faire basculer le diagnostic, et les autres variables ne peuvent pas compenser. Sur ce dataset, area_worst est quasi séparatrice à elle seule (cf. notebook 03, section 11.2), ce qui explique des scores proches de 1 mais limite la portée clinique du modèle.

Ces interprétations sont descriptives : elles expliquent le comportement du modèle, pas une relation de causalité, et ne remplacent pas l'avis d'un anatomopathologiste.