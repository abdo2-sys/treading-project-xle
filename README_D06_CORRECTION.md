# Correction scientifique D06 — rendement simple

## Modifications 
- Les prévisions D03/D05 et `actual_next_ret` demeurent des rendements logarithmiques.
- `src/strategy.py` ajoute `actual_simple_ret = np.expm1(actual_next_ret)`.
- Rendement brut : `weight * actual_simple_ret`. Rendement net : rendement brut moins frais.
- Les capitaux sont composés par le produit de (1 + rendement simple).
- Le Buy & Hold utilise désormais également les rendements simples.
- Le capital initial est inclus dans le sommet de référence du drawdown, de sorte que la première perte compte.
- La figure D06 hors échantillon est rebasée avant la première séance et non après celle-ci.
- Les seuils de signal, les poids GARCH, les paramètres et les prévisions D03–D05 restent inchangés.

## Reproduire
Depuis la racine :
```bash
python scripts/run_D06.py
python -m pytest -q tests/test_strategy.py tests/test_end_to_end_d08.py tests/test_live.py
python -m streamlit run app/streamlit_app.py
```

D06 a été recalculé à partir des artefacts historiques fournis ; 15 tests ciblés réussissent.
Les avertissements de dépendances n'empêchent pas leur réussite.

La dernière version de l'application à deux modes est incluse. Le nouveau fichier JSON du portefeuille débutant est créé lors du premier dépôt sur l'ordinateur de l'utilisateur. Si un portefeuille local existe déjà, conserver le fichier `data/portfolio_state.json`.

D03, D04 et D05 ne sont ni réentraînés ni modifiés. Les rapports D07/D09 historiques ne sont pas régénérés par cette correction. La récupération réelle de cotations Yahoo Finance n'a pas été testée ici.
