# Correction du signal « RESTER EN CASH »

## Lancer
Depuis la racine du dossier extrait, avec l'environnement Python du projet :

```powershell
python -m pip install -r requirements.txt
python -m streamlit run app/streamlit_app.py
```

Activer « Mise à jour en direct (Aujourd'hui) ». Le bouton « Actualiser les données et la prévision » invalide le cache et recalcule la prévision. Le premier lancement (notamment pour LSTM/GRU) peut être plus lent : le modèle choisi est réentraîné sur le Train. Le cache est valable une heure.

## Ce qui change

- `src/live.py` : télécharge un historique cohérent XLE/SPY, exclut la séance courante non clôturée et génère une véritable prévision du rendement de la prochaine séance. Le risque GARCH est aussi recalculé.
- `src/features.py` : conserve les variables explicatives de la dernière séance en mode inférence, même si la cible future est inconnue.
- `src/models/ml_dl.py` : permet de ne réentraîner que le modèle DL choisi; les cibles inconnues ne sont pas utilisées pour l'entraînement ou l'arrêt anticipé.
- `app/streamlit_app.py` : sépare la nouvelle prévision et le backtest historique, affiche la date et le mode de calcul, et signale explicitement un échec de téléchargement/calcul (pas d'ordre simulé en direct dans ce cas).
- `src/strategy.py` : conserve le seuil de 0,15 % avec les paramètres par défaut et précise les motifs de la décision CASH; une prédiction non finie ne peut pas produire de signal.
- `tests/test_live.py` : vérifie la dernière séance, le seuil et la sensibilité du modèle aux dernières données.

Les prévisions historiques D03–D06 et leurs rapports d'origine sont préservés. Le SARIMAX live utilise une estimation avec les exogènes retardées : le rendement de t+1 est prédit avec les exogènes disponibles à t. Les modèles live sont réentraînés à partir de données réactualisées; les anciennes statistiques ne constituent pas une validation de ce nouveau pipeline. Un nouveau backtest causal serait nécessaire pour valider ses performances.

La prédiction peut toujours être inférieure au seuil, auquel cas le signal CASH est normal. Aucun signal d'achat n'est forcé. Le portefeuille est une simulation, sans exécution réelle; le mode short reste disponible dans le backtest mais les ordres de portefeuille virtuels sont désactivés en mode short.

## Vérifications

- 20 tests Python réussis (tests live, stratégie, risque, intégration D08, économétrie et données).
- Sur les données historiques fournies, l'inférence de Random Forest, HistGradientBoosting et SARIMAX génère une prédiction à la dernière séance disponible, le 30/10/2026. Une perturbation de la dernière observation modifie la sortie Random Forest.
- Streamlit vérifié avec une source de données simulée (pas de téléchargement Yahoo réel), en mode live, historique et simulateur.
- LSTM/GRU et tests associés non exécutés dans cet environnement (PyTorch absent).
- L'import CSV conserve son fonctionnement historique; cette correction cible le mode live XLE/SPY.

Pour relancer les tests après installation des dépendances :

```powershell
python -m pytest -q
```
