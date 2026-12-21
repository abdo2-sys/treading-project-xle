# Portefeuille persistant XLE — nouvelle version

## Lancement

Depuis le dossier principal :

```bash
python -m pip install -r requirements.txt
python -m streamlit run app/streamlit_app.py
```

SQLite est inclus dans Python. Aucun serveur SQL n'est nécessaire.

## Données et fonctionnement

- Au premier accès, `data/portfolio.db` est créé automatiquement. Les modes Débutant (capital virtuel initial 0 USD) et Avancé (100 000 USD au départ) possèdent leurs propres soldes, parts, transactions, valorisations, alertes et réglages.
- Le portefeuille Débutant importe une seule fois une éventuelle ancienne sauvegarde `data/portfolio_state.json`, laissée intacte. Pour migrer, copier ce fichier dans le dossier `data` avant la première utilisation du mode. Les données Avancé auparavant conservées exclusivement en session ne sont pas récupérables après fermeture de cette session.
- Chaque opération est atomique et persistante. Les versions du portefeuille empêchent d'écraser une opération concurrente. Les dépôts augmentent le capital versé; le capital du backtest Avancé est indépendant du portefeuille réel simulé.
- Dans **Mon Portefeuille & Performance**, la courbe compare la valeur estimée du portefeuille (cash + parts XLE × dernier cours) au capital versé. Les points sont enregistrés aux opérations et lors des changements de cotation observés. Pas de données inventées ni de reconstitution rétroactive. Quand le cours est inconnu, la valorisation d'une position ouverte est omise.
- Le PDF contient la situation à la date de consultation, le prix de revient, les gains réalisés et latents, le graphique et les transactions. Il est régénéré à la demande.
- Dans **Alertes & Explorateur de Risque**, les seuils sont personnalisables : changement de signal, gain/perte latent(e), VaR pondérée par l'exposition XLE, régime GARCH turbulent. Les alertes sont locales, persistent après redémarrage et se déclenchent à l'entrée dans une condition. Le signal est initialisé sans fausse notification de changement. Les seuils sont des paramètres de simulation, pas des recommandations financières.
- L'application consulte le cours Yahoo Finance (potentiellement différé) et réévalue les alertes sur les pages 1, 2 et 4 toutes les 5 minutes pendant l'utilisation du mode actif, ou lors d'une actualisation manuelle. Pas de service de surveillance en arrière-plan, notification courriel/SMS ni transaction réelle.
- Le bouton de réinitialisation Avancé comporte une confirmation : il efface uniquement le portefeuille, ses transactions, ses valorisations et ses notifications Avancé, conserve les réglages et repart avec 100 000 USD. Sauvegarder la base avant toute réinitialisation.
- La base est locale, mono-utilisateur : les deux modes ne sont pas des comptes authentifiés. Ne pas publier le fichier SQLite ou JSON. Pour sauvegarder le portefeuille, fermer l'application puis copier `data/portfolio.db` dans un endroit sûr.

## Tests de la persistance et du PDF

```bash
python -m unittest discover -s tests -p 'test_portfolio_storage.py' -v
```

Les modèles et résultats scientifiques D02 à D06 sont conservés.
