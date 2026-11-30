# Campaign Decision Copilot

Un outil qui dit à une équipe marketing si une campagne a vraiment marché, ce qu'elle a rapporté sur la marge, et quoi faire ensuite. Sans data scientist.

## Le problème

Après une promotion, un e-mail ou un pilote régional, on compare souvent les ventes avant et après, ou les clients touchés et les autres. Ces comparaisons se trompent : les ventes bougent seules (saisons, fêtes, rentrée), les clients touchés ne ressemblent pas aux autres, et une remise profite aussi à ceux qui auraient acheté de toute façon.

## Ce que fait l'outil

1. **Lit n'importe quel fichier** (CSV, Excel) et devine le rôle de chaque colonne.
2. **Reconnaît la situation** et choisit la méthode la plus fiable possible, en expliquant pourquoi.
3. **Vérifie la fiabilité** : tirage au sort, tendances parallèles, test placebo, semaines inhabituelles, sensibilité.
4. **Mesure ce que les autres outils ratent** : effet d'aubaine, achats seulement avancés, effet sur ceux qui ont vraiment vu le message.
5. **Calcule le bilan sur la marge** (retours déduits), avec sa fourchette d'incertitude, et **recommande une décision**.
6. **Prépare le prochain test** : taille d'échantillon, effet minimal détectable, qui cibler.

## Les méthodes

| Situation | Méthode |
| --- | --- |
| Clients tirés au sort | Test A/B, ANCOVA / CUPED |
| Tout le monde n'ouvre pas le message | Variable instrumentale (effet sur les exposés) |
| Beaucoup de clients | Uplift modeling (T-learner) et courbe de ciblage |
| Zones touchées et non touchées | Différence de différences, étude d'événement, sensibilité |
| Très peu de zones touchées | Contrôle synthétique avec test placebo |
| Cible définie par un seuil | Régression sur discontinuité |
| Exposés et non exposés sans tirage | Pondération par score de propension (IPW) |
| Aucun groupe de comparaison | Série contrefactuelle avec placebo |

## Cas de validation

- **Hillstrom (MineThatData)** : vraie campagne e-mail, 64 000 clients tirés au sort. E-mail Homme : +7,7 points de visites ; le ciblage devient rentable dès que le contact coûte plus de 0,22 $.
- **Maison Atlas** (base fictive du cours *Analyse de la performance*, ESITH, non publiée) : l'outil retrouve les conclusions de l'étude : l'offre « livraison offerte » est la plus rentable, 66 % des acheteurs de l'offre « -20 % » auraient acheté sans elle, et le pilote « Look Complet » vend plus mais perd de la marge. Les fichiers `data/exemple_*.csv` en sont des extraits agrégés.

## Lancer l'application

```bash
pip install -r requirements.txt
streamlit run app.py
```

Tests : `python -m pytest tests`

---
Sara Oulcaid · ESITH, Génie Industriel, Business & Data Management · 2026
