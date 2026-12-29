# NBA Quant Predictor — version mobile installable

## Ce que contient le projet

- `nba_predictor_mobile.py` : moteur et serveur web/PWA.
- `assets/icon-192.png` et `assets/icon-512.png` : icônes de l'application.
- `requirements.txt` : dépendances Python.
- `render.yaml` / `Procfile` : configuration de déploiement.
- `nettoyeur_fichier_nba.py` n'est plus nécessaire au lancement : son principe de filtrage est intégré à l'actualisation automatique.

## Faut-il décompresser le ZIP ?

Oui, pour **déployer** le projet : télécharge `NBA_Quant_Predictor_Mobile.zip`, puis fais clic droit → **Extraire tout…**. Tu obtiens un dossier contenant les fichiers ci-dessus. Tu n'installes pas le ZIP directement sur le téléphone : l'application est une PWA, elle s'installe depuis son adresse HTTPS après hébergement.

## Déploiement HTTPS sur Render (méthode guidée)

### 1. Décompresser et envoyer le projet sur GitHub

1. Décompresse le ZIP sur ton PC.
2. Connecte-toi à GitHub et crée un nouveau dépôt, par exemple `nba-quant-predictor`. Tu peux le mettre en **privé**.
3. Dans le dépôt, clique sur **Add file → Upload files**.
4. Ouvre le dossier décompressé sur ton PC et glisse-dépose son contenu (pas le dossier ZIP) dans GitHub. Vérifie que `render.yaml`, `nba_predictor_mobile.py`, `requirements.txt`, `Procfile` et le dossier `assets` sont bien à la racine du dépôt.
5. Clique sur **Commit changes**.

Ne téléverse jamais `kaggle.json`, une clé API, ni les CSV de données dans GitHub.

### 2. Créer le service Render

1. Crée un compte sur [Render](https://render.com/).
2. Dans le tableau de bord, clique **New → Blueprint** (ou **New → Web Service** si tu préfères configurer manuellement).
3. Connecte GitHub et sélectionne ton dépôt `nba-quant-predictor`.
4. Si tu utilises Blueprint, Render lit `render.yaml` et prépare le service `nba-quant-predictor`. Vérifie que le disque persistant `/var/data` est bien créé.
5. Lance le déploiement. Le premier lancement peut être long : il télécharge les fichiers Kaggle, les nettoie, entraîne les modèles joueurs et construit le moteur.

Render fournit une URL publique `https://....onrender.com` et gère le certificat TLS/HTTPS. Tu n'as pas à acheter ni installer toi-même un certificat SSL.

### 3. Créer et renseigner la clé API Kaggle

1. Ouvre [les paramètres Kaggle / API Tokens](https://www.kaggle.com/settings).
2. Dans la section API, crée un token/une clé API. Selon l'interface Kaggle, le nom du bouton peut être **Create New Token** ou **Create API Token**.
3. Dans Render, ouvre ton service → **Environment** → ajoute les variables :
   - `KAGGLE_USERNAME` = ton nom d'utilisateur Kaggle.
   - `KAGGLE_KEY` = la clé API générée.
4. Enregistre puis redéploie si Render le demande.

Le bouton « Créer / récupérer ma clé API Kaggle » est également présent dans l'application. Il ouvre cette page Kaggle. La clé doit rester dans les variables secrètes Render : ne la saisis jamais dans l'interface publique de l'application et ne la partage pas.

### 4. Installer sur le téléphone

Attends que le service Render indique **Live**, puis ouvre son URL `https://....onrender.com` sur le téléphone.

- **Android (Chrome)** : menu ⋮ → **Installer l'application** ou **Ajouter à l'écran d'accueil**.
- **iPhone (Safari)** : bouton **Partager** → **Sur l'écran d'accueil** → **Ajouter**.

L'icône NBA Predictor apparaît ensuite sur l'écran d'accueil. L'application a besoin d'une connexion Internet pour lancer les analyses côté serveur.

## Actualisation quotidienne et cache

- Le premier lancement sans données locales télécharge les deux CSV Kaggle et les nettoie.
- La date de dernière actualisation réussie est enregistrée dans `/var/data/.kaggle_last_successful_refresh.json`, sur le disque persistant Render.
- Les CSV sont considérés valides pendant **24 heures glissantes** à partir de la fin du dernier téléchargement réussi : une analyse 10 minutes après, ou même après un redémarrage du serveur, ne relance pas le téléchargement.
- Au premier appel de prédiction après expiration des 24 heures, les fichiers sont actualisés une seule fois, puis le moteur est reconstruit.
- Le verrou empêche deux demandes simultanées de déclencher deux téléchargements.
- Les fichiers actifs ne sont remplacés qu'après téléchargement et validation des deux fichiers. En cas d'échec, les anciens CSV restent en place et l'API signale l'erreur.
- Les fichiers sont traités par blocs de 100 000 lignes. Les archives temporaires, anciens dossiers de téléchargement et caches de modèle obsolètes sont supprimés après actualisation réussie.

Le disque persistant est important : sans lui, Render peut perdre les données téléchargées lors d'un redémarrage ou d'un redéploiement.

## Données Kaggle et nettoyage

Source : [Historical NBA Data and Player Box Scores](https://www.kaggle.com/datasets/eoinamoore/historical-nba-data-and-player-box-scores)

Les téléchargements sont limités aux deux fichiers utilisés par le moteur :
- `TeamStatistics.csv` : colonnes listées dans `TEAM_COLS`, données conservées depuis le 1er octobre 2021 pour préserver l'historique d'initialisation du moteur de match.
- `PlayerStatistics.csv` : colonnes listées dans `PLAYER_COLS`, données conservées à partir du 1er juillet 2022, conformément au nettoyeur fourni.

## Modèles joueurs

Le moteur de résultat du match (vainqueur, probabilité, écart et score) est conservé séparément.

Un moteur indépendant entraîne quatre régressions globales : points, passes décisives, rebonds et tirs à trois points réussis. Les variables sont calculées avec décalage temporel (matchs précédents uniquement), à partir de moyennes mobiles 3/5/10/20 matchs, de la dispersion récente, des minutes et du repos. Une MAE de validation chronologique est calculée lorsque le volume de données le permet.

Ces valeurs sont des projections statistiques, pas des garanties. Le dataset de box scores ne fournit pas nécessairement les blessures, compositions confirmées, restrictions de minutes ni changements de rôle annoncés avant le match. Il faut donc vérifier les compositions et absences avant d'utiliser une projection.

## Installation locale (facultative, pour tester sur PC)

1. Installer Python 3.11.
2. Ouvrir PowerShell dans le dossier décompressé.
3. Exécuter :

   ```powershell
   py -3.11 -m venv .venv
   .venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   python nba_predictor_mobile.py
   ```

4. Ouvrir `http://127.0.0.1:8765`. Cette adresse locale ne permet pas l'installation sur le téléphone depuis Internet : pour cela, utilise le déploiement HTTPS Render décrit plus haut.
