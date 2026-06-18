# Découverte de Modèles d'IA Locaux et Multimodaux : Traitement d'Image

## 1. Contexte et Objectifs du Projet
[cite_start]Ce projet s'inscrit dans le cadre de l'apprentissage de la manipulation d'images et des algorithmes de Deep Learning orientés autour de la vision par ordinateur[cite: 7]. 

[cite_start]L'objectif principal est de concevoir un pipeline de traitement complet capable de réaliser un détourage ciblé et chirurgical (Instance Segmentation) d'un objet spécifique au milieu d'une image complexe[cite: 8]. [cite_start]Pour valoriser ce travail, la logique algorithmique est industrialisée sous forme d'une API web de production[cite: 24].

### Le Pipeline Étape par Étape :
1. [cite_start]Sélection de l'image : Récupération d'images de test issues de bases de données généralistes de référence comme MS COCO ou ImageNet[cite: 14].
2. [cite_start]Détection d'Objets (Object Detection) : Application d'un modèle pour localiser les objets et obtenir leurs coordonnées sous forme de boîtes englobantes (Bounding Boxes)[cite: 15].
3. [cite_start]Extraction (Crop) : Découpage automatique de la portion de l'image contenant l'objet détecté[cite: 19].
4. [cite_start]Segmentation d'Instance : Application d'un modèle de segmentation sur la zone isolée pour obtenir un masque du contour exact[cite: 21].
5. [cite_start]Projection Finale : Superposition du masque de segmentation sur l'image initiale pour extraire proprement l'élément[cite: 23].
6. [cite_start]Déploiement API : Création d'un point d'accès avec FastAPI permettant d'envoyer une image et de récupérer l'objet segmenté[cite: 24].

---

## 2. Choix Technologiques & Architecture

Pour ce pipeline, nous combinons la rapidité de la détection et la précision du détourage en exploitant des modèles de pointe disponibles sur Hugging Face et Ultralytics :

* Base de données (MS COCO) : Utilisation d'images de contexte réel comprenant 80 classes du quotidien (dont la classe Chien / Dog).
* Détection (YOLOv8n) : Le modèle d'architecture Nano de YOLOv8 a été choisi pour sa vitesse d'exécution fulgurante, servant d'éclaireur pour localiser précisément l'objet.
* Segmentation (SAM - Segment Anything Model) : Développé par Meta, ce modèle est guidé par la boîte englobante (Bounding Box) fournie par YOLO pour isoler l'objet au pixel près, éliminant tout arrière-plan.

[cite_start](Note : Le sujet suggère également l'utilisation alternative des couples YOLOS-small / Maskformer sur Hugging Face [cite: 17, 22]).

---

## 3. Structure du Projet

Le dépôt est organisé de la manière suivante pour garantir la clarté des livrables :
```text
├── app.py               # Code de l'API de production (FastAPI)
├── notebook.ipynb       # Expérimentations pas à pas et tests (Google Colab)
├── requirements.txt     # Liste des dépendances et bibliothèques Python
└── README.md            # Documentation détaillée du projet (ce fichier)

```

---

## 4. Installation Locale

Pour faire tourner le projet sur votre machine, suivez les étapes suivantes :

### Prérequis

Avoir Python 3.10 ou supérieur installé.

### 1. Cloner le dépôt

```bash
git clone [https://github.com/VOTRE_NOM_UTILISATEUR/NOM_DE_VOTRE_REPO.git](https://github.com/VOTRE_NOM_UTILISATEUR/NOM_DE_VOTRE_REPO.git)
cd NOM_DE_VOTRE_REPO

```

### 2. Installer les dépendances

Exécutez la commande suivante pour installer l'ensemble des bibliothèques nécessaires :

```bash
pip install -r requirements.txt

```

---

## 5. Guide d'Utilisation

### Option A : Phase de Recherche et d'Analyse (notebook.ipynb)

Le fichier notebook.ipynb contient l'implémentation originale sur Google Colab. Il permet de comprendre visuellement le comportement des modèles grâce à des affichages graphiques (matplotlib). Chaque bloc de code exécute une fonction précise :

* Téléchargement d'une image de test via une URL.
* Extraction de la boîte de détection YOLOv8n.
* Génération du masque binaire par SAM.
* Reconstruction de l'image finale isolant l'objet.

### Option B : Lancement de l'API de Production (app.py)

Pour instancier le serveur local et proposer le service de segmentation sous forme d'API :

```bash
python app.py

```

Le serveur démarre sur l'hôte local : http://127.0.0.1:8000.

#### Tester l'API via l'interface interactive (Swagger GUI) :

FastAPI génère automatiquement une documentation interactive complète.

1. Ouvrez votre navigateur et accédez à http://127.0.0.1:8000/docs.
2. Déployez le point d'accès POST /segment-dog/.
3. Cliquez sur "Try it out".
4. Importez une photo contenant un chien (format JPG/PNG) et cliquez sur "Execute".
5. L'API traite l'image à la volée à travers le pipeline et vous renvoie directement le fichier PNG du chien parfaitement détouré sur fond noir.

---

## 6. Analyse du Code Principal (app.py)

La force de FastAPI réside dans sa capacité à intégrer des modèles de Deep Learning de manière asynchrone et performante. Voici la logique interne de l'application :

* Chargement initial des modèles en mémoire (exécuté une seule fois au démarrage).
* Détection YOLOv8n : L'image reçue est convertie en tableau numpy. YOLO localise la classe correspondante et extrait les coordonnées de la boîte englobante.
* Guidage SAM : Les coordonnées sont injectées dans le processeur de SAM. Le modèle focalise sa capacité d'attention sur cette zone exclusive.
* Reconstruction : Le masque binaire généré (True/False pour chaque pixel) sert de filtre. Seul l'objet d'intérêt conserve ses valeurs colorimétriques, le reste de la matrice d'image est mis à zéro (noir complet).
* Streaming : L'image résultante est encodée au format PNG à l'aide d'un flux mémoire (io.BytesIO) pour être renvoyée instantanément sans écriture intermédiaire sur le disque du serveur.
