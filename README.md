# Flappy Bird AI — Comparatif Algorithme Génétique vs Deep RL

Projet de portfolio comparant deux paradigmes d'apprentissage automatique sur un même jeu (**Flappy Bird à difficulté progressive**) :
1. **Étape 1 (prête)** : **Algorithme Génétique (Neuroévolution)** — population de 50 oiseaux évoluant en parallèle par sélection naturelle.
2. **Étape 2 (à venir)** : **Deep Reinforcement Learning (DQN)** — un seul agent apprenant par récompenses et descente de gradient.
3. **Étape 3 (à venir)** : **Benchmark comparatif & Étude d'hyperparamètres** — courbes comparées en fonction du nombre de parties jouées + évaluation sur 10 parcours de test identiques.

---

## Structure du projet

- `01_flappy_bird_genetic_algorithm.ipynb` : Notebook Google Colab complet (50 oiseaux en parallèle, difficulté progressive, vidéos MP4, courbes, benchmark 10 seeds, export `.json`).
- `play/index.html` : Labo web local (zéro installation) avec :
  - Physique 100 % identique à Colab + **difficulté progressive** (vitesse, trou vertical et espacement horizontal).
  - **Sliders de paramètres de partie** (vitesse, trou vertical, espacement horizontal, gravité, force du saut).
  - **Score arcade en haut de la partie** + **animation de mort** (flash, tremblement, particules, chute en vrille).
  - **Animation temps réel de l'IA** (touche virtuelle `▲ SAUTER`, durée d'appui en ms/frames, oscilloscope de la sortie du réseau).
  - **Dashboard de stats & courbes** (glisse-dépose `ga_best_brain.json` et `ga_metrics.json`).

---

## Comment démarrer (Étape 1)

1. Ouvre [Google Colab](https://colab.research.google.com/) → **Fichier → Importer un notebook** → `01_flappy_bird_genetic_algorithm.ipynb` → **Tout exécuter**.
2. Récupère `ga_best_brain.json` et `ga_metrics.json` téléchargés à la fin.
3. Ouvre `play/index.html` dans ton navigateur et **glisse-dépose les deux fichiers** dans la zone d'import.
