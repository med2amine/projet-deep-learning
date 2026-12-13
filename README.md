# Classification de chiffres manuscrits : recherche automatique d’hyperparamètres

Réseau de neurones à une couche, programmé avec NumPy, qui reconnaît les chiffres de 0 à 9 (dataset `load_digits` de scikit-learn).

Au lieu de tester les paramètres à la main, une boucle entraîne et compare **150 modèles** automatiquement, puis choisit le meilleur.

## Ce que fait le projet

1. Exploration du dataset (1 797 images de 8 × 8 pixels, 10 classes)
2. Division en entraînement (60 %), validation (20 %) et test (20 %)
3. Standardisation des données
4. Recherche par grille :
   - **Activations :** sigmoïde, softmax, tanh, ReLU, Leaky ReLU
   - **Taux d’apprentissage :** 0.001, 0.01, 0.05, 0.14, 0.5, 1.0
   - **Époques :** 50, 100, 241, 500, 1000
5. Classement sur la validation et visualisation des résultats
6. Évaluation du meilleur modèle sur le test

## Résultats

Meilleur modèle : **softmax, taux d’apprentissage 1.0, 500 époques**

| Ensemble | Précision |
|---|---|
| Entraînement | 100 % |
| Validation | 96,9 % |
| Test | 96,4 % |

## Installation et exécution

```bash
git clone https://github.com/med2amine/projet-deep-learning.git
cd projet-deep-learning
pip install numpy matplotlib scikit-learn jupyter
jupyter notebook main.ipynb
```

Exécutez ensuite toutes les cellules dans l’ordre.

## Structure

```
├── main.ipynb   # code complet et graphiques
└── README.md
```

## Améliorations possibles

- Ajouter une couche cachée et tester son nombre de neurones
- Utiliser la validation croisée
- Ajouter une régularisation L2