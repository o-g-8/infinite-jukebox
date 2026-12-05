# Infinite Jukebox

![CI](https://github.com/o-g-8/infinite-jukebox/actions/workflows/ci.yml/badge.svg)

Un programme Python qui joue un morceau à l'infini. Il le découpe en
groupes de battements, repère les passages qui se ressemblent, et saute de
temps en temps de l'un à l'autre de façon naturelle.

## Principe

Un morceau a souvent des parties qui reviennent : deux refrains, deux
couplets sur les mêmes accords. Si on arrive à dire « ce passage ressemble à
celui-là », on peut quitter le premier au moment où il finit et reprendre sur
l'autre, sans que l'oreille remarque le saut.

Le programme fait donc trois choses :

1. trouver les battements et couper le morceau en segments de 4 temps 
2. mesurer la ressemblance entre tous les segments 
3. lire le morceau en choisissant, de temps en temps, un autre segment où sauter

![Matrice de distances entre segments](docs/matrice_distances.png)

*Distances entre les segments d'un morceau. Les cases sombres loin de la
diagonale sont des passages qui se ressemblent : ce sont les endroits où le
programme peut sauter.*

## Installation

Python 3.10 ou plus récent.

```
pip install numpy scipy librosa sounddevice soundfile
pip install matplotlib        # seulement pour l'option --plot
```

Sous Linux, `sounddevice` a besoin de PortAudio :

```
sudo apt install libportaudio2
```

## Utilisation

```
python main.py morceau.mp3
python main.py morceau.mp3 --stay-min 4 --stay-max 12 --seed 42
```

Sans argument, le programme prend l'unique fichier audio du dossier courant
s'il n'y en a qu'un. `Ctrl+C` arrête la lecture.

Le terminal affiche les décisions au moment où on les entend :

```
Lecture lancée — segment 1/87. Ctrl+C pour arrêter.
Segment 1 -> 2 (suite naturelle)
Segment 2 -> 3 (suite naturelle)
Segment 3 -> 58 (saut, distance=0.412)
```

(Les numéros et la distance sont donnés à titre d'exemple.)

| Option | Défaut | Rôle |
|---|---|---|
| `--beats-per-segment` | 4 | taille d'un segment, en battements |
| `--stay-min`, `--stay-max` | 2, 6 | nombre de segments joués d'affilée, sans saut, entre deux sauts |
| `--top-k` | 8 | nombre de candidats parmi lesquels tirer la destination |
| `--min-gap` | 2 | on évite les segments à cette distance ou moins dans le morceau |
| `--history` | 5 | nombre de segments récents à ne pas rejouer |
| `--crossfade-ms` | 80 | durée du fondu |
| `--skip-intro` | | démarrer au premier battement plutôt qu'au début du fichier |
| `--no-snap` | | ne pas recaler les battements sur les attaques |
| `--plot` | | afficher les matrices de distances |
| `--seed` | | graine du hasard, pour rejouer le même parcours |

## Comment ça marche

**Analyse.** Le fichier est chargé à sa fréquence d'origine pour l'écoute, et
une copie mono à 22 050 Hz sert à l'analyse. `librosa` donne la position des
battements ;  je les ajuste ensuite au début du son le plus proche (pic de
l'enveloppe d'onset dans une fenêtre de ±40 ms, puis recul de 8 ms), car les positions estimées par librosa ne sont pas assez précises.

**Ressemblance.** Chaque segment est résumé par ses 20 MFCC (moyenne et
écart-type, donc le timbre) et son chroma moyen (quelles notes sonnent). Chaque
colonne est standardisée, les distances euclidiennes sont divisées par la
racine du nombre de colonnes pour que MFCC et chroma soient comparables, puis
mélangées à 65 % / 35 %. Ces poids viennent de mes premiers essais, je ne les
ai pas optimisés.

**Choix du saut.** Quand on quitte le segment *n*, ce qu'on entend ensuite est
le début de la destination. On cherche donc un segment qui ressemble à *n + 1*
(ce qui aurait dû suivre), et non à *n*. La destination est tirée au hasard
parmi les `top-k` plus proches, avec plus de chances pour les plus proches. On
exclut le segment courant, le suivant naturel, les voisins immédiats et les
derniers segments joués.

**Lecture.** Trois acteurs se partagent le travail.

```
thread producteur ──blocs──▶ file (3 blocs) ──▶ callback sounddevice ──▶ carte son
(choisit, mixe)                                  (copie seulement)
```

Le producteur décide du prochain segment et prépare son audio avec NumPy. Le
callback appelé par la carte son ne fait que copier des échantillons déjà
prêts : s'il devait calculer, on entendrait des coupures.

## Problèmes rencontrés

Ce que j'ai appris sur ce projet vient surtout de trois défauts audibles.

**Un clic à chaque saut.** La première version utilisait `pygame`, avec un
fondu demandé à la bibliothèque et des `time.sleep` pour déclencher les
transitions. Le volume du fondu y est appliqué par paquets, pas échantillon par
échantillon, et le réveil du `sleep` n'est pas précis. J'ai remplacé tout ça par
un mixage fait moi-même (fondu à puissance constante) et un flux `sounddevice`
en callback.

**Deux temps forts en même temps.** Mon fondu était centré sur la frontière
entre deux segments : pendant sa durée, on entendait le temps fort de l'ancien
morceau *et* celui du nouveau. Le fondu se fait maintenant entièrement avant la
frontière, et le nouveau segment démarre sur son temps fort à pleine puissance.
Pour que ça marche, chaque bloc audio a exactement la durée de son segment, ce
qui garde la grille rythmique intacte quel que soit le nombre de sauts. Sur une
suite naturelle (segment *n + 1* après *n*), on enchaîne sans fondu.

**Un journal en avance sur le son.** Le producteur travaille plusieurs
segments à l'avance, donc ses messages s'affichaient bien avant d'être
entendus. Chaque message voyage maintenant avec son bloc audio, et il est
affiché quand le callback le lit, en tenant compte de la latence du flux.

Le son d'origine était aussi joué en 22 050 Hz, ce qui étouffait les aigus :
la lecture garde maintenant l'original.

## Limites

- Tout repose sur l'estimation du tempo de `librosa`. Si elle double ou divise
  le tempo, les segments ne correspondent plus à des mesures ; `--beats-per-segment`
  permet de compenser à la main.
- Ça marche mieux sur une musique au rythme régulier.
- L'introduction n'est jouée qu'au démarrage, et la fin du morceau n'est
  jamais jouée.
- Le morceau entier est gardé en mémoire, en plusieurs copies : prévoir
  quelques centaines de Mo pour un long morceau en stéréo.

## Tests

```
pip install pytest
python -m pytest
```

Les tests du fondu utilisent un audio factice où chaque échantillon vaut sa
propre position dans le fichier. On peut ainsi vérifier exactement d'où vient
chaque échantillon d'un bloc, et repérer un trou, une répétition ou un décalage.
La lecture réelle sur une carte son n'est pas testée automatiquement.

## Notes

Projet réalisé dans le cadre de mon stage de Master 1 en informatique au LERIA (2022-2023).