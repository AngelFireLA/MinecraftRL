[![English](https://img.shields.io/badge/lang-English-lightgrey)](README.md)
[![Français](https://img.shields.io/badge/lang-Fran%C3%A7ais-blue)](README.fr.md)

# MinecraftRL

MinecraftRL est un environnement de reinforcement learning pour Minecraft Java Edition 1.8.9. Un agent Python apprend à viser, à choisir ses outils, à faire un pont au-dessus du vide ou à percer la défense d'un lit en contrôlant un vrai client Forge. Chaque action fait avancer le serveur intégré d'un tick avant que Python reçoive l'observation suivante.

## Les tâches

| Tâche | Ce que la politique apprend |
| --- | --- |
| `aim_break_tnt` | Se tourner vers un bloc de TNT et le casser. |
| `multi_tool_break` | Viser, prendre le bon outil et casser plusieurs cibles de matériaux différents. |
| `bridging` | Poser des blocs au bord d'une plateforme et traverser un trou. L'entraînement commence avec un trou d'un bloc, puis passe à des longueurs variables. |
| `bed_defense_break_v2` | Trouver un chemin à travers des couches de matériaux, choisir ses outils et atteindre le lit. Les observations décrivent la défense par rapport au lit, ce qui permet de la faire tourner. |

Une première expérience sur le parkour n'a pas réussi à apprendre une politique fiable. La tâche `pvp_benchmark` sert à mesurer le système : elle fait tourner les resets et les combats contre un zombie scripté.

## Comment se passe un pas

```mermaid
flowchart LR
    A["Python envoie une action"] --> B["Le client applique l'entrée et envoie les paquets"]
    B --> C["Le serveur intégré avance d'un tick"]
    C --> D["Le client traite les mises à jour"]
    D --> E["Python reçoit des observations structurées"]
```

Chaque tâche définit ses espaces d'actions et d'observations Gymnasium, ses récompenses et ses règles de reset. Le mod Forge construit et réinitialise les arènes, puis n'envoie que les champs demandés par la tâche, en JSON (une ligne par message) sur une connexion TCP locale. HeadlessMC donne à chaque client son propre monde et son propre port. Stable-Baselines3 entraîne PPO sur ces environnements indépendants.

## Vitesse d'entraînement

Sur un benchmark apparié de Bed Defense V2, **l'entraînement PPO avec dix clients locaux traite 84 % de transitions par seconde en plus** après deux changements. Les clients Java sans rendu attendent la nouvelle action entre deux pas au lieu de tourner à vide, ce qui libère du CPU pour l'entraînement. Des workers Python légers partagent les buffers d'observations sans charger PyTorch dans chaque processus.

| Mesure | Workers partagés, attente active | Workers légers, attente sur événement |
| --- | ---: | ---: |
| Transitions/s médianes après chauffe, mises à jour PPO comprises | 632 | **1 164** |
| Mémoire maximale (RSS cumulée des processus) | 16,67 Gio | **11,26 Gio** |
| Latence p95 médiane d'un pas vectorisé | 20,27 ms | **13,00 ms** |

Trois graines appariées, politique sur CPU, 1 Gio de heap Java maximum par client et 25 600 transitions par run. Le chronométrage commence après la chauffe et s'arrête avant la sauvegarde finale. Le [rapport de benchmark](RLCraft/benchmarks/optimization_summary.md) (en anglais) détaille les mesures de chaque changement et le run qui s'est arrêté à la limite de mémoire du système.

## Le lancer

Commencez avec un seul client sous Windows. Le [guide d'installation](docs/setup.md) (en anglais) couvre les prérequis Java et Python, la compilation du mod Forge, un test rapide, puis l'entraînement et l'évaluation d'une première politique PPO.

- [Référence des tâches et du protocole](RLCraft/README.md) (en anglais)
- [Notes sur le lanceur HeadlessMC](HeadlessMC/README.md) (en anglais)

## Crédits

AngelFireLA a conçu les tâches de RL : leurs actions, observations, récompenses et curriculums. Des agents de code IA ont généré le pont Java/Python et l'implémentation de l'entraînement.

MinecraftRL est un projet indépendant, sans lien avec Mojang ou Microsoft. [Mentions des tiers](THIRD_PARTY_NOTICES.md)

## Licence

Le contenu original de MinecraftRL est distribué sous licence MIT avec la Commons Clause 1.0. Vous pouvez utiliser, modifier et partager le projet dans ces conditions. La Commons Clause interdit de vendre MinecraftRL ou de faire payer un produit ou un service qui tire l'essentiel de sa valeur de ses fonctionnalités. [Licence du projet](LICENSE)
