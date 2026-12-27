"""Tableau et courbes d'apprentissage pour un jeu.

A lancer depuis le dossier Jericho, une fois les runs termines :
    pip install matplotlib
    python courbes.py library

Lit   output/<jeu>_jitrl, output/<jeu>_static et output/<jeu>_awm
Ecrit figures/<jeu>.png et figures/<jeu>_scores.csv
"""
import csv
import json
import statistics
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Score moyen de JitRL avec Qwen3-32B dans l'article (tableau 14), score maximal du jeu
ARTICLE = {"library": (20.8, 30), "zork1": (42.1, 350), "zork3": (2.3, 7)}
METHODES = [("jitrl", "JitRL", "#257de0"), ("static", "Static", "#f47230"), ("awm", "AWM", "#00b894")]
FENETRE = 5  # moyenne glissante sur les 5 dernieres parties
ENCRE, GRIS, GRILLE = "#191919", "#666666", "#e7e7e7"


def charger(jeu, methode):
    """Scores du run le plus complet trouve pour cette methode."""
    fichiers = Path(f"output/{jeu}_{methode}").rglob("evaluation_summary_*.json")
    runs = [json.loads(f.read_text())["individual_scores"] for f in fichiers]
    if len(runs) > 1:
        print(f"Attention : {len(runs)} runs dans output/{jeu}_{methode}, je garde le plus long.")
    return max(runs, key=len) if runs else []


def lisser(scores):
    return [statistics.mean(scores[max(0, i - FENETRE + 1):i + 1]) for i in range(len(scores))]


def virgule(x):
    return f"{x:.1f}".replace(".", ",")


def main():
    if len(sys.argv) != 2 or sys.argv[1] not in ARTICLE:
        sys.exit("Usage : python courbes.py library|zork1|zork3")
    jeu = sys.argv[1]
    reference, maximum = ARTICLE[jeu]
    donnees = {m: s for m, _, _ in METHODES if (s := charger(jeu, m))}
    if not donnees:
        sys.exit(f"Aucun resultat trouve pour {jeu} dans output/.")

    print(f"\n{jeu} (score maximal {maximum}, JitRL dans l'article : {reference})")
    print(f"{'methode':8} {'parties':>7} {'moyenne':>8} {'ecart-type':>10} {'10 prem.':>9} {'10 dern.':>9} {'derniere':>9} {'max':>5}")
    for m, s in donnees.items():
        ecart = statistics.stdev(s) if len(s) > 1 else 0
        print(f"{m:8} {len(s):7} {statistics.mean(s):8.2f} {ecart:10.2f} "
              f"{statistics.mean(s[:10]):9.2f} {statistics.mean(s[-10:]):9.2f} {s[-1]:9} {max(s):5}")

    Path("figures").mkdir(exist_ok=True)
    with open(f"figures/{jeu}_scores.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["partie"] + list(donnees))
        for i in range(max(map(len, donnees.values()))):
            w.writerow([i + 1] + [s[i] if i < len(s) else "" for s in donnees.values()])

    fig, ax = plt.subplots(figsize=(8, 4.6), dpi=200)
    fins = []
    for m, nom, couleur in METHODES:
        if m not in donnees:
            continue
        s, x = donnees[m], range(1, len(donnees[m]) + 1)
        ax.scatter(x, s, s=12, color=couleur, alpha=0.35, linewidths=0)
        ax.plot(x, lisser(s), color=couleur, linewidth=2, label=nom, solid_capstyle="round")
        fins.append([lisser(s)[-1], len(s), nom])
    n = max(f[1] for f in fins)
    ax.axhline(reference, color=GRIS, linewidth=1, linestyle=(0, (4, 3)))
    haut = max(max(max(s) for s in donnees.values()), reference) * 1.12

    # Noms au bout des lignes, ecartes s'ils se chevauchent
    fins.append([reference, n, f"JitRL, article\n(moyenne : {virgule(reference)})"])
    fins.sort()
    y = None
    for valeur, _, nom in fins:
        y = valeur if y is None else max(valeur, y + haut * 0.075)
        ax.text(n + 1, y, nom, va="center", fontsize=9, color=GRIS if "article" in nom else ENCRE)
        if "\n" in nom:
            y += haut * 0.03

    ax.set_xlim(0, n + 0.5)
    ax.set_ylim(0, haut)
    ax.set_xlabel("Partie", color=GRIS)
    ax.set_ylabel("Score", color=GRIS)
    ax.grid(axis="y", color=GRILLE, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=GRIS, length=0)
    for cote in ("top", "right", "left"):
        ax.spines[cote].set_visible(False)
    ax.spines["bottom"].set_color("#c2c2c2")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False, fontsize=9)
    fig.text(0.01, 0.005, f"Points : score de chaque partie. Lignes : moyenne des {FENETRE} dernières parties. "
             "Qwen3-32B, un run par méthode.", fontsize=7.5, color=GRIS)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(f"figures/{jeu}.png")
    print(f"\nFigure : figures/{jeu}.png   Scores : figures/{jeu}_scores.csv")


if __name__ == "__main__":
    main()
