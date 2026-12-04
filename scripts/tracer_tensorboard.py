"""Trace les courbes TensorBoard d'un ou plusieurs entraînements avec matplotlib, sans passer par TensorBoard.

    python scripts/tracer_tensorboard.py runs/essai_2026-11-23_11h37
    python scripts/tracer_tensorboard.py runs/essai_A runs/essai_B --tags "Q/r_" --lissage 0.9
    python scripts/tracer_tensorboard.py runs/essai_A runs/essai_B --tags "partie/(z|bilan_mat)" --sortie a.png
    python scripts/tracer_tensorboard.py runs/essai_A --lister

Chaque dossier donné est un entraînement : tous les fichiers d'événements qu'il contient (à la racine
ou dans ses sous-dossiers parties/, corrections/, tensorboard/…) sont lus et rassemblés.
Un graphique par courbe (tag), une couleur par entraînement : trait clair = valeurs brutes,
trait foncé = moyenne mobile exponentielle, la même que le curseur « Smoothing » de TensorBoard.
"""
import argparse
import math
import re
from pathlib import Path

import numpy as np

# --- Lecture ------------------------------------------------------------------

def dossiers_d_evenements(dossier_run: Path) -> list[Path]:
    """Les dossiers (le run lui-même et ses sous-dossiers) qui contiennent des fichiers d'événements."""
    return sorted({f.parent for f in Path(dossier_run).rglob("events.out.tfevents*")})


def lire_dossier(dossier: Path) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Toutes les courbes d'un dossier d'événements : {tag: (steps, valeurs)}, sans rien purger."""
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    ea = EventAccumulator(str(dossier), size_guidance={"scalars": 0}, purge_orphaned_data=False)
    ea.Reload()
    courbes = {}
    for tag in ea.Tags()["scalars"]:
        points = ea.Scalars(tag)
        courbes[tag] = (np.array([p.step for p in points]), np.array([p.value for p in points]))
    return courbes


def lire_run(dossier_run: Path, lecteur=lire_dossier) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Rassemble les courbes de tous les fichiers d'événements d'un entraînement, triées par step."""
    rassemblees: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {}
    for dossier in dossiers_d_evenements(dossier_run):
        for tag, (steps, valeurs) in lecteur(dossier).items():
            rassemblees.setdefault(tag, []).append((steps, valeurs))
    courbes = {}
    for tag, morceaux in rassemblees.items():
        steps = np.concatenate([s for s, _ in morceaux])
        valeurs = np.concatenate([v for _, v in morceaux])
        ordre = np.argsort(steps, kind="stable")
        courbes[tag] = (steps[ordre], valeurs[ordre])
    return courbes


# --- Calculs ------------------------------------------------------------------

def lisser(valeurs: np.ndarray, poids: float) -> np.ndarray:
    """Moyenne mobile exponentielle avec correction du biais de départ, comme le « Smoothing » de TensorBoard.
    poids = 0 : pas de lissage ; 0,9 : mémoire d'environ 10 points ; 0,99 : environ 100 points."""
    if poids <= 0 or len(valeurs) == 0:
        return np.asarray(valeurs, dtype=float)
    lisse = np.empty(len(valeurs))
    dernier = 0.0
    for i, v in enumerate(valeurs):
        dernier = poids * dernier + (1 - poids) * v
        lisse[i] = dernier / (1 - poids ** (i + 1))       # correction du biais vers 0 au début
    return lisse


def selectionner(tags, motif: str | None) -> list[str]:
    """Les tags qui contiennent le motif (expression régulière), triés ; tous si pas de motif."""
    tags = sorted(tags)
    return tags if not motif else [t for t in tags if re.search(motif, t)]


# --- Tracé --------------------------------------------------------------------

def tracer(runs: dict[str, dict], tags: list[str], lissage: float, sortie: Path | None, colonnes: int = 3):
    import matplotlib
    if sortie is not None:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    lignes = math.ceil(len(tags) / colonnes)
    fig, axes = plt.subplots(lignes, colonnes, figsize=(5 * colonnes, 3.4 * lignes), squeeze=False)
    couleurs = plt.rcParams["axes.prop_cycle"].by_key()["color"]

    for ax, tag in zip(axes.flat, tags, strict=False):     # moins de tags que de cases
        for k, (nom, courbes) in enumerate(runs.items()):
            if tag not in courbes:
                continue
            steps, valeurs = courbes[tag]
            couleur = couleurs[k % len(couleurs)]
            ax.plot(steps, valeurs, color=couleur, alpha=0.2, linewidth=0.8)
            ax.plot(steps, lisser(valeurs, lissage), color=couleur, linewidth=1.8, label=nom)
        ax.set_title(tag, fontsize=10, loc="left")
        ax.grid(alpha=0.3)
        ax.tick_params(labelsize=8)
    for ax in list(axes.flat)[len(tags):]:
        ax.remove()

    poignees, noms = axes.flat[0].get_legend_handles_labels()
    if len(runs) > 1 and poignees:
        fig.legend(poignees, noms, loc="upper right", fontsize=9, frameon=False)
    fig.suptitle(f"Lissage {lissage}", x=0.01, ha="left", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.97))

    if sortie is not None:
        fig.savefig(sortie, dpi=120)
        print(f"Image enregistrée : {sortie}")
    else:
        plt.show()


# --- Ligne de commande --------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Trace les courbes TensorBoard d'un ou plusieurs entraînements.")
    parser.add_argument("dossiers", nargs="+", type=Path, help="Dossiers des entraînements (runs/essai_…)")
    parser.add_argument("--tags", default=None, help='Filtre sur les noms de courbes, ex. "Q/r_" ou "partie/"')
    parser.add_argument("--lissage", type=float, default=0.9, help="Lissage entre 0 et 1 (défaut 0.9)")
    parser.add_argument("--sortie", type=Path, default=None, help="Enregistre l'image au lieu de l'afficher")
    parser.add_argument("--lister", action="store_true", help="Affiche seulement les courbes disponibles")
    args = parser.parse_args()

    runs = {}
    for dossier in args.dossiers:
        if not dossiers_d_evenements(dossier):
            print(f"Aucun fichier d'événements dans {dossier}")
            continue
        runs[dossier.resolve().name] = lire_run(dossier)

    tous_les_tags = set().union(*(courbes.keys() for courbes in runs.values())) if runs else set()
    if args.lister:
        for nom, courbes in runs.items():
            print(f"\n{nom}")
            for tag in sorted(courbes):
                steps, _ = courbes[tag]
                print(f"  {tag} : {len(steps)} points (steps {steps.min()} à {steps.max()})")
        return

    tags = selectionner(tous_les_tags, args.tags)
    if not tags:
        print("Aucune courbe ne correspond. Utilise --lister pour voir les noms disponibles.")
        return
    tracer(runs, tags, args.lissage, args.sortie)


if __name__ == "__main__":
    main()