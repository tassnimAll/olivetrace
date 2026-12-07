"""Réentraîne les modèles OliveTrace et régénère la fiche modèle.

Utilisation :  python train_model.py
"""
from utils.training import train_and_save

if __name__ == "__main__":
    carte = train_and_save(progress=lambda texte, valeur: print(f"[{valeur:4.0%}] {texte}"))
    print()
    print("Modèle retenu :", carte["modele_retenu"])
    for cible in ["region", "zone"]:
        m = carte["metriques"][cible]
        print(f"  {cible:6s} F1 macro = {m['f1_macro']:.3f}  accuracy = {m['accuracy']:.3f}  erreurs = {m['erreurs']}")
    print("Durée :", carte["duree_secondes"], "s")
