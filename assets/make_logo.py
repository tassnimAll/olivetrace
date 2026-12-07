"""Génère le logo OliveTrace (exécuté une seule fois pendant le développement)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, PathPatch, FancyBboxPatch
from matplotlib.path import Path
import numpy as np

OLIVE, SAUGE, OR = "#556B2F", "#8A9A5B", "#B8963E"


def goutte(ax, cx, cy, s, couleur):
    # goutte d'huile : pointe en haut, ventre arrondi en bas
    verts = [(cx, cy + 1.0 * s), (cx + 0.15 * s, cy + 0.55 * s), (cx + 0.62 * s, cy + 0.05 * s),
             (cx + 0.62 * s, cy - 0.32 * s), (cx + 0.62 * s, cy - 0.75 * s), (cx, cy - 0.95 * s),
             (cx, cy - 0.95 * s), (cx, cy - 0.95 * s), (cx - 0.62 * s, cy - 0.75 * s),
             (cx - 0.62 * s, cy - 0.32 * s), (cx - 0.62 * s, cy + 0.05 * s), (cx - 0.15 * s, cy + 0.55 * s),
             (cx, cy + 1.0 * s)]
    codes = [Path.MOVETO] + [Path.CURVE4] * 12
    ax.add_patch(PathPatch(Path(verts, codes), facecolor="none", edgecolor=couleur, lw=5.5 * s, joinstyle="round"))


def icone(ax, cx=0, cy=0, s=1.0, clair=False):
    OLIVE = "#E9E4CF" if clair else globals()["OLIVE"]
    SAUGE = "#B5C28F" if clair else globals()["SAUGE"]
    goutte(ax, cx, cy, s, OLIVE)
    # rameau
    t = np.linspace(0, 1, 50)
    ax.plot(cx - 0.42 * s + 0.75 * s * t, cy - 0.55 * s + 0.75 * s * t ** 1.3, color=OLIVE, lw=3 * s,
            solid_capstyle="round")
    for (dx, dy, ang, c) in [(-0.18, -0.16, 35, SAUGE), (0.05, 0.02, 40, OLIVE), (0.22, -0.20, -20, SAUGE),
                             (-0.05, -0.38, -25, OLIVE)]:
        ax.add_patch(Ellipse((cx + dx * s, cy + dy * s), 0.34 * s, 0.13 * s, angle=ang, color=c))
    ax.add_patch(Ellipse((cx + 0.28 * s, cy + 0.12 * s), 0.17 * s, 0.22 * s, angle=20, color=OR))


# Icône seule (carrée)
fig = plt.figure(figsize=(2, 2), dpi=200)
ax = fig.add_axes([0, 0, 1, 1])
icone(ax)
ax.set_xlim(-1.1, 1.1); ax.set_ylim(-1.1, 1.15); ax.set_aspect("equal"); ax.axis("off")
fig.savefig("assets/logo_icon.png", transparent=True)
plt.close(fig)

# Logo complet (icône + nom), version foncée et version claire (pour la barre latérale)
for nom, clair, c1, c2 in [("logo.png", False, "#2B3220", "#6B7055"), ("logo_light.png", True, "#F4F1E6", "#C9CDB4")]:
    fig = plt.figure(figsize=(4.6, 1.2), dpi=220)
    ax = fig.add_axes([0, 0, 1, 1])
    icone(ax, cx=0.62, cy=0.6, s=0.5, clair=clair)
    ax.text(1.32, 0.76, "OLIVETRACE", fontsize=19, fontweight="bold", color=c1, va="center", family="DejaVu Sans")
    ax.text(1.34, 0.33, "Intelligent Olive Oil Analytics", fontsize=9.3, color=c2, va="center", family="DejaVu Sans")
    ax.set_xlim(0, 5.75); ax.set_ylim(0, 1.2); ax.set_aspect("equal"); ax.axis("off")
    fig.savefig(f"assets/{nom}", transparent=True)
    plt.close(fig)

fig = plt.figure(figsize=(2, 2), dpi=200)
ax = fig.add_axes([0, 0, 1, 1])
icone(ax, clair=True)
ax.set_xlim(-1.1, 1.1); ax.set_ylim(-1.1, 1.15); ax.set_aspect("equal"); ax.axis("off")
fig.savefig("assets/logo_icon_light.png", transparent=True)
plt.close(fig)
print("logos générés")
