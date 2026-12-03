"""
Lab 2 - Policy Evaluation im deterministischen Gridworld (13x13)

Umgebung:
  - 13x13 = 169 Zustaende, nummeriert von 1 (oben links) bis 169 (unten rechts).
  - Ziel / Terminal State: 169 (unten rechts). Sein Wert bleibt fix 0.
  - Aktionen: North, South, East, West.
  - Deterministisch: P(s'|s,a) = 1 fuer genau ein s'.
  - Trifft der Agent eine Wand, bleibt er im aktuellen Zustand.
  - Policy: pi(a|s) = 1/4 fuer alle Aktionen (gleichverteilt zufaellig).

Aufgabe 1 - Reward-Funktion:
  r = +1 fuer den Schritt, mit dem das Ziel (169) betreten wird
  r = -1 fuer jeden anderen Schritt (auch wenn man an einer Wand abprallt)
  Begruendung: Jeder Schritt "kostet" etwas, also lohnt es sich, das Ziel
  moeglichst schnell zu erreichen. Das Ziel selbst wird belohnt.
  Discount-Faktor lambda = 0.8.

Aufgabe 2 - Algorithmus: siehe policy_evaluation(), 1:1 nach dem Pseudocode.
Aufgabe 3 - Entwicklung nach jedem Sweep: Konsolenausgabe + Heatmap-PNG.
Aufgabe 4 - Beobachtungen: siehe Kommentar am Ende der Datei.
"""

import os

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm

# ---------------------------------------------------------------------------
# Umgebung
# ---------------------------------------------------------------------------
N = 100                              # Grid ist N x N
STATES = list(range(1, N * N + 1))  # 1 ... 169

# Mehrere Terminal States. Positionen als Anteil (Zeile, Spalte) von N,
# damit sie bei jeder Grid-Groesse sinnvoll verteilt sind.
GOAL_POSITIONS = [
    (1.00, 1.00),   # Ecke unten rechts (urspruengliches Ziel)
    (0.20, 0.25),   # oben links
    (0.10, 0.85),   # oben rechts
    (0.50, 0.45),   # Mitte ...
    (0.58, 0.55),   # ... mit einem nahen Nachbarn (Hoefe ueberlappen)
    (0.85, 0.12),   # unten links
]
GOALS = {int(r * (N - 1)) * N + int(c * (N - 1)) + 1 for r, c in GOAL_POSITIONS}
ACTIONS = ["North", "South", "East", "West"]


def next_state(s, a):
    """Deterministischer Uebergang. An der Wand bleibt der Agent stehen."""
    row = (s - 1) // N
    col = (s - 1) % N
    if a == "North" and row > 0:
        row -= 1
    elif a == "South" and row < N - 1:
        row += 1
    elif a == "East" and col < N - 1:
        col += 1
    elif a == "West" and col > 0:
        col -= 1
    return row * N + col + 1


def possible_next_states(s, a):
    """Liefert alle (s', P(s'|s,a)). Deterministisch -> genau ein s' mit P=1."""
    return [(next_state(s, a), 1.0)]


def reward(s, a, s_next):
    """+1 beim Betreten des Ziels, sonst -1."""
    if s_next in GOALS:
        return 1.0
    return -1.0


def policy(a, s):
    """pi(a|s) = 1/4 fuer alle Aktionen."""
    return 0.25


# Policy Evaluation
# -----------------
def policy_evaluation(epsilon, lam):
    # 2: v_old, v_new mit Nullen initialisieren (Index 0 bleibt ungenutzt)
    v_old = np.zeros(N * N + 1)
    v_new = np.zeros(N * N + 1)

    history = []  # Value Function nach jedem Sweep (fuer Aufgabe 3)

    # 4: repeat
    while True:
        # 5: for s in S
        for s in STATES:
            if s in GOALS:
                continue  # Terminal State: Wert bleibt 0
            # 6
            Return = 0.0
            # 7: for a in A|s
            for a in ACTIONS:
                # 8: for s' in S|(s,a)
                for s_next, p in possible_next_states(s, a):
                    # 9
                    r = reward(s, a, s_next)
                    Return = Return + policy(a, s) * p * (r + lam * v_old[s_next])
            # 12
            v_new[s] = Return
        # 14
        delta = np.max(np.abs(v_new - v_old))
        # 15
        v_old = v_new.copy()

        history.append(v_old[1:].reshape(N, N).copy())
        print(f"Sweep {len(history):3d}: delta = {delta:.6f}")

        # 16: until delta < epsilon
        if delta < epsilon:
            break

    return v_old[1:].reshape(N, N), history


# ---------------------------------------------------------------------------
# Ausgabe
# ---------------------------------------------------------------------------
def print_grid(v, title):
    print(f"\n{title}")
    for row in v:
        print(" ".join(f"{x:6.2f}" for x in row))


def plot_sweeps(history, sweeps_to_show, filename):
    fig, axes = plt.subplots(2, 4, figsize=(18, 9))
    vmin = min(h.min() for h in history)
    for ax, k in zip(axes.flat, sweeps_to_show):
        im = ax.imshow(history[k - 1], cmap="viridis", vmin=vmin, vmax=1)
        ax.set_title(f"Sweep {k}")
        ax.set_xticks([])
        ax.set_yticks([])
        for i in range(N):
            for j in range(N):
                ax.text(j, i, f"{history[k - 1][i, j]:.1f}",
                        ha="center", va="center", fontsize=6, color="white")
    fig.colorbar(im, ax=axes, shrink=0.8, label="v(s)")
    fig.suptitle("Policy Evaluation 13x13 Gridworld (random policy, lambda=0.8)")
    plt.show()
    # plt.savefig(filename, dpi=120)
    # print(f"\nPlot gespeichert: {filename}")


def plot_final(v, sweeps):
    """Heatmap nur der finalen Value Function (wird nur angezeigt, nicht gespeichert)."""
    fig, ax = plt.subplots(figsize=(9, 8))
    # Nicht-lineare Farbskala: gamma < 1 spreizt den Bereich der kleinen Werte
    # (weit weg vom Ziel), damit der Einfluss des Ziels ueberall sichtbar wird.
    # gamma = 1 waere wieder linear; kleiner = staerker gespreizt.
    norm = PowerNorm(gamma=0.4, vmin=v.min(), vmax=v.max())
    im = ax.imshow(v, cmap="viridis", norm=norm)
    ax.set_title(f"Finale Value Function nach {sweeps} Sweeps")
    ax.set_xticks([])
    ax.set_yticks([])
    for i in range(N):
        for j in range(N):
            ax.text(j, i, f"{v[i, j]:.2f}",
                    ha="center", va="center", fontsize=7, color="white")
    fig.colorbar(im, ax=ax, label="v(s)")
    plt.show()


def plot_final_colors(v, sweeps):
    """Nur Farben (keine Zahlen, kein Rahmen) - gut lesbar auch bei grossem N."""
    fig, ax = plt.subplots(figsize=(9, 8))
    norm = PowerNorm(gamma=0.4, vmin=v.min(), vmax=v.max())
    im = ax.imshow(v, cmap="viridis", norm=norm, interpolation="nearest")
    ax.set_title(f"Finale Value Function nach {sweeps} Sweeps")
    ax.axis("off")  # keine Achsen, Ticks und Umrandung
    fig.colorbar(im, ax=ax, label="v(s)")
    plt.show()


if __name__ == "__main__":
    # 1: Parameter initialisieren
    epsilon = 1e-4
    lam = 0.995

    v, history = policy_evaluation(epsilon, lam)

    n = len(history)
    sweeps_to_show = [k for k in [1, 2, 10, 20, 50, 100, 400] if k < n] + [n]
    for k in sweeps_to_show:
        print_grid(history[k - 1], f"Value Function nach Sweep {k}:")

    #plot_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gridworld_sweeps.png")
    #plot_sweeps(history, sweeps_to_show, plot_file)
    # plot_final(v, n)
    plot_final_colors(v, n)


# ---------------------------------------------------------------------------
# Aufgabe 4 - Beobachtungen
# ---------------------------------------------------------------------------
# Ergebnis: Konvergenz nach 43 Sweeps (epsilon = 1e-4).
#
# 1) Entwicklung pro Sweep:
#    - Sweep 1: alle Felder -1 (ein Schritt kostet -1), nur die zwei Nachbarn
#      des Ziels haben -0.5 (1/4 Chance auf +1 statt -1).
#    - Mit jedem Sweep "wandert" die Information vom Ziel genau ein Feld weiter
#      nach aussen (Sweep k beeinflusst Felder mit Abstand <= k zum Ziel).
#    - delta faellt in jedem Sweep exakt um den Faktor lambda = 0.8
#      (1.0, 0.8, 0.64, ...) -> geometrische Konvergenz.
#
# 2) Endergebnis:
#    - Weit entfernte Felder konvergieren gegen -1 / (1 - 0.8) = -5. Fuer sie
#      ist das Ziel praktisch unerreichbar: der Zufallsagent braucht im Mittel
#      sehr viele Schritte, und lambda = 0.8 "sieht" nur ca. 5 Schritte voraus.
#    - Nur ca. 5-6 Felder um das Ziel herum haben merklich bessere Werte
#      (-2.65 direkt neben dem Ziel, dann -3.88, -4.23, -4.54 ...).
#    - Die Werte sind symmetrisch zur Diagonale (Zeile/Spalte vertauschbar),
#      wie es die Geometrie des Grids erwarten laesst.
#
# 3) Logisches Verhalten?
#    - Ja, qualitativ: Je naeher am Ziel, desto hoeher der Wert. Ein Agent, der
#      gierig zum Nachbarn mit dem hoechsten v(s) geht, laeuft zum Ziel.
#    - Nein, was die Policy selbst angeht: v bewertet die *zufaellige* Policy,
#      die nicht zielgerichtet laeuft und oft gegen Waende laeuft. Deshalb sind
#      die Werte so schlecht (fast ueberall -5).
#    - Problem: Weit weg vom Ziel ist v fast flach (-5.00 auf 2 Nachkommastellen).
#      Dort gibt es kaum ein Gefaelle, das die Richtung zum Ziel zeigt.
#      Ein groesseres lambda (z. B. 0.95 oder 0.99) wuerde den Horizont
#      verlaengern und den Gradienten ueber das ganze Grid sichtbar machen.
