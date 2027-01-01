import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from . import FIG
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID, BASE = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUES = mpl.colors.LinearSegmentedColormap.from_list("b", ["#f4f8fe", "#cce3fd", "#84b9f3", "#257de0", "#0e3d7e"])
DIV = mpl.colors.LinearSegmentedColormap.from_list("d", ["#1757ac", "#84b9f3", "#efefef", "#f5a88c", "#b8321f"])
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": BASE, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": .6,
    "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 8.5, "axes.titlelocation": "left",
    "axes.titleweight": "bold", "legend.frameon": False, "legend.fontsize": 7.5, "lines.linewidth": 1.8, "figure.constrained_layout.use": True,
    "savefig.dpi": 220, "pdf.fonttype": 42})


def save(fig, name):
    fig.savefig(FIG / f"{name}.png"); fig.savefig(FIG / f"{name}.pdf"); plt.close(fig)
