"""Beam and load schematic plus response diagrams."""

from matplotlib.figure import Figure
from matplotlib.patches import Polygon, Rectangle
from numpy import linspace

from beam import Quantity, Support

INK = "#233348"
BLUE = "#17649a"
TEAL = "#087f75"


def schematic(case):
    loads = [
        (f"P{i}", load.x, load.x, load.force, "N", BLUE)
        for i, load in enumerate(case.points, 1)
    ] + [
        (f"q{i}", load.start, load.end, load.intensity, "N/mm", TEAL)
        for i, load in enumerate(case.uniforms, 1)
    ]
    length = case.length
    fig = Figure(figsize=(9, max(2.1, 1.55 + 0.45 * len(loads))), layout="constrained")
    ax = fig.subplots()
    ax.plot([0, length], [0, 0], color=INK, linewidth=4, solid_capstyle="round")

    if case.support in (Support.CANTILEVER, Support.FIXED):
        ax.add_patch(Rectangle((-0.035 * length, -0.24), 0.035 * length, 0.48, hatch="////",
                               facecolor="#e9eff3", edgecolor=INK))
    if case.support is Support.FIXED:
        ax.add_patch(Rectangle((length, -0.24), 0.035 * length, 0.48, hatch="////",
                               facecolor="#e9eff3", edgecolor=INK))
    if case.support is Support.SIMPLE:
        for x in (0.0, length):
            span = length * 0.023
            ax.add_patch(Polygon([(x, 0), (x - span, -0.25), (x + span, -0.25)],
                                 facecolor="#e9eff3", edgecolor=INK))
            ground = -0.25
            if x == length:
                for offset in (-0.01, 0.01):
                    ax.plot([x + length * offset], [-0.31], "o", markersize=3, color=INK)
                ground = -0.37
            ax.plot([x - 1.25 * span, x + 1.25 * span], [ground, ground], color=INK)

    for index, (label, start, end, value, unit, color) in enumerate(loads):
        height = 0.63 + index * 0.44
        if start != end:
            ax.plot([start, end], [height, height], lw=1.1, color=color)
        for x in linspace(start, end, 7 if start != end else 1):
            if value == 0:
                ax.plot([x], [height], "o", color=color, markersize=3)
                continue
            tip, tail = (height - 0.24, height) if value > 0 else (height, height - 0.24)
            ax.annotate("", (x, tip), (x, tail),
                        arrowprops={"arrowstyle": "-|>", "color": color, "lw": 1.05, "shrinkA": 0, "shrinkB": 0})
        if start == end:
            ax.plot([start, start], [0.06, height - 0.28], color=color, lw=0.65, ls=":")
        label_x = (start + end) / 2
        ax.text(label_x, height + 0.06, f"{label} = {value:.5g} {unit}",
                ha="left" if label_x < 0.15 * length else "right" if label_x > 0.85 * length else "center",
                va="bottom", fontsize=9, color=color)

    ax.set(xlim=(-0.055 * length, 1.055 * length),
           ylim=(-0.44, 0.98 + 0.44 * max(len(loads) - 1, 0)), xlabel="x [mm]")
    ax.set_yticks([])
    ax.spines[["top", "left", "right"]].set_visible(False)
    ax.spines["bottom"].set_color("#b0bfcc")
    return fig


def response(result):
    fig = Figure(figsize=(9, 6.1), layout="constrained")
    axes = fig.subplots(3, 1, sharex=True)
    for quantity, ax, label, color in zip(
        Quantity, axes, ("V [N]", "M [N·mm]", "v [mm]"), (BLUE, TEAL, "#9f4a20")
    ):
        previous = 0.0
        for segment in result.segments:
            u = linspace(0.0, 1.0, 41)
            x = segment.start + u * (segment.end - segment.start)
            y = segment.curves[quantity.value](u)
            ax.plot(x, y, color=color, linewidth=1.8)
            ax.fill_between(x, y, alpha=0.13, color=color)
            if quantity is Quantity.SHEAR:
                ax.plot([x[0], x[0]], [previous, y[0]], color=color, linewidth=1.3)
                previous = y[-1]
        if quantity is Quantity.SHEAR:
            length = result.case.length
            ax.plot([length, length], [previous, 0.0], color=color, linewidth=1.3)
        peak, peak_x = result.peak(quantity)
        ax.plot(peak_x, peak, "o", color=color, markersize=4)
        ax.axhline(0.0, color=INK, alpha=0.42, linewidth=0.75)
        ax.set_ylabel(label, color=INK)
        ax.grid(alpha=0.19)
        ax.spines[["top", "right"]].set_visible(False)
    axes[-1].set_xlabel("x [mm]")
    return fig
