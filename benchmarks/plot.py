"""Plot successful repairs from a CSV written by save_statistics."""

import argparse
import csv
import math
from pathlib import Path

import matplotlib.pyplot as plt


def read_results(path):
    with path.open(newline="") as source:
        rows = [row for row in csv.DictReader(source)
                if int(row["success_simulated_ms_count"]) > 0]
    if not rows:
        raise ValueError("No successful repairs to plot")
    return rows


def confidence_interval(row, prefix, stat):
    key = prefix + stat + "_ci95_"
    lower, upper = row[key + "lower"], row[key + "upper"]
    return (float(lower), float(upper)) if lower and upper else None


def plot_metric(axis, rows, metric, ylabel):
    width = 0.8 / len(rows)
    for i, row in enumerate(rows):
        label = row["label"] or f"Run {i + 1}"
        prefix = f"success_{metric}_"
        offset = (i - (len(rows) - 1) / 2) * width
        positions = [offset + group for group in range(3)]
        color = f"C{i % 10}"
        if not int(row[prefix + "count"]):
            for x in positions:
                axis.text(x, 0, "N/A", ha="center", va="bottom", color=color)
            continue

        stats = ("mean", "p90", "p99")
        heights = [float(row[prefix + stat]) for stat in stats]
        axis.bar(positions, heights, width * 0.94, label=label, color=color)
        for x, stat, estimate in zip(positions, stats, heights):
            bounds = confidence_interval(row, prefix, stat)
            top, text = estimate, "CI N/A"
            if bounds:
                lower, top = bounds
                below, above = estimate - lower, top - estimate
                axis.errorbar(x, estimate, yerr=[[below], [above]], fmt="none",
                              ecolor="black", capsize=6, capthick=1.6, elinewidth=1.6)
                text = f"±{above:.2g}" if math.isclose(below, above) else f"+{above:.2g}\n−{below:.2g}"
            axis.annotate(text, (x, top), xytext=(0, 5), textcoords="offset points",
                          ha="center", fontsize=9)

    axis.set_ylabel(ylabel)
    axis.set_xticks(range(3), ["Mean", "P90", "P99"])
    axis.set_xlim(-0.5, 2.5)
    axis.margins(y=0.22)


def plot_results(rows, output):
    fig, (time, bandwidth) = plt.subplots(
        2, figsize=(max(8, len(rows) * 3.6), 7), layout="constrained"
    )
    plot_metric(time, rows, "simulated_ms", "Simulated repair time (ms)")
    plot_metric(bandwidth, rows, "cross_rack_gbps", "Cross-rack bandwidth (Gbps)")
    time.legend(loc="lower center", bbox_to_anchor=(0.5, 1), ncol=min(4, len(rows)))
    fig.suptitle("Successful repairs · Approximate 95% confidence intervals")
    fig.savefig(output, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("-o", "--output", type=Path, help="Defaults to the CSV name with a .png extension")
    args = parser.parse_args()
    try:
        plot_results(read_results(args.csv), args.output or args.csv.with_suffix(".png"))
    except KeyError as error:
        parser.error(f"Missing benchmark CSV column {error}")
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
