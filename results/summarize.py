#!/usr/bin/env python3
"""This script counts the wins, ties and losses in table_of_record.csv.

    python3 results/summarize.py

A row of the table is one (point, system, variant, mode), and its column `class` holds win, tie, loss
or not_counted. The script counts the classes of the standard points in synchronized mode and lists
the ratios that are not counted. Z-MoE's time is the numerator, so a ratio below 1 means Z-MoE is faster.
"""
import csv
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def classify(row):
    """win, tie, loss or not_counted for one row.

    A row that is not counted has no ratio. In every other row the class follows from the ratio by mean
    and the margin of its run, max(0.01, 2 * abs(A/A - 1)), where A/A is the default held twice.
    """
    if row["class"] == "not_counted":
        return "not_counted"
    ratio, margin = float(row["ratio_by_mean"]), float(row["margin"])
    return "win" if ratio < 1 - margin else "loss" if ratio > 1 + margin else "tie"


def main():
    rows = list(csv.DictReader(open(os.path.join(HERE, "table_of_record.csv"), newline="")))
    print("Z-MoE's time over the baseline's, held timing by mean, standard points, synchronized")
    print("system  variant  wins  ties  losses  counted  not counted")
    for system in ("A", "B"):
        for variant in ("default", "fast"):
            c = [r["class"] for r in rows if (r["system"], r["variant"], r["mode"], r["standard_point"]) == (system, variant, "sync", "1")]
            n = [c.count(k) for k in ("win", "tie", "loss", "not_counted")]
            print("%-6s  %-7s  %4d  %4d  %6d  %7d  %11d" % (system, variant, n[0], n[1], n[2], sum(n[:3]), n[3]))
    print("ratios not counted: " + ", ".join("%s %s %s" % (r["point"], r["system"], r["variant"]) for r in rows if r["class"] == "not_counted"))
    counted = [r for r in rows if r["class"] != "not_counted"]
    agree = sum(classify(r) == r["class"] for r in counted)
    print("win, tie and loss follow from the ratio and the margin in %d of %d counted rows" % (agree, len(counted)))
    return 0 if agree == len(counted) else 1


if __name__ == "__main__":
    sys.exit(main())
