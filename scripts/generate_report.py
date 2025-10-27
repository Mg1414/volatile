#!/usr/bin/env python3
"""End-to-end pipeline: load/simulate chain, calibrate, and write report.

This script is intended for batch runs and CI-style checks and mirrors
run_demo.py, but focuses on file outputs instead of printing or plotting.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import markdown


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="REPORT.md")
    ap.add_argument("--output", default="runs/report.html")
    args = ap.parse_args()

    text = Path(args.input).read_text()
    html = markdown.markdown(text, output_format="html5")
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html)
    print("wrote", out_path)


if __name__ == "__main__":
    main()
