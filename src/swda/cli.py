"""Command-line entry point: `swda`.

After `pip install -e .` the command `swda` is available in a terminal:

    swda clean <raw folder> --start 1995 --end 2026 --out <output folder>
    swda --version

How this file is organised
--------------------------
    Section 1  build_parser(): the commands and their options
    Section 2  main(): run the chosen command
"""

import argparse

from swda import __version__


# ============================================================================
# SECTION 1: build_parser() - the commands and their options
# ----------------------------------------------------------------------------
# What this section is for:
#   Describes what can be typed after `swda`, using Python's argparse
#   module. argparse also writes the help text (`swda clean --help`).
#
# How it works:
#   clean : folder with raw files, --start and --end year, --out folder,
#           optional --format (parquet or csv.gz).
# ============================================================================

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="swda",
        description="Clean and prepare solar wind data for statistical and ML analysis.",
    )
    parser.add_argument("--version", action="version", version=f"swda {__version__}")
    sub = parser.add_subparsers(dest="command")

    clean = sub.add_parser("clean", help="Clean OMNI 1-min data, one file per year.")
    clean.add_argument("folder", help="Folder with full/omni_minYYYY.asc or OMNI_YYYY_RAW.lst files")
    clean.add_argument("--start", type=int, required=True, help="First year")
    clean.add_argument("--end", type=int, help="Last year (default: same as --start)")
    clean.add_argument("--out", required=True, help="Output folder")
    clean.add_argument("--format", choices=["parquet", "csv.gz"], help="1-min output format "
                       "(default: parquet if pyarrow is installed, else csv.gz)")
    return parser


# ============================================================================
# SECTION 2: main() - run the chosen command
# ----------------------------------------------------------------------------
# What this section is for:
#   Reads the command line and calls the matching Python function.
#
# How it works:
#   clean -> swda.pipeline.run()
#   The modules are imported inside the branches, so `swda --version` starts
#   fast. main() returns 0 (success), which becomes the exit code.
# ============================================================================

def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 0
    if args.command == "clean":
        from swda import pipeline

        table = pipeline.run(args.folder, args.start, args.end or args.start, args.out, fmt=args.format)
        print(f"\nDone: {len(table)} year(s). Summary in {args.out}/quality_summary.csv")
        return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
