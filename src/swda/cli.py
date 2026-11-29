"""Command-line entry point: `swda`."""

import argparse

from swda import __version__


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
