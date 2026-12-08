from swda import __version__
from swda.cli import build_parser, main


def test_version_string():
    assert __version__.count(".") == 2


def test_help_runs():
    assert main([]) == 0


def test_clean_arguments_parse():
    args = build_parser().parse_args(["clean", "data/raw", "--start", "1995", "--end", "2026", "--out", "data/processed"])
    assert args.folder == "data/raw"
    assert (args.start, args.end) == (1995, 2026)


def test_cir_arguments_parse():
    args = build_parser().parse_args(["cir", "data/processed", "--start", "2008-01-01",
                                      "--end", "2019-12-31", "--out", "cirs.csv"])
    assert (args.start, args.end, args.all) == ("2008-01-01", "2019-12-31", False)
