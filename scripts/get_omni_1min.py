"""Download OMNI 1-minute data and save it in the thesis "RAW .lst" format.

For each year, this script:
  1. downloads NASA SPDF's full 1-minute file  omni_minYYYY.asc  (46 columns),
  2. keeps the 24 columns used in the thesis (same order and Fortran widths
     as an OMNIWeb "Create file" request), and
  3. writes  OMNI_YYYY_RAW.lst  into the output folder.

Years whose .lst file already exists are skipped, so you can stop the script
at any time and run the same command again to continue.

Columns written (identical to omni_min_*.fmt.txt from OMNIWeb):
   1 Year  2 Day  3 Hour  4 Minute  5 # pts IMF  6 # pts plasma
   7 Percent interp  8 Time btwn obs (s)  9 |B|  10 Bx  11 By GSM  12 Bz GSM
  13 Speed  14 Np  15 T  16 Flow pressure  17 Ey  18 Plasma beta
  19 Alfven Mach  20 Magnetosonic Mach  21 AE  22 AL  23 SYM-H  24 ASY-H

Usage:
    # 1) safety check: compare against a year you already have (e.g. 2008)
    python get_omni_1min.py --check 2008 --out "H:\\...\\Raw_Data"

    # 2) download everything that is missing
    python get_omni_1min.py --start 1995 --end 2026 --out "H:\\...\\Raw_Data"

    # 3) also keep NASA's full 46-column files (spacecraft IDs, time shift,
    #    Vx/Vy/Vz, B in GSE, B RMS, AU, PC(N), ...) in <out>/full/
    python get_omni_1min.py --start 1995 --end 2026 --out "H:\\...\\Raw_Data" --full
"""

import argparse
import sys
import time
from pathlib import Path

from download_omni import BASE, download

ASC_URL = f"{BASE}/high_res_omni/omni_min{{year}}.asc"
N_ASC_COLUMNS = 46

# (index in the 46-column .asc file, Fortran format of the thesis .lst)
COLUMNS = [
    (0, "I4"),     # Year
    (1, "I4"),     # Day of year
    (2, "I3"),     # Hour
    (3, "I3"),     # Minute
    (6, "I4"),     # # of points in IMF averages
    (7, "I4"),     # # of points in plasma averages
    (8, "I4"),     # Percent interpolation
    (12, "I7"),    # Time between observations, s
    (13, "F8.2"),  # Field magnitude average, nT
    (14, "F8.2"),  # Bx, nT (GSE, GSM)
    (17, "F8.2"),  # By, nT (GSM)
    (18, "F8.2"),  # Bz, nT (GSM)
    (21, "F8.1"),  # Flow speed, km/s
    (25, "F7.2"),  # Proton density, n/cc
    (26, "F9.0"),  # Proton temperature, K
    (27, "F6.2"),  # Flow pressure, nPa
    (28, "F7.2"),  # Electric field, mV/m
    (29, "F7.2"),  # Plasma beta
    (30, "F6.1"),  # Alfven Mach number
    (45, "F5.1"),  # Magnetosonic Mach number
    (37, "I6"),    # AE index, nT
    (38, "I6"),    # AL index, nT
    (41, "I6"),    # SYM/H, nT
    (43, "I6"),    # ASY/H, nT
]


def fortran(value: str, fmt: str) -> str:
    """Format one value the way Fortran would (I4, F8.2, F9.0, ...)."""
    width = int(fmt[1:].split(".")[0])
    if fmt[0] == "I":
        return f"{int(float(value)):{width}d}"
    decimals = int(fmt.split(".")[1])
    if decimals == 0:                      # F9.0 prints a trailing dot: "  65385."
        return f"{float(value):{width - 1}.0f}."
    return f"{float(value):{width}.{decimals}f}"


def convert_line(line: str) -> str:
    parts = line.split()
    if len(parts) != N_ASC_COLUMNS:
        raise ValueError(f"expected {N_ASC_COLUMNS} columns, found {len(parts)}: {line[:60]!r}")
    return "".join(fortran(parts[i], fmt) for i, fmt in COLUMNS)


def convert_file(asc: Path, lst: Path) -> int:
    tmp = lst.with_suffix(".lst.part")
    rows = 0
    with open(asc, "r") as src, open(tmp, "w", newline="\n") as out:
        for line in src:
            if line.strip():
                out.write(convert_line(line) + "\n")
                rows += 1
    tmp.replace(lst)
    return rows


def get_asc(year: int, folder: Path) -> Path:
    asc = folder / f"omni_min{year}.asc"
    status = download(ASC_URL.format(year=year), asc)
    print(f"  omni_min{year}.asc: {status}")
    if not asc.exists():
        raise FileNotFoundError(status)
    return asc


def check(year: int, out: Path, tmp_dir: Path, n_lines: int = 20000) -> int:
    """Convert a year you already have and compare it with your existing file."""
    existing = out / f"OMNI_{year}_RAW.lst"
    if not existing.exists():
        print(f"No {existing.name} in {out} to compare with.")
        return 1
    asc = get_asc(year, tmp_dir)
    same = differ = 0
    with open(asc) as a, open(existing) as b:
        for i, (la, lb) in enumerate(zip(a, b)):
            if i >= n_lines:
                break
            if convert_line(la) == lb.rstrip("\r\n"):
                same += 1
            else:
                differ += 1
                if differ <= 3:
                    print("  DIFFERENT row", i + 1)
                    print("    yours:", lb.rstrip())
                    print("    new  :", convert_line(la))
    print(f"\nChecked {same + differ} rows of {year}: {same} identical, {differ} different.")
    if differ == 0:
        print("PASS - the new files will match your thesis files exactly.")
    else:
        print("Some rows differ. Send the lines above to Claude before downloading more.")
    return 0 if differ == 0 else 1


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Get OMNI 1-min data in thesis .lst format.")
    p.add_argument("--out", required=True, help="Folder with your OMNI_YYYY_RAW.lst files")
    p.add_argument("--start", type=int, default=1995)
    p.add_argument("--end", type=int, default=2026)
    p.add_argument("--check", type=int, metavar="YEAR",
                   help="Only compare one year you already have, then stop")
    p.add_argument("--keep-asc", action="store_true",
                   help="Keep NASA's full .asc files (about 2-3x larger) after converting")
    p.add_argument("--full", action="store_true",
                   help="Also keep NASA's full 46-column files in <out>/full/ "
                        "(read them with swda.readers.read_omni_asc)")
    args = p.parse_args(argv)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tmp_dir = out / "_nasa_asc"
    tmp_dir.mkdir(exist_ok=True)

    if args.check:
        return check(args.check, out, tmp_dir)

    full_dir = out / "full"
    if args.full:
        full_dir.mkdir(exist_ok=True)

    failed = []
    for year in range(args.start, args.end + 1):
        lst = out / f"OMNI_{year}_RAW.lst"
        full = full_dir / f"omni_min{year}.asc"
        have_lst = lst.exists() and lst.stat().st_size > 0
        have_full = full.exists() and full.stat().st_size > 0
        if have_lst and (have_full or not args.full):
            print(f"{year}: already have {lst.name}, skipping")
            continue
        print(f"{year}:")
        t0 = time.time()
        try:
            asc = get_asc(year, full_dir if args.full else tmp_dir)
            if not have_lst:
                rows = convert_file(asc, lst)
                print(f"  wrote {lst.name} ({rows:,} rows) in {time.time() - t0:.0f} s")
            if args.full:
                print(f"  kept full 46-column file: full/{asc.name}")
            elif not args.keep_asc:
                asc.unlink()
        except Exception as err:  # keep going with the next year
            print(f"  FAILED: {err}")
            failed.append(year)

    print("\nDone.")
    if failed:
        print("Failed years:", ", ".join(map(str, failed)))
        print("Run the same command again to retry them.")
    print("Note: the current year's NASA file keeps growing. To refresh it later,")
    print("delete that year's .lst file and run the command again.")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
