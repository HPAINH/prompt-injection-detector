import argparse

from pig.config import load_config
from pig.data.export import export_dataset


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--no-reports", action="store_true")
    args = ap.parse_args()
    archive = export_dataset(load_config(args.config), args.out, not args.no_reports)
    print(archive)


if __name__ == "__main__":
    main()
