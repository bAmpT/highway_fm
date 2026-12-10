import argparse
import os
import sys

# Allow running directly as `python scripts/convert_to_lmdb.py` from the repo root.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from highway_fm.data.dataset import convert_npz_to_lmdb


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert legacy .npz sample directories into LMDB databases."
    )
    parser.add_argument("input_dir", help="Directory containing sample_*.npz files.")
    parser.add_argument(
        "output_lmdb",
        nargs="?",
        default=None,
        help="Output LMDB directory path (defaults to <input_dir>.lmdb).",
    )
    parser.add_argument(
        "--map-size-gb",
        type=float,
        default=10.0,
        help="LMDB virtual map size in GiB (default: 10.0).",
    )
    parser.add_argument(
        "--commit-interval",
        type=int,
        default=500,
        help="Commit LMDB transaction every N samples (default: 500).",
    )
    parser.add_argument(
        "--compress-level",
        type=int,
        default=6,
        help="Zlib compression level 0-9 (0 disables compression, default: 6).",
    )
    args = parser.parse_args()

    output_lmdb = args.output_lmdb or f"{args.input_dir.rstrip(os.sep)}.lmdb"
    map_size = int(args.map_size_gb * (1024**3))
    count = convert_npz_to_lmdb(
        npz_dir=args.input_dir,
        lmdb_path=output_lmdb,
        map_size=map_size,
        commit_interval=args.commit_interval,
        compress_level=args.compress_level,
    )
    print(f"Converted {count} samples from {args.input_dir} -> {output_lmdb}")


if __name__ == "__main__":
    main()
