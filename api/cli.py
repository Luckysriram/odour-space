"""Local commands using the same inference functions as the demo."""
import argparse
from contextlib import redirect_stdout
import json
import os
from pathlib import Path
import sys


def main(argv=None):
    parser = argparse.ArgumentParser(prog="smell", description="Predict odours locally from SMILES.")
    commands = parser.add_subparsers(dest="action", required=True)
    predict = commands.add_parser("predict", help="Predict one SMILES or a CSV of molecules")
    predict.add_argument("input", help="SMILES, path ending in .csv, or - for CSV on stdin")
    predict.add_argument("--probabilities", action="store_true", help="Append all 138 probabilities to CSV")
    similar = commands.add_parser("similar", help="Find neighbours in the learned odour map")
    similar.add_argument("input", metavar="SMILES")
    for cmd in (predict, similar):
        cmd.add_argument("-o", "--output", type=Path, help="Write to a new file instead of stdout")
    predict.add_argument("-k", type=int, default=None, help="Number of descriptors for one molecule (default 8)")
    similar.add_argument("-k", type=int, default=5, help="Number of neighbours (default 5)")
    args = parser.parse_args(argv)
    batch = args.action == "predict" and (args.input == "-" or args.input.lower().endswith(".csv"))
    if args.k is not None and not 1 <= args.k <= (50 if args.action == "similar" else 138):
        parser.error("k must be 1–50 for similar or 1–138 for predict")
    if batch and args.k is not None:
        parser.error("CSV uses a fixed top five. Omit -k.")
    if args.action == "predict" and args.probabilities and not batch:
        parser.error("--probabilities requires CSV input")
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    from fastapi import HTTPException
    try:
        if args.output and args.output.exists():
            raise FileExistsError(f"Output already exists: {args.output}")
        with redirect_stdout(sys.stderr):
            from api import app
            if batch:
                if args.input == "-":
                    body = sys.stdin.buffer.read(app.MAX_CSV_BYTES + 1)
                else:
                    with Path(args.input).open("rb") as stream:
                        body = stream.read(app.MAX_CSV_BYTES + 1)
                output = app.predict_csv_bytes(body, args.probabilities)
            else:
                if args.action == "similar":
                    result = app.neighbours(args.input, args.k)
                else:
                    result = app.predict(app.PredictIn(smiles=args.input, top_k=args.k or 8))
                output = (json.dumps(result, indent=2, allow_nan=False) + "\n").encode()
        if args.output:
            with args.output.open("xb") as stream:
                stream.write(output)
        else:
            sys.stdout.buffer.write(output)
    except HTTPException as error:
        parser.error(error.detail)
    except (OSError, ImportError, RuntimeError, ValueError) as error:
        print(f"smell: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
