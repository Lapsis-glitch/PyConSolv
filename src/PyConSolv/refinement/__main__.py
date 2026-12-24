"""Run a metal refinement or an explicit solvent simulation from a JSON job."""

import argparse
import json
from pathlib import Path
from .explicit import populations
from .metal import refine
from .swarm import swarm
from .solvate import solvate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=("metal", "swarm", "solvate", "populations"))
    parser.add_argument("job", type=Path)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    settings = json.loads(args.job.read_text())
    if args.method == "populations":
        print(populations(args.output, **settings)["text"])
        return 0
    job = {"metal": refine, "swarm": swarm, "solvate": solvate}[args.method]
    result = job(args.output, **settings)
    valid = sum("error" not in row for row in result)
    print(f"{valid}/{len(result)} accepted")
    return 0 if valid else 1


if __name__ == "__main__":
    raise SystemExit(main())
