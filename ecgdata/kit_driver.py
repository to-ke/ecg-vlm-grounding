import json
import random
import sys
import time

import imgaug
import numpy as np
from gen_ecg_image_from_data import get_parser, run_single_file


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    imgaug.seed(seed)


def main(jobs_path: str) -> None:
    parser = get_parser()
    with open(jobs_path, encoding="utf-8") as f:
        jobs = [json.loads(line) for line in f if line.strip()]
    for job in jobs:
        start = time.perf_counter()
        args = parser.parse_args([
            "-i", job["dat"], "-hea", job["hea"], "-o", job["out_dir"], "-se", str(job["seed"]), "-st", "0",
            *job["flags"],
        ])
        seed_everything(job["seed"])
        run_single_file(args)
        print(json.dumps({"id": job["id"], "seconds": round(time.perf_counter() - start, 3)}), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
