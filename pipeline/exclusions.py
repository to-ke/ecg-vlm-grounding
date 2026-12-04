import argparse
import io
import json
import re
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

from pipeline.sources import DATA

OUT = DATA / "raw" / "exclusions"
USER_AGENT = "pipeline-exclusions/1.0"
RETRY_STATUS = {429, 500, 502, 503, 504}

ECGBENCH_ROWS = "https://datasets-server.huggingface.co/rows?dataset=PULSE-ECG/ECGBench&config={config}&split=test&offset={offset}&length=100"
ECGBENCH_PTBXL_CONFIGS = ("ptb-test", "ptb-test-report", "ecgqa-test")
ECGBENCH_IMAGE = re.compile(r"^ptb-xl/(\d{5})_hr")

ECG_IMAGE_DB_ZIP = "https://www.kaggle.com/api/v1/datasets/download/physionet/ecg-image-database"
ECG_IMAGE_DB_PTBXL = re.compile(r"(?:^|/)D0_(\d{6})/")


def _get(url: str, headers: dict[str, str] | None = None, attempts: int = 8) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, **(headers or {})})
    for attempt in range(attempts):
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code not in RETRY_STATUS or attempt == attempts - 1:
                raise
            time.sleep(float(e.headers.get("Retry-After") or min(60, 2 ** attempt)))
    raise AssertionError("unreachable")


def ecgbench_ptbxl_ids(config: str) -> set[int]:
    ids, offset = set(), 0
    while True:
        page = json.loads(_get(ECGBENCH_ROWS.format(config=config, offset=offset)))
        for row in page["rows"]:
            if m := ECGBENCH_IMAGE.match(row["row"]["image_path"]):
                ids.add(int(m.group(1)))
        offset += len(page["rows"])
        if not page["rows"] or offset >= page["num_rows_total"]:
            return ids


class HttpRangeFile(io.RawIOBase):
    def __init__(self, url: str):
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Range": "bytes=0-0"})
        with urllib.request.urlopen(req, timeout=120) as r:
            self.url, self.size = r.url, int(r.headers["Content-Range"].rsplit("/", 1)[1])
        self.pos = 0

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        self.pos = {io.SEEK_SET: 0, io.SEEK_CUR: self.pos, io.SEEK_END: self.size}[whence] + offset
        return self.pos

    def readinto(self, buf) -> int:
        end = min(self.size, self.pos + len(buf))
        if end <= self.pos:
            return 0
        data = _get(self.url, {"Range": f"bytes={self.pos}-{end - 1}"})
        buf[: len(data)] = data
        self.pos += len(data)
        return len(data)


def ecg_image_db_ptbxl_ids(url: str = ECG_IMAGE_DB_ZIP) -> set[int]:
    names = zipfile.ZipFile(io.BufferedReader(HttpRangeFile(url), buffer_size=1 << 20)).namelist()
    return {int(m.group(1)) for n in names if (m := ECG_IMAGE_DB_PTBXL.search(n))}


def write_ids(path: Path, ids: set[int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(f"{i}\n" for i in sorted(ids)), encoding="utf-8", newline="\n")


def main() -> None:
    ap = argparse.ArgumentParser(description="Fetch PTB-XL ecg_ids used by ECGBench and ECG-Image-Database.")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    per_config = {c: ecgbench_ptbxl_ids(c) for c in ECGBENCH_PTBXL_CONFIGS}
    for c, ids in per_config.items():
        print(f"ecgbench {c}: {len(ids)} PTB-XL records")
    ecgbench = set().union(*per_config.values())
    write_ids(args.out / "ecgbench.txt", ecgbench)
    image_db = ecg_image_db_ptbxl_ids()
    write_ids(args.out / "ecg_image_db.txt", image_db)
    print(f"ecgbench: {len(ecgbench)}, ecg_image_db: {len(image_db)} -> {args.out}")


if __name__ == "__main__":
    main()
