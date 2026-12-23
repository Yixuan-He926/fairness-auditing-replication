"""下载 COMPAS 原始数据到 data/compas-scores-two-years.csv 并校验 SHA256。

数据来源：原作者仓库 jjcherian/fairaudit（ProPublica COMPAS 公开数据）。
运行：python download_data.py
"""
from pathlib import Path
import hashlib
import sys
import urllib.request

URL = "https://raw.githubusercontent.com/jjcherian/fairaudit/main/data/compas-scores-two-years.csv"
SHA256 = "c451db85908b2f7fef1d83203bedf6b71ecda0d5af468d82ae62178f91d0cc7d"


def main():
    out = Path(__file__).resolve().parent / "data" / "compas-scores-two-years.csv"
    out.parent.mkdir(exist_ok=True)
    if out.exists() and hashlib.sha256(out.read_bytes()).hexdigest() == SHA256:
        print("Already present and verified:", out)
        return
    print("Downloading", URL)
    with urllib.request.urlopen(URL, timeout=120) as resp:
        blob = resp.read()
    digest = hashlib.sha256(blob).hexdigest()
    if digest != SHA256:
        sys.exit(f"SHA256 mismatch: got {digest}")
    out.write_bytes(blob)
    print(f"Saved {out} ({len(blob)} bytes), SHA256 OK")


if __name__ == "__main__":
    main()