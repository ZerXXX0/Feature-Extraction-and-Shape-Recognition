"""Skrip pengemas arsip pengumpulan Tugas1_<NIM>_<NamaLengkap>.zip."""

from __future__ import annotations

import argparse
import os
import zipfile

from generate_report import build_report


def create_submission_zip(nim: str, nama: str) -> str:
    safe_nama = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in nama.strip().replace(" ", ""))
    pdf_name = "Laporan_Tugas1.pdf"
    build_report(nim=nim, nama=nama, output_pdf=pdf_name)

    zip_name = f"Tugas1_{nim}_{safe_nama}.zip"
    include_files = [
        "shape_recognition.py",
        "app.py",
        "requirements.txt",
        "README.md",
        "test_shape_recognition.py",
        "generate_dataset.py",
        pdf_name,
    ]
    include_dirs = ["dataset", "output_preview"]

    with zipfile.ZipFile(zip_name, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fpath in include_files:
            if os.path.isfile(fpath):
                zf.write(fpath, arcname=fpath)
        for dpath in include_dirs:
            if os.path.isdir(dpath):
                for root, _, files in os.walk(dpath):
                    for fn in sorted(files):
                        full = os.path.join(root, fn)
                        zf.write(full, arcname=full)
    return zip_name


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--nim", required=True)
    parser.add_argument("--nama", required=True)
    args = parser.parse_args()
    out_zip = create_submission_zip(args.nim, args.nama)
    print(f"Created {out_zip}")
