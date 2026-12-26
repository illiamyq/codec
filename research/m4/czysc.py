"""Usuwa wejscia wygenerowane przez skrypty (data/m4) i pliki tymczasowe pomiarow. Powstana znowu przy nastepnym pomiarze.

python research/m4/czysc.py [wzorzec ...]      np. "testsrc_1920x1080_1800*"; bez wzorca usuwa wszystkie
"""
import shutil
import sys

from wspolne import ROOT, WEJSCIA

if __name__ == "__main__":
    pliki = {p for w in sys.argv[1:] or ["*"] for p in WEJSCIA.glob(w)
             if p.is_file() and p.name.split("_")[0] in ("testsrc", "photo", "szum", "ruch")}
    print(f"usunieto {len(pliki)} plikow, {sum(p.stat().st_size for p in pliki) / 1e9:.1f} GB")
    for p in pliki:
        p.unlink()
    if not sys.argv[1:]:
        shutil.rmtree(ROOT / "build" / "m4_tmp", ignore_errors=True)
