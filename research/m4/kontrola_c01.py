"""Proba kontrolna do C01: N koderow naraz, kazdy na swoim rdzeniu, bez Redisa, API i kolejek.

python research/m4/kontrola_c01.py        wynik: wyniki/tabele/C01_kontrola.csv
Jesli etapy zwalniaja tak samo jak w klastrze, strate powoduje wspolny sprzet, a nie koordynator.
"""
import csv
import json
import shutil
import statistics
import subprocess
import sys

import psutil

from klaster import film
from plan import RDZENIE_FIZYCZNE, seq
from wspolne import HERE, ROOT, TMP, exe, sprawdz_maszyne, stan

sys.path.insert(0, str(ROOT / "cluster"))
from mycodec_cluster.gop_jobs import split_y4m_sequence  # noqa: E402

POWT, NARAZ = 5, (1, 2, 4, 6, 8)


def grupa(n, gopy, kat):
    ja = psutil.Process()
    maska = ja.cpu_affinity()
    procesy = []
    for i in range(n):
        ja.cpu_affinity([RDZENIE_FIZYCZNE[i]])
        procesy.append(subprocess.Popen(
            [str(exe({})), "encode", "--mode", "intra", "--device", "cpu", "--quality", "90", "--size", "1920x1080", "--fps", "30",
             "--json", str(kat / f"{i}.json"), str(gopy[i].input_path), str(kat / f"{i}.mjpeg")], stdout=subprocess.DEVNULL))
    ja.cpu_affinity(maska)
    if any(p.wait() for p in procesy):
        raise SystemExit("koder zakonczyl sie bledem")
    return [{e["etap"]: e["czas_ms"] for e in json.loads((kat / f"{i}.json").read_text(encoding="utf-8"))} for i in range(n)]


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sprawdz_maszyne(stan(), False)
    kat = TMP / "kontrola"
    shutil.rmtree(kat, ignore_errors=True)
    kat.mkdir(parents=True)
    try:
        _, gopy = split_y4m_sequence(film(seq(klatki=160)), kat, 10)
        proby = {n: [] for n in NARAZ}
        for rep in range(POWT + 1):
            for n in NARAZ:
                w = grupa(n, gopy, kat)
                proby[n] += w if rep else []
    finally:
        shutil.rmtree(kat, ignore_errors=True)
    etapy = list(proby[1][0])
    cel = HERE / "wyniki" / "tabele" / "C01_kontrola.csv"
    cel.parent.mkdir(parents=True, exist_ok=True)
    with open(cel, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["etap", *(f"mediana_ms_{n}_naraz" for n in NARAZ), "ile_razy_wolniej_przy_8"])
        for e in etapy:
            m = [statistics.median(p[e] for p in proby[n]) for n in NARAZ]
            w.writerow([e, *(f"{x:.2f}" for x in m), f"{m[-1] / m[0]:.2f}" if m[0] else ""])
    print(cel.read_text(encoding="utf-8-sig"))
