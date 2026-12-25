"""Test narzedzi na 360p po jednym powtorzeniu (build/m4_proba). To nie sa wyniki badan.

python research/m4/proba.py [ID ...]
"""
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ["M4_PROBA"] = "1"
from plan import PLAN  # noqa: E402

HERE = Path(__file__).resolve().parent
SKRYPT = {"run": "run.py", "nsys": "profil.py", "nsys-pamiec": "profil.py", "ncu": "profil.py", "klaster": "klaster.py"}


def tor(zadania):
    wyniki = []
    for e in zadania:
        t = time.time()
        p = subprocess.run([sys.executable, str(HERE / SKRYPT[e.narzedzie]), e.id], capture_output=True, text=True,
                           encoding="utf-8", errors="replace")
        wyniki.append((e.id, p.returncode, time.time() - t, (p.stdout + p.stderr).strip()))
    return wyniki


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    wybrane = [e for e in PLAN if not sys.argv[1:] or e.id in sys.argv[1:]]
    pomiary, profile, klastry = ([e for e in wybrane if SKRYPT[e.narzedzie] == s] for s in ("run.py", "profil.py", "klaster.py"))
    tory = [pomiary[::2], pomiary[1::2], profile, klastry]
    with ThreadPoolExecutor(len(tory)) as pula:
        wyniki = sorted(w for t in pula.map(tor, tory) for w in t)
    for i, kod, czas, log in wyniki:
        powod = "" if kod == 0 else "brak dostepu do licznikow GPU" if "ERR_NVGPUCTRPERM" in log else log[-600:]
        print(f"{i}  {'OK  ' if kod == 0 else 'BLAD'}  {czas:5.1f} s  {powod}")
    sys.exit(any(kod for _, kod, _, _ in wyniki))
