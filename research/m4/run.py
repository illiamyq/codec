"""Pomiary czasu i zasobow procesu bez profilera.

python research/m4/run.py                     lista eksperymentow i ich stan
python research/m4/run.py A02 --sucho         polecenia bez uruchamiania
python research/m4/run.py A02 [--powt N]      pomiar -> dane/A02/<data>/
"""
import argparse
import random
import subprocess
import sys
import time

from plan import EKSPERYMENTY, PLAN
from wspolne import DANE, ROOT, Sesja, metadane, polecenie, skrot, sprawdz_maszyne, stan, uruchom, wejscie
from pathlib import Path


def lista():
    for e in PLAN:
        sesje = sorted(p.parent.name for p in (DANE / e.id).glob("*/meta.json"))
        print(f"{e.id}  {e.narzedzie:<12}{len(e.konfiguracje):>3} konf. x {e.powtorzenia:<3}{sesje[-1] if sesje else '-':<17}{e.tytul}")


def klucz_wyniku(k):
    return tuple(str(k.get(x, "")) for x in ("tryb", "seq", "quality", "restart", "radius"))


def pomiar(e, powt, katalog, wymus, pauza):
    for k in e.konfiguracje:
        wejscie(k["seq"])
    uwagi = sprawdz_maszyne(stan(), wymus)
    meta = metadane(e, e.konfiguracje, powt)
    meta.update(uwagi=uwagi, ziarno=0, pauza_s=pauza, sha256={}, stany=[])
    s = Sesja(e, meta, katalog)
    los, wzorce, n = random.Random(0), {}, 0
    for rep in range(powt + 1):
        kolejnosc = list(e.konfiguracje)
        los.shuffle(kolejnosc)
        meta["stany"].append(stan())
        for k in kolejnosc:
            m, wynik = uruchom(k)
            if rep == 0:
                h = skrot(wynik)
                if wzorce.setdefault(klucz_wyniku(k), h) != h:
                    raise SystemExit(f"wynik niezgodny bitowo: {k}")
            s.dodaj(k, rep, n, m)
            n += 1
            print(f"\r{e.id}: powtorzenie {rep}/{powt}, przebieg {n}/{(powt + 1) * len(kolejnosc)}", end="", flush=True)
            time.sleep(pauza)
    print()
    meta["sha256"] = {" ".join(x for x in k if x): h for k, h in wzorce.items()}
    s.koniec()


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("id", nargs="*")
    ap.add_argument("--powt", type=int)
    ap.add_argument("--sucho", action="store_true")
    ap.add_argument("--wymus", action="store_true")
    ap.add_argument("--pauza", type=float, default=0.3)
    ap.add_argument("--dane", default=DANE, type=Path)
    a = ap.parse_args()
    if not a.id:
        lista()
    for i in a.id:
        e = EKSPERYMENTY[i]
        if e.narzedzie != "run":
            raise SystemExit(f"{i}: uzyj {'klaster.py' if e.narzedzie == 'klaster' else 'profil.py'}")
        if a.sucho:
            for k in e.konfiguracje:
                print(subprocess.list2cmdline(polecenie(k, "stat.json", "wynik.bin")).replace(str(ROOT) + "\\", ""))
        else:
            pomiar(e, a.powt or e.powtorzenia, a.dane, a.wymus, a.pauza)
