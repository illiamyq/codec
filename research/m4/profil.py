"""Profile Nsight Systems (N01, N02) i Nsight Compute (N03-N05).

python research/m4/profil.py N01 [--powt N]   wynik: dane/N01/<data>/, surowe raporty: build/m4_prof/N01/
Nsight Compute potrzebuje dostepu do licznikow GPU: terminal administratora albo Panel sterowania NVIDIA >
Pulpit > Wlacz ustawienia programisty > Zarzadzaj licznikami wydajnosci GPU > Zezwol wszystkim.
"""
import argparse
import csv
import json
import os
import shutil
import sqlite3
import statistics
import subprocess
import sys
from pathlib import Path

from plan import EKSPERYMENTY
from wspolne import DANE, ROOT, TMP, Sesja, metadane, polecenie, sprawdz_maszyne, stan

sys.path.insert(0, str(ROOT / "research" / "partA"))
from nsys_nakladanie import overlap_ns, union_ns  # noqa: E402

NVIDIA = Path(r"C:\Program Files\NVIDIA Corporation")
SUROWE = ROOT / "build" / "m4_prof"
PRACA_CPU = ("wczytanie", "rle", "huffman", "naglowki_jpeg", "zapis")
MIN_KOPIA_B = 4096


def narzedzie(zmienna, wzor):
    if os.environ.get(zmienna):
        return os.environ[zmienna]
    znalezione = sorted(NVIDIA.glob(wzor))
    if not znalezione:
        raise SystemExit(f"nie znaleziono {wzor}; ustaw zmienna {zmienna}")
    return str(znalezione[-1])


def wykonaj(cmd):
    p = subprocess.run(cmd, capture_output=True, text=True, errors="replace")
    if p.returncode != 0:
        raise SystemExit(f"{subprocess.list2cmdline(cmd)}\n{(p.stdout + p.stderr)[-2500:]}")
    return p.stdout + p.stderr


def nazwa(konf):
    return "_".join(str(v).replace(":", "-") for v in konf.values())


def nsys(konf, baza, pamiec):
    stat = TMP / "stat.json"
    wykonaj([narzedzie("NSYS", "Nsight Systems */target-windows-x64/nsys.exe"), "profile", "--trace=cuda,nvtx",
             "--sample=none", "--cpuctxsw=none", f"--cuda-memory-usage={'true' if pamiec else 'false'}",
             "--export=sqlite", "--force-overwrite=true", "-o", str(baza),
             *polecenie(konf, stat, TMP / "wynik.bin", profil=True)])
    etapy = {e["etap"]: e["czas_ms"] for e in json.loads(stat.read_text(encoding="utf-8"))}
    return sqlite3.connect(f"{baza}.sqlite"), etapy


def os_czasu(c):
    kopie = c.execute("select start, end, streamId, copyKind, bytes from CUPTI_ACTIVITY_KIND_MEMCPY "
                      "where bytes > ? and copyKind in (1, 2)", (MIN_KOPIA_B,)).fetchall()
    jadra = c.execute("select k.start, k.end, k.streamId, s.value from CUPTI_ACTIVITY_KIND_KERNEL k "
                      "join StringIds s on s.id = k.shortName").fetchall()
    cpu = c.execute("select n.start, n.end, coalesce(n.text, s.value) from NVTX_EVENTS n "
                    "left join StringIds s on s.id = n.textId where n.end is not null").fetchall()
    ops = [(s, e, "gpu", "H2D" if k == 1 else "D2H", sid, b) for s, e, sid, k, b in kopie]
    ops += [(s, e, "gpu", n, sid, 0) for s, e, sid, n in jadra]
    ops += [(s, e, "cpu", n, "", 0) for s, e, n in cpu]
    return sorted(ops, key=lambda o: o[0])


def metryki_osi(ops):
    ms = 1e-6
    gpu = [o for o in ops if o[2] == "gpu"]
    h2d = [(o[0], o[1]) for o in gpu if o[3] == "H2D"]
    d2h = [(o[0], o[1]) for o in gpu if o[3] == "D2H"]
    jadra = [(o[0], o[1]) for o in gpu if o[3] not in ("H2D", "D2H")]
    wszystkie = h2d + d2h + jadra
    praca = [(o[0], o[1]) for o in ops if o[2] == "cpu" and o[3] in PRACA_CPU]
    okno = max(e for _, e in wszystkie) - min(s for s, _ in wszystkie)
    zajete = union_ns(wszystkie)
    m = {"okno_gpu_ms": okno * ms, "gpu_zajete_ms": zajete * ms, "gpu_bezczynne_ms": (okno - zajete) * ms,
         "h2d_ms": union_ns(h2d) * ms, "d2h_ms": union_ns(d2h) * ms, "jadra_ms": union_ns(jadra) * ms,
         "nakl_kopie_jadra_ms": overlap_ns(h2d + d2h, jadra) * ms, "nakl_h2d_d2h_ms": overlap_ns(h2d, d2h) * ms,
         "nakl_gpu_cpu_ms": overlap_ns(wszystkie, praca) * ms, "praca_cpu_ms": union_ns(praca) * ms,
         "czekanie_cpu_ms": sum(o[1] - o[0] for o in ops if o[3] == "wait") * ms}
    for kier in ("H2D", "D2H"):
        k = [o for o in gpu if o[3] == kier]
        if k:
            m[f"{kier.lower()}_GBps"] = sum(o[5] for o in k) / sum(o[1] - o[0] for o in k)
            m[f"{kier.lower()}_MB"] = sum(o[5] for o in k) / 1e6
    for n in sorted({o[3] for o in gpu} - {"H2D", "D2H"}):
        m[f"jadro.{n}_ms"] = statistics.median(o[1] - o[0] for o in gpu if o[3] == n) * ms
    return m


def metryki_pamieci(c):
    zdarzenia = c.execute("select memKind, memoryOperationType, address, bytes from CUDA_GPU_MEMORY_USAGE_EVENTS "
                          "order by start").fetchall()
    m = {}
    for rodzaj, etykieta in ((1, "pinned_szczyt_MB"), (2, "vram_szczyt_MB")):
        zywe, teraz, szczyt = {}, 0, 0
        for k, op, adres, b in zdarzenia:
            if k != rodzaj:
                continue
            if op == 0:
                zywe[adres] = b
                teraz += b
                szczyt = max(szczyt, teraz)
            else:
                teraz -= zywe.pop(adres, 0)
        m[etykieta] = szczyt / 1e6
    return m


def profil_nsys(e, s, powt):
    for i, konf in enumerate(e.konfiguracje):
        for rep in range(powt + 1):
            baza = SUROWE / e.id / f"{i:02d}_{nazwa(konf)}"
            baza.parent.mkdir(parents=True, exist_ok=True)
            c, etapy = nsys(konf, baza, e.narzedzie == "nsys-pamiec")
            ops = os_czasu(c)
            m = metryki_pamieci(c) if e.narzedzie == "nsys-pamiec" else metryki_osi(ops)
            c.close()
            m["t.petla"] = etapy["calosc"]
            s.dodaj(konf, rep, i, m)
            print(f"{e.id} {nazwa(konf)} rep {rep}: petla {etapy['calosc']:.1f} ms")
        if e.narzedzie == "nsys":
            t0 = min(o[0] for o in ops if o[2] == "gpu")
            with open(s.dir / f"os_{i:02d}.csv", "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["start_ms", "koniec_ms", "tor", "operacja", "strumien", "bajty"])
                w.writerows([f"{(o[0] - t0) / 1e6:.4f}", f"{(o[1] - t0) / 1e6:.4f}", *o[2:]] for o in ops)


def profil_ncu(e, s, powt):
    prog = narzedzie("NCU", "Nsight Compute */ncu.bat")
    for i, konf in enumerate(e.konfiguracje):
        baza = SUROWE / e.id / f"{i:02d}_{nazwa(konf)}"
        baza.parent.mkdir(parents=True, exist_ok=True)
        filtr = ["-k", konf["jadra"]] if konf.get("jadra") else []
        wykonaj([prog, "--set", "detailed", "--filter-mode", "per-launch-config", "-c", str(powt), *filtr,
                 "-f", "-o", str(baza), *polecenie(konf, TMP / "stat.json", TMP / "wynik.bin", profil=True)])
        log = Path(f"{baza}.csv")
        wykonaj([prog, "--import", f"{baza}.ncu-rep", "--csv", "--page", "raw", "--log-file", str(log)])
        wiersze = [w for w in csv.DictReader(l for l in log.read_text(encoding="utf-8", errors="replace").splitlines()
                                             if l.startswith('"')) if w["ID"].strip()]
        if not wiersze:
            raise SystemExit(f"{log}: brak jader w raporcie")
        shutil.copy(log, s.dir / f"ncu_{i:02d}.csv")
        licznik = {}
        for w in wiersze:
            j = w["Kernel Name"].split("(")[0]
            licznik[j] = licznik.get(j, 0) + 1
            liczby = {}
            for k, v in w.items():
                try:
                    liczby[k] = float((v or "").replace(",", ""))
                except ValueError:
                    continue
            s.dodaj({**konf, "jadra": j}, licznik[j], i, {k: v for k, v in liczby.items() if "__" in k})
        print(f"{e.id} {nazwa(konf)}: {len(wiersze)} uruchomien jader")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("id")
    ap.add_argument("--powt", type=int)
    ap.add_argument("--wymus", action="store_true")
    ap.add_argument("--dane", default=DANE, type=Path)
    a = ap.parse_args()
    e = EKSPERYMENTY[a.id]
    if e.narzedzie not in ("nsys", "nsys-pamiec", "ncu"):
        raise SystemExit(f"{a.id}: uzyj run.py albo klaster.py")
    TMP.mkdir(parents=True, exist_ok=True)
    uwagi = sprawdz_maszyne(stan(), a.wymus)
    s = Sesja(e, {**metadane(e, e.konfiguracje, a.powt or e.powtorzenia, profil=True), "uwagi": uwagi}, a.dane)
    (profil_ncu if e.narzedzie == "ncu" else profil_nsys)(e, s, a.powt or e.powtorzenia)
    s.koniec()
