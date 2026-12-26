"""Tabele CSV i wykresy PNG z ostatnich ukonczonych sesji.

python research/m4/wyniki.py        dane/ -> wyniki/tabele/*.csv i wyniki/wykresy/*.png
"""
import csv
import sys

import numpy as np
import pandas as pd

from dokument import pasuje, przedzial, sesja
from plan import KLUCZE, PLAN
from wspolne import HERE

sys.path.insert(0, str(HERE.parent))
import style  # noqa: E402
from style import AQUA, BLUE, GRAY, ORANGE, TEXT2, VIOLET, YELLOW, plt  # noqa: E402

WYNIKI = HERE / "wyniki"
TABELE, WYKRESY = WYNIKI / "tabele", WYNIKI / "wykresy"
E = {e.id: e for e in PLAN}
DANE = {e.id: s for e in PLAN if (s := sesja(e))}


def pl(x, miejsca=0):
    return f"{x:,.{miejsca}f}".replace(",", " ").replace(".", ",")


def med(i, metryka, **war):
    d = pasuje(DANE[i][2], war)
    d = d[d.metryka == metryka]
    if d[KLUCZE].drop_duplicates().shape[0] != 1:
        raise ValueError(f"{i} {metryka} {war}: warunek nie wskazuje jednej konfiguracji")
    return d.wartosc.median()


def tabele():
    for i, (katalog, _, df) in DANE.items():
        e = E[i]
        wiersze = []
        for konf, g in df.groupby(KLUCZE, sort=False):
            k = dict(zip(KLUCZE, konf))
            for m, x in g.groupby("metryka", sort=False).wartosc:
                w = {"sesja": katalog.name, **k, "metryka": m, "n": len(x), "mediana": x.median(),
                     "q1": x.quantile(.25), "q3": x.quantile(.75), "min": x.min(), "max": x.max()}
                glowna = df[df.metryka == m]
                if m == e.metryka and e.narzedzie in ("run", "klaster"):
                    b = pasuje(pasuje(glowna, e.baza), {q: k[q] for q in e.grupa}).wartosc.to_numpy()
                    if len(b):
                        waga = float(k["workery"] or k["threads"]) if e.skalowanie == "slabe" else 1.0
                        lo, hi = przedzial(b, x.to_numpy(), waga)
                        w.update(przyspieszenie=waga * np.median(b) / x.median(), pu95_od=lo, pu95_do=hi)
                wiersze.append(w)
        t = pd.DataFrame(wiersze)
        t = t[[c for c in t.columns if c not in KLUCZE or (t[c] != "").any()]]
        t.to_csv(TABELE / f"{i}.csv", index=False, encoding="utf-8-sig", float_format="%.4f")


def zapisz(fig, nazwa):
    fig.savefig(WYKRESY / f"{nazwa}.png")
    plt.close(fig)


def slupki_poziome(ax, etykiety, wartosci, kolory, miejsca=0, jednostka=" ms"):
    y = np.arange(len(etykiety))[::-1]
    ax.barh(y, wartosci, color=kolory, height=.62)
    ax.set_yticks(y, etykiety)
    ax.grid(axis="y", visible=False)
    for a, v in zip(y, wartosci):
        ax.text(v, a, f"  {pl(v, miejsca)}{jednostka}", va="center", fontsize=9)
    ax.set_xlim(0, max(wartosci) * 1.17)


def wykres_a01():
    f = "testsrc:1920x1080:30"
    v = [("CPU, 1 wątek", med("A01", "t.petla", device="cpu")),
         ("OpenMP, 16 wątków", med("A01", "t.petla", wariant="final", device="omp")),
         ("CUDA v5, 1 klatka w locie", med("A01", "t.petla", wariant="v5-gpu-potok", slots=1)),
         ("CUDA v5, 3 klatki w locie", med("A01", "t.petla", wariant="v5-gpu-potok", slots=3)),
         ("CUDA v6, DCT w pamięci współdzielonej", med("A01", "t.petla", wariant="v6-gpu-dct-shared")),
         ("CUDA v7, RLE na GPU", med("A01", "t.petla", wariant="final", device="cuda", rle="gpu")),
         ("CUDA v7, RLE na CPU (wariant końcowy)", med("A01", "t.petla", wariant="final", device="cuda", rle="cpu", seq=f))]
    fig, ax = plt.subplots()
    slupki_poziome(ax, [a for a, _ in v], [b for _, b in v], [GRAY] + [BLUE] * 4 + [ORANGE, BLUE])
    ax.set_title("Kolejne wersje kodera: czas kodowania 30 klatek 1080p")
    ax.set_xlabel("mediana czasu pętli [ms]")
    zapisz(fig, "A01_wersje")


def krzywe(i, serie, x, metryka, tytul, xlab, ylab, nazwa, idealne=False, ymax=None, legenda=None):
    fig, ax = plt.subplots()
    for etykieta, war, kolor in serie:
        d = pasuje(DANE[i][2], war)
        g = d[d.metryka == metryka].groupby(d[x].astype(int)).wartosc
        m, q1, q3 = g.median(), g.quantile(.25), g.quantile(.75)
        if idealne:
            b = m.iloc[0]
            m, q1, q3 = b / m, b / q3, b / q1
        ax.fill_between(m.index, q1, q3, color=kolor, alpha=.15, lw=0)
        ax.plot(m.index, m, "o-", color=kolor, label=etykieta)
    if idealne:
        n = max(m.index)
        ax.plot([1, n], [1, n], "--", color=GRAY, lw=1.2, label="przyspieszenie idealne")
    ax.set_ylim(0, ymax)
    ax.set_xticks(list(m.index))
    ax.set(title=tytul, xlabel=xlab, ylabel=ylab)
    if len(serie) + idealne > 1:
        ax.legend(loc=legenda or "best")
    zapisz(fig, nazwa)


def wykres_a04():
    v = [("1 wątek, 1 rdzeń", med("A04", "t.petla", threads=1)), ("4 wątki, 4 rdzenie", med("A04", "t.petla", threads=4)),
         ("8 wątków, 4 rdzenie (SMT)", med("A04", "t.petla", maska="0 1 2 3 4 5 6 7")),
         ("8 wątków, 8 rdzeni", med("A04", "t.petla", maska="0 2 4 6 8 10 12 14")),
         ("16 wątków, 8 rdzeni (SMT)", med("A04", "t.petla", threads=16))]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    slupki_poziome(ax, [a for a, _ in v], [b for _, b in v], [GRAY, BLUE, ORANGE, BLUE, ORANGE])
    ax.set(title="Rdzenie fizyczne a SMT: 30 klatek 1080p, OpenMP", xlabel="mediana czasu pętli [ms]")
    zapisz(fig, "A04_rdzenie_smt")


def wykres_etapy_omp():
    etapy = [("kolor", "t.kolor_ycbcr"), ("DCT", "t.dct"), ("kwantyzacja", "t.kwantyzacja"), ("podpróbkowanie", "t.podprobkowanie"),
             ("zigzag", "t.zigzag"), ("RLE", "t.rle"), ("Huffman", "t.huffman"), ("DPCM", "t.dpcm"), ("bloki 8x8", "t.bloki")]
    s = {r: [med("A02", m, seq=f"testsrc:{r}:30", threads=1) / med("A02", m, seq=f"testsrc:{r}:30", threads=8) for _, m in etapy]
         for r in ("1920x1080", "3840x2160")}
    fig, ax = plt.subplots(figsize=(9.5, 4.5))
    x = np.arange(len(etapy))
    for d, (r, v), k, n in zip((-.2, .2), s.items(), (BLUE, ORANGE), ("1080p", "4K")):
        ax.bar(x + d, v, .37, color=k, label=n)
        for a, b in zip(x + d, v):
            ax.text(a, b + .06, pl(b, 1), ha="center", fontsize=8)
    ax.set_xticks(x, [n for n, _ in etapy], fontsize=8)
    ax.grid(axis="x", visible=False)
    ax.set(title="Przyspieszenie etapów na 8 wątkach OpenMP", ylabel="ile razy szybciej niż 1 wątek")
    ax.legend()
    zapisz(fig, "A02_etapy")


def wykres_a05():
    roz = ["640x360", "1280x720", "1920x1080", "2560x1440", "3840x2160"]
    mpx = [np.prod([int(a) for a in r.split("x")]) * 30 / 1e6 for r in roz]
    serie = [("CPU, 1 wątek", dict(device="cpu"), GRAY), ("OpenMP, 16 wątków", dict(device="omp"), BLUE),
             ("CUDA, wariant końcowy", dict(device="cuda", slots=3, rle="cpu"), ORANGE)]
    fig, osie = plt.subplots(1, 2, figsize=(11, 4.4))
    for ax, metryka, tytul in zip(osie, ("t.petla", "wall_ms"), ("sama pętla kodowania", "cały proces, ze startem")):
        for (n, war, k), dx in zip(serie, (-.27, 0, .27)):
            v = [med("A05", metryka, seq=f"testsrc:{r}:30", **war) / m for r, m in zip(roz, mpx)]
            ax.bar(np.arange(5) + dx, v, .25, color=k, label=n)
            for a, b in zip(np.arange(5) + dx, v):
                ax.text(a, b + .3, pl(b, 1), ha="center", fontsize=7)
        ax.set_xticks(range(5), ["360p", "720p", "1080p", "1440p", "4K"])
        ax.grid(axis="x", visible=False)
        ax.set(title=f"Czas na megapiksel: {tytul}", ylabel="ms na Mpiksel",
               ylim=(0, 32), yticks=range(0, 31, 5))
    osie[0].legend(loc="upper right", fontsize=9)
    zapisz(fig, "A05_rozmiar")


def wykres_a06():
    fig, ax = plt.subplots()
    for n, dev, k in (("OpenMP, 16 wątków", "omp", BLUE), ("CUDA, wariant końcowy", "cuda", ORANGE)):
        d = pasuje(DANE["A06"][2], dict(device=dev))
        d = d[d.metryka == "wall_ms"]
        m = d.groupby(d.seq.str.split(":").str[2].astype(int)).wartosc.median()
        ax.plot(m.index, m, "o-", color=k, label=n)
        b, a = np.polyfit(m.index, m, 1)
        ax.annotate(f"start {pl(a)} ms, {pl(b, 1)} ms na klatkę", (60, m[60]), textcoords="offset points",
                    xytext=(-8, 14) if dev == "omp" else (10, -16), ha="right" if dev == "omp" else "left", fontsize=9, color=TEXT2)
    ax.set(title="Czas całego procesu a liczba klatek 1080p", xlabel="liczba klatek", ylabel="czas procesu [ms]", ylim=(0, None))
    ax.legend()
    zapisz(fig, "A06_klatki")


def wykres_n01():
    fig, osie = plt.subplots(3, 1, figsize=(8.5, 5.3), sharex=True)
    nazwy = ("1 klatka w locie, RLE na CPU", "3 klatki w locie, RLE na CPU", "3 klatki w locie, RLE na GPU")
    kolory = {"H2D": ORANGE, "D2H": YELLOW, "jądra": BLUE, "praca CPU": AQUA}
    praca = {"wczytanie", "rle", "huffman", "naglowki_jpeg", "zapis"}
    for ax, i, tytul in zip(osie, (0, 1, 2), nazwy):
        with open(DANE["N01"][0] / f"os_{i:02d}.csv", encoding="utf-8") as f:
            for w in csv.DictReader(f):
                s, k = float(w["start_ms"]) - 40, float(w["koniec_ms"]) - 40
                if k < 0 or s > 15:
                    continue
                o = w["operacja"]
                if w["tor"] == "cpu":
                    if o in praca:
                        ax.barh(0, k - s, left=s, color=kolory["praca CPU"], height=.7)
                else:
                    ax.barh(1, k - s, left=s, color=kolory.get(o, BLUE), height=.7)
        ax.set_yticks([0, 1], ["CPU", "GPU"])
        ax.grid(axis="y", visible=False)
        ax.set_title(tytul)
    osie[2].set(xlim=(0, 15), xlabel="czas [ms], wycinek ze środka przebiegu")
    fig.legend([plt.Rectangle((0, 0), 1, 1, color=c) for c in kolory.values()],
               ["kopia z CPU do GPU", "kopia z GPU do CPU", "jądra", "praca CPU"], loc="upper center", ncols=4, fontsize=10.5, columnspacing=1.2)
    fig.tight_layout(rect=(0, 0, 1, .94))
    zapisz(fig, "N01_os_czasu")


def wykres_a09():
    d = DANE["A09"][2]
    t = d.pivot_table(index=d.restart.astype(int), columns="metryka", values="wartosc", aggfunc="median")
    kolejnosc = [0, 4080, 1920, 960, 480, 240, 120, 60, 30, 8, 1]
    segm = ["1" if r == 0 else str(-(-8160 // r)) for r in kolejnosc]
    fig, osie = plt.subplots(2, 1, figsize=(8, 5.6), sharex=True)
    for ax, v, opis in zip(osie, (t.loc[kolejnosc, "t.huffman"], (t.loc[kolejnosc, "plik_B"] / t.loc[0, "plik_B"] - 1) * 100),
                           ("czas Huffmana [ms]", "przyrost pliku [%]")):
        ax.bar(segm, v, .62, color=[ORANGE if r == 120 else BLUE for r in kolejnosc])
        for a, b in enumerate(v):
            ax.text(a, b, pl(b, 1 if "ms" in opis else 2), ha="center", va="bottom", fontsize=8)
        ax.grid(axis="x", visible=False)
        ax.set_ylabel(opis)
    osie[0].set_title("Liczba segmentów restartu na klatkę: czas Huffmana i rozmiar pliku")
    osie[1].set_xlabel("segmenty na klatkę (pomarańczowy: ustawienie domyślne)")
    zapisz(fig, "A09_restart")


def wykres_a10():
    fig, ax = plt.subplots()
    tresci = [(z, q) for z in ("testsrc", "photo", "szum") for q in (90, 100)]
    x = np.arange(len(tresci))
    for dx, dev, k, n in ((-.2, "omp", BLUE, "OpenMP, 16 wątków"), (.2, "cuda", ORANGE, "CUDA, wariant końcowy")):
        v = [med("A10", "t.petla", device=dev, seq=f"{z}:1920x1080:30", quality=q) for z, q in tresci]
        ax.bar(x + dx, v, .37, color=k, label=n)
        for a, b in zip(x + dx, v):
            ax.text(a, b + 8, pl(b), ha="center", fontsize=8)
    nazwy = {"testsrc": "obraz testowy", "photo": "zdjęcie", "szum": "szum losowy"}
    ax.set_xticks(x, [f"{nazwy[z]}\njakość {q}" for z, q in tresci], fontsize=8)
    ax.grid(axis="x", visible=False)
    ax.set(title="Czas kodowania a treść obrazu, 30 klatek 1080p", ylabel="mediana czasu pętli [ms]")
    ax.legend()
    zapisz(fig, "A10_tresc")


def wykres_b02():
    fig, ax = plt.subplots()
    x = np.arange(3)
    s = "ruch:1920x1080:10"
    for dx, war, k, n in ((-.3, dict(device="omp"), GRAY, "CPU: AVX2, 16 wątków"), (-.1, dict(kernel="global"), ORANGE, "GPU: pamięć globalna"),
                          (.1, dict(kernel="shared"), BLUE, "GPU: pamięć współdzielona"), (.3, dict(kernel="vsad"), VIOLET, "GPU: współdzielona i vsad")):
        v = [med("B02", "t.full_search", seq=s, radius=r, **war) for r in (8, 16, 32)]
        ax.bar(x + dx, v, .19, color=k, label=n)
        for a, b in zip(x + dx, v):
            ax.text(a, b + 10, pl(b), ha="center", fontsize=8)
    ax.set_xticks(x, ["promień 8", "promień 16", "promień 32"])
    ax.grid(axis="x", visible=False)
    ax.set(title="Estymacja ruchu: czas przeszukiwania, 10 klatek 1080p", ylabel="mediana [ms]")
    ax.legend()
    zapisz(fig, "B02_jadra")


def wykres_c02():
    fig, osie = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    for ax, dev, n in zip(osie, ("cpu", "cuda"), ("CPU, 1 wątek na worker", "CUDA")):
        for dx, we, k, op in ((-.2, "fs", BLUE, "wspólny dysk"), (.2, "http", ORANGE, "HTTP")):
            v = [med("C02", "makespan_ms", device=dev, gop=g, wejscie=we) for g in (5, 20, 80)]
            ax.bar(np.arange(3) + dx, v, .37, color=k, label=op)
            for a, b in zip(np.arange(3) + dx, v):
                ax.text(a, b + 40, pl(b), ha="center", fontsize=8)
        ax.set_xticks(range(3), ["GOP 5", "GOP 20", "GOP 80"])
        ax.grid(axis="x", visible=False)
        ax.set_title(f"Klaster, 2 workery, {n}")
    osie[0].set_ylabel("czas partii [ms]")
    osie[0].legend()
    zapisz(fig, "C02_gop_transfer")


def wykres_a11():
    roz = ["1280x720", "1920x1080", "3840x2160", "7680x4320"]
    fig, ax = plt.subplots()
    for dx, dev, k, n in ((-.27, "cpu", GRAY, "CPU, 1 wątek"), (0, "omp", BLUE, "OpenMP, 16 wątków"), (.27, "cuda", ORANGE, "CUDA")):
        v = [med("A11", "t.petla", device=dev, seq=f"film:{r}:10") / (np.prod([int(a) for a in r.split("x")]) * 10 / 1e6) for r in roz]
        ax.bar(np.arange(4) + dx, v, .25, color=k, label=n)
        for a, b in zip(np.arange(4) + dx, v):
            ax.text(a, b + .2, pl(b, 1), ha="center", fontsize=8)
    ax.set_xticks(range(4), ["720p", "1080p", "4K", "8K"])
    ax.grid(axis="x", visible=False)
    ax.set(title="Czas na megapiksel do 8K, z czytaniem pliku", ylabel="ms na Mpiksel", ylim=(0, 19), yticks=range(0, 19, 5))
    ax.legend(ncols=3)
    zapisz(fig, "A11_do_8k")


def wykres_a12():
    kl = (30, 300, 900, 1800)
    fig, ax = plt.subplots()
    for dev, k, n in (("omp", BLUE, "OpenMP, 16 wątków"), ("cuda", ORANGE, "CUDA")):
        ax.plot([f / 30 for f in kl], [med("A12", "wall_ms", device=dev, seq=f"film:1920x1080:{f}") / 1e3 for f in kl], "o-", color=k, label=n)
    ax.plot([f / 30 for f in kl], [med("A12", "t.wczytanie", device="cuda", seq=f"film:1920x1080:{f}") / 1e3 for f in kl], "o--",
            color=GRAY, label="CUDA: samo czytanie pliku")
    ax.set(title="Czas kodowania a długość filmu 1080p", xlabel="długość filmu [s]", ylabel="czas całego procesu [s]", ylim=(0, None))
    ax.legend()
    zapisz(fig, "A12_dlugosc")


def wykres_c03():
    ww = (1, 2, 4, 8)
    fig, ax = plt.subplots()
    part, cie = ([med("C03", m, workery=w) / 1e3 for w in ww] for m in ("makespan_ms", "ciecie_ms"))
    ax.bar([str(w) for w in ww], cie, .6, color=GRAY, label="cięcie wejścia")
    ax.bar([str(w) for w in ww], part, .6, bottom=cie, color=BLUE, label="kodowanie partii")
    for i, (a, b) in enumerate(zip(cie, part)):
        ax.text(i, a + b + .1, pl(a + b, 1), ha="center", fontsize=9)
    ax.grid(axis="x", visible=False)
    ax.set(title="Słabe skalowanie klastra: 40 klatek 1080p na worker", xlabel="liczba workerów", ylabel="czas [s]")
    ax.legend()
    zapisz(fig, "C03_slabe")


PODZIAL = [("1 worker, 8 wątków CPU", dict(workery=1, device="omp")), ("2 workery po 4 wątki", dict(workery=2, device="omp")),
           ("4 workery po 2 wątki", dict(workery=4, device="omp")), ("8 workerów po 1 wątku", dict(device="cpu")),
           ("1 worker CUDA", dict(workery=1, device="cuda")), ("2 workery CUDA", dict(workery=2, device="cuda")),
           ("3 workery CUDA", dict(workery=3, device="cuda"))]


def wykres_c04():
    fig, ax = plt.subplots()
    slupki_poziome(ax, [n for n, _ in PODZIAL], [med("C04", "makespan_ms", **w) for _, w in PODZIAL], [BLUE] * 4 + [ORANGE] * 3)
    ax.set(title="Ten sam laptop, różny podział na workery: 320 klatek 1080p", xlabel="czas partii [ms]")
    zapisz(fig, "C04_podzial")


def system_900():
    s, f = "testsrc:1920x1080:900", "film:1920x1080:900"
    return [("jeden proces CUDA", 0, med("A12", "wall_ms", device="cuda", seq=f)),
            ("jeden proces OpenMP", 0, med("A12", "wall_ms", device="omp", seq=f)),
            ("klaster, 2 workery CUDA", med("C05", "ciecie_ms", device="cuda", seq=s), med("C05", "makespan_ms", device="cuda", seq=s)),
            ("klaster, 8 workerów CPU", med("C05", "ciecie_ms", device="cpu", seq=s), med("C05", "makespan_ms", device="cpu", seq=s))]


def wykres_c05():
    d = system_900()
    fig, ax = plt.subplots(figsize=(8, 3.8))
    y = np.arange(len(d))[::-1]
    cie, kod = [a / 1e3 for _, a, _ in d], [b / 1e3 for _, _, b in d]
    ax.barh(y, cie, .6, color=GRAY, label="cięcie wejścia")
    ax.barh(y, kod, .6, left=cie, color=BLUE, label="kodowanie")
    for i, a, b in zip(y, cie, kod):
        ax.text(a + b, i, f"  {pl(a + b, 1)} s", va="center", fontsize=9)
    ax.set_yticks(y, [n for n, _, _ in d])
    ax.grid(axis="y", visible=False)
    ax.set(title="Cały system: film 900 klatek 1080p (30 s) na jednym laptopie", xlabel="czas [s]", xlim=(0, 23))
    ax.legend(loc="upper right")
    zapisz(fig, "C05_caly_system")


def main():
    TABELE.mkdir(parents=True, exist_ok=True)
    WYKRESY.mkdir(parents=True, exist_ok=True)
    tabele()
    wykres_a01()
    krzywe("A02", [("720p", dict(seq="testsrc:1280x720:30"), AQUA), ("1080p", dict(seq="testsrc:1920x1080:30"), BLUE),
                   ("4K", dict(seq="testsrc:3840x2160:30"), ORANGE)], "threads", "t.petla",
           "Silne skalowanie OpenMP", "liczba wątków", "ile razy szybciej niż 1 wątek", "A02_silne", idealne=True, ymax=8)
    wykres_etapy_omp()
    krzywe("A03", [("czas", {}, BLUE)], "threads", "t.petla", "Słabe skalowanie OpenMP: 128 wierszy obrazu na wątek",
           "liczba wątków", "mediana czasu pętli [ms]", "A03_slabe")
    wykres_a04()
    wykres_a05()
    wykres_a06()
    krzywe("A07", [("RLE na CPU", dict(rle="cpu"), BLUE), ("RLE na GPU", dict(rle="gpu"), ORANGE)], "slots", "t.petla",
           "CUDA: liczba klatek w locie a czas kodowania", "klatki w locie", "mediana czasu pętli [ms]", "A07_sloty")
    wykres_n01()
    krzywe("A08", [("RLE na CPU", dict(rle="cpu"), BLUE), ("RLE na GPU", dict(rle="gpu"), ORANGE)], "threads", "t.petla",
           "CUDA: liczba wątków CPU a czas kodowania", "wątki CPU", "mediana czasu pętli [ms]", "A08_watki_cpu")
    wykres_a09()
    wykres_a10()
    krzywe("B01", [("kod skalarny", dict(simd="scalar"), GRAY), ("AVX2", dict(simd="avx2"), BLUE)], "threads", "t.full_search",
           "Estymacja ruchu na CPU: skalowanie z liczbą wątków", "liczba wątków", "ile razy szybciej niż 1 wątek", "B01_simd_watki",
           idealne=True, ymax=10)
    wykres_b02()
    if "C01" in DANE:
        krzywe("C01", [("klaster", {}, BLUE)], "workery", "makespan_ms", "Klaster: przyspieszenie partii 16 zadań (160 klatek 1080p)",
               "liczba workerów, po jednym rdzeniu", "ile razy szybciej niż 1 worker", "C01_workery", idealne=True)
    if "C02" in DANE:
        wykres_c02()
    for i, wykres in (("A11", wykres_a11), ("A12", wykres_a12), ("C03", wykres_c03), ("C04", wykres_c04), ("C05", wykres_c05)):
        if i in DANE:
            wykres()
    print(f"zapisano {WYNIKI}: tabele {len(list(TABELE.glob('*.csv')))}, wykresy {len(list(WYKRESY.glob('*.png')))}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
