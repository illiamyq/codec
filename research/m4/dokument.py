"""Dokument LaTeX z danych: opisy z plan.py, tabele z dane/, brakujace szkielety sekcji.

python research/m4/dokument.py        nadpisuje doc/gen/, nigdy nie zmienia istniejacych doc/sekcje/*.tex
"""
import json
import sys

import numpy as np
import pandas as pd

from plan import KLUCZE, PLAN, PROBA
from wspolne import DANE, HERE

DOC = HERE / "doc"
GEN = DANE / "gen" if PROBA else DOC / "gen"
SEKCJE = DOC / "sekcje"
NAGLOWKI = {"threads": "wątki", "seq": "wejście", "slots": "sloty", "quality": "jakość", "radius": "$r$",
            "device": "urządzenie", "maska": "procesory", "workery": "workery", "gop": "GOP", "wejscie": "transfer",
            "jadra": "jądro", "kernel": "jądro", "t.petla": "pętla [ms]", "wall_ms": "proces [ms]",
            "rdzenie_zajete": "zajęte rdzenie", "rss_szczyt_MB": "RAM [MB]", "plik_B": "plik [B]",
            "t.huffman": "Huffman [ms]", "t.rle": "RLE [ms]", "t.full_search": "przeszukiwanie [ms]", "t.h2d": "H2D [ms]",
            "makespan_ms": "partia [ms]", "zajetosc_workerow": "zajętość", "narzut_na_zadanie_ms": "narzut [ms]",
            "transfer_MBps": "transfer [MB/s]", "t.wczytanie": "czytanie [ms]", "ciecie_ms": "cięcie [ms]",
            "petla_na_zadanie_ms": "zadanie [ms]"}
NCU = {"gpu__time_duration.sum": "czas [ns]",
       "sm__throughput.avg.pct_of_peak_sustained_elapsed": "obliczenia [\\%]",
       "gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed": "pamięć [\\%]",
       "dram__throughput.avg.pct_of_peak_sustained_elapsed": "DRAM [\\%]",
       "sm__warps_active.avg.pct_of_peak_sustained_active": "warpy [\\%]"}


def tex(x):
    if isinstance(x, float) and x.is_integer():
        x = int(x)
    s = str(x)
    for a, b in (("\\", r"\textbackslash{}"), ("_", r"\_"), ("%", r"\%"), ("&", r"\&"), ("#", r"\#")):
        s = s.replace(a, b)
    return s


def liczba(v):
    if v is None or not np.isfinite(v):
        return "--"
    if abs(v) >= 100 or v == 0:
        return f"{v:,.0f}".replace(",", r"\,")
    return f"{v:.{2 if abs(v) >= 1 else 3}f}".replace(".", "{,}")


def tabela(naglowki, wiersze, uklad=None):
    uklad = uklad or "l" + "r" * (len(naglowki) - 1)
    return "\n".join([r"\begin{center}\footnotesize\resizebox{\ifdim\width>\linewidth\linewidth\else\width\fi}{!}{%",
                      rf"\begin{{tabular}}{{{uklad}}}\toprule", " & ".join(naglowki) + r" \\ \midrule",
                      *(" & ".join(w) + r" \\" for w in wiersze), r"\bottomrule\end{tabular}}\end{center}"]) + "\n"


def sesja(e):
    for d in sorted((DANE / e.id).glob("*"), reverse=True):
        meta = json.loads((d / "meta.json").read_text(encoding="utf-8")) if (d / "meta.json").exists() else {}
        if meta.get("ukonczony"):
            df = pd.read_csv(d / "pomiary.csv", dtype={k: str for k in KLUCZE}, keep_default_na=False)
            df["wartosc"] = pd.to_numeric(df["wartosc"])
            return d, meta, df if e.powtorzenia == 0 else df[df.rep > 0]
    return None


def przedzial(baza, x, waga, ile=2000):
    los = np.random.default_rng(0)
    b = np.median(los.choice(baza, (ile, len(baza))), axis=1)
    y = np.median(los.choice(x, (ile, len(x))), axis=1)
    return np.percentile(waga * b / y, [2.5, 97.5])


def pasuje(df, warunek):
    m = pd.Series(True, index=df.index)
    for k, v in warunek.items():
        m &= df[k] == str(v)
    return df[m]


def tabela_pomiarow(e, df):
    rozne = [k for k in KLUCZE if df[k].nunique() > 1]
    glowna = df[df.metryka == e.metryka]
    skala = "workery" if "workery" in rozne else "threads"
    efekt = bool(e.skalowanie)
    nag = [NAGLOWKI.get(k, k) for k in rozne] + [NAGLOWKI.get(e.metryka, tex(e.metryka)), "IQR", "$S$", r"95\% PU"]
    nag += ["$E$"] * efekt + ["$e$"] * (e.skalowanie == "silne") + [NAGLOWKI.get(d, tex(d)) for d in e.dodatkowe]
    wiersze = []
    for konf, g in glowna.groupby(KLUCZE, sort=False):
        k = dict(zip(KLUCZE, konf))
        x = g.wartosc.to_numpy()
        baza = pasuje(pasuje(glowna, e.baza), {q: k[q] for q in e.grupa}).wartosc.to_numpy()
        q1, med, q3 = np.percentile(x, [25, 50, 75])
        p = float(k[skala] or 1) if efekt else 1.0
        waga = p if e.skalowanie == "slabe" else 1.0
        w = [tex(k[r]) or "--" for r in rozne] + [liczba(med), liczba(q3 - q1)]
        if len(baza):
            s = waga * np.median(baza) / med
            lo, hi = przedzial(baza, x, waga)
            w += [liczba(s), f"{liczba(lo)}--{liczba(hi)}"]
        else:
            s = np.nan
            w += ["--", "--"]
        if efekt:
            w.append(liczba(s / p))
        if e.skalowanie == "silne":
            w.append(liczba((1 / s - 1 / p) / (1 - 1 / p)) if p > 1 else "--")
        calosc = pasuje(df, k)
        w += [liczba(calosc[calosc.metryka == d].wartosc.median()) for d in e.dodatkowe]
        wiersze.append((tuple(float(k[r]) if k[r].isdigit() else k[r] for r in rozne), w))
    if e.id != "A01":
        wiersze.sort(key=lambda t: tuple((isinstance(v, str), v) for v in t[0]))
    return tabela(nag, [w for _, w in wiersze], "l" * len(rozne) + "r" * (len(nag) - len(rozne)))


def tabela_modelu(e, df):
    os_x = {"A05": ("piksele", lambda s: np.prod([int(v) for v in s.split(":")[1].split("x")]) / 1e6, "ms/Mpiksel"),
            "A06": ("klatki", lambda s: float(s.split(":")[2]), "ms/klatkę")}
    if e.id not in os_x:
        return ""
    _, x_z, jednostka = os_x[e.id]
    wiersze = []
    for metryka in ("t.petla", "wall_ms"):
        d = df[df.metryka == metryka]
        for konf, g in d.groupby(["device", "slots", "rle"], sort=False):
            med = g.groupby("seq").wartosc.median()
            x = np.array([x_z(s) for s in med.index], float)
            if len(set(x)) < 3:
                continue
            b, a = np.polyfit(x, med, 1)
            r2 = 1 - ((med - (a + b * x)) ** 2).sum() / ((med - med.mean()) ** 2).sum()
            blad = np.max(np.abs(a + b * x - med) / med) * 100
            wiersze.append([tex(" ".join(filter(None, konf))), NAGLOWKI[metryka], liczba(a), liczba(b),
                            f"{r2:.4f}".replace(".", "{,}"), liczba(blad)])
    if not wiersze:
        return ""
    return "\nModel liniowy $T=a+bx$ dopasowany do median (metoda najmniejszych kwadratów).\n" + tabela(
        ["wariant", "czas", "$a$ [ms]", f"$b$ [{jednostka}]", "$R^2$", r"maks. błąd [\%]"], wiersze, "llrrrr")


def tabela_profilu(e, df):
    if e.narzedzie == "ncu":
        kol = [m for m in NCU if m in set(df.metryka)]
        klucz = ["wariant", "seq", "jadra"] if e.id == "N04" else ["jadra"]
        wiersze = []
        for konf, g in df.groupby(klucz, sort=False):
            med = g.groupby("metryka").wartosc.median()
            wiersze.append([tex(" ".join(np.atleast_1d(konf)))] + [liczba(med.get(m, np.nan)) for m in kol])
        return tabela(["jądro"] + [NCU[m] for m in kol], wiersze)
    rozne = [k for k in KLUCZE if df[k].nunique() > 1]
    konfy = list(df.groupby(KLUCZE, sort=False).groups)
    opis = [tex(" ".join(filter(None, (f"{NAGLOWKI.get(k, k)}={v}" if v else "" for k, v in zip(KLUCZE, c) if k in rozne))))
            for c in konfy]
    med = df.groupby(KLUCZE + ["metryka"], sort=False).wartosc.median()
    metryki = list(dict.fromkeys(df.metryka))
    legenda = "\n".join(rf"\item[({i})] {o}" for i, o in enumerate(opis, 1))
    return rf"\begin{{description}}\itemsep0pt" + "\n" + legenda + "\n" + r"\end{description}" + "\n" + tabela(
        ["metryka"] + [f"({i})" for i in range(1, len(konfy) + 1)],
        [[tex(m)] + [liczba(med.get((*c, m), np.nan)) for c in konfy] for m in metryki])


def opis(e):
    klucze = [k for k in KLUCZE if any(k in c for c in e.konfiguracje)]
    param = "; ".join(f"{NAGLOWKI.get(k, k)}: " + ", ".join(dict.fromkeys(
        tex(" ".join(map(str, c[k])) if isinstance(c[k], list) else c[k]) for c in e.konfiguracje if k in c)) for k in klucze)
    skrypt = {"run": "run.py", "klaster": "klaster.py"}.get(e.narzedzie, "profil.py")
    return "\n".join([rf"\paragraph{{Cel.}} {e.cel}", rf"\paragraph{{Hipoteza.}} {e.hipoteza}",
                      rf"\paragraph{{Konfiguracja.}} {len(e.konfiguracje)} konfiguracji, {e.powtorzenia} powtórzeń. {param}.",
                      rf"Polecenie: \texttt{{python research/m4/{skrypt} {e.id}}}."]) + "\n"


SZKIELET = r"""\subsection{%(id)s. %(tytul)s}\label{sec:%(id)s}
\opis{%(id)s}
\paragraph{Wyniki.}
\wyniki{%(id)s}
\paragraph{Analiza.}
\doUzupelnienia{co wynika z liczb, czy hipoteza się potwierdziła, dlaczego, co mogło zaburzyć pomiar}
\paragraph{Wniosek.}
\doUzupelnienia{jedno zdanie i jego skutek dla projektu}
"""


def main():
    GEN.mkdir(parents=True, exist_ok=True)
    SEKCJE.mkdir(parents=True, exist_ok=True)
    stan, platforma = [], None
    for e in PLAN:
        (GEN / f"{e.id}_opis.tex").write_text(opis(e), encoding="utf-8")
        plik = SEKCJE / f"{e.id}.tex"
        if not plik.exists() and not PROBA:
            plik.write_text(SZKIELET % {"id": e.id, "tytul": e.tytul}, encoding="utf-8")
        s = sesja(e)
        if s is None:
            stan.append([e.id, e.tytul, e.narzedzie, "nie wykonano", "--"])
            (GEN / f"{e.id}.tex").unlink(missing_ok=True)
            continue
        d, meta, df = s
        platforma = platforma or meta
        tresc = tabela_pomiarow(e, df) + tabela_modelu(e, df) if e.narzedzie in ("run", "klaster") else tabela_profilu(e, df)
        uwagi = "; ".join(meta.get("uwagi", []))
        tresc += rf"\zrodlo{{{e.id}/{d.name}}}{{{meta['commit'][:7]}{' + zmiany lokalne' if meta['zmiany_src'] else ''}}}{{{tex(uwagi) or 'brak'}}}" + "\n"
        (GEN / f"{e.id}.tex").write_text(tresc, encoding="utf-8")
        stan.append([e.id, e.tytul, e.narzedzie, d.name[:8], meta["commit"][:7]])
    (GEN / "stan.tex").write_text(tabela(["ID", "eksperyment", "narzędzie", "sesja", "commit"], stan, "lllll"), encoding="utf-8")
    (GEN / "eksperymenty.tex").write_text("".join(rf"\input{{sekcje/{e.id}}}" + "\n" for e in PLAN), encoding="utf-8")
    if platforma:
        p = platforma
        (GEN / "platforma.tex").write_text(tabela(["element", "wartość"], [
            ["procesor", f"{tex(p['cpu'])}, {p['rdzenie'][0]} rdzeni, {p['rdzenie'][1]} wątków"], ["RAM", f"{p['ram_MB']} MB"],
            ["GPU (nazwa, sterownik, pamięć, PCIe gen., linie)", tex(p["gpu"])],
            ["plan zasilania", tex(p["plan_zasilania"].split("(")[-1].rstrip(")"))]], "ll"), encoding="utf-8")
    print(f"zapisano {GEN}; z wynikami: {sum(w[3] != 'nie wykonano' for w in stan)}/{len(PLAN)}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
