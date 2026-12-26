"""Wspolny styl wykresow (matplotlib) dla prezentacji: cienkie znaczniki, wyciszona siatka,
staly porzadek kolorow kategorii (paleta sprawdzona pod katem daltonizmu)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = C
TEXT, TEXT2, GRID, SURF = "#191919", "#666666", "#e6e6e6", "#ffffff"
GRAY = "#b3b3b3"

plt.rcParams.update({
    "figure.figsize": (8, 4.5),
    "figure.dpi": 100,
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
    "savefig.facecolor": SURF,
    "font.size": 10,
    "font.family": "DejaVu Sans",
    "axes.edgecolor": GRID,
    "axes.labelcolor": TEXT2,
    "axes.titlesize": 11,
    "axes.titleweight": "normal",
    "axes.titlecolor": TEXT,
    "axes.titlelocation": "left",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "xtick.color": TEXT2,
    "ytick.color": TEXT2,
    "xtick.major.size": 0,
    "ytick.major.size": 0,
    "lines.linewidth": 2,
    "lines.markersize": 6,
    "legend.frameon": False,
    "text.color": TEXT,
})


_pending = {}
NOTES = []  # (sciezka, opis) -> opis_wykresow.md; na samym wykresie nie ma podpisow

# Co pokazujemy na prezentacji (folder pokaz/, sledzony w git). Reszta trafia do dodatkowe/ (ciekawostki,
# poza repo, .gitignore). Zmiana podzialu = zmiana tej listy i ponowne uruchomienie skryptow.
MAIN = {
    # czesc A
    "porownanie_jakosci.mp4", "v3_blok_8x8.png", "01_wersje_czas.png", "02_wersje_etapy.png",
    "03_omp_skalowanie.png", "04_omp_etapy.png", "18_nsys_os_czasu.png", "19_etapy_ograniczenia.png", "20_sloty_podloga.png",
    "13_objetosc_danych.png", "17_przyspieszenia_wszystkie.png",
    # 05, 06, 11, 12 przeniesione do dodatkowe/ (13.12): 12 to model obalony przez Nsight (zastapiony 18)
    # czesci B i C
    "b2_me_gpu_jadra.png", "b3_me_jadro_a_reszta.png", "c1_klaster_kodery.png",
}


def group(name):
    return "pokaz" if name in MAIN else "dodatkowe"


def dest(path):
    """base/nazwa -> base/pokaz/nazwa albo base/dodatkowe/nazwa (tworzy folder)."""
    from pathlib import Path
    p = Path(path)
    d = p.parent / group(p.name)
    d.mkdir(parents=True, exist_ok=True)
    return d / p.name


def caption(fig, text):
    """Opis wykresu (zrodlo, metodyka, jak czytac). Nie trafia na rysunek, tylko do pliku z opisami."""
    _pending.setdefault(id(fig), []).append(text)


def save(fig, path, extra=""):
    path = dest(path)
    fig.savefig(path)
    txt = " ".join(_pending.pop(id(fig), []))
    if extra:
        txt = (txt + "\n\n" + extra).strip()
    NOTES.append((path, txt))
    plt.close(fig)
    print("zapisano", path)


def write_notes(base, header, conclusions=None):
    """Zapisuje base/pokaz/opis_wykresow.md i base/dodatkowe/opis_wykresow.md;
    conclusions: {nazwa_pliku: wniosek z liczbami}."""
    from pathlib import Path
    conclusions = conclusions or {}
    for g in ("pokaz", "dodatkowe"):
        md = Path(base) / g / "opis_wykresow.md"
        md.parent.mkdir(parents=True, exist_ok=True)
        title = "wykresy do pokazania" if g == "pokaz" else "ciekawostki (jeśli starczy czasu)"
        lines = [header.replace("\n", f" — {title}\n", 1), ""]
        for path, txt in sorted(NOTES, key=lambda t: Path(t[0]).name):
            p = Path(path)
            if group(p.name) != g:
                continue
            lines += [f"## {p.name}", "", f"![]({p.name})" if p.suffix == ".png" else f"[{p.name}]({p.name})", ""]
            if txt:
                lines += [txt, ""]
            if p.name in conclusions:
                lines += [f"Wniosek: {conclusions[p.name]}", ""]
        md.write_text("\n".join(lines), encoding="utf-8")
        print("zapisano", md)
