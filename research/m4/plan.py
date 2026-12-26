"""Rejestr eksperymentow Milestone 4: jedno zrodlo konfiguracji dla run.py, profil.py, klaster.py i dokument.py."""
import os
from dataclasses import dataclass, field

HD, FHD, QHD, UHD, UHD8 = "1280x720", "1920x1080", "2560x1440", "3840x2160", "7680x4320"
ROZMIARY = ["640x360", HD, FHD, QHD, UHD]
WATKI = [1, 2, 3, 4, 6, 8, 10, 12, 14, 16]
RDZENIE_FIZYCZNE = [0, 2, 4, 6, 8, 10, 12, 14]


def seq(rozmiar=FHD, klatki=30, zrodlo="testsrc"):
    return f"{zrodlo}:{rozmiar}:{klatki}"


@dataclass
class Eksperyment:
    id: str
    czesc: str
    narzedzie: str
    tytul: str
    cel: str
    hipoteza: str
    konfiguracje: list
    metryka: str = "t.petla"
    baza: dict = field(default_factory=dict)
    grupa: tuple = ()
    dodatkowe: tuple = ("wall_ms", "rdzenie_zajete", "rss_szczyt_MB")
    skalowanie: str = ""
    powtorzenia: int = 10


CPU = dict(device="cpu")
OMP = dict(device="omp", threads=16)
CUDA1 = dict(device="cuda", slots=1, rle="cpu")
KONCOWY = dict(device="cuda", slots=3, rle="cpu")
RLE_GPU = dict(device="cuda", slots=3, rle="gpu")

PLAN = [
    Eksperyment(
        "A01", "A", "run", "Kolejne wersje kodera",
        "Porównać wariant końcowy z wybranymi wcześniejszymi (tagi git) na tej samej maszynie i tym samym wejściu.",
        "Największy skok daje przejście na GPU i nakładanie pracy GPU z CPU (v5); samo szybsze jądro DCT (v6) "
        "i RLE na GPU (v7) nie skracają całości.",
        [dict(wariant="final", seq=seq(), **CPU),
         dict(wariant="krok-openmp", seq=seq(), **OMP),
         dict(wariant="v4-gpu-podstawy", seq=seq(), device="cuda"),
         dict(wariant="v5-gpu-potok", seq=seq(), device="cuda", slots=1),
         dict(wariant="v5-gpu-potok", seq=seq(), device="cuda", slots=3),
         dict(wariant="v6-gpu-dct-shared", seq=seq(), device="cuda", slots=3),
         dict(wariant="final", seq=seq(), **OMP),
         dict(wariant="final", seq=seq(), **RLE_GPU),
         dict(wariant="final", seq=seq(), **KONCOWY)],
        baza=CPU),
    Eksperyment(
        "A02", "A", "run", "Silne skalowanie OpenMP",
        "Zmierzyć przyspieszenie i efektywność dla stałego rozmiaru problemu przy 1--16 wątkach i trzech rozdzielczościach.",
        "Przyspieszenie nasyca się w okolicy 8 rdzeni fizycznych; frakcja Karpa--Flatta rośnie z liczbą wątków, "
        "czyli ogranicza pamięć i narzut, a nie tylko stała część sekwencyjna.",
        [dict(device="omp", threads=t, seq=seq(r)) for r in (HD, FHD, UHD) for t in WATKI],
        baza=dict(threads=1), grupa=("seq",), skalowanie="silne"),
    Eksperyment(
        "A03", "A", "run", "Słabe skalowanie OpenMP",
        "Sprawdzić, czy czas pozostaje stały, gdy praca na wątek jest stała (128 wierszy obrazu, czyli 8 wierszy MCU na wątek).",
        "Efektywność spada szybciej, niż wynika z prawa Gustafsona, bo etapy przepisujące bufory dzielą jedno pasmo RAM.",
        [dict(device="omp", threads=p, seq=seq(f"1920x{128 * p}")) for p in (1, 2, 4, 6, 8, 12, 16)],
        baza=dict(threads=1), skalowanie="slabe"),
    Eksperyment(
        "A04", "A", "run", "Rdzenie fizyczne a SMT",
        "Oddzielić wpływ liczby rdzeni fizycznych od wątków SMT przez maskę powinowactwa procesu.",
        "8 wątków na 8 rdzeniach jest wyraźnie szybsze niż 8 wątków na 4 rdzeniach z SMT; drugi wątek rdzenia daje mało, "
        "bo etapy obliczeniowe zajmują te same jednostki zmiennoprzecinkowe.",
        [dict(device="omp", threads=t, maska=m, seq=seq()) for t, m in (
            (1, [0]), (4, RDZENIE_FIZYCZNE[:4]), (8, list(range(8))), (8, RDZENIE_FIZYCZNE), (16, list(range(16))))],
        baza=dict(threads=1), skalowanie="silne"),
    Eksperyment(
        "A05", "A", "run", "Rozmiar problemu a rodzaj jednostki obliczeniowej",
        "Zmierzyć czas pętli i całego procesu od 360p do 4K dla CPU, OpenMP i CUDA; dopasować model $T=a+bN$.",
        "Czas pętli rośnie liniowo z liczbą pikseli. Dla całego procesu istnieje rozmiar, poniżej którego OpenMP wygrywa "
        "z CUDA przez stały koszt utworzenia kontekstu.",
        [dict(seq=seq(r), **k) for r in ROZMIARY for k in (CPU, OMP, CUDA1, KONCOWY, RLE_GPU)],
        baza=CPU, grupa=("seq",)),
    Eksperyment(
        "A06", "A", "run", "Liczba klatek i amortyzacja startu",
        "Rozdzielić stały koszt uruchomienia od kosztu na klatkę: $T_{proc}(F)=T_{start}+F\\,t_{kl}$.",
        "Czas procesu jest liniowy względem liczby klatek; start CUDA zwraca się dopiero od kilkunastu klatek 1080p.",
        [dict(seq=seq(FHD, f), **k) for f in (1, 5, 10, 30, 60, 120) for k in (OMP, KONCOWY)],
        metryka="wall_ms", baza=OMP, grupa=("seq",), dodatkowe=("t.petla", "rss_szczyt_MB")),
    Eksperyment(
        "A07", "A", "run", "Głębokość potoku CUDA",
        "Zmierzyć, ile daje kolejna klatka w locie i ile kosztuje w pamięci przypiętej i pamięci karty.",
        "Druga klatka skraca czas, bo nakłada GPU na CPU; kolejne tylko zajmują pamięć, która rośnie liniowo z liczbą slotów.",
        [dict(device="cuda", slots=s, rle=r, seq=seq()) for r in ("cpu", "gpu") for s in range(1, 9)],
        baza=dict(slots=1), grupa=("rle",)),
    Eksperyment(
        "A08", "A", "run", "Wątki CPU wspierające GPU",
        "Sprawdzić, ilu rdzeni CPU potrzebuje potok CUDA, żeby entropia nie wstrzymywała karty.",
        "Po kilku wątkach czas przestaje spadać, bo ogranicza kolejka operacji na karcie.",
        [dict(device="cuda", slots=3, rle=r, threads=t, seq=seq()) for r in ("cpu", "gpu") for t in (1, 2, 4, 6, 8, 12, 16)],
        baza=dict(threads=1), grupa=("rle",)),
    Eksperyment(
        "A09", "A", "run", "Ziarnistość równoległości entropii (restart interval)",
        "Zmierzyć kompromis między liczbą niezależnych segmentów a rozmiarem pliku.",
        "Od kilkudziesięciu segmentów czas Huffmana jest prawie stały, a rozmiar pliku rośnie wraz z liczbą znaczników RST.",
        [dict(seq=seq(zrodlo="photo"), restart=r, **OMP) for r in (0, 4080, 1920, 960, 480, 240, 120, 60, 30, 8, 1)],
        metryka="t.huffman", baza=dict(restart=0), dodatkowe=("t.petla", "plik_B")),
    Eksperyment(
        "A10", "A", "run", "Zależność od treści i przypadek pesymistyczny",
        "Skonfrontować analizę najgorszego przypadku z pomiarem: szum losowy przy jakości 100 wobec treści syntetycznej i zdjęcia.",
        "Etapy blokowe trwają tyle samo dla każdej treści, a RLE, Huffman i zapis rosną wraz z liczbą niezerowych współczynników.",
        [dict(seq=seq(zrodlo=z), quality=q, **k) for z in ("testsrc", "photo", "szum") for q in (50, 90, 100)
         for k in (OMP, KONCOWY)],
        baza=dict(seq=seq(), quality=90), grupa=("device",), dodatkowe=("t.rle", "t.huffman", "plik_B")),
    Eksperyment(
        "N01", "A", "nsys", "Oś czasu potoku w Nsight Systems",
        "Zmierzyć nakładanie kopii, jąder i pracy CPU, przepustowość PCIe i bezczynność karty.",
        "Przy trzech slotach karta wykonuje kopie i jądra po kolei; zysk potoku pochodzi z nakładania karty z entropią na CPU.",
        [dict(seq=seq(), **CUDA1), dict(seq=seq(), **KONCOWY), dict(seq=seq(), **RLE_GPU),
         dict(seq=seq(), threads=1, **KONCOWY), dict(seq=seq(UHD), **KONCOWY)],
        powtorzenia=5),
    Eksperyment(
        "N02", "A", "nsys-pamiec", "Zużycie pamięci karty i pamięci przypiętej",
        "Zmierzyć szczyt alokacji w zależności od rozdzielczości i liczby slotów i porównać z modelem $\\Theta(kN)$.",
        "Pomiar zgadza się z sumą buforów w konstruktorze \\texttt{GpuPipeline}; RLE na GPU wielokrotnie zwiększa zużycie.",
        [dict(device="cuda", slots=s, rle=r, seq=seq(z)) for z in (FHD, UHD) for r in ("cpu", "gpu") for s in (1, 3, 8)],
        powtorzenia=1),
    Eksperyment(
        "N03", "A", "ncu", "Jądra kodera w Nsight Compute",
        "Dla każdego jądra ustalić, czy ogranicza je pamięć, obliczenia czy za mała liczba wątków.",
        "Kwantyzacja, zigzag i podział na bloki są ograniczone pamięcią; DPCM zajmuje ułamek karty, bo ma jeden wątek na segment.",
        [dict(seq=seq(), slots=1, device="cuda", rle="gpu")], powtorzenia=5),
    Eksperyment(
        "N04", "A", "ncu", "DCT: pamięć globalna a współdzielona",
        "Wyjaśnić licznikami sprzętowymi, skąd bierze się różnica czasu jądra między v5 i v6.",
        "Wersja v5 czyta blok z wielu sektorów na żądanie; v6 ładuje go kolejnymi adresami i liczy w pamięci współdzielonej.",
        [dict(wariant="v5-gpu-potok", seq=seq(), device="cuda", slots=1, jadra="k_dct"),
         dict(wariant="v6-gpu-dct-shared", seq=seq(), device="cuda", slots=1, jadra="k_dct_shared")], powtorzenia=5),
    Eksperyment(
        "N05", "B", "ncu", "Jądra estymacji ruchu w Nsight Compute",
        "Porównać trzy jądra pełnego przeszukiwania pod względem obciążenia jednostek i pamięci.",
        "Wersje z pamięcią współdzieloną przenoszą ograniczenie z pamięci na jednostki obliczeniowe.",
        [dict(tryb="me", device="cuda", kernel=k, radius=16, seq=seq(FHD, 3, "ruch")) for k in ("global", "shared", "vsad")],
        powtorzenia=2),
    Eksperyment(
        "B01", "B", "run", "Estymacja ruchu: SIMD i wątki",
        "Zmierzyć przyspieszenie pełnego przeszukiwania od instrukcji wektorowych i od wątków.",
        "SIMD i wątki mnożą się do liczby rdzeni fizycznych; dalej ogranicza współdzielenie jednostek wektorowych.",
        [dict(tryb="me", device="omp", threads=t, simd=s, radius=16, seq=seq(FHD, 10, "ruch"))
         for s in ("scalar", "avx2") for t in (1, 2, 4, 8, 12, 16)],
        metryka="t.full_search", baza=dict(threads=1), grupa=("simd",), dodatkowe=("t.petla", "rdzenie_zajete"),
        skalowanie="silne", powtorzenia=5),
    Eksperyment(
        "B02", "B", "run", "Estymacja ruchu: promień, rozdzielczość i jądro GPU",
        "Zmierzyć wpływ rozmiaru problemu $N(2r+1)^2$ na czas dla CPU i trzech jąder GPU.",
        "Czas przeszukiwania rośnie jak $(2r+1)^2$; przy małym promieniu na GPU dominują kopie i przygotowanie danych.",
        [dict(tryb="me", radius=r, seq=seq(z, 10, "ruch"), **k) for z in (HD, FHD) for r in (8, 16, 32)
         for k in (dict(device="omp", threads=16, simd="avx2"), *(dict(device="cuda", kernel=j) for j in ("global", "shared", "vsad")))],
        metryka="t.full_search", baza=dict(device="omp"), grupa=("seq", "radius"), dodatkowe=("t.petla", "t.h2d"),
        powtorzenia=5),
    Eksperyment(
        "C01", "C", "klaster", "Skalowanie klastra: liczba węzłów",
        "Zmierzyć czas wykonania partii GOP-ów dla 1--8 workerów, po jednym rdzeniu na worker.",
        "Do 8 rdzeni fizycznych przyspieszenie jest bliskie liniowemu, a stratę powodują start procesu, cięcie wejścia i najdłuższe zadanie.",
        [dict(workery=w, gop=10, device="cpu", wejscie="fs", seq=seq(FHD, 160)) for w in (1, 2, 4, 6, 8)],
        metryka="makespan_ms", baza=dict(workery=1), dodatkowe=("zajetosc_workerow", "narzut_na_zadanie_ms"),
        skalowanie="silne", powtorzenia=5),
    Eksperyment(
        "C02", "C", "klaster", "Klaster: długość GOP, urządzenie i transfer wejścia",
        "Zmierzyć, jak ziarnistość zadań, start CUDA i pobieranie wejścia przez HTTP wpływają na czas partii.",
        "Krótkie GOP-y przegrywają przez koszt startu na zadanie, najmocniej na CUDA; HTTP dodaje koszt proporcjonalny do bajtów.",
        [dict(workery=2, gop=g, device=d, wejscie=w, seq=seq(FHD, 160)) for g in (5, 20, 80) for d in ("cpu", "cuda")
         for w in ("fs", "http")],
        metryka="makespan_ms", baza=dict(gop=20), grupa=("device", "wejscie"),
        dodatkowe=("zajetosc_workerow", "narzut_na_zadanie_ms", "transfer_MBps"), powtorzenia=5),
    Eksperyment(
        "A11", "A", "run", "Rozdzielczość do 8K",
        "Sprawdzić, czy przyspieszenie i czas na piksel utrzymują się do 8K: po 10 klatek, czytanych bez wczytywania całości do RAM.",
        "CUDA utrzymuje czas na piksel do 8K, a przyspieszenie OpenMP dalej spada, bo bufory są coraz większe od pamięci L3.",
        [dict(seq=seq(r, 10, "film"), **k) for r in (HD, FHD, UHD, UHD8) for k in (CPU, OMP, KONCOWY)],
        baza=CPU, grupa=("seq",), dodatkowe=("t.wczytanie", "wall_ms", "rss_szczyt_MB"), powtorzenia=5),
    Eksperyment(
        "A12", "A", "run", "Długość filmu do 60 s, czytanie z dysku",
        "Zmierzyć czas całego procesu i pamięć dla filmu 1080p od 1 do 60 s, czytanego klatka po klatce bez wczytywania do RAM.",
        "Czas rośnie liniowo z długością, a pamięć jest stała. Przy długim filmie CUDA ogranicza czytanie wejścia, a nie karta.",
        [dict(seq=seq(FHD, f, "film"), **k) for f in (30, 300, 900, 1800) for k in (OMP, KONCOWY)],
        metryka="wall_ms", baza=OMP, grupa=("seq",), dodatkowe=("t.petla", "t.wczytanie", "rss_szczyt_MB"), powtorzenia=3),
    Eksperyment(
        "C03", "C", "klaster", "Słabe skalowanie klastra",
        "Sprawdzić, czy czas partii pozostaje stały, gdy liczba klatek rośnie razem z liczbą workerów (40 klatek 1080p na worker).",
        "Efektywność spada podobnie jak w C01, bo workery na jednej maszynie dzielą RAM; cięcie wejścia rośnie liniowo z liczbą klatek.",
        [dict(workery=w, gop=10, device="cpu", wejscie="fs", seq=seq(FHD, 40 * w)) for w in (1, 2, 4, 8)],
        metryka="makespan_ms", baza=dict(workery=1), dodatkowe=("ciecie_ms", "zajetosc_workerow", "petla_na_zadanie_ms"),
        skalowanie="slabe", powtorzenia=3),
    Eksperyment(
        "C04", "C", "klaster", "Cały system: podział maszyny między workery",
        "Znaleźć najlepszy podział tej samej maszyny na workery i wątki oraz sprawdzić, ile procesów CUDA opłaca się na jednej karcie.",
        "Podział 8 rdzeni na workery i wątki prawie nie zmienia czasu, bo ogranicza RAM. Drugi worker CUDA przyspiesza, trzeci już nie.",
        [*(dict(workery=w, threads=8 // w, gop=40, device="omp", wejscie="fs", seq=seq(FHD, 320)) for w in (1, 2, 4)),
         dict(workery=8, gop=40, device="cpu", wejscie="fs", seq=seq(FHD, 320)),
         *(dict(workery=w, gop=40, device="cuda", wejscie="fs", seq=seq(FHD, 320)) for w in (1, 2, 3))],
        metryka="makespan_ms", baza=dict(workery=1, device="omp"), dodatkowe=("zajetosc_workerow", "petla_na_zadanie_ms"), powtorzenia=3),
    Eksperyment(
        "C05", "C", "klaster", "Cały system: długość filmu",
        "Zmierzyć czas partii i cięcia wejścia dla filmu 1080p o długości 160, 300 i 900 klatek (do 30 s).",
        "Czas partii rośnie liniowo z długością filmu, a sekwencyjne cięcie wejścia zajmuje coraz większą część całości na CUDA.",
        [dict(workery=w, gop=20, device=d, wejscie="fs", seq=seq(FHD, f)) for f in (160, 300, 900) for w, d in ((8, "cpu"), (2, "cuda"))],
        metryka="makespan_ms", baza=dict(device="cpu"), grupa=("seq",), dodatkowe=("ciecie_ms", "zajetosc_workerow"), powtorzenia=3),
    Eksperyment(
        "C06", "C", "klaster", "Klaster w 4K",
        "Sprawdzić skalowanie klastra dla klatki 4 razy większej niż w C01 (60 klatek 4K). Najwyżej 3 workery, żeby zmieścić się w 8 GB RAM.",
        "Przyspieszenie jest mniejsze niż w 1080p, bo klatka 4K jeszcze mocniej obciąża wspólny RAM.",
        [dict(workery=w, gop=10, device="cpu", wejscie="fs", seq=seq(UHD, 60)) for w in (1, 2, 3)],
        metryka="makespan_ms", baza=dict(workery=1), dodatkowe=("zajetosc_workerow", "petla_na_zadanie_ms"),
        skalowanie="silne", powtorzenia=3),
]

PROBA = bool(os.environ.get("M4_PROBA"))
if PROBA:
    for e in PLAN:
        e.powtorzenia = 0 if e.narzedzie == "klaster" else 1
        e.konfiguracje = [{**k, "seq": f"{k['seq'].split(':')[0]}:640x360:{40 if 'workery' in k else 10}"} for k in e.konfiguracje]
        e.konfiguracje = [k for i, k in enumerate(e.konfiguracje) if k not in e.konfiguracje[:i]]
        if e.narzedzie == "klaster":
            e.konfiguracje = e.konfiguracje[::len(e.konfiguracje) // 2]
        if "seq" in e.baza:
            e.baza = {**e.baza, "seq": "testsrc:640x360:10"}

EKSPERYMENTY = {e.id: e for e in PLAN}
KLUCZE = ["wariant", "tryb", "device", "seq", "threads", "maska", "slots", "rle", "restart", "quality",
          "radius", "simd", "kernel", "jadra", "workery", "gop", "wejscie"]
