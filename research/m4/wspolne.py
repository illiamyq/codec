"""Wejscia, uruchamianie mycodec, pomiar zasobow procesu i metadane sesji (Windows)."""
import csv
import ctypes
import hashlib
import json
import os
import subprocess
import tempfile
import time
from ctypes import wintypes
from pathlib import Path

import numpy as np
import psutil

from plan import KLUCZE, PROBA

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
WEJSCIA = ROOT / "data" / "m4"
TMP = ROOT / "build" / "m4_tmp" / (str(os.getpid()) if PROBA else "")
DANE = ROOT / "build" / "m4_proba" if PROBA else HERE / "dane"
FOTO = Path(r"C:\Windows\Web\Screen\img102.jpg")
GOTOWE = {
    "testsrc:640x360:30": "testsrc_360p.rgb",
    "testsrc:1280x720:30": "testsrc_720p.rgb",
    "testsrc:1920x1080:30": "testsrc_1080p.rgb",
    "testsrc:3840x2160:30": "testsrc_2160p.rgb",
    "photo:1920x1080:30": "photo_pan_1080p.rgb",
}
FLAGI = {"device": "--device", "threads": "--threads", "slots": "--slots", "rle": "--rle", "restart": "--restart",
         "quality": "--quality", "radius": "--radius", "simd": "--simd", "kernel": "--kernel"}


class PamiecProcesu(ctypes.Structure):
    _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
        (n, ctypes.c_size_t) for n in ("PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
                                       "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage",
                                       "PagefileUsage", "PeakPagefileUsage")]


K32 = ctypes.WinDLL("kernel32", use_last_error=True)
K32.K32GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PamiecProcesu), wintypes.DWORD]
K32.GetProcessTimes.argtypes = [wintypes.HANDLE] + [ctypes.POINTER(wintypes.FILETIME)] * 4


def zasoby(proces):
    uchwyt = int(proces._handle)
    pam = PamiecProcesu()
    pam.cb = ctypes.sizeof(pam)
    czasy = [wintypes.FILETIME() for _ in range(4)]
    if not K32.K32GetProcessMemoryInfo(uchwyt, ctypes.byref(pam), pam.cb):
        raise ctypes.WinError(ctypes.get_last_error())
    if not K32.GetProcessTimes(uchwyt, *(ctypes.byref(c) for c in czasy)):
        raise ctypes.WinError(ctypes.get_last_error())
    cpu = sum((c.dwHighDateTime << 32 | c.dwLowDateTime) for c in czasy[2:]) / 1e4
    return cpu, pam.PeakWorkingSetSize / 1e6


def ffmpeg(*args):
    cel = Path(args[-1])
    czesc = cel.with_name(f"{cel.name}.{os.getpid()}.part")
    subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-y", *map(str, args[:-1]), str(czesc)], check=True)
    os.replace(czesc, cel)


def wejscie(nazwa):
    if nazwa in GOTOWE and (ROOT / "data" / GOTOWE[nazwa]).exists():
        return ROOT / "data" / GOTOWE[nazwa]
    zrodlo, rozmiar, klatki = nazwa.split(":")
    w, h = map(int, rozmiar.split("x"))
    WEJSCIA.mkdir(parents=True, exist_ok=True)
    rdzen = WEJSCIA / f"{zrodlo}_{rozmiar}_{klatki}"
    if zrodlo == "ruch":
        ref, curr = Path(f"{rdzen}_ref.y4m"), Path(f"{rdzen}_curr.y4m")
        if not curr.exists():
            src = ("-f", "lavfi", "-i", f"testsrc2=size={rozmiar}:rate=30")
            y4m = ("-frames:v", klatki, "-pix_fmt", "yuv420p", "-f", "yuv4mpegpipe")
            ffmpeg(*src, *y4m, ref)
            ffmpeg(*src, "-vf", "trim=start_frame=1,setpts=PTS-STARTPTS", *y4m, curr)
        return ref, curr
    plik = Path(f"{rdzen}.rgb")
    if plik.exists():
        return plik
    if zrodlo == "film":
        plik = WEJSCIA / f"testsrc_{rozmiar}_{klatki}.y4m"
        if not plik.exists():
            ffmpeg("-f", "lavfi", "-i", f"testsrc=size={rozmiar}:rate=30", "-frames:v", klatki, "-pix_fmt", "yuv420p",
                   "-f", "yuv4mpegpipe", plik)
        return plik
    raw = ("-frames:v", klatki, "-f", "rawvideo", "-pix_fmt", "rgb24", plik)
    if zrodlo == "testsrc":
        ffmpeg("-f", "lavfi", "-i", f"testsrc=size={rozmiar}:rate=30", *raw)
    elif zrodlo == "photo":
        ffmpeg("-loop", "1", "-framerate", "30", "-i", FOTO, "-vf",
               f"scale=3200:-2,crop={w}:{h}:x='600+t*120':y=500", *raw)
    elif zrodlo == "szum":
        rng = np.random.default_rng(0)
        czesc = plik.with_name(f"{plik.name}.{os.getpid()}.part")
        with open(czesc, "wb") as f:
            for _ in range(int(klatki)):
                f.write(rng.bytes(w * h * 3))
        os.replace(czesc, plik)
    else:
        raise ValueError(f"nieznane zrodlo: {zrodlo}")
    return plik


def exe(konf, profil=False):
    wariant = konf.get("wariant", "final")
    if wariant != "final":
        p = ROOT / "build-warianty" / wariant / "build" / "Release" / "mycodec.exe"
    else:
        p = ROOT / ("build-prof" if profil else "build") / "Release" / "mycodec.exe"
    if not p.exists():
        raise FileNotFoundError(f"{p} (uruchom research/m4/zbuduj.ps1)")
    return p


def polecenie(konf, stat, wynik, profil=False):
    program = exe(konf, profil)
    flagi = [x for k, f in FLAGI.items() if konf.get(k) is not None for x in (f, str(konf[k]))]
    we = wejscie(konf["seq"])
    if konf.get("tryb") == "me":
        return [str(program), "me", *flagi, "--json", str(stat), str(we[0]), str(we[1]), str(wynik)]
    bez = konf.get("wariant") in ("krok-openmp", "v4-gpu-podstawy") or konf["seq"].startswith("film:")
    preload = [] if bez else ["--preload"]
    return [str(program), "encode", "--mode", "intra", *flagi, *preload, "--size", konf["seq"].split(":")[1],
            "--fps", "30", "--json", str(stat), str(we), str(wynik)]


def uruchom(konf):
    TMP.mkdir(parents=True, exist_ok=True)
    stat, wynik = TMP / "stat.json", TMP / "wynik.bin"
    cli = polecenie(konf, stat, wynik)
    ja = psutil.Process()
    maska = ja.cpu_affinity()
    try:
        if konf.get("maska"):
            ja.cpu_affinity(konf["maska"])
        with tempfile.TemporaryFile() as log:
            t0 = time.perf_counter()
            p = subprocess.Popen(cli, stdout=log, stderr=log)
            kod = p.wait()
            wall = (time.perf_counter() - t0) * 1e3
            log.seek(0)
            komunikat = log.read().decode(errors="replace")
    finally:
        ja.cpu_affinity(maska)
    if kod != 0:
        raise RuntimeError(f"{' '.join(cli)}\n{komunikat}")
    cpu, rss = zasoby(p)
    etapy = json.loads(stat.read_text(encoding="utf-8"))
    m = {f"t.{e['etap']}": e["czas_ms"] for e in etapy}
    m.update({f"b.{e['etap']}": e["bajty"] for e in etapy if "bajty" in e})
    m["t.petla"] = m.get("t.calosc", sum(e["czas_ms"] for e in etapy))
    m.update(wall_ms=wall, cpu_ms=cpu, rdzenie_zajete=cpu / wall, rss_szczyt_MB=rss, plik_B=wynik.stat().st_size)
    return m, wynik


def skrot(plik):
    h = hashlib.sha256()
    with open(plik, "rb") as f:
        while blok := f.read(1 << 20):
            h.update(blok)
    return h.hexdigest()


def tekst(cmd):
    return subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT).stdout.strip()


def stan():
    pola = "temperature.gpu,clocks.sm,clocks.mem,power.draw,utilization.gpu,memory.used,clocks_event_reasons.active"
    g = tekst(["nvidia-smi", f"--query-gpu={pola}", "--format=csv,noheader,nounits"])
    b = psutil.sensors_battery()
    return {"czas": time.strftime("%Y-%m-%d %H:%M:%S"), "gpu": dict(zip(pola.split(","), g.split(", "))),
            "zasilacz": b.power_plugged if b else True, "bateria_proc": b.percent if b else None,
            "ram_wolny_MB": round(psutil.virtual_memory().available / 1e6), "cpu_proc": psutil.cpu_percent(0.3)}


def metadane(e, konfiguracje, powtorzenia, profil=False):
    programy = sorted({exe(k, profil) for k in konfiguracje})
    return {
        "eksperyment": e.id, "tytul": e.tytul, "powtorzenia": powtorzenia, "konfiguracje": konfiguracje,
        "commit": tekst(["git", "rev-parse", "HEAD"]),
        "zmiany_src": tekst(["git", "status", "--porcelain", "--", "src", "CMakeLists.txt", "cluster"]).splitlines(),
        "programy": {str(p.relative_to(ROOT)): skrot(p) for p in programy},
        "cpu": tekst(["powershell", "-NoProfile", "-c", "(Get-CimInstance Win32_Processor).Name"]),
        "rdzenie": [psutil.cpu_count(False), psutil.cpu_count()],
        "ram_MB": round(psutil.virtual_memory().total / 1e6),
        "gpu": tekst(["nvidia-smi", "--query-gpu=name,driver_version,memory.total,pcie.link.gen.max,pcie.link.width.current",
                      "--format=csv,noheader"]),
        "plan_zasilania": tekst(["powershell", "-NoProfile", "-c", "powercfg /getactivescheme"]),
        "stan_przed": stan(),
    }


def sprawdz_maszyne(s, wymus):
    uwagi = []
    if not s["zasilacz"]:
        uwagi.append("laptop na baterii")
    if s["cpu_proc"] > 15:
        uwagi.append(f"CPU zajete w {s['cpu_proc']:.0f}% przez inne programy")
    if int(s["gpu"].get("utilization.gpu", "0")) > 15:
        uwagi.append(f"GPU zajete w {s['gpu']['utilization.gpu']}%")
    if s["ram_wolny_MB"] < 2000:
        uwagi.append(f"tylko {s['ram_wolny_MB']} MB wolnej pamieci")
    if uwagi and not (wymus or PROBA):
        raise SystemExit("Pomiar wstrzymany: " + "; ".join(uwagi) + ". Usun przyczyne albo dodaj --wymus.")
    return uwagi


class Sesja:
    def __init__(self, e, meta, katalog):
        self.dir = Path(katalog) / e.id / time.strftime("%Y%m%d-%H%M%S")
        self.dir.mkdir(parents=True)
        self.meta = meta
        self.plik = open(self.dir / "pomiary.csv", "w", newline="", encoding="utf-8")
        self.csv = csv.writer(self.plik)
        self.csv.writerow(KLUCZE + ["rep", "kolejnosc", "metryka", "wartosc"])
        self.zapisz_meta()

    @classmethod
    def wznow(cls, e, katalog):
        s = cls.__new__(cls)
        s.dir = sorted((Path(katalog) / e.id).glob("*/meta.json"))[-1].parent
        s.meta = json.loads((s.dir / "meta.json").read_text(encoding="utf-8"))
        if s.meta.get("ukonczony"):
            raise SystemExit(f"{s.dir}: sesja jest juz ukonczona")
        s.plik = open(s.dir / "pomiary.csv", "a", newline="", encoding="utf-8")
        s.csv = csv.writer(s.plik)
        return s

    def dodaj(self, konf, rep, kolejnosc, metryki):
        klucz = ["final" if k == "wariant" and k not in konf else
                 "encode" if k == "tryb" and k not in konf else
                 " ".join(map(str, konf[k])) if k == "maska" and konf.get(k) else konf.get(k, "") for k in KLUCZE]
        self.csv.writerows(klucz + [rep, kolejnosc, m, w] for m, w in metryki.items())
        self.plik.flush()

    def zapisz_meta(self):
        (self.dir / "meta.json").write_text(json.dumps(self.meta, ensure_ascii=False, indent=1), encoding="utf-8")

    def koniec(self):
        self.plik.close()
        self.meta["stan_po"] = stan()
        self.meta["ukonczony"] = True
        self.zapisz_meta()
        print(f"zapisano {self.dir}")
