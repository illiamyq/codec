"""Skalowanie klastra (C01, C02): Redis w kontenerze, koordynator i N workerow na tej maszynie.

python research/m4/klaster.py C01 [--powt N] [--limit S]   po S sekundach konczy, zostawiajac sesje do wznowienia
python research/m4/klaster.py C01 --wznow [--limit S]      kontynuuje ostatnia nieukonczona sesje
Kazdy worker CPU dostaje jeden rdzen fizyczny (maska powinowactwa), wiec udaje osobny jednordzeniowy wezel.
Redis (port 6390) i API (port 8390) sluchaja tylko na 127.0.0.1 i sa usuwane po pomiarze.
"""
import argparse
import functools
import http.server
import json
import os
import random
import shutil
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

import httpx
import psutil

from plan import EKSPERYMENTY, PROBA, RDZENIE_FIZYCZNE
from wspolne import DANE, ROOT, TMP, Sesja, exe, metadane, skrot, sprawdz_maszyne, stan, wejscie

sys.path.insert(0, str(ROOT / "cluster"))
from mycodec_cluster.gop_jobs import split_y4m_sequence  # noqa: E402

REDIS, API, PLIKI = 6390, 8390, 8391
MIN_RAM_MB = 500
KONTENER = "mycodec-m4-redis"


class CichySerwer(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass


def film(nazwa):
    return wejscie("film:" + nazwa.split(":", 1)[1])


def czekaj(warunek, opis, limit=30):
    koniec = time.monotonic() + limit
    while time.monotonic() < koniec:
        try:
            if warunek():
                return
        except (httpx.HTTPError, OSError):
            pass
        time.sleep(0.1)
    raise SystemExit(f"przekroczono czas: {opis}")


def redis_start():
    p = subprocess.run(["docker", "run", "--rm", "-d", "--name", KONTENER, "-p", f"127.0.0.1:{REDIS}:6379", "redis:7-alpine"],
                       capture_output=True, text=True)
    if p.returncode != 0 and PROBA:
        from fakeredis import TcpFakeServer
        print("proba: Docker nie dziala, uzywam fakeredis")
        serwer = TcpFakeServer(("127.0.0.1", REDIS))
        serwer.handle_error = lambda *_: None
        serwer.daemon_threads = True
        threading.Thread(target=serwer.serve_forever, daemon=True).start()
        return
    if p.returncode != 0:
        raise SystemExit(f"Redis nie wystartowal (czy Docker Desktop dziala?): {p.stderr.strip()}")
    czekaj(lambda: subprocess.run(["docker", "exec", KONTENER, "redis-cli", "ping"], capture_output=True,
                                  text=True).stdout.strip() == "PONG", "start Redis")


class Klaster:
    def __init__(self, workery, device, watki, wyjscie):
        env = {**os.environ, "REDIS_URL": f"redis://127.0.0.1:{REDIS}/0", "PYTHONPATH": str(ROOT / "cluster"),
               "MYCODEC_SCHEDULER": "lpt", "MYCODEC_DISPATCH_BATCH_SIZE": "256"}
        cichy = dict(env=env, cwd=ROOT / "cluster", stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.procesy = [subprocess.Popen([sys.executable, "-m", "uvicorn", "mycodec_cluster.app:app", "--host", "127.0.0.1",
                                          "--port", str(API), "--log-level", "warning"], **cichy)]
        ja = psutil.Process()
        maska = ja.cpu_affinity()
        for i in range(workery):
            if device != "cuda":
                ja.cpu_affinity([RDZENIE_FIZYCZNE[(i * watki + j) % len(RDZENIE_FIZYCZNE)] for j in range(watki)])
            self.procesy.append(subprocess.Popen(
                [sys.executable, "-m", "mycodec_cluster.worker", "--id", f"w{i}-{time.time_ns()}", "--capabilities", "intra",
                 "--codec-path", str(exe({})), "--output-dir", str(wyjscie)], **cichy))
        ja.cpu_affinity(maska)
        self.http = httpx.Client(base_url=f"http://127.0.0.1:{API}", timeout=30)
        czekaj(lambda: len(self.http.get("/workers").json()) == workery, "rejestracja workerow")

    def zamknij(self):
        self.http.close()
        for p in self.procesy:
            p.terminate()
        for p in self.procesy:
            p.wait(timeout=10)


def partia(k, wspolny):
    wyjscie = wspolny / "wyniki"
    klaster = Klaster(k["workery"], k["device"], k.get("threads", 1), wyjscie)
    try:
        t0 = time.time()
        _, gopy = split_y4m_sequence(film(k["seq"]), wspolny, k["gop"])
        ciecie = (time.time() - t0) * 1e3
        w, h = map(int, k["seq"].split(":")[1].split("x"))
        zlecone = []
        t1 = time.time()
        for g in gopy:
            sciezka = str(g.input_path) if k["wejscie"] == "fs" else \
                f"http://127.0.0.1:{PLIKI}/{g.input_path.relative_to(wspolny).as_posix()}"
            r = klaster.http.post("/jobs", json=dict(kind="codec", work_units=g.frame_count * w * h, input_path=sciezka,
                                                     width=w, height=h, device=k["device"], threads=k.get("threads")))
            r.raise_for_status()
            zlecone.append(r.json()["job_id"])
        rekordy, czekajace = {}, set(zlecone)
        while czekajace:
            for j in sorted(czekajace):
                r = klaster.http.get(f"/jobs/{j}").json()
                if r["status"] == "failed":
                    raise SystemExit(f"zadanie {j}: {r.get('error')}")
                if r["status"] == "completed":
                    rekordy[j] = r
                    czekajace.discard(j)
            time.sleep(0.05)
    finally:
        klaster.zamknij()
    makespan = (max(float(r["updated_at"]) for r in rekordy.values()) - t1) * 1e3
    czasy = [float(r["duration_seconds"]) * 1e3 for r in rekordy.values()]
    wyniki = [json.loads(r["result"]) for r in rekordy.values()]
    petle = [next(e["czas_ms"] for e in x["stage_timings"] if e["etap"] == "calosc") for x in wyniki]
    na_workera = {}
    for r, c in zip(rekordy.values(), czasy):
        na_workera[r["worker_id"]] = na_workera.get(r["worker_id"], 0) + c
    starty = sorted(float(r["started_at"]) - t1 for r in rekordy.values())
    m = {"makespan_ms": makespan, "start_pierwszego_ms": starty[0] * 1e3, "ciecie_ms": ciecie, "zadania": len(zlecone), "praca_workerow_ms": sum(czasy),
         "zajetosc_workerow": sum(czasy) / (makespan * k["workery"]), "najdluzszy_worker_ms": max(na_workera.values()),
         "narzut_na_zadanie_ms": statistics.median(c - p for c, p in zip(czasy, petle)),
         "petla_na_zadanie_ms": statistics.median(petle)}
    transfer = [x["input_transfer_seconds"] for x in wyniki if "input_transfer_seconds" in x]
    if transfer:
        bajty = sum(g.input_path.stat().st_size for g in gopy)
        m["transfer_MBps"] = bajty / 1e6 / sum(transfer)
        m["transfer_ms"] = sum(transfer) * 1e3
    odcisk = [skrot(json.loads(rekordy[j]["result"])["output_path"]) for j in zlecone]
    return m, odcisk


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("id")
    ap.add_argument("--powt", type=int)
    ap.add_argument("--wymus", action="store_true")
    ap.add_argument("--dane", default=DANE, type=Path)
    ap.add_argument("--limit", type=float, default=float("inf"))
    ap.add_argument("--wznow", action="store_true")
    a = ap.parse_args()
    e = EKSPERYMENTY[a.id]
    if e.narzedzie != "klaster":
        raise SystemExit(f"{a.id}: uzyj run.py albo profil.py")
    for k in e.konfiguracje:
        film(k["seq"])
    start = time.monotonic()
    wspolny = TMP / "klaster"
    uwagi = sprawdz_maszyne(stan(), a.wymus)
    if a.wznow:
        s = Sesja.wznow(e, a.dane)
        s.meta["uwagi"] = list(dict.fromkeys([*s.meta["uwagi"], *uwagi]))
    else:
        s = Sesja(e, {**metadane(e, e.konfiguracje, a.powt or e.powtorzenia), "uwagi": uwagi, "ziarno": 0,
                      "partie": 0, "wzorce": {}}, a.dane)
    powt, wzorce = s.meta["powtorzenia"], s.meta["wzorce"]
    redis_start()
    los = random.Random(0)
    try:
        for rep in range(powt + 1):
            for n, k in enumerate(los.sample(e.konfiguracje, len(e.konfiguracje))):
                if rep * len(e.konfiguracje) + n < s.meta["partie"]:
                    continue
                ram = psutil.virtual_memory().available / 1e6
                if time.monotonic() - start > a.limit or ram < MIN_RAM_MB:
                    s.zapisz_meta()
                    print(f"{e.id}: {'za malo RAM' if ram < MIN_RAM_MB else 'limit czasu'} po {s.meta['partie']} partiach, dalej: --wznow")
                    sys.exit(3)
                shutil.rmtree(wspolny, ignore_errors=True)
                wspolny.mkdir(parents=True)
                serwer = http.server.ThreadingHTTPServer(("127.0.0.1", PLIKI),
                                                         functools.partial(CichySerwer, directory=str(wspolny)))
                threading.Thread(target=serwer.serve_forever, daemon=True).start()
                try:
                    m, odcisk = partia(k, wspolny)
                finally:
                    serwer.shutdown()
                    serwer.server_close()
                if wzorce.setdefault(f"{k['seq']} {k['gop']}", odcisk) != odcisk:
                    raise SystemExit(f"wynik niezgodny bitowo: {k}")
                s.dodaj(k, rep, n, m)
                s.meta["partie"] += 1
                s.zapisz_meta()
                print(f"{e.id} rep {rep}/{powt} {k}: {m['makespan_ms']:.0f} ms", flush=True)
    finally:
        subprocess.run(["docker", "stop", KONTENER], capture_output=True)
        shutil.rmtree(wspolny, ignore_errors=True)
    s.koniec()
