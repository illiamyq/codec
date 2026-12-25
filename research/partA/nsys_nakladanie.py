"""Analiza profilu Nsight Systems: czy kopie i jadra na GPU nakladaja sie w czasie.

Wejscie: plik .sqlite, ktory tworzy `nsys stats plik.nsys-rep` (albo `nsys export --type sqlite`).
Uzycie:  python research/partA/nsys_nakladanie.py build/demo/potok.sqlite

Drukuje: sumy czasow H2D / D2H / jader, czas nakladania sie tych operacji, bezczynnosc GPU,
przepustowosc kopii i kolejnosc operacji GPU dla pierwszych klatek (strumien, rodzaj, start, koniec).
Zapisuje tez wszystkie operacje GPU do data/nsys_potok.csv (z tego analyze.py rysuje wykres 18).
"""
import csv
import sqlite3
import statistics as st
import sys
from pathlib import Path

MIN_COPY_BYTES = 1_000_000  # pomija male kopie (tablice do pamieci stalej)


def union_ns(iv):
    total, cur_s, cur_e = 0, None, None
    for s, e in sorted(iv):
        if cur_s is None or s > cur_e:
            if cur_s is not None:
                total += cur_e - cur_s
            cur_s, cur_e = s, e
        else:
            cur_e = max(cur_e, e)
    return total + (cur_e - cur_s if cur_s is not None else 0)


def overlap_ns(a, b):
    ev = [(s, 1, 0) for s, _ in a] + [(e, -1, 0) for _, e in a] + [(s, 1, 1) for s, _ in b] + [(e, -1, 1) for _, e in b]
    ev.sort()
    cnt, last, total = [0, 0], None, 0
    for t, d, w in ev:
        if last is not None and cnt[0] > 0 and cnt[1] > 0:
            total += t - last
        last = t
        cnt[w] += d
    return total


def main(path):
    c = sqlite3.connect(path)
    mem = c.execute("select start, end, copyKind, bytes, streamId from CUPTI_ACTIVITY_KIND_MEMCPY "
                    "where bytes > ? order by start", (MIN_COPY_BYTES,)).fetchall()
    ker = c.execute("select start, end, streamId from CUPTI_ACTIVITY_KIND_KERNEL order by start").fetchall()
    h2d = [(s, e, b) for s, e, k, b, _ in mem if k == 1]
    d2h = [(s, e, b) for s, e, k, b, _ in mem if k == 2]
    kr = [(s, e) for s, e, _ in ker]
    H, D = [(s, e) for s, e, _ in h2d], [(s, e) for s, e, _ in d2h]
    ms = lambda ns: ns / 1e6
    t0 = min(s for s, _ in H + D + kr)
    t1 = max(e for _, e in H + D + kr)
    busy = union_ns(H + D + kr)

    print(f"aktywnosc GPU od pierwszej do ostatniej operacji: {ms(t1 - t0):.1f} ms")
    print(f"H2D: {len(H)} kopii, {ms(union_ns(H)):.1f} ms | D2H: {len(D)} kopii, {ms(union_ns(D)):.1f} ms | "
          f"jadra: {len(kr)}, {ms(union_ns(kr)):.1f} ms")
    print(f"GPU zajete: {ms(busy):.1f} ms, bezczynne w tym czasie: {ms(t1 - t0 - busy):.1f} ms")
    print(f"nakladanie H2D z D2H: {ms(overlap_ns(H, D)):.1f} ms")
    print(f"nakladanie kopii z jadrami: {ms(overlap_ns(H + D, kr)):.1f} ms")
    for name, L in (("H2D", h2d), ("D2H", d2h)):
        if L:
            med = st.median(e - s for s, e, _ in L)
            print(f"{name}: mediana {ms(med):.3f} ms na kopie, {L[0][2] / med:.2f} GB/s")
    print("H2D po kolei [ms]:", [round(ms(e - s), 2) for s, e, _ in h2d])

    print("\nkolejnosc operacji GPU (strumien, rodzaj, start, koniec w ms; jadra jednej klatki scalone):")
    ops = [(s, e, sid, "jadra") for s, e, sid in ker] + \
          [(s, e, sid, "H2D" if k == 1 else "D2H") for s, e, k, _, sid in mem]
    ops.sort()
    seq = []
    for s, e, sid, kind in ops:
        if seq and seq[-1][2] == sid and seq[-1][3] == kind == "jadra":
            seq[-1][1] = e
        else:
            seq.append([s, e, sid, kind])
    for s, e, sid, kind in seq[:18]:
        print(f"  {sid:>3} {kind:<6} {ms(s - t0):7.2f} {ms(e - t0):7.2f}")

    # zapis osi czasu do repo (profil .nsys-rep/.sqlite jest poza repo) -> wykres 18 w analyze.py
    names = dict(c.execute("select id, value from StringIds"))
    kn = c.execute("select start, end, streamId, shortName from CUPTI_ACTIVITY_KIND_KERNEL").fetchall()
    rows = [(s, e, sid, "jadro", names.get(n, "?"), 0) for s, e, sid, n in kn] + \
           [(s, e, sid, "H2D" if k == 1 else "D2H", "", b) for s, e, k, b, sid in mem]
    rows.sort()
    out = Path(__file__).resolve().parent / "data" / "nsys_potok.csv"
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["start_ms", "koniec_ms", "strumien", "rodzaj", "jadro", "bajty"])
        for s, e, sid, kind, name, b in rows:
            w.writerow([f"{ms(s - t0):.4f}", f"{ms(e - t0):.4f}", sid, kind, name, b])
    print("\nzapisano", out)


if __name__ == "__main__":
    main(sys.argv[1])
