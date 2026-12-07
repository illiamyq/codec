# iteracje implementacji

moja część to Koder intra MJPEG (JPEG baseline, 4:2:0): CPU, OpenMP, CUDA. Wszystkie urządzenia dają plik identyczny co do bajtu (SHA-256, `check.ps1`). pomiary są z parametrami 1080p, 30 klatek, `--preload`, mediany z 5 uruchomień. iteracje kodu (komity) tagowano,

---

## 0. Szkielet (`komity z tagiem v0-szkielet`)
Zrobiono bazowe programy `hello_cpu`, `hello_omp`, `hello_cuda`, Cmake, sprawdzono środowisko (VS 2022, CUDA, FFmpeg).

## 1. CLI, wejście wideo, pomiar (`komity z tagiem v1-cli-io`)
1. Co zrobiono: parser argumentów do cli dla dalszej pracy i uruchomienia poszczegolnych modulow, `VideoReader` (Y4M 4:2:0 i surowe RGB24 z `--size`), `Timer`, `StageRecord`, wyjście JSON.

2. do sprawdzenia: brak kodowania, tylko wczytanie i pomiar.
Na tym etapie jest tylko wczytanie i pomiar. Natomiast powstalo jedno miejsce na późniejsze pomiary, czytelniejszty JSON, wejście z Y4M i RGB.

## 2. Etapy CPU (`v2-etapy-cpu`)
wzorujac potokiem jak w jpeg baseline https://www.comp.nus.edu.sg/~cs5342/readings/wallace.pdf zrobiono po kolei etapy 
1. kolor BT.601, 
2. podpróbkowanie 2×2, 
3. dopełnienie do 16, bloki w kolejności MCU,
4. DCT macierzowe C·X·Cᵀ, 
5. kwantyzacja (Annex K, skala jak libjpeg), 
6. zigzag, DPCM z restartem, RLE (ZRL, EOB).
tablice i zigzag z pamięci, niezweryfikowane
na tym etapie napisano rowniez skrypt testowy **Testy:** `test_stages` OK (zigzag, DCT vs wzór naiwny, blok stały, RLE, DPCM); kryterium błędu DCT < 1e-2. Bajty na etap dla 640×360: kolor 21 196 800, bloki i DCT po 42 393 600.

## 3. Strumień JPEG (`v3-jpeg-huffman`)
**Co zrobiono:** standardowe tablice Huffmana, BitWriter (byte stuffing, dopełnianie jedynkami), nagłówki SOI/APP0/DQT/SOF0/DHT/DRI/SOS, markery RSTn, EOI. Restart co wiersz MCU.
 stałe tablice Huffmana: pliki o prawie 28% większe niż FFmpeg z optymalnymi tablicami; PSNR przy tym samym rozmiarze niższy o 0,3–1,8 dB.
**Co lepiej:** pełny, poprawny MJPEG dekodowany przez FFmpeg.
Testy i wyniki (obecnie 360p, 30 klatek): FFmpeg dekoduje bez błędów; nagłówki 629 B na klatkę; ok. 24,9 kB na klatkę (27,8× względem RGB24, jakość 90); krzywa PSNR monotoniczna (28,0 dB przy 311 kB, 44,2 dB przy 941 kB). Czasy etapów (jedno uruchomienie, 1 wątek): kwantyzacja 60 ms, kolor 54, DCT 50, RLE 23, Huffman 14, zapis 2,6; entropia ok. 16% czasu.
(?) jakości względem FFmpeg nie koniecznie poprawiać, celem jest przede wszystkim referencja do skalowania.

## 3+. OpenMP (`krok-openmp`)
Dodano OpenMP do istniejących etapów: kolor, podpróbkowanie i padding (wiersze), DCT, kwantyzacja, zigzag i RLE (bloki) oraz DPCM i Huffman (segmenty restartu). Restart co wiersz MCU pozwolił kodować segmenty niezależnie, do osobnych buforów, które są później łączone z markerami RSTn. Zamiast `collapse` użyto jednej pętli po MCU (MSVC obsługuje tylko OpenMP 2.0).

W testach wynik jest bajt w bajt z CPU. czeste rozwiązanie w podobnym projekcie to skrypty i dodałem `check.ps1`, `psnr.ps1`, `rd_curve.ps1` i `scaling.ps1`.

W wynikach wychodzi 1114 ms (1 wątek), 317 ms (8), 292 ms (12), 337 ms (16). Maksymalne przyspieszenie ok. 4x, !wazny wniosek: bez zysku powyżej 8 wątków. DCT, kolor i kwantyzacja przyspieszają ok. 4×, ale bloki tylko 1,2×, a DPCM porównywalny dla obu wersji (trochę lepiej ale niewystarczająco by stwierdzić przewagę)

!! Wprowadzono medianę z 5 pomiarów, generalnie pojedyńcze pomiary dają dośc różny wynik i w późniejszym etapie trzeba oczywiśćie dużo więcej instancji.
Ważny wynik: bez restartów (`-Restart 0`) Huffman trwa 132 ms zamiast 24 ms i nie skaluje się. Restart interval jest więc potrzebny do równoległego kodowania entropii co w sumie było przewidywane.
trzeba też sprawdzić możliwy wpływ przepustowości pamięci i spadku taktowania CPU przy pełnym obciążeniu w bardziej rozszerzonej wersji testowania.

## 4. CUDA v0 (`v4-gpu-podstawy`)
na GPU przeniesiono wszystkie etapy do DPCM włącznie: kolor, podpróbkowanie, padding, bloki, DCT (1 wątek = 1 blok), kwantyzacja, zigzag, DPCM. W tym w póżniejszych etapach będzie RLE i Huffman, które obecnie na CPU. tablice w pamięci stałej, `--fmad=false` żeby wyniki zgadzały się z CPU co do bitu.
w testach buforów pośrednich hashe zgodne.

wyniki 1080p: ok. 173 ms (CPU 1 wątek 1114 ms, OpenMP 292–317 ms). podział czasu:
- kopie H2D + D2H ok. 42-46% na roznych uruchomieniach
- jądra mniej 30% (najdłuższe DCT, 17,5 ms)
- RLE + Huffman na CPU mniej niz 35% (tak bardziej 28%)
intermediate wniosek: po przyspieszeniu obliczeń widać już entropię na CPU, ale większym kosztem są kopie.
do sprawdzenia przede wszystikm entropia na GPU, nakładanie kopii i entropii z obliczeniami & DCT w shared memory, 

## 5. Potok klatek (`v5-gpu-potok`)
dodano pamięć przypiętą (pinned), nieblokujące strumienie CUDA i `--slots N`. w tym podejściu GPU liczy kolejną klatkę, a CPU w tym czasie koduje entropię poprzedniej. do tego `--preload` (całe wejście w RAM przed pomiarem), etap `calosc` i test asynchroniczny (8 klatek na 3 slotach).

z tego co tutaj https://developer.nvidia.com/blog/how-overlap-data-transfers-cuda-cc/ to GPU ma osobne jednostki do kopiowania i do liczenia, więc jak każda klatka idzie w swoim strumieniu, to kopia jednej klatki może się dziać w tym samym czasie co liczenie drugiej. warunek jest taki, że pamięć po stronie CPU musi być przypięta, inaczej kopia i tak czeka.
(tez pinned przyspiesza same kopie? https://developer.nvidia.com/blog/how-optimize-data-transfers-cuda-cc/): zwykłą pamięć sterownik najpierw przepisuje do swojego bufora pinned i dopiero potem wysyła na GPU, z pinned to jedno kopiowanie odpada.
- hashe CUDA = CPU (360p, 1080p, też przy ponownym użyciu slotów)
- pinned: kopie krótsze o 21-26%, ok. 6,5 GB/s
- `calosc`: 202,1 ms (1 slot) -> 113,2 ms (3 sloty), 1,78x
- 10,8x vs CPU 1 wątek, 3,6x vs OpenMP. zgadza się: transfer to granica łącza (PCIe 3.0 x8, teor. ok. 7,9 GB/s)
- też nie wychodzi przewidywane ok. 49 ms, wyszło ponad 2x więcej, kopie to ok. 60% czasu GPU
- (?) H2D rośnie z 29,3 do 39,8 ms przy 3 slotach, nie sprawdzone w Nsight

## 6. DCT w pamięci współdzielonej (`v6-gpu-dct-shared`)
DCT przepisane na shared memory: 4 bloki na CTA, 256 wątków, kolejność działań bez zmian, żeby hashe zostały identyczne.
- hashe bez zmian, `test_gpu` i `check.ps1` OK
- jądro 13,8 -> 5,8 ms
- `calosc` praktycznie bez zmian, DCT to tylko 10-15% czasu
- (?) wcześniej DCT 17,3-17,5 ms, porównać mediany

## wstępne pomiary (1080p, 30 klatek, `--preload`)
 
| konfiguracja | `calosc` (ms) | przyspieszenie vs cpu_1 |
|---|---|---|
| cpu, 1 wątek | 1218,7 | 1× |
| omp, 16 wątków | 411,7 | 3,0× |
| cuda, `--slots 1` | 202,1 | 6,0× |
| cuda, `--slots 3`, RLE na CPU (najlepsza) | 113,2* | 10,8× (ok. 3,8 ms na klatkę, ok. 265 klatek/s) |

* kilka razy uruchamiałem pomiary 113,2 (w późniejszej sesji ok. 111,1, 110.7; założono, że różnice wynikają z szumu)

## 7. RLE na GPU z kompakcją (`v7-gpu-rle`)
pomiary wstepne dla gpu rle
...
| cuda, `--slots 3`, `--rle gpu` | 131,3 (?) | ok. 9,3× (gorsza od RLE na CPU) |
...
samo RLE w jpeg https://en.wikipedia.org/wiki/JPEG#Entropy_coding
RLE na GPU (`k_rle`) + kompakcja symboli (`k_compact`, `cub::DeviceScan::ExclusiveSum`), dwie fazy: najpierw liczniki, potem symbole. po stronie CPU `encode_scan_compact`, i dodano w uruchomieniu opcje `--rle gpu|cpu`.

z tego co tutaj https://developers.redhat.com/articles/2024/08/15/your-first-gpu-algorithm-scanprefix-sum to kompakcja działa na zaszdzie ze każdy blok 8x8 ma miejsce na max 64 symbole, ale zwykle używa kilku. najpierw każdy blok liczy, ile symboli wyprodukował, np. [3, 0, 5, 2]. suma prefiksowa robi z tego miejsca startu w buforze wyjściowym, [0, 3, 3, 8], więc każdy blok może od razu przepisać swoje symbole we właściwe miejsce, bez czekania na inne i bez dziur. stąd te dwie fazy.

- hashe zgodne z CPU
- zgadza się: D2H mniejsze o ok. 80% (30 -> 6 ms)
- nie zgadza się: `calosc` 131,3 ms zamiast 113,2 ms (RLE na CPU)
- prawdopodobnie: jądra rle + kompakcja ok. 17 ms i synchronizacja między fazami zjadają zysk
- !! domyślne w kodzie jest `--rle gpu` (`cli.hpp`), choć szybsze jest `--rle cpu`
- wniosek: mniej kopiowanych danych nie znaczy szybciej
- po merge PR #2 wczorajrle cpu 95,6 ms, rle gpu 118,7 ms, kolejność ta sama, `check.ps1` OK
 

