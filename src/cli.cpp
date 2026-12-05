#include "cli.hpp"
#include <cstdlib>
#include <vector>

// szkielet dla bazowej konfigurancji cli, przez ktora mozna przjsc do testow na roznych platformach 
// (w tym juz dodalem opcje mode-intra ktora moglabys pozniej zupdatowac do inter tez)
// bazowa obsluga tych opcji w parse_args i - usage dla odniesienia w terminalu bezposrednio 

std::string usage() {
    return "uzycie: mycodec encode --mode intra --device cpu|omp|cuda [--rle cpu|gpu] [--threads N] [--slots N] [--preload] [--quality N] [--restart N] [--size WxH] [--fps N] [--json plik] wejscie wyjscie\n"
           "wejscie: .y4m (4:2:0) albo surowy RGB24 (wymaga --size)\n"
           "--restart: liczba MCU na segment (domyslnie jeden wiersz MCU, 0 = bez restartow)\n"
           "--threads: liczba watkow CPU (omp, a dla cuda: Huffman i ewentualnie RLE); domyslnie wszystkie\n"
           "--slots: liczba klatek w locie dla cuda (1..8, domyslnie 3)\n"
           "--rle: gdzie liczyc RLE dla cuda (gpu domyslnie, cpu = poprzednia wersja)\n"
           "--preload: wczytaj wszystkie klatki do pamieci przed kodowaniem (bez I/O w czasie)\n";
}

bool parse_args(int argc, char** argv, Options& opts, std::string& error) {
    if (argc < 2 || std::string(argv[1]) != "encode") {
        error = "pierwszym argumentem musi byc: encode";
        return false;
    }
    std::vector<std::string> positional;
    for (int i = 2; i < argc; i++) {
        const std::string arg = argv[i];
        if (arg == "--preload") {
            opts.preload = true;
            continue;
        }
        if (arg == "--mode" || arg == "--device" || arg == "--size" || arg == "--fps" ||
            arg == "--json" || arg == "--quality" || arg == "--restart" || arg == "--threads" ||
            arg == "--slots" || arg == "--rle") {
            if (i + 1 >= argc) {
                error = "brak wartosci dla " + arg;
                return false;
            }
            const std::string value = argv[++i];
            if (arg == "--mode") {
                opts.mode = value;
            } else if (arg == "--device") {
                opts.device = value;
            } else if (arg == "--fps") {
                opts.fps = std::atoi(value.c_str());
            } else if (arg == "--json") {
                opts.json_path = value;
            } else if (arg == "--quality") {
                opts.quality = std::atoi(value.c_str());
            } else if (arg == "--restart") {
                opts.restart = std::atoi(value.c_str());
                if (opts.restart < 0) {
                    error = "--restart musi byc >= 0";
                    return false;
                }
            } else if (arg == "--threads") {
                opts.threads = std::atoi(value.c_str());
                if (opts.threads < 1) {
                    error = "--threads musi byc >= 1";
                    return false;
                }
            } else if (arg == "--slots") {
                opts.slots = std::atoi(value.c_str());
                if (opts.slots < 1 || opts.slots > 8) {
                    error = "--slots musi byc w zakresie 1..8";
                    return false;
                }
            } else if (arg == "--rle") {
                opts.rle = value;
                if (value != "cpu" && value != "gpu") {
                    error = "--rle musi byc: cpu albo gpu";
                    return false;
                }
            } else {
                const size_t x = value.find('x');
                if (x == std::string::npos) {
                    error = "--size wymaga formatu WxH";
                    return false;
                }
                opts.width = std::atoi(value.substr(0, x).c_str());
                opts.height = std::atoi(value.substr(x + 1).c_str());
            }
        } else if (arg.rfind("--", 0) == 0) {
            error = "nieznana opcja: " + arg;
            return false;
        } else {
            positional.push_back(arg);
        }
    }
    if (opts.mode != "intra") {
        error = "obslugiwany tryb: intra";
        return false;
    }
    if (opts.device != "cpu" && opts.device != "omp" && opts.device != "cuda") {
        error = "--device musi byc: cpu, omp albo cuda";
        return false;
    }
    if (opts.quality < 1 || opts.quality > 100) {
        error = "--quality musi byc w zakresie 1..100";
        return false;
    }
    if (positional.size() != 2) {
        error = "wymagane dokladnie dwa argumenty: wejscie i wyjscie";
        return false;
    }
    opts.input = positional[0];
    opts.output = positional[1];
    return true;
}