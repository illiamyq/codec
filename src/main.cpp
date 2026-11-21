#include <iostream>
#include "cli.hpp"

int main(int argc, char** argv) {
    Options opts;
    std::string error;
    if (!parse_args(argc, argv, opts, error)) {
        std::cerr << error << "\n" << usage();
        return 2;
    }
    std::cout << opts.device << " " << opts.input << " -> " << opts.output << "\n";
    return 0;
}