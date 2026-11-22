#pragma once

// proponowalbym taki bez dodatkowych parametrow i implementacja tutaj bo trywial
struct Layout {
    int width;
    int height;
    int pw;
    int ph;
    int cw;
    int ch;
    int mcu_cols;
    int mcu_rows;
    int mcus;
    int blocks;
};

inline Layout make_layout(int width, int height) {
    Layout l{};
    l.width = width;
    l.height = height;
    l.mcu_cols = (width + 15) / 16;
    l.mcu_rows = (height + 15) / 16;
    l.pw = l.mcu_cols * 16;
    l.ph = l.mcu_rows * 16;
    l.cw = l.pw / 2;
    l.ch = l.ph / 2;
    l.mcus = l.mcu_cols * l.mcu_rows;
    l.blocks = l.mcus * 6;
    return l;
}