#pragma once

#ifdef MYCODEC_NVTX
#include <nvtx3/nvToolsExt.h>

class NvtxRange {
public:
    explicit NvtxRange(const char* name) { nvtxRangePushA(name); }
    ~NvtxRange() { nvtxRangePop(); }
    NvtxRange(const NvtxRange&) = delete;
    NvtxRange& operator=(const NvtxRange&) = delete;
};
#else
class NvtxRange {
public:
    explicit NvtxRange(const char*) {}
    ~NvtxRange() {}
};
#endif
