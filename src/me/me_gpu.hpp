#pragma once
#include <memory>
#include <vector>
#include "me/me.hpp"

namespace me {

enum class GpuKernel { Global, Shared, Vsad };

constexpr int kMaxSharedRadius = 96;

struct GpuStageTimes {
    double h2d = 0.0;
    double search = 0.0;
    double d2h = 0.0;
};

class GpuSearch {
public:
    GpuSearch(int width, int height, int radius, GpuKernel kernel = GpuKernel::Shared);
    ~GpuSearch();
    GpuSearch(const GpuSearch&) = delete;
    GpuSearch& operator=(const GpuSearch&) = delete;
    GpuStageTimes run(const Plane& ref, const Plane& curr, std::vector<MotionVector>& mv);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}
