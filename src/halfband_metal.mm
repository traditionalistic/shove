#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "halfband.hpp"

namespace shove::halfband {
namespace {

struct Filter {
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    id<MTLCommandQueue> queue = [device newCommandQueue];
    id<MTLComputePipelineState> pipeline = nil;

    Filter() {
        static_assert(taps.size() == 192 && sizeof(int) == 4);
        if (!queue) return;
        // Keep the same signed Q26 rounding as Predictor, including negative ties.
        NSString* source = @R"metal(
            #include <metal_stdlib>
            using namespace metal;
            kernel void predict(device const int* input [[buffer(0)]],
                                device int* output [[buffer(1)]],
                                constant int* taps [[buffer(2)]],
                                constant uint& count [[buffer(3)]],
                                uint i [[thread_position_in_grid]]) {
                if (i >= count) return;
                device const int* p = input + 384 + i;
                long sum = 1 << 25;
                for (int j = 0; j < 192; ++j)
                    sum += long(taps[j]) * (p[-2 * j] + p[2 * j + 2]);
                output[i] = int(sum >> 26);
            }
        )metal";
        auto library = [device newLibraryWithSource:source options:nil error:nil];
        auto kernel = [library newFunctionWithName:@"predict"];
        if (kernel) pipeline = [device newComputePipelineStateWithFunction:kernel error:nil];
    }
};

} // namespace

bool metal(View source, const std::function<void()>& overlap,
           const std::function<void(std::span<const int>)>& receive) {
    @autoreleasepool {
        static const Filter filter;
        if (!filter.pipeline) return false;
        constexpr unsigned pad = 2 * taps.size();
        unsigned n = source.size() / 3;
        auto src = [filter.device newBufferWithLength:(n + 2 * pad) * sizeof(int)
                                              options:MTLResourceStorageModeShared];
        auto dst = [filter.device newBufferWithLength:n * sizeof(int)
                                              options:MTLResourceStorageModeShared];
        if (!src || !dst) return false;
        auto p = static_cast<int*>(src.contents);
        std::fill_n(p, pad, 0);
        for (unsigned i = 0; i < n; ++i) p[pad + i] = sample(&source[3 * i]);
        std::fill_n(p + pad + n, pad, 0);

        auto buffer = [filter.queue commandBuffer];
        auto encoder = [buffer computeCommandEncoder];
        if (!encoder) return false;
        [encoder setComputePipelineState:filter.pipeline];
        [encoder setBuffer:src offset:0 atIndex:0];
        [encoder setBuffer:dst offset:0 atIndex:1];
        [encoder setBytes:taps.data() length:sizeof(taps) atIndex:2];
        [encoder setBytes:&n length:sizeof(n) atIndex:3];
        auto threads = std::min<NSUInteger>(256, filter.pipeline.maxTotalThreadsPerThreadgroup);
        [encoder dispatchThreadgroups:MTLSizeMake((n + threads - 1) / threads, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
        [encoder endEncoding];
        [buffer commit];
        overlap();
        [buffer waitUntilCompleted];
        if (buffer.status != MTLCommandBufferStatusCompleted) return false;
        receive({static_cast<const int*>(dst.contents), n});
        return true;
    }
}

} // namespace shove::halfband
