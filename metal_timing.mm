// Read hardware timestamps for the active PyTorch Metal command buffer.
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#include <torch/mps.h>

extern "C" void *retain_current_buffer() {
    __block id<MTLCommandBuffer> buffer;
    dispatch_sync(torch::mps::get_dispatch_queue(), ^{
        auto current = (MPSCommandBuffer *)torch::mps::get_command_buffer();
        buffer = current.commandBuffer;
    });
    return (__bridge_retained void *)buffer;
}

extern "C" double elapsed_us_and_release(void *handle) {
    id<MTLCommandBuffer> buffer = (__bridge_transfer id<MTLCommandBuffer>)handle;
    if (buffer.status != MTLCommandBufferStatusCompleted) return -1;
    return (buffer.GPUEndTime - buffer.GPUStartTime) * 1e6;
}
