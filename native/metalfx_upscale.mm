// Standalone Apple Silicon MetalFX Spatial Scaler for Moldavite Frame Buffer previews.
// Reads raw RGBA8 (in_w x in_h) from stdin, upscales via MTLFXSpatialScaler on Metal GPU
// to (out_w x out_h), and writes raw RGBA8 to stdout.
// Usage: silica-metalfx-upscale <in_w> <in_h> <out_w> <out_h>

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalFX/MetalFX.h>

#include <cstdio>
#include <cstdlib>
#include <vector>

int main(int argc, char** argv)
{
    @autoreleasepool {
        if (argc != 5) {
            std::fprintf(stderr, "Usage: %s <in_w> <in_h> <out_w> <out_h>\n", argv[0]);
            return 2;
        }
        const NSUInteger inW = static_cast<NSUInteger>(std::strtoul(argv[1], nullptr, 10));
        const NSUInteger inH = static_cast<NSUInteger>(std::strtoul(argv[2], nullptr, 10));
        const NSUInteger outW = static_cast<NSUInteger>(std::strtoul(argv[3], nullptr, 10));
        const NSUInteger outH = static_cast<NSUInteger>(std::strtoul(argv[4], nullptr, 10));
        if (!inW || !inH || !outW || !outH || inW > 8192 || inH > 8192 || outW > 8192 || outH > 8192) {
            std::fprintf(stderr, "Invalid dimensions\n");
            return 2;
        }

        const size_t inBytes = inW * inH * 4;
        const size_t outBytes = outW * outH * 4;
        std::vector<uint8_t> inBuf(inBytes);
        if (std::fread(inBuf.data(), 1, inBytes, stdin) != inBytes) {
            std::fprintf(stderr, "Short read on stdin\n");
            return 3;
        }

        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device) {
            std::fprintf(stderr, "No Metal device available\n");
            return 4;
        }
        if (![MTLFXSpatialScalerDescriptor supportsDevice:device]) {
            std::fprintf(stderr, "MetalFX Spatial Scaler unsupported on this device\n");
            return 5;
        }

        MTLFXSpatialScalerDescriptor* desc = [[MTLFXSpatialScalerDescriptor alloc] init];
        desc.inputWidth = inW;
        desc.inputHeight = inH;
        desc.outputWidth = outW;
        desc.outputHeight = outH;
        desc.colorTextureFormat = MTLPixelFormatRGBA8Unorm;
        desc.outputTextureFormat = MTLPixelFormatRGBA8Unorm;
        desc.colorProcessingMode = MTLFXSpatialScalerColorProcessingModePerceptual;

        id<MTLFXSpatialScaler> scaler = [desc newSpatialScalerWithDevice:device];
        if (!scaler) {
            std::fprintf(stderr, "Failed to create MTLFXSpatialScaler\n");
            return 6;
        }

        MTLTextureDescriptor* inTexDesc =
            [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                               width:inW
                                                              height:inH
                                                           mipmapped:NO];
        inTexDesc.storageMode = MTLStorageModeShared;
        inTexDesc.usage = scaler.colorTextureUsage | MTLTextureUsageShaderRead;

        MTLTextureDescriptor* outTexDesc =
            [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                               width:outW
                                                              height:outH
                                                           mipmapped:NO];
        outTexDesc.storageMode = MTLStorageModePrivate;
        outTexDesc.usage = scaler.outputTextureUsage | MTLTextureUsageShaderWrite | MTLTextureUsageRenderTarget;

        MTLTextureDescriptor* readbackDesc =
            [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                               width:outW
                                                              height:outH
                                                           mipmapped:NO];
        readbackDesc.storageMode = MTLStorageModeShared;
        readbackDesc.usage = MTLTextureUsageShaderRead;

        id<MTLTexture> inTex = [device newTextureWithDescriptor:inTexDesc];
        id<MTLTexture> outTex = [device newTextureWithDescriptor:outTexDesc];
        id<MTLTexture> readbackTex = [device newTextureWithDescriptor:readbackDesc];
        if (!inTex || !outTex || !readbackTex) {
            std::fprintf(stderr, "Failed to allocate Metal textures\n");
            return 7;
        }

        [inTex replaceRegion:MTLRegionMake2D(0, 0, inW, inH)
                 mipmapLevel:0
                   withBytes:inBuf.data()
                 bytesPerRow:inW * 4];

        id<MTLCommandQueue> queue = [device newCommandQueue];
        id<MTLCommandBuffer> cmdBuf = [queue commandBuffer];
        scaler.colorTexture = inTex;
        scaler.outputTexture = outTex;
        scaler.inputContentWidth = inW;
        scaler.inputContentHeight = inH;
        [scaler encodeToCommandBuffer:cmdBuf];

        id<MTLBlitCommandEncoder> blit = [cmdBuf blitCommandEncoder];
        [blit copyFromTexture:outTex
                  sourceSlice:0
                  sourceLevel:0
                 sourceOrigin:MTLOriginMake(0, 0, 0)
                   sourceSize:MTLSizeMake(outW, outH, 1)
                    toTexture:readbackTex
             destinationSlice:0
             destinationLevel:0
            destinationOrigin:MTLOriginMake(0, 0, 0)];
        [blit endEncoding];

        [cmdBuf commit];
        [cmdBuf waitUntilCompleted];

        if (cmdBuf.status != MTLCommandBufferStatusCompleted) {
            std::fprintf(stderr, "MetalFX command buffer failed\n");
            return 8;
        }

        std::vector<uint8_t> outBuf(outBytes);
        [readbackTex getBytes:outBuf.data()
                  bytesPerRow:outW * 4
                   fromRegion:MTLRegionMake2D(0, 0, outW, outH)
                  mipmapLevel:0];

        if (std::fwrite(outBuf.data(), 1, outBytes, stdout) != outBytes) {
            std::fprintf(stderr, "Short write on stdout\n");
            return 9;
        }
        std::fflush(stdout);
        return 0;
    }
}
